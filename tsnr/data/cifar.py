"""CIFAR-10 como fuente de campos vectoriales solenoidales en el toro.

Lee el formato oficial "python version" (lotes pickle) sin torchvision.
Cada imagen se usa como función de corriente `psi`:

    gris -> reescalado a size x size -> estandarizado -> ventana de Tukey
    x = d1T(psi) / rms + c,   c = flujo medio constante (parte armónica)

La ventana lleva `psi` a cero en los bordes; sin ella, el corte de la imagen al
envolverla en el toro crea un salto que d1T convierte en una línea de
vorticidad artificial en el borde.
"""
import hashlib
import pickle
import tarfile
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from tsnr.complex.grid import d1T

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"
FOLDER = "cifar-10-batches-py"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "datasets"


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_cifar10(root=DEFAULT_ROOT, download=True):
    """Devuelve la carpeta extraída; extrae el .tar.gz o lo descarga si falta."""
    root = Path(root)
    folder = root / FOLDER
    if (folder / "test_batch").exists():
        return folder
    tar = root / "cifar-10-python.tar.gz"
    if not tar.exists():
        if not download:
            raise FileNotFoundError(f"no está {tar}; usa download=True")
        root.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, tar)
    if _md5(tar) != MD5:
        raise RuntimeError(f"{tar} está corrupto (md5 no coincide)")
    with tarfile.open(tar) as t:
        if hasattr(tarfile, "data_filter"):
            t.extractall(root, filter="data")
        else:
            t.extractall(root)
    return folder


def load_cifar10(split="train", root=DEFAULT_ROOT, download=True):
    """-> (imágenes uint8 (N, 3, 32, 32), etiquetas int64 (N,)).

    split = "train" (50 000) o "test" (10 000).
    """
    folder = ensure_cifar10(root, download)
    if split == "train":
        files = [f"data_batch_{k}" for k in range(1, 6)]
    elif split == "test":
        files = ["test_batch"]
    else:
        raise ValueError(f"split desconocido: {split!r}")
    xs, ys = [], []
    for name in files:
        with open(folder / name, "rb") as f, warnings.catch_warnings():
            warnings.simplefilter("ignore")  # dtype antiguo en los pickles (numpy >= 2.4)
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"])
        ys.extend(d[b"labels"])
    x = np.concatenate(xs).reshape(-1, 3, 32, 32)
    return torch.from_numpy(x), torch.tensor(ys, dtype=torch.int64)


def tukey(n, alpha, dtype=torch.float32):
    """Ventana de Tukey de longitud n (alpha = fracción con coseno)."""
    if alpha <= 0:
        return torch.ones(n, dtype=dtype)
    t = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    w = torch.ones(n, dtype=torch.float64)
    a = alpha / 2
    lo, hi = t < a, t > 1 - a
    w[lo] = 0.5 * (1 - torch.cos(torch.pi * t[lo] / a))
    w[hi] = 0.5 * (1 - torch.cos(torch.pi * (1 - t[hi]) / a))
    return w.to(dtype)


def images_to_streamfunction(images, size=64, taper=0.25):
    """uint8 (B, 3, 32, 32) -> psi (B, size, size), media 0, desviación 1, con ventana."""
    x = images.float() / 255.0
    gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    psi = F.interpolate(gray[:, None], size=(size, size), mode="bilinear",
                        align_corners=False)[:, 0]
    psi = psi - psi.mean(dim=(-2, -1), keepdim=True)
    psi = psi / psi.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    w = tukey(size, taper, psi.dtype).to(psi.device)
    return psi * (w[:, None] * w[None, :])


def streamfunction_to_field(psi, mean_flow=None):
    """psi (B, H, W) -> campo solenoidal (B, 2, H, W) con RMS 1 + flujo medio."""
    u = d1T(psi)
    u = u / u.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
    if mean_flow is not None:
        u = u + mean_flow[:, :, None, None]
    return u


class CIFARFields(Dataset):
    """Campos solenoidales 64x64 a partir de CIFAR-10, generados al vuelo.

    El flujo medio de cada índice es determinista (semilla `seed + idx`), así
    que el conjunto de test es fijo entre corridas.
    """

    def __init__(self, split="train", size=64, taper=0.25, mean_flow_std=0.5,
                 seed=0, root=DEFAULT_ROOT, download=True):
        self.images, self.labels = load_cifar10(split, root, download)
        self.size, self.taper = size, taper
        self.mean_flow_std, self.seed = mean_flow_std, seed

    def __len__(self):
        return len(self.images)

    def mean_flow(self, idx):
        """Flujo medio (1, 2) del índice `idx`."""
        g = torch.Generator().manual_seed(self.seed + int(idx))
        return self.mean_flow_std * torch.randn(1, 2, generator=g)

    def __getitem__(self, idx):
        psi = images_to_streamfunction(self.images[idx:idx + 1], self.size, self.taper)
        return streamfunction_to_field(psi, self.mean_flow(idx))[0], self.labels[idx]

    def batch(self, idx, device=None):
        """Campos (B, 2, size, size) de los índices `idx`, calculados en `device`.

        Mismos campos que `__getitem__`, pero el lote entero pasa por la
        interpolación y `d1T` de una vez: es la vía rápida para entrenar en GPU.
        """
        idx = torch.as_tensor(idx).flatten().cpu()
        c = torch.cat([self.mean_flow(i) for i in idx]).to(device)
        psi = images_to_streamfunction(self.images[idx].to(device), self.size, self.taper)
        return streamfunction_to_field(psi, c)
