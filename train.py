"""Entrena un método de la comparación TSNR (B1, B3, T1, T2 o G).

    y = A x (+ ruido),   x_hat = modelo(y),   pérdida por componente de Hodge
    en el espacio nulo (o el error en los modos de S para la línea base GSNR)

Uso:
    python train.py --config configs/T2.yaml
    python train.py --config configs/B1.yaml --set data.kind=coupled train.seed=1
"""
import argparse
import copy
import time
from pathlib import Path

import torch
import yaml

from tsnr.data.cifar import DEFAULT_ROOT, KINDS, CIFARFields
from tsnr.hodge.projectors import TorusHodge
from tsnr.losses import CoefficientLoss, HodgeNullLoss, SmoothReg, TotalLoss
from tsnr.metrics import MetricMeter, count_parameters, field_metrics
from tsnr.models.heads import TRAINED, build_model, reconstruct
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.nullmodes import SmoothNullModes

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"


# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------

def _merge(base, new):
    out = copy.deepcopy(base)
    for k, v in new.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read(path):
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    return _merge(_read(path.parent / base), cfg) if base else cfg


def load_config(path=None, overrides=()):
    """Lee un YAML (con herencia `base:`) sobre configs/base.yaml y aplica
    sustituciones `clave.subclave=valor` (el valor se interpreta como YAML)."""
    cfg = _read(CONFIGS / "base.yaml")
    if path is not None:
        cfg = _merge(cfg, _read(path))
    for item in overrides:
        key, _, value = item.partition("=")
        node, *rest = key.split(".")
        target = cfg
        for part in [node, *rest][:-1]:
            if not isinstance(target.get(part), dict):
                raise KeyError(f"clave de configuración desconocida: {key!r}")
            target = target[part]
        leaf = key.split(".")[-1]
        if leaf not in target:
            raise KeyError(f"clave de configuración desconocida: {key!r}")
        target[leaf] = yaml.safe_load(value)
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg["method"] not in TRAINED:
        raise ValueError(f"método no entrenable: {cfg['method']!r} (opciones: {TRAINED})")
    if cfg["data"]["kind"] not in KINDS:
        raise ValueError(f"conjunto desconocido: {cfg['data']['kind']!r} (opciones: {KINDS})")


# --------------------------------------------------------------------------
# Piezas: datos, operador, modelo, pérdida
# --------------------------------------------------------------------------

def pick_device(name):
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        print("aviso: CUDA no está disponible en este entorno; se usa la CPU")
        return torch.device("cpu")
    return torch.device(name)


def load_fields(cfg, split, device=None, root=DEFAULT_ROOT):
    """Todos los campos (N, 2, 32, 32) de una partición de CIFAR-10."""
    d = cfg["data"]
    if d["size"] != 32:
        raise ValueError(f"los campos de CIFAR-10 son de 32 x 32, no de {d['size']}")
    return CIFARFields(split, d["kind"], d["margin"], d["chroma"], d["grad_fraction"], root=root).tensor(device)


def train_subset(n_total, n_train, seed):
    """Índices de los `n_train` campos de entrenamiento de la semilla `seed`.

    Depende solo de la semilla: todos los métodos ven el mismo subconjunto.
    """
    if n_train is None or n_train >= n_total:
        return torch.arange(n_total)
    return torch.randperm(n_total, generator=torch.Generator().manual_seed(1000 + seed))[:n_train]


def gsnr_modes(cfg):
    modes = cfg["gsnr"]["modes"]
    if modes == "auto":
        return ("c",) if cfg["data"]["kind"] == "sol" else ("g", "c")
    return tuple(modes)


def build_operator(cfg, device):
    """-> (op, hodge, S): operador de medida, Hodge y (solo para G) los modos de S."""
    o, n = cfg["operator"], cfg["data"]["size"]
    mask = random_mask(n, n, o["fraction"], seed=o["mask_seed"])
    op, hodge = KSpaceMask(mask).to(device), TorusHodge(n, n).to(device)
    S = SmoothNullModes(mask, cfg["gsnr"]["p"], gsnr_modes(cfg)).to(device) if cfg["method"] == "G" else None
    return op, hodge, S


def build_loss(cfg, op, hodge, S=None):
    lo = cfg["loss"]
    data = CoefficientLoss(S) if cfg["method"] == "G" else HodgeNullLoss(op, hodge, lo["weights"])
    reg = SmoothReg(op, hodge, lo["tau"], degree=lo["cheb_degree"]) if lo["lam"] else None
    return TotalLoss(data, reg, lo["lam"])


def measure(op, x, noise_std=0.0, generator=None):
    """y = A (x + ruido): ruido blanco de desviación `noise_std` visto por A."""
    if noise_std:
        x = x + noise_std * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return op(x)


@torch.no_grad()
def evaluate(method, model, op, hodge, x, noise_std=0.0, noise_seed=0, criterion=None, batch_size=1000):
    """Métricas medias de `method` sobre los campos `x` (ruido fijo por semilla)."""
    if model is not None:
        model.eval()
    gen = torch.Generator(device=x.device).manual_seed(noise_seed)
    meter, loss, n = MetricMeter(), 0.0, 0
    for s in range(0, len(x), batch_size):
        xb = x[s:s + batch_size]
        y = measure(op, xb, noise_std, gen)
        x_hat = reconstruct(method, model, op, y)
        meter.update(field_metrics(op, hodge, x_hat, xb, y))
        if criterion is not None:
            loss, n = loss + float(criterion(x_hat, xb)) * len(xb), n + len(xb)
    out = meter.mean()
    if criterion is not None:
        out["loss"] = loss / n
    return out


def batches(indices, batch_size, generator):
    """Flujo infinito de lotes de índices, por épocas barajadas sin repetición."""
    batch_size = min(batch_size, len(indices))
    while True:
        order = indices[torch.randperm(len(indices), generator=generator)]
        for s in range(0, len(order) - batch_size + 1, batch_size):
            yield order[s:s + batch_size]


# --------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------

def run_dir(cfg):
    d, t = cfg["data"], cfg["train"]
    return Path(cfg["out"]) / f"{cfg['method']}_{d['kind']}_seed{t['seed']}"


def fit(cfg, fields=None):
    """Entrena `cfg["method"]` y devuelve el historial de validación.

    `fields`: dict opcional {"train": tensor, "val": tensor} (N, 2, n, n) para
    no leer CIFAR-10 (tests). Guarda en `run_dir(cfg)` config.yaml, model.pt e
    history.yaml.
    """
    validate(cfg)
    t = cfg["train"]
    device = pick_device(cfg["device"])
    torch.manual_seed(t["seed"])
    if fields is None:
        fields = {s: load_fields(cfg, s, device) for s in ("train", "val")}
    x_train, x_val = fields["train"].to(device), fields["val"].to(device)
    cfg = _merge(cfg, {"data": {"size": x_train.shape[-1]}})
    subset = train_subset(len(x_train), cfg["data"]["n_train"], t["seed"]).to(device)

    op, hodge, S = build_operator(cfg, device)
    model = build_model(cfg["method"], op, hodge, S, cfg["model"]["base_channel"], cfg["model"]["padding"]).to(device)
    criterion = build_loss(cfg, op, hodge, S)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"])
    noise = cfg["operator"]["noise_std"]

    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"{cfg['method']} | {cfg['data']['kind']} | {len(subset)} campos de entrenamiento | "
          f"{count_parameters(model) / 1e6:.3f} M parámetros | {device} | {out}")

    sampler = torch.Generator().manual_seed(t["seed"])
    noise_gen = torch.Generator(device=device).manual_seed(t["seed"])
    stream = batches(subset.cpu(), t["batch_size"], sampler)
    history, running, n_run, t0 = [], 0.0, 0, time.time()
    for step in range(1, t["steps"] + 1):
        model.train()
        x = x_train[next(stream).to(device)]
        loss = criterion(model(measure(op, x, noise, noise_gen)), x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running, n_run = running + loss.detach(), n_run + 1
        if step % t["eval_every"] == 0 or step == t["steps"]:
            val = evaluate(cfg["method"], model, op, hodge, x_val, noise, criterion=criterion)
            history.append({"step": step, "seconds": time.time() - t0, "train_loss": float(running) / n_run,
                            **{f"val_{k}": v for k, v in val.items()}})
            running, n_run = 0.0, 0
            print(f"paso {step}/{t['steps']} | pérdida {history[-1]['train_loss']:.5f} / val {val['loss']:.5f} | "
                  f"NRMSE val {val['nrmse']:.4f} (nulo {val['nrmse_null']:.4f})", flush=True)
    torch.save(model.state_dict(), out / "model.pt")
    with open(out / "history.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(history, f, sort_keys=False)
    return history


def build_parser():
    parser = argparse.ArgumentParser(description="Entrena un método de la comparación TSNR.")
    parser.add_argument("--config", type=str, default=None, help="YAML de configs/ (por defecto, base.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                        help="Sustituciones, por ejemplo data.kind=coupled train.seed=1")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    fit(load_config(args.config, args.set))
