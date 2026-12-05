"""Entrena el predictor G(y) ~ S x, como `predict_sx.py` de GSNR, en el toro.

Mismo esquema que GSNR (https://github.com/yromariogh/GSNR):

    y = A x,   x0 = A^T y,   x_hat = UNet(x0),   pérdida = mean((S x_hat - S x)^2)

con cada pieza cambiada por su versión topológica:

    H (matriz)                 -> A = KSpaceMask (submuestreo en espacio k)
    L (laplaciano de grafo)    -> L_1 (laplaciano de Hodge en aristas)
    S (autovectores de PnLPn)  -> SmoothNullModes (modos nulos suaves por
                                  componente de Hodge, aplicados con FFT)
    UNetLeon con ceros         -> UNetLeon con relleno periódico
    imágenes                   -> campos solenoidales de CIFARFields

Uso:
    python -m tsnr.train.predict_sx --p 0.1 --modes c --epochs 50
"""
import argparse
import time
from pathlib import Path

import torch
import yaml

from tsnr.complex.grid import d1
from tsnr.data.cifar import DEFAULT_ROOT, CIFARFields
from tsnr.models.unet import UNetLeon
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.nullmodes import NULL_MODES, SmoothNullModes

RESULTS_ROOT = Path(__file__).resolve().parents[2] / "results"
EPS = 1e-12


def snr_db(signal, error):
    """10 log10(señal / error) por muestra, a partir de energías (B,)."""
    return 10 * torch.log10(signal.clamp_min(EPS) / error.clamp_min(EPS))


def field_energy(u):
    return u.pow(2).sum(dim=(1, 2, 3))


def predict(model, A, x, amp=False):
    """x -> (x0, x_hat): retroproyección de las medidas y salida de la red.

    Con `amp`, la red corre en precisión mixta (solo en CUDA); la salida vuelve
    a float32 porque S y las métricas usan FFT.
    """
    x0 = A.adjoint(A(x))
    with torch.autocast(x.device.type, enabled=amp and x.device.type == "cuda"):
        x_hat = model(x0)
    return x0, x_hat.float()


def batch_metrics(A, S, x, x0, x_hat):
    """Sumas sobre el lote (para promediar por muestra al final).

    snr_sx     : SNR de los coeficientes predichos, S x_hat contra S x.
    snr_x0     : SNR de la retroproyección x0 contra x (sin red).
    snr_rec    : SNR de x0 + S^T S x_hat contra x (medidas + modos predichos).
    snr_oracle : SNR de x0 + S^T S x contra x: el techo para esta S.
    coverage   : fracción de la energía nula de x que capturan los modos de S.
    """
    sx, sx_hat = S(x), S(x_hat)
    e_sx, e_err = S.energy(sx), S.energy(sx_hat - sx)
    e_x, e_null = field_energy(x), field_energy(x - x0)
    return {
        "snr_sx": snr_db(e_sx, e_err).sum(),
        "snr_x0": snr_db(e_x, e_null).sum(),
        "snr_rec": snr_db(e_x, field_energy(x - x0 - S.adjoint(sx_hat))).sum(),
        "snr_oracle": snr_db(e_x, e_null - e_sx).sum(),
        "coverage": (e_sx / e_null.clamp_min(EPS)).sum(),
    }


def run_epoch(model, A, S, data, order, batch_size, device, optimizer=None, scaler=None):
    """Una pasada sobre `data` en el orden `order`; entrena si hay optimizador.

    `data` solo necesita `batch(idx, device) -> (B, 2, H, W)`. `scaler` es un
    `torch.amp.GradScaler`; si está activo, la red corre en precisión mixta.
    """
    train = optimizer is not None
    amp = scaler is not None and scaler.is_enabled()
    model.train(train)
    totals, n = {}, 0
    with torch.set_grad_enabled(train):
        for start in range(0, len(order), batch_size):
            x = data.batch(order[start:start + batch_size], device)
            x0, x_hat = predict(model, A, x, amp)
            loss = S.mse(x_hat, x)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            with torch.no_grad():
                stats = batch_metrics(A, S, x, x0, x_hat)
                stats["loss"] = loss.detach() * x.shape[0]
                for k, v in stats.items():
                    totals[k] = totals.get(k, 0.0) + v
            n += x.shape[0]
    return {k: float(v) / n for k, v in totals.items()}


def save_figure(path, model, A, S, data, device, rows=3):
    """Vorticidad de x, S^T S x_hat, S^T S x y x0: la figura por época de GSNR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = min(rows, len(data))
    model.eval()
    with torch.no_grad():
        x = data.batch(torch.arange(rows), device)
        x0, x_hat = predict(model, A, x)
        sx, sx_hat = S(x), S(x_hat)
        snr = snr_db(S.energy(sx), S.energy(sx_hat - sx))
        cols = [d1(v).cpu().numpy() for v in (x, S.adjoint(sx_hat), S.adjoint(sx), x0)]
    titles = ["x", r"$S^\top G(x_0)$", r"$S^\top S\,x$", r"$x_0 = A^\top y$"]
    fig, axs = plt.subplots(rows, 4, figsize=(11, 2.8 * rows), squeeze=False)
    for i in range(rows):
        for j, (w, title) in enumerate(zip(cols, titles)):
            lim = float(abs(w[i]).max()) or 1.0
            axs[i, j].imshow(w[i], cmap="RdBu_r", vmin=-lim, vmax=lim)
            axs[i, j].set_title(title + (f"\nSNR = {snr[i]:.2f} dB" if j == 1 else ""))
            axs[i, j].set_axis_off()
    fig.suptitle("Vorticidad (d1 del campo)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_dir(args):
    name = (f"cifar_kspace_{args.fraction}_{''.join(args.modes)}"
            f"_p_{args.p}_lr_{args.lr}")
    return Path(args.out) / "models" / name


def main(args):
    """Entrena con los campos de CIFAR-10."""
    if args.n != 32:
        raise SystemExit("los campos de CIFAR-10 son de 32 x 32: usa --n 32")
    train = CIFARFields("train", args.kind, root=args.data_root)
    val = CIFARFields("val", args.kind, root=args.data_root)
    return fit(args, train, val)


def fit(args, train, test):
    """Entrena y valida; `train` y `test` exponen `__len__` y `batch(idx, device)`.

    Guarda en `run_dir(args)`: config.yaml, model.pt (pesos de la última época),
    metrics.yaml (historial) y una figura por época. Devuelve el historial.
    """
    if args.device == "cuda" and not torch.cuda.is_available():
        print("aviso: CUDA no está disponible en este entorno; se usa la CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    n_train = min(len(train), args.num_train_images or len(train))
    n_val = min(len(test), args.num_val_images or len(test))
    if args.debug:
        n_train, n_val, args.epochs = min(n_train, 256), min(n_val, 128), min(args.epochs, 2)

    mask = random_mask(args.n, args.n, args.fraction, seed=args.mask_seed)
    A = KSpaceMask(mask).to(device)
    S = SmoothNullModes(mask, args.p, args.modes).to(device)
    model = UNetLeon(2, args.base_channel, args.padding).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp and device.type == "cuda")

    out = run_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**vars(args), "modes": list(args.modes), "p_eff": S.p_eff,
                        "rank": S.rank, "n_null": S.n_null, "tau": S.tau,
                        "n_train": n_train, "n_val": n_val}, f, sort_keys=False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"dispositivo: {device} | UNetLeon: {n_params / 1e6:.2f} M parámetros")
    print(f"máscara: {int(mask.sum())}/{mask.numel()} frecuencias medidas | "
          f"S: modos {'+'.join(args.modes)}, {S.n_sel}/{S.n_null} frecuencias nulas "
          f"(p efectivo {S.p_eff:.4f}), rango {S.rank}")
    print(f"entrenamiento: {n_train} campos | validación: {n_val} | salida: {out}")

    g = torch.Generator().manual_seed(args.seed)
    val_order = torch.arange(n_val)
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = torch.randperm(n_train, generator=g)
        tr = run_epoch(model, A, S, train, order, args.batch_size, device, optimizer, scaler)
        va = run_epoch(model, A, S, test, val_order, args.batch_size, device, scaler=scaler)
        dt = time.time() - t0
        history.append({"epoch": epoch, "seconds": dt,
                        **{f"train_{k}": v for k, v in tr.items()},
                        **{f"val_{k}": v for k, v in va.items()}})
        print(f"época {epoch}/{args.epochs} ({dt:.0f} s) | "
              f"pérdida {tr['loss']:.4f} / val {va['loss']:.4f} | "
              f"SNR Sx {tr['snr_sx']:.2f} / val {va['snr_sx']:.2f} dB | "
              f"val rec {va['snr_rec']:.2f} dB (x0 {va['snr_x0']:.2f}, "
              f"techo {va['snr_oracle']:.2f})", flush=True)
        torch.save(model.state_dict(), out / "model.pt")
        with open(out / "metrics.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(history, f, sort_keys=False)
        if not args.no_figures:
            save_figure(out / f"reconstruction_epoch_{epoch}.png", model, A, S, test, device)
    return history


def build_parser():
    parser = argparse.ArgumentParser(description="Entrena G(y) ~ S x en el toro.")
    parser.add_argument("--n", type=int, default=32, help="Lado de la malla (múltiplo de 8)")
    parser.add_argument("--kind", type=str, default="sol", choices=["sol", "coupled", "indep"],
                        help="Conjunto de campos de CIFAR-10")
    parser.add_argument("--fraction", type=float, default=0.25,
                        help="Fracción de frecuencias medidas")
    parser.add_argument("--mask_seed", type=int, default=0, help="Semilla de la máscara")
    parser.add_argument("--p", type=float, default=0.1,
                        help="Fracción de los modos nulos que entra en S")
    parser.add_argument("--modes", type=lambda s: tuple(s), default=("c",),
                        help="Componentes de Hodge de S: c, g o gc")
    parser.add_argument("--base_channel", type=int, default=64, help="Ancho de la U-Net")
    parser.add_argument("--padding", type=str, default="circular",
                        choices=["circular", "zeros"],
                        help="Relleno de las convoluciones (zeros = GSNR original)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="Tasa de aprendizaje")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num_train_images", type=int, default=None,
                        help="Campos de entrenamiento (por defecto, los 45 000)")
    parser.add_argument("--num_val_images", type=int, default=None,
                        help="Campos de validación (por defecto, los 5 000)")
    parser.add_argument("--device", type=str, default="cuda", help="cuda o cpu")
    parser.add_argument("--amp", action="store_true",
                        help="Precisión mixta en la red (solo CUDA; más rápido)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--out", type=str, default=str(RESULTS_ROOT),
                        help="Carpeta de resultados")
    parser.add_argument("--no_figures", action="store_true", help="No guardar figuras")
    parser.add_argument("--debug", action="store_true", help="Corrida mínima de prueba")
    return parser


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    if any(j not in NULL_MODES for j in args.modes):
        raise SystemExit(f"--modes debe usar solo {NULL_MODES}: {args.modes!r}")
    return args


if __name__ == "__main__":
    main(parse_args())
