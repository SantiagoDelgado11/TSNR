"""Curva de cobertura de la línea base GSNR sobre los campos de CIFAR-10.

Cobertura C(p) = energía del espacio nulo que capturan los modos de S (los
`p` más suaves de cada componente de Hodge) / energía total del espacio nulo,
promediada por muestra. También da el techo de la reconstrucción
x0 + S^T S x (el NRMSE que quedaría con una predicción perfecta de S x).

Solo sirve para elegir `p` en la línea base GSNR; los métodos TSNR no usan S.
Se calcula sobre validación: el test no se toca hasta la evaluación final.

Uso:
    python coverage.py                # los tres conjuntos, máscara al 25 %
"""
import argparse
from pathlib import Path

import torch
import yaml

from tsnr.data.cifar import DEFAULT_ROOT, KINDS, CIFARFields
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.nullmodes import SmoothNullModes

P_GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
MODES = {"sol": ("c",), "coupled": ("g", "c"), "indep": ("g", "c")}
LABELS = {"sol": "(a) solenoidal", "coupled": "(b) mixto acoplado", "indep": "(c) mixto independiente"}


def energy(u):
    return u.pow(2).sum(dim=(1, 2, 3))


def coverage_curve(x, mask, modes, p_grid=P_GRID):
    """-> lista de dicts con p, p_eff, rank, coverage y nrmse_ceiling."""
    A = KSpaceMask(mask).to(x.device)
    null = A.null_proj(x)
    e_x, e_null = energy(x), energy(null)
    rows = []
    for p in p_grid:
        S = SmoothNullModes(mask, p, modes).to(x.device)
        left = energy(null - S.project(x))            # lo que S no alcanza
        rows.append({"p": p, "p_eff": S.p_eff, "rank": S.rank,
                     "coverage": float((1 - left / e_null).mean()),
                     "nrmse_ceiling": float((left / e_x).sqrt().mean())})
    return rows, float((e_null / e_x).mean())


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    mask = random_mask(32, 32, args.fraction, seed=args.mask_seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"split": "val", "fraction": args.fraction, "mask_seed": args.mask_seed, "curves": {}}
    for kind in KINDS:
        x = CIFARFields("val", kind, root=args.data_root, dtype=torch.float64).tensor(device)
        rows, null_fraction = coverage_curve(x, mask, MODES[kind])
        report["curves"][kind] = {"modes": "".join(MODES[kind]), "null_energy_fraction": null_fraction,
                                  "rows": rows}
        print(f"{LABELS[kind]}: modos {'+'.join(MODES[kind])}, energía nula / total = {null_fraction:.3f}")
        for r in rows:
            print(f"   p={r['p']:<5} rango={r['rank']:<5} cobertura={r['coverage']:.4f} "
                  f"techo NRMSE={r['nrmse_ceiling']:.4f}")
    with open(out / "cobertura.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(report, f, sort_keys=False, allow_unicode=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for kind, c in report["curves"].items():
        ps = [r["p"] for r in c["rows"]]
        axs[0].plot(ps, [r["coverage"] for r in c["rows"]], marker="o", ms=3, label=LABELS[kind])
        axs[1].plot(ps, [r["nrmse_ceiling"] for r in c["rows"]], marker="o", ms=3, label=LABELS[kind])
    axs[0].set(xlabel="p (fracción de modos nulos en S)", ylabel="cobertura C(p)", title="Cobertura")
    axs[1].set(xlabel="p (fracción de modos nulos en S)", ylabel="NRMSE con S x perfecto",
               title="Techo de la línea base GSNR", yscale="log")
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].legend(frameon=False)
    fig.suptitle(f"Validación de CIFAR-10, máscara al {args.fraction:.0%} (semilla {args.mask_seed})")
    fig.tight_layout()
    fig.savefig(out / "cobertura.png", dpi=130)
    plt.close(fig)
    print(f"guardado en {out}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fraction", type=float, default=0.25, help="Fracción de frecuencias medidas")
    parser.add_argument("--mask_seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "docs" / "resultados"))
    main(parser.parse_args())
