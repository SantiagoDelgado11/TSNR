"""Evalúa métodos de la comparación TSNR sobre una partición de CIFAR-10.

B0 (`A^+ y`) no necesita pesos; B2 usa los de una corrida de B1 con la
proyección solenoidal en inferencia; los demás usan su propia corrida.

Uso:
    python eval.py --run results/runs/T2_sol_seed0 --split val
    python eval.py --run results/runs/B1_sol_seed0 --method B2 --split val
"""
import argparse
from pathlib import Path

import torch
import yaml

from tsnr.metrics import NAMES, count_parameters
from tsnr.models.heads import WEIGHTS_FROM, build_model

from train import build_operator, evaluate, load_fields, pick_device

SHOWN = ("nrmse", "nrmse_null", "err_g", "err_c", "err_h", "grad_ratio", "div", "residual")


def load_run(run, device):
    """-> (cfg, modelo con los pesos de la corrida, op, hodge)."""
    run = Path(run)
    with open(run / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    op, hodge, S = build_operator(cfg, device)
    model = build_model(cfg["method"], op, hodge, S, cfg["model"]["base_channel"], cfg["model"]["padding"]).to(device)
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    return cfg, model.eval(), op, hodge


def evaluate_run(run, split="val", method=None, device="cuda", fields=None):
    """Métricas de la corrida `run` sobre `split`, con el método `method`
    (por defecto, el de la corrida; "B0" y "B2" se evalúan con cualquier corrida
    y con una de B1, respectivamente)."""
    device = pick_device(device)
    cfg, model, op, hodge = load_run(run, device)
    method = method or cfg["method"]
    if method != "B0" and WEIGHTS_FROM.get(method, method) != cfg["method"]:
        raise ValueError(f"el método {method} no puede usar los pesos de una corrida de {cfg['method']}")
    x = load_fields(cfg, split, device) if fields is None else fields.to(device)
    out = evaluate(method, None if method == "B0" else model, op, hodge, x, cfg["operator"]["noise_std"])
    out["n_params"] = 0 if method == "B0" else count_parameters(model)
    return out


def format_row(name, m):
    return f"{name:<4}" + "".join(f"{m[k]:>12.4f}" for k in SHOWN) + f"{m['n_params']:>12}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa una corrida de TSNR.")
    parser.add_argument("--run", type=str, required=True, help="Carpeta de la corrida")
    parser.add_argument("--method", type=str, default=None, help="Método (por defecto, el de la corrida)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    assert set(SHOWN) <= set(NAMES)
    m = evaluate_run(args.run, args.split, args.method, args.device)
    print(f"{'':<4}" + "".join(f"{k:>12}" for k in SHOWN) + f"{'parámetros':>12}")
    print(format_row(args.method or Path(args.run).name.split("_")[0], m))
