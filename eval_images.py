"""Evaluación de las corridas sobre imágenes (CelebA, k=0): tabla por componentes.

Para cada corrida terminada de `results/celeba` evalúa el mejor modelo por
validación sobre el test oficial, y `A⁺y` (sin red) una vez por tarea. Junto
al error global (PSNR, SSIM, RMSE, NRMSE) la tabla lleva siempre:

    RMSE rango   error en ran(A^T): solo lo pone el ruido de las medidas, la ec. 2 no lo toca
    RMSE nulo    error en ker A: lo único que la red puede cambiar
    nulo c / h   |P_N Pi_j (x_hat - x)| / |x| por componente de Hodge (coexacta y armónica)

(rmse^2 = rango^2 + nulo^2). Con k=0 la componente armónica es la media de
cada canal y, salvo con el mosaico de Bayer, se mide entera: su columna vale 0
y está ahí para comprobarlo, no porque se espere ganar algo
(docs/TSNR_como_subir_rendimiento.md, §0.1 y §5).

Las semillas se resumen como media ± desviación típica muestral. Las métricas
de cada corrida se guardan en su carpeta (`metrics_<split>.yaml`) y se reutilizan.

Uso:
    python eval_images.py                                  # tabla sobre test en docs/resultados/celeba/
    python eval_images.py --split val --report results/val_celeba
    python eval_images.py --run results/celeba/<corrida>   # una sola corrida, por pantalla
"""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
import yaml

import train as tr
from eval import load_run, mean_std
from tsnr.metrics import IMAGE_NAMES, count_parameters

RUNS = tr.ROOT / "results" / "celeba"
REPORT = tr.ROOT / "docs" / "resultados" / "celeba"
REFERENCE = "B0"                                         # A^+ y: sin red, una fila por tarea
LABELS = {"B0": "A⁺y", "G": "GSNR", "GC": "GSNR-Chebyshev", "B1": "Red de espacio nulo", "T2": "TSNR"}
ORDER = ("B0", "G", "GC", "B1", "T2")
COLUMNS = ("psnr", "ssim", "rmse", "nrmse", "rmse_range", "rmse_null", "null_c", "null_h", "residual")
HEADERS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "rmse": "RMSE", "nrmse": "NRMSE", "rmse_range": "RMSE rango",
           "rmse_null": "RMSE nulo", "nrmse_null": "NRMSE nulo", "nrmse_range": "NRMSE rango",
           "err_c": "err c", "err_h": "err h", "null_c": "nulo c", "null_h": "nulo h", "residual": "residuo"}
DIGITS = {"psnr": 2}


# --------------------------------------------------------------------------
# Etiquetas
# --------------------------------------------------------------------------

def task(cfg):
    """Etiqueta de la tarea de una corrida: operador, tamaño y ruido."""
    o, n = cfg["operator"], cfg["data"]["size"]
    if o["type"] == "sr":
        label = f"super-resolución ×{o['factor']}" + ("" if o["sr_mode"] == "average" else " (decimado)")
    elif o["type"] == "blur":
        label = f"desenfoque gaussiano σ={o['sigma']:g}, corte {o['rcond']:g}"
    elif o["type"] == "mosaic":
        label = "demosaicing (Bayer)"
    else:
        label = f"Hadamard {o['cs_ratio']:.0%}"
    label += f" · {n} × {n}"
    if o["noise_std"]:
        label += f" · ruido σ² = {o['noise_std'] ** 2:.3g}"
    return label


def graph_note(cfg):
    g = cfg["graph"]
    return f"L₀ de {g['neighbors']} vecinos" + (", periódico" if g["boundary"] == "periodic" else "")


def filter_note(cfg):
    c = cfg["cheb"]
    cut = f"p = {cfg['gsnr']['p']:g}" if c["cutoff"] == "auto" else f"corte {c['cutoff']:g}"
    shape = {"heat": f"calor τ = {c['tau']:g}", "step": f"escalón, {cut}", "identity": "h = 1"}[c["filter"]]
    return f"{shape}, grado {c['degree']}" + (", coeficientes aprendidos" if c["learnable"] else "")


def variant(cfg, method=None):
    """Nombre de la fila: el método y lo que lo distingue de otra corrida de la misma tarea."""
    method = method or cfg["method"]
    notes = []
    if method == "G":
        notes += [graph_note(cfg), f"p = {cfg['gsnr']['p']:g}"]
    if method == "GC":
        notes += ["L = I" if cfg["cheb"]["laplacian"] == "identity" else graph_note(cfg), filter_note(cfg)]
    if method in tr.FILTERED_HEADS and cfg["cheb"]["heads"]:
        notes.append(f"filtro h_j(T) por cabeza: {filter_note(cfg)}")
    if method != REFERENCE and cfg["loss"]["weighting"] != "fixed":
        notes.append({"variance": "pesos por varianza", "uncertainty": "pesos por incertidumbre"}[cfg["loss"]["weighting"]])
    if method != REFERENCE and (cfg["model"]["base_channel"] != 64 or cfg["model"]["padding"] != "zeros"):
        notes.append(f"red C = {cfg['model']['base_channel']}, relleno {cfg['model']['padding']}")
    return LABELS.get(method, method) + (f" ({'; '.join(notes)})" if notes else "")


# --------------------------------------------------------------------------
# Una corrida
# --------------------------------------------------------------------------

def is_image_run(run):
    run = Path(run)
    return (run / "summary.yaml").exists() and tr.is_image(tr.read_run_config(run))


def evaluate_run(run, split="test", method=None, device="cuda", fields=None, size=None):
    """Métricas de la corrida `run` sobre `split` (por defecto con su método; "B0" = A⁺y).

    fields : tensor de imágenes para no leer CelebA (tests).
    size   : evalúa a otra resolución que la de entrenamiento (ver `resolution_shift.py`):
             el operador se reconstruye a ese tamaño y los pesos de la red son los mismos.
    """
    device = tr.pick_device(device)
    cfg = tr.read_run_config(run)
    if size is not None and size != cfg["data"]["size"]:
        cfg = tr._merge(cfg, {"data": {"size": size}})
        op, hodge, S = tr.build_operator(cfg, device)
        model = tr.build_net(cfg, op, hodge, S).to(device)
        model.load_state_dict(torch.load(Path(run) / "best.pt", map_location=device, weights_only=True))
    else:
        cfg, model, op, hodge = load_run(run, device)
    method = method or cfg["method"]
    if method not in (REFERENCE, cfg["method"]):
        raise ValueError(f"el método {method} no puede usar los pesos de una corrida de {cfg['method']}")
    x = tr.load_fields(cfg, split) if fields is None else fields
    out = tr.evaluate(method, None if method == REFERENCE else model.eval(), op, hodge, x,
                      cfg["operator"]["noise_std"], device=device)
    out["n_params"] = 0 if method == REFERENCE else count_parameters(model)
    return out


# --------------------------------------------------------------------------
# Todas las corridas
# --------------------------------------------------------------------------

def collect(out=RUNS, split="test", device="cuda", fields=None, runs=None):
    """Evalúa las corridas de imágenes terminadas de `out` (o solo las de `runs`).

    -> filas {variant, method, task, size, n_train, seed, run, metrics, best_step}.
    `fields`: dict {lado: tensor} para no leer CelebA (tests).
    """
    out, rows, reference_done, cache = Path(out), [], set(), dict(fields or {})
    wanted = None if runs is None else {Path(r).name for r in runs}
    for run in sorted(p for p in out.iterdir() if is_image_run(p)) if out.is_dir() else []:
        if wanted is not None and run.name not in wanted:
            continue
        cfg = tr.read_run_config(run)
        with open(run / "summary.yaml", encoding="utf-8") as f:
            summary = yaml.safe_load(f)
        stored, metrics = run / f"metrics_{split}.yaml", None
        if stored.exists():
            with open(stored, encoding="utf-8") as f:
                metrics = yaml.safe_load(f)
            if not all(set(IMAGE_NAMES) <= set(m) for m in metrics.values()):
                metrics = None
        if metrics is None:
            size = cfg["data"]["size"]
            if size not in cache:
                cache[size] = tr.load_fields(cfg, split)
            metrics = {m: evaluate_run(run, split, m, device, cache[size]) for m in (cfg["method"], REFERENCE)}
            with open(stored, "w", encoding="utf-8") as f:
                yaml.safe_dump(metrics, f, sort_keys=False)
        label = task(cfg)
        for method, m in metrics.items():
            row = {"variant": variant(cfg, method), "method": method, "task": label, "size": cfg["data"]["size"]}
            if method == REFERENCE:                          # no depende de la corrida: una vez por tarea
                if label in reference_done:
                    continue
                reference_done.add(label)
                rows.append({**row, "n_train": None, "seed": None, "run": None, "metrics": m})
            else:
                rows.append({**row, "n_train": summary["n_train"], "seed": summary["seed"], "run": run.name,
                             "metrics": m, "best_step": summary["best_step"]})
    return rows


def aggregate(rows):
    """-> {(tarea, n_train): {variante: {"n", "seeds", métrica: (media, desviación)}}}.

    `A⁺y` no tiene entrenamiento: aparece en todos los tamaños de su tarea.
    """
    sizes, groups = defaultdict(set), defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["method"] != REFERENCE:
            sizes[r["task"]].add(r["n_train"])
    for r in rows:
        for n in (sizes[r["task"]] if r["method"] == REFERENCE else [r["n_train"]]):
            groups[(r["task"], n)][r["variant"]].append(r)
    table = {}
    for key in sorted(groups):
        table[key] = {}
        rank = lambda name: (ORDER.index(m) if (m := groups[key][name][0]["method"]) in ORDER else len(ORDER), name)
        for name in sorted(groups[key], key=rank):               # referencia, GSNR, variantes, TSNR
            rs = groups[key][name]
            entry = {"n": len(rs), "method": rs[0]["method"],
                     "seeds": sorted(r["seed"] for r in rs if r["seed"] is not None)}
            for k in rs[0]["metrics"]:
                entry[k] = mean_std([r["metrics"][k] for r in rs])
            table[key][name] = entry
    return table


def _cell(entry, metric):
    digits = DIGITS.get(metric, 4)
    mean, std = entry[metric]
    return f"{mean:.{digits}f}" if entry["n"] < 2 else f"{mean:.{digits}f} ± {std:.{digits}f}"


def markdown(table, split, columns=COLUMNS):
    lines = [f"# CelebA (k=0): resultados sobre {split}", "",
             "Media ± desviación típica entre semillas (un solo valor si hay una). PSNR y SSIM con rango 1 "
             "(imágenes en [0, 1], sin recortar la reconstrucción): más es mejor; en las demás, menos. "
             "«RMSE rango» es el error en ran(Aᵀ), que solo pone el ruido de las medidas y la ec. 2 no "
             "corrige; «RMSE nulo», el error en ker A, lo único que cambia la red (RMSE² = rango² + nulo²). "
             "«nulo c» y «nulo h» son |P_N Π_j (x̂ − x)| / |x| para la parte coexacta y la armónica (la media "
             "de cada canal). `A⁺y` no tiene red.", "",
             "Con k=0 la descomposición de Hodge no separa nada más que la media, así que TSNR se reduce a "
             "GSNR: esta tabla es un control, no la prueba de una mejora "
             "(`docs/TSNR_como_subir_rendimiento.md`, §0.1).", ""]
    for (label, n), methods in table.items():
        lines += [f"## {label} · {n} imágenes de entrenamiento", "",
                  "| Método | Semillas | " + " | ".join(HEADERS[c] for c in columns) + " | Parámetros |",
                  "|---|---|" + "---|" * (len(columns) + 1)]
        for name, e in methods.items():
            seeds = "—" if e["method"] == REFERENCE else str(e["n"])
            lines.append(f"| {name} | {seeds} | " + " | ".join(_cell(e, c) for c in columns)
                         + f" | {e['n_params'][0]:.0f} |")
        lines.append("")
    return "\n".join(lines)


def write_report(out=RUNS, report=REPORT, split="test", device="cuda", name="tabla", fields=None, runs=None):
    """Evalúa todo y escribe la tabla (Markdown y YAML). -> (tabla, archivos)."""
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    rows = collect(out, split, device, fields, runs)
    table = aggregate(rows)
    files = [report / f"{name}_{split}.md", report / f"{name}_{split}.yaml"]
    files[0].write_text(markdown(table, split), encoding="utf-8", newline="\n")
    with open(files[1], "w", encoding="utf-8") as f:
        yaml.safe_dump(rows, f, sort_keys=False, allow_unicode=True)
    return table, files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluación de las corridas sobre imágenes (CelebA).")
    parser.add_argument("--out", type=str, default=str(RUNS), help="Carpeta de corridas")
    parser.add_argument("--report", type=str, default=str(REPORT), help="Carpeta del informe")
    parser.add_argument("--name", type=str, default="tabla", help="Nombre base de la tabla")
    parser.add_argument("--run", type=str, default=None, help="Evalúa solo esta corrida, por pantalla")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    if args.run:
        cfg = tr.read_run_config(args.run)
        print(f"{task(cfg)}\n{'':<28}" + "".join(f"{HEADERS[k]:>13}" for k in COLUMNS))
        for method in (REFERENCE, cfg["method"]):
            m = evaluate_run(args.run, args.split, method, args.device)
            print(f"{variant(cfg, method)[:27]:<28}" + "".join(f"{m[k]:>13.4f}" for k in COLUMNS))
    else:
        table, files = write_report(args.out, args.report, args.split, args.device, args.name)
        print(markdown(table, args.split))
        print("archivos:\n  " + "\n  ".join(str(f) for f in files))
