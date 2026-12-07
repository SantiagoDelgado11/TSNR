"""Evaluación de las corridas sobre imágenes (CelebA, k=0): tabla por componentes.

Para cada corrida terminada de `results/celeba` evalúa el mejor modelo por
validación sobre el test oficial, y `A⁺y` (sin red) una vez por tarea. Cada
tarea lleva además sus techos, que usan la imagen verdadera y por tanto no son
métodos sino cotas:

    Techo de la ec. 2   A⁺y + P_N x: el espacio nulo perfecto. Es lo mejor que puede dar cualquier
                        red que deje las medidas como están; lo que le falta es el ruido del rango.
    Techo de GSNR       A⁺y + SᵀS x: los coeficientes de S perfectos. Lo que le falta respecto al
                        anterior es la parte del espacio nulo que S deja fuera (la fracción 1 - p).

Junto al error global (PSNR, SSIM, RMSE, NRMSE) la tabla lleva siempre:

    RMSE rango   error en ran(A^T): solo lo pone el ruido de las medidas, la ec. 2 no lo toca
    RMSE nulo    error en ker A: lo único que la red puede cambiar
    nulo c / h   |P_N Pi_j (x_hat - x)| / |x| por componente de Hodge (coexacta y armónica)

(rmse^2 = rango^2 + nulo^2). Con k=0 la componente armónica es la media de
cada canal y, salvo con el mosaico de Bayer, se mide entera: su columna vale 0
y está ahí para comprobarlo, no porque se espere ganar algo
(docs/TSNR_como_subir_rendimiento.md, §0.1 y §5).

Las semillas se resumen como media ± desviación típica muestral. Las métricas
de cada corrida se guardan en su carpeta (`metrics_<split>.yaml`) y se reutilizan.

Detrás de cada tabla de calidad va la de coste computacional (`tsnr/cost.py`):
tiempo de preparación, de entrenamiento y de inferencia, memoria, y cuántas
veces se aplica cada operador en una reconstrucción, con la columna «Óptimo»
(ningún otro método da más PSNR con menos tiempo de inferencia). Los tiempos son
del equipo donde se ejecuta este script; se guardan en `cost.yaml`, por equipo.

Uso:
    python eval_images.py                                  # tablas sobre test en docs/resultados/celeba/
    python eval_images.py --no-cost                        # solo la calidad, sin medir el coste
    python eval_images.py --split val --report results/val_celeba
    python eval_images.py --run results/celeba/<corrida>   # una sola corrida, por pantalla
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml

import train as tr
from eval import load_run, mean_std
from tsnr import cost as tc
from tsnr.metrics import IMAGE_NAMES, count_parameters

RUNS = tr.ROOT / "results" / "celeba"
REPORT = tr.ROOT / "docs" / "resultados" / "celeba"
REFERENCE = "B0"                                         # A^+ y: sin red, una fila por tarea
CEILING, CEILING_G = "TOP", "TOPG"                       # techos con la imagen verdadera (ver arriba)
NO_NETWORK = (REFERENCE, CEILING, CEILING_G)
LABELS = {"B0": "A⁺y", "G": "GSNR", "GC": "GSNR-Chebyshev", "B1": "Red de espacio nulo", "T2": "TSNR",
          "TOP": "Techo de la ec. 2", "TOPG": "Techo de GSNR"}
ORDER = ("B0", "G", "GC", "B1", "T2", "TOPG", "TOP")
COLUMNS = ("psnr", "ssim", "rmse", "nrmse", "rmse_range", "rmse_null", "null_c", "null_h", "residual")
HEADERS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "rmse": "RMSE", "nrmse": "NRMSE", "rmse_range": "RMSE rango",
           "rmse_null": "RMSE nulo", "nrmse_null": "NRMSE nulo", "nrmse_range": "NRMSE rango",
           "err_c": "err c", "err_h": "err h", "null_c": "nulo c", "null_h": "nulo h", "residual": "residuo"}
DIGITS = {"psnr": 2}
COST_BATCH = 32                                          # lote con el que se mide la inferencia (el de entrenamiento)
# «Óptimo»: calidad (PSNR) frente a estos costes; (relativa, absoluta) = diferencia que cuenta como empate
COST_CRITERIA = {"ms_per_image": (0.10, 0.0), "setup_seconds": (0.10, 1.0), "stored_mb": (0.10, 1.0)}
PSNR_TOLERANCE = 0.05                                    # dB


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
        label += f" · ruido σ = {o['noise_std']:g}"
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
    if method in ("G", CEILING_G):
        notes += [graph_note(cfg), f"p = {cfg['gsnr']['p']:g}"]
    if method == "GC":
        notes += ["L = I" if cfg["cheb"]["laplacian"] == "identity" else graph_note(cfg), filter_note(cfg)]
    if method in tr.FILTERED_HEADS and cfg["cheb"]["heads"]:
        notes.append(f"filtro h_j(T) por cabeza: {filter_note(cfg)}")
    if method not in NO_NETWORK and cfg["loss"]["weighting"] != "fixed":
        notes.append({"variance": "pesos por varianza", "uncertainty": "pesos por incertidumbre"}[cfg["loss"]["weighting"]])
    if method not in NO_NETWORK and (cfg["model"]["base_channel"] != 64 or cfg["model"]["padding"] != "zeros"):
        notes.append(f"red C = {cfg['model']['base_channel']}, relleno {cfg['model']['padding']}")
    return LABELS.get(method, method) + (f" ({'; '.join(notes)})" if notes else "")


# --------------------------------------------------------------------------
# Una corrida
# --------------------------------------------------------------------------

def is_image_run(run):
    run = Path(run)
    return (run / "summary.yaml").exists() and tr.is_image(tr.read_run_config(run))


def evaluate_run(run, split="test", method=None, device="cuda", fields=None, size=None, loaded=None):
    """Métricas de la corrida `run` sobre `split` (por defecto con su método; "B0" = A⁺y;
    "TOP" y "TOPG" = techos con la imagen verdadera, el segundo solo en corridas de GSNR).

    fields : tensor de imágenes para no leer CelebA (tests).
    size   : evalúa a otra resolución que la de entrenamiento (ver `resolution_shift.py`):
             el operador se reconstruye a ese tamaño y los pesos de la red son los mismos.
    loaded : resultado de `load_run`, para no repetir la carga (la S densa de GSNR se
             recalcula cada vez que se carga la corrida).
    """
    device = tr.pick_device(device)
    cfg = tr.read_run_config(run)
    if loaded is not None:
        cfg, model, op, hodge = loaded
    elif size is not None and size != cfg["data"]["size"]:
        cfg = tr._merge(cfg, {"data": {"size": size}})
        op, hodge, S = tr.build_operator(cfg, device)
        model = tr.build_net(cfg, op, hodge, S).to(device)
        model.load_state_dict(torch.load(Path(run) / "best.pt", map_location=device, weights_only=True))
    else:
        cfg, model, op, hodge = load_run(run, device)
    method = method or cfg["method"]
    if method not in (*NO_NETWORK, cfg["method"]) or (method == CEILING_G and cfg["method"] != "G"):
        raise ValueError(f"el método {method} no puede usar los pesos de una corrida de {cfg['method']}")
    x = tr.load_fields(cfg, split) if fields is None else fields
    oracle = None
    if method == CEILING:                                    # espacio nulo perfecto: solo queda el error del rango
        oracle = lambda xb, y: op.pinv(y) + op.null_proj(xb)
    elif method == CEILING_G:                                # coeficientes de S perfectos
        oracle = lambda xb, y: op.pinv(y) + model.S.project(xb)
    out = tr.evaluate(method, None if method in NO_NETWORK else model.eval(), op, hodge, x,
                      cfg["operator"]["noise_std"], device=device, oracle=oracle)
    out["n_params"] = 0 if method in NO_NETWORK else count_parameters(model)
    return out


# --------------------------------------------------------------------------
# Todas las corridas
# --------------------------------------------------------------------------

def timed_load(run, device):
    """-> (resultado de `load_run`, segundos que tarda): la preparación del método antes de reconstruir."""
    device = tr.pick_device(device)
    if device.type == "cuda":
        torch.zeros(1, device=device)                        # el arranque de CUDA no es del método
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    loaded = load_run(run, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return loaded, time.perf_counter() - start


@torch.no_grad()
def measure_cost(run, device="cuda", loaded=None, setup_seconds=None, batch=COST_BATCH, repeats=30):
    """Coste de reconstruir con la corrida `run` en este equipo. -> {método: coste}, para A⁺y y su método.

    Cada coste es el de `tsnr.cost.inference_cost` (operaciones por reconstrucción, ms por imagen
    con un lote de `batch`, memoria) más `setup_seconds`, lo que tarda en estar listo el método:
    construir el operador y, según el caso, autodescomponer la S de GSNR o calibrar el filtro.
    Las medidas son de un lote aleatorio: el coste no depende del contenido de la imagen.
    """
    device = tr.pick_device(device)
    if loaded is None:
        loaded, setup_seconds = timed_load(run, device)
    cfg, model, op, hodge = loaded
    start = time.perf_counter()
    tr.build_operator(tr._merge(cfg, {"method": REFERENCE}), device)
    reference_setup = time.perf_counter() - start
    n = cfg["data"]["size"]
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(batch, tr.channels(cfg), n, n, generator=gen).to(device)
    y = op.measure(x, cfg["operator"]["noise_std"])
    return {REFERENCE: {**tc.inference_cost(lambda v: op.pinv(v), None, op, hodge, y, repeats),
                        "setup_seconds": reference_setup},
            cfg["method"]: {**tc.inference_cost(lambda v: model(v), model, op, hodge, y, repeats),
                            "setup_seconds": setup_seconds}}


def run_cost(run, device, loaded=None, setup_seconds=None, batch=COST_BATCH, repeats=30):
    """`measure_cost` con las medidas guardadas en `cost.yaml` de la corrida, una entrada por equipo y lote."""
    stored, key = Path(run) / "cost.yaml", f"{tc.device_name(tr.pick_device(device))} · lote {batch}"
    saved = {}
    if stored.exists():
        with open(stored, encoding="utf-8") as f:
            saved = yaml.safe_load(f) or {}
    if key not in saved:
        saved[key] = measure_cost(run, device, loaded, setup_seconds, batch, repeats)
        with open(stored, "w", encoding="utf-8") as f:
            yaml.safe_dump(saved, f, sort_keys=False, allow_unicode=True)
    return saved[key], key


def collect(out=RUNS, split="test", device="cuda", fields=None, runs=None, cost=False, cost_batch=COST_BATCH):
    """Evalúa las corridas de imágenes terminadas de `out` (o solo las de `runs`).

    -> filas {variant, method, task, size, n_train, seed, run, metrics, best_step}.
    `fields`: dict {lado: tensor} para no leer CelebA (tests).
    `cost`: añade a cada fila con método su coste computacional (`measure_cost` y, de la
    corrida, el tiempo y la memoria de entrenamiento) en la clave "cost".
    """
    out, rows, reference_done, cache = Path(out), [], set(), dict(fields or {})
    wanted = None if runs is None else {Path(r).name for r in runs}
    for run in sorted(p for p in out.iterdir() if is_image_run(p)) if out.is_dir() else []:
        if wanted is not None and run.name not in wanted:
            continue
        cfg = tr.read_run_config(run)
        with open(run / "summary.yaml", encoding="utf-8") as f:
            summary = yaml.safe_load(f)
        stored, metrics, loaded, setup = run / f"metrics_{split}.yaml", None, None, None
        if stored.exists():
            with open(stored, encoding="utf-8") as f:
                metrics = yaml.safe_load(f)
            if CEILING not in metrics or not all(set(IMAGE_NAMES) <= set(m) for m in metrics.values()):
                metrics = None                               # guardadas por una versión anterior: se rehacen
        if metrics is None:
            size = cfg["data"]["size"]
            if size not in cache:
                cache[size] = tr.load_fields(cfg, split)
            methods = (cfg["method"], REFERENCE, CEILING) + ((CEILING_G,) if cfg["method"] == "G" else ())
            loaded, setup = timed_load(run, device)          # una sola carga para todos: la S densa es cara
            metrics = {m: evaluate_run(run, split, m, device, cache[size], loaded=loaded) for m in methods}
            with open(stored, "w", encoding="utf-8") as f:
                yaml.safe_dump(metrics, f, sort_keys=False)
        costs, where = run_cost(run, device, loaded, setup, cost_batch) if cost else ({}, None)
        del loaded
        training = {"train_seconds": summary["seconds"], "train_steps": summary["steps_run"],
                    "train_gpu_peak_gb": summary.get("gpu_peak_gb")}
        label = task(cfg)
        for method, m in metrics.items():
            row = {"variant": variant(cfg, method), "method": method, "task": label, "size": cfg["data"]["size"]}
            if method in costs:
                row["cost"] = {**costs[method], "measured_on": where,
                               **(training if method == cfg["method"] else {})}
            if method in NO_NETWORK:                         # no depende de la corrida: una vez por tarea
                if (label, row["variant"]) in reference_done:
                    continue
                reference_done.add((label, row["variant"]))
                rows.append({**row, "n_train": None, "seed": None, "run": None, "metrics": m})
            else:
                rows.append({**row, "n_train": summary["n_train"], "seed": summary["seed"], "run": run.name,
                             "metrics": m, "best_step": summary["best_step"]})
    return rows


def aggregate(rows):
    """-> {(tarea, n_train): {variante: {"n", "seeds", métrica: (media, desviación)}}}.

    `A⁺y` y los techos no tienen entrenamiento: aparecen en todos los tamaños de su tarea.
    """
    sizes, groups = defaultdict(set), defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["method"] not in NO_NETWORK:
            sizes[r["task"]].add(r["n_train"])
    for r in rows:
        for n in (sizes[r["task"]] if r["method"] in NO_NETWORK else [r["n_train"]]):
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
             "Los techos usan la imagen verdadera: no son métodos, son cotas. «Techo de la ec. 2» es "
             "A⁺y + P_N x (el espacio nulo perfecto): lo mejor que puede dar cualquier red que deje las medidas "
             "como están, y lo que le falta es solo el ruido del rango. «Techo de GSNR» es A⁺y + SᵀS x (los "
             "coeficientes de S perfectos): lo que le falta respecto al anterior es la parte del espacio nulo "
             "que S deja fuera con ese p.", "",
             "Con k=0 la descomposición de Hodge no separa nada más que la media, así que TSNR se reduce a "
             "GSNR: esta tabla es un control, no la prueba de una mejora "
             "(`docs/TSNR_como_subir_rendimiento.md`, §0.1).", ""]
    for (label, n), methods in table.items():
        lines += [f"## {label} · {n} imágenes de entrenamiento", "",
                  "| Método | Semillas | " + " | ".join(HEADERS[c] for c in columns) + " | Parámetros |",
                  "|---|---|" + "---|" * (len(columns) + 1)]
        for name, e in methods.items():
            seeds = "—" if e["method"] in NO_NETWORK else str(e["n"])
            lines.append(f"| {name} | {seeds} | " + " | ".join(_cell(e, c) for c in columns)
                         + f" | {e['n_params'][0]:.0f} |")
        lines.append("")
    return "\n".join(lines)


def cost_table(rows):
    """-> {(tarea, n_train): {variante: coste medio entre semillas}}, de las filas con "cost".

    Cada entrada lleva además `psnr`, `n_params` y `optimal`: si ningún otro método de la misma tabla
    la domina, es decir, la iguala o mejora en PSNR y en todos los costes de `COST_CRITERIA` (tiempo de
    inferencia, preparación y matrices guardadas) y la mejora en alguno.
    """
    sizes, groups = defaultdict(set), defaultdict(lambda: defaultdict(list))
    rows = [r for r in rows if "cost" in r]
    for r in rows:
        if r["method"] not in NO_NETWORK:
            sizes[r["task"]].add(r["n_train"])
    for r in rows:
        for n in (sizes[r["task"]] if r["method"] in NO_NETWORK else [r["n_train"]]):
            groups[(r["task"], n)][r["variant"]].append(r)
    mean = lambda values: sum(values) / len(values) if values and all(v is not None for v in values) else None
    table = {}
    for key in sorted(groups):
        rank = lambda name: (ORDER.index(m) if (m := groups[key][name][0]["method"]) in ORDER else len(ORDER), name)
        entries = {}
        for name in sorted(groups[key], key=rank):
            rs = groups[key][name]
            costs = [r["cost"] for r in rs]
            entry = {"method": rs[0]["method"], "n": len(rs), "operations": costs[0]["operations"],
                     "batch": costs[0]["batch"], "measured_on": costs[0]["measured_on"],
                     "psnr": mean([r["metrics"]["psnr"] for r in rs]),
                     "n_params": rs[0]["metrics"]["n_params"]}
            for k in ("setup_seconds", "ms_per_image", "layer_ms_per_image", "stored_mb",
                      "gpu_inference_gb", "train_seconds", "train_steps", "train_gpu_peak_gb"):
                entry[k] = mean([c.get(k) for c in costs])
            entries[name] = entry
        flags = tc.pareto_optimal([(e["psnr"], *(e[k] for k in COST_CRITERIA)) for e in entries.values()],
                                  PSNR_TOLERANCE, COST_CRITERIA.values())
        for e, flag in zip(entries.values(), flags):
            e["optimal"] = flag
        table[key] = entries
    return table


def _num(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def cost_markdown(table):
    if not table:
        return ""
    where = sorted({e["measured_on"] for entries in table.values() for e in entries.values()})
    lines = ["# Coste computacional", "",
             f"Tiempos y memoria de inferencia medidos en: {'; '.join(where)}. Los de entrenamiento son del equipo "
             "donde se entrenó cada corrida. Media entre semillas.", "",
             "- **Preparación**: lo que tarda el método en estar listo antes de la primera reconstrucción "
             "(construir el operador; en GSNR, autodescomponer la matriz densa de la que sale S; en "
             "GSNR-Chebyshev, calibrar el corte del filtro). Se paga una vez por operador y tamaño de imagen.",
             "- **Entrenamiento** y **ms/paso**: tiempo del bucle de entrenamiento, con sus validaciones, y ese "
             "tiempo entre el número de pasos. **GPU entrenando**: pico de memoria de GPU de la corrida "
             "(«—» en las corridas anteriores a esta medida).",
             "- **Inferencia**: milisegundos por imagen del método completo, y **Capa**: la parte que no es la "
             "red (Aᵀy, A⁺y y la capa de reconstrucción), medida con la salida de la red ya calculada. La red "
             "es la misma en todos los métodos, así que la diferencia de coste entre ellos está en la capa.",
             "- **GPU inferencia**: pesos, matrices fijas y pico de activaciones con ese lote. **Matrices**: lo "
             "que el método guarda además de los pesos (S, máscaras, coeficientes).",
             "- **Operaciones**: cuántas veces se aplica cada pieza en una reconstrucción. No depende del "
             "equipo. P_N cuenta como una (equivale a aplicar A y A⁺); Π es un proyector de Hodge; L, el "
             "laplaciano del grafo; SᵀS, el producto por la matriz densa de GSNR y su traspuesta.",
             "- **Óptimo** (frente de Pareto): «sí» si ningún otro método de la tabla lo iguala o mejora a la vez "
             "en PSNR, tiempo de inferencia, preparación y matrices guardadas, mejorándolo en algo. Cuentan como "
             f"empate menos de {PSNR_TOLERANCE:g} dB, del {COST_CRITERIA['ms_per_image'][0]:.0%} de un coste, de "
             f"{COST_CRITERIA['setup_seconds'][1]:g} s de preparación o de {COST_CRITERIA['stored_mb'][1]:g} MB. "
             "Un «no» significa que hay otro método mejor o igual en todo. `A⁺y` sale siempre óptimo porque "
             "nada es más barato: es el coste mínimo, no un competidor en calidad.", ""]
    for (label, n), entries in table.items():
        lines += [f"## {label} · {n} imágenes de entrenamiento", "",
                  "| Método | Parámetros | Preparación (s) | Entrenamiento (s) | ms/paso | GPU entrenando (GB) | "
                  "Inferencia (ms/imagen) | Capa (ms/imagen) | GPU inferencia (GB) | Matrices (MB) | "
                  "Operaciones por reconstrucción | PSNR (dB) | Óptimo |",
                  "|---|" + "---|" * 12]
        for name, e in entries.items():
            step = None if not e["train_steps"] else 1e3 * e["train_seconds"] / e["train_steps"]
            lines.append(f"| {name} | {e['n_params']:.0f} | {_num(e['setup_seconds'])} | "
                         f"{_num(e['train_seconds'], 0)} | {_num(step, 1)} | {_num(e['train_gpu_peak_gb'])} | "
                         f"{_num(e['ms_per_image'], 3)} | {_num(e['layer_ms_per_image'], 3)} | "
                         f"{_num(e['gpu_inference_gb'])} | {_num(e['stored_mb'], 1)} | "
                         f"{tc.operations_text(e['operations'])} | {_num(e['psnr'])} | "
                         f"{'sí' if e['optimal'] else 'no'} |")
        lines.append("")
    return "\n".join(lines)


def write_report(out=RUNS, report=REPORT, split="test", device="cuda", name="tabla", fields=None, runs=None,
                 cost=False, cost_batch=COST_BATCH):
    """Evalúa todo y escribe la tabla (Markdown y YAML). -> (tabla, archivos).

    Con `cost`, el Markdown lleva detrás las tablas de coste computacional (`cost_table`).
    """
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    rows = collect(out, split, device, fields, runs, cost, cost_batch)
    table = aggregate(rows)
    files = [report / f"{name}_{split}.md", report / f"{name}_{split}.yaml"]
    text = markdown(table, split) + ("\n" + cost_markdown(cost_table(rows)) if cost else "")
    files[0].write_text(text, encoding="utf-8", newline="\n")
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
    parser.add_argument("--no-cost", action="store_true", help="No mide el coste computacional")
    parser.add_argument("--cost-batch", type=int, default=COST_BATCH, help="Lote con el que se mide la inferencia")
    args = parser.parse_args()
    if args.run:
        cfg = tr.read_run_config(args.run)
        print(f"{task(cfg)}\n{'':<28}" + "".join(f"{HEADERS[k]:>13}" for k in COLUMNS))
        loaded, setup = timed_load(args.run, args.device)
        for method in (REFERENCE, cfg["method"], *((CEILING_G,) if cfg["method"] == "G" else ()), CEILING):
            m = evaluate_run(args.run, args.split, method, args.device, loaded=loaded)
            print(f"{variant(cfg, method)[:27]:<28}" + "".join(f"{m[k]:>13.4f}" for k in COLUMNS))
        if not args.no_cost:
            costs, where = run_cost(args.run, args.device, loaded, setup, args.cost_batch)
            print(f"\ncoste ({where})")
            for method, c in costs.items():
                gpu = "" if c["gpu_inference_gb"] is None else f" | GPU {c['gpu_inference_gb']:.2f} GB"
                print(f"{variant(cfg, method)[:27]:<28} preparación {c['setup_seconds']:.2f} s | "
                      f"{c['ms_per_image']:.3f} ms/imagen (capa {c['layer_ms_per_image']:.3f}){gpu} | "
                      f"matrices {c['stored_mb']:.1f} MB | {tc.operations_text(c['operations'])}")
    else:
        table, files = write_report(args.out, args.report, args.split, args.device, args.name,
                                    cost=not args.no_cost, cost_batch=args.cost_batch)
        print(files[0].read_text(encoding="utf-8"))
        print("archivos:\n  " + "\n  ".join(str(f) for f in files))
