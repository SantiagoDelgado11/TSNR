"""Lanza las rejillas de experimentos de TSNR, varias corridas a la vez.

Cada corrida es un proceso `train.py --resume`: las terminadas se saltan y las
interrumpidas continúan, así que el comando se puede repetir hasta completar.

Rejillas:

    main    tabla B0-T2 (más B3 en (a) y la línea base G) sobre los conjuntos
            (a), (b) y (c), con 100, 1 000 y todas las muestras de
            entrenamiento y tres semillas. Operador compatible al 25 %.
    robust  segunda tanda sobre (a) y (b) con todas las muestras: otras
            semillas de máscara, máscara de densidad variable y ruido en las
            medidas.

Uso:
    python experiments.py --grid main --workers 4
    python experiments.py --grid main --dry        # solo lista las corridas
"""
import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import train as tr

ROOT = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
N_TRAIN = (100, 1000, None)
KINDS = ("sol", "coupled", "indep")

# Condiciones de la segunda tanda: nombre -> sustituciones del operador
ROBUST = {
    "mask1": ["operator.mask_seed=1"],
    "mask2": ["operator.mask_seed=2"],
    "variable": ["operator.mask=variable"],
    "noise0.1": ["operator.noise_std=0.1"],
}


def methods_for(kind, grid="main"):
    if grid == "main":
        return ["B1", "T1", "T2", "G"] + (["B3"] if kind == "sol" else [])
    return ["B1", "T2"] + (["T1"] if kind == "sol" else [])


def main_grid():
    """-> lista de (método, sustituciones), ordenada por semilla."""
    return [(m, [f"data.kind={kind}", f"data.n_train={'null' if n is None else n}", f"train.seed={seed}"])
            for seed in SEEDS for n in N_TRAIN for kind in KINDS for m in methods_for(kind)]


def robust_grid():
    return [(m, [f"data.kind={kind}", f"train.seed={seed}", *extra])
            for seed in SEEDS for extra in ROBUST.values() for kind in ("sol", "coupled")
            for m in methods_for(kind, "robust")]


GRIDS = {"main": main_grid, "robust": robust_grid}


def job_config(method, overrides, out):
    return tr.load_config(tr.CONFIGS / f"{method}.yaml", [*overrides, f"out={Path(out).as_posix()}"])


def pending(jobs, out):
    """Corridas de `jobs` que aún no tienen summary.yaml."""
    return [(m, o) for m, o in jobs if not (tr.run_dir(job_config(m, o, out)) / "summary.yaml").exists()]


def launch(job, out, logs):
    method, overrides = job
    name = tr.run_name(job_config(method, overrides, out))
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "train.py"), "--config", str(tr.CONFIGS / f"{method}.yaml"),
           "--resume", "--set", *overrides, f"out={Path(out).as_posix()}"]
    with open(logs / f"{name}.log", "a", encoding="utf-8") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    return name, code


def run_grid(jobs, out, workers=4):
    out = Path(out)
    logs = out.parent / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    todo = pending(jobs, out)
    print(f"{len(jobs)} corridas en la rejilla, {len(jobs) - len(todo)} ya terminadas, "
          f"{len(todo)} por hacer con {workers} procesos", flush=True)
    done, failed, lock, t0 = [], [], threading.Lock(), time.time()

    def work(job):
        name, code = launch(job, out, logs)
        with lock:
            (done if code == 0 else failed).append(name)
            n = len(done) + len(failed)
            elapsed = time.time() - t0
            eta = elapsed / n * (len(todo) - n)
            print(f"[{n}/{len(todo)}] {'ok   ' if code == 0 else 'FALLO'} {name} | "
                  f"{elapsed / 60:.0f} min transcurridos, faltan ~{eta / 60:.0f} min", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    if failed:
        print(f"{len(failed)} corridas fallaron (ver {logs}):\n  " + "\n  ".join(failed), flush=True)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lanza una rejilla de experimentos de TSNR.")
    parser.add_argument("--grid", choices=sorted(GRIDS), required=True)
    parser.add_argument("--workers", type=int, default=4, help="Corridas simultáneas")
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "runs"))
    parser.add_argument("--dry", action="store_true", help="Solo lista las corridas pendientes")
    parser.add_argument("--extra", nargs="*", default=[], metavar="CLAVE=VALOR",
                        help="Sustituciones añadidas a todas las corridas (para pruebas)")
    parser.add_argument("--limit", type=int, default=None, help="Solo las primeras N corridas (para pruebas)")
    args = parser.parse_args()
    jobs = [(m, [*o, *args.extra]) for m, o in GRIDS[args.grid]()][:args.limit]
    if args.dry:
        todo = pending(jobs, args.out)
        for m, o in todo:
            print(tr.run_name(job_config(m, o, args.out)))
        print(f"{len(todo)} pendientes de {len(jobs)}")
    else:
        sys.exit(1 if run_grid(jobs, args.out, args.workers) else 0)
