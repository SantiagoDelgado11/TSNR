"""Entrena un método de la comparación TSNR (B1, B3, T1, T2 o G).

    y = A x + w,   x_hat = modelo(y),   pérdida por componente de Hodge
    en el espacio nulo (o el error en los modos de S para la línea base GSNR)

El modelo directo y la red son los de GSNR: A es uno de sus operadores de
medida (por defecto la super-resolución x4), el ruido w va en las medidas, y
la red es su `UNetLeon` (C = 64) sobre x0 = A^T y. La
reconstrucción es la de TSNR: x_hat = A^+ y + sum_j P_N Pi_j G_j(x0).

Presupuesto por pasos (no por épocas), Adam con scheduler de coseno, y cada
`eval_every` pasos una evaluación sobre validación. En la carpeta de la
corrida quedan:

    config.yaml    configuración completa
    best.pt        pesos del mejor modelo por NRMSE de validación
    last.pt        punto de control para reanudar (se borra al terminar)
    history.yaml   historial de validación
    curves.png     curvas de entrenamiento
    summary.yaml   resumen; su presencia marca la corrida como terminada

En una terminal se ve una barra de progreso (tqdm) con los pasos; si la salida
va a un archivo, como en `experiments.py`, solo quedan las líneas de validación.

El conjunto de test no se usa aquí: solo lo lee eval.py.

Uso:
    python train.py --config configs/T2.yaml
    python train.py --config configs/B1.yaml --set data.kind=coupled train.seed=1
    python train.py --config configs/T2.yaml --resume      # continúa o salta si ya terminó
"""
import argparse
import copy
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from tsnr.data.cifar import DEFAULT_ROOT, KINDS, CIFARFields
from tsnr.hodge.projectors import TorusHodge
from tsnr.losses import CoefficientLoss, HodgeNullLoss, SmoothReg, TotalLoss
from tsnr.metrics import MetricMeter, count_parameters, field_metrics
from tsnr.models.heads import INPUTS, TRAINED, build_model, reconstruct
from tsnr.operators.blur import GaussianBlur
from tsnr.operators.hadamard import HadamardCS
from tsnr.operators.kspace import KSpaceMask, random_mask, variable_density_mask
from tsnr.operators.sampling import PointSampling, mosaic_mask, random_edge_mask
from tsnr.operators.superres import Downsampling
from tsnr.spectral.graphmodes import BOUNDARIES, GraphNullModes
from tsnr.spectral.nullmodes import SmoothNullModes

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"
OPERATORS = ("blur", "sr", "mosaic", "cs", "kspace", "points")
# Valor que tenían, cuando aún no existían como opción, las claves que hoy
# tienen otro valor por defecto: así se leen las corridas guardadas antes.
LEGACY = {"operator": {"type": "kspace"}, "model": {"input": "pinv"}}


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
    if cfg["operator"]["type"] not in OPERATORS:
        raise ValueError(f"operador desconocido: {cfg['operator']['type']!r} (opciones: {OPERATORS})")
    if cfg["gsnr"]["graph"] not in BOUNDARIES:
        raise ValueError(f"grafo desconocido: {cfg['gsnr']['graph']!r} (opciones: {BOUNDARIES})")
    if cfg["model"]["input"] not in INPUTS:
        raise ValueError(f"entrada de la red desconocida: {cfg['model']['input']!r} (opciones: {INPUTS})")
    if cfg["operator"]["noise_std"] < 0:
        raise ValueError(f"noise_std no puede ser negativo: {cfg['operator']['noise_std']!r}")


def complete_config(cfg):
    """Rellena las claves que le falten a `cfg` (corridas guardadas antes de que
    existiera una opción): con `LEGACY` si la opción ha cambiado de valor por
    defecto desde entonces, y con configs/base.yaml en otro caso."""
    return _merge(_merge(_read(CONFIGS / "base.yaml"), LEGACY), cfg)


def read_run_config(run):
    """Configuración guardada de una corrida, completada con los valores por defecto."""
    with open(Path(run) / "config.yaml", encoding="utf-8") as f:
        return complete_config(yaml.safe_load(f))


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


def build_mask(cfg):
    o, n = cfg["operator"], cfg["data"]["size"]
    if o["mask"] == "uniform":
        return random_mask(n, n, o["fraction"], seed=o["mask_seed"])
    if o["mask"] == "variable":
        return variable_density_mask(n, n, o["fraction"], seed=o["mask_seed"])
    raise ValueError(f"tipo de máscara desconocido: {o['mask']!r}")


def build_operator(cfg, device):
    """-> (op, hodge, S): operador de medida, Hodge y (solo para G) los modos de S.

    operator.type, los modelos directos de GSNR:
        blur    desenfoque gaussiano de desviación `sigma` (deblurring), con el
                espacio nulo definido por la SVD truncada en `rcond`
        sr      super-resolución: submuestreo espacial por `factor`
        mosaic  una arista por sitio en tablero de ajedrez (demosaicing)
        cs      primeras filas de Hadamard, la fracción `cs_ratio` (compressed sensing)
    y los propios de TSNR:
        kspace  submuestreo en espacio k (la misma máscara en ux y uy)
        points  subconjunto aleatorio de aristas (`fraction`, `mask_seed`)
    Con blur y kspace, P_N es una máscara de Fourier y S se aplica por FFT sobre
    los modos de Hodge elegidos; con los demás es la S de GSNR (modos nulos más
    suaves del grafo, densa).
    """
    o, g, n = cfg["operator"], cfg["gsnr"], cfg["data"]["size"]
    hodge, S = TorusHodge(n, n), None
    if o["type"] in ("blur", "kspace"):
        if o["type"] == "blur":
            op = GaussianBlur((n, n), o["sigma"], o["rcond"])
            mask = op.measured
        else:
            mask = build_mask(cfg)
            op = KSpaceMask(mask)
        if cfg["method"] == "G":
            S = SmoothNullModes(mask, g["p"], gsnr_modes(cfg))
    else:
        if o["type"] == "sr":
            if n % o["factor"]:
                raise ValueError(f"el factor {o['factor']} no divide al lado de la malla ({n})")
            op = Downsampling(o["factor"], o["sr_mode"])
        elif o["type"] == "mosaic":
            op = PointSampling(mosaic_mask(n, n))
        elif o["type"] == "cs":
            op = HadamardCS((n, n), o["cs_ratio"])
        else:
            op = PointSampling(random_edge_mask(n, n, o["fraction"], o["mask_seed"]))
        if cfg["method"] == "G":
            if g["modes"] != "auto":
                raise ValueError("gsnr.modes solo se puede elegir con los operadores blur y kspace")
            S = GraphNullModes(op, (n, n), g["p"], g["graph"])
    return op.to(device), hodge.to(device), None if S is None else S.to(device)


def build_loss(cfg, op, hodge, S=None):
    lo = cfg["loss"]
    data = CoefficientLoss(S) if cfg["method"] == "G" else HodgeNullLoss(op, hodge, lo["weights"])
    reg = SmoothReg(op, hodge, lo["tau"], degree=lo["cheb_degree"]) if lo["lam"] else None
    return TotalLoss(data, reg, lo["lam"])


def build_net(cfg, op, hodge, S=None):
    """Red del método de `cfg`, con el ancho, el relleno y la entrada configurados."""
    m = cfg["model"]
    return build_model(cfg["method"], op, hodge, S, m["base_channel"], m["padding"], m["input"])


def measure(op, x, noise_std=0.0, generator=None):
    """y = A x + w: ruido blanco de desviación `noise_std` en las medidas (ec. 1 de GSNR)."""
    return op.measure(x, noise_std, generator)


@torch.no_grad()
def evaluate(method, model, op, hodge, x, noise_std=0.0, noise_seed=0, criterion=None, batch_size=100):
    """Métricas medias de `method` sobre los campos `x` (ruido fijo por semilla).

    El lote de 100 mantiene cada proceso cerca de 1,3 GB de GPU con la red de
    GSNR (C = 64); con lotes de evaluación mucho mayores, varias corridas en
    paralelo dejan de caber en 8 GB."""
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


class BatchSampler:
    """Lotes de índices por épocas barajadas sin repetición, con estado guardable."""

    def __init__(self, indices, batch_size, seed):
        self.indices = indices.cpu()
        self.batch_size = min(batch_size, len(indices))
        self.generator = torch.Generator().manual_seed(seed)
        self.order, self.pos = None, 0

    def next(self):
        if self.order is None or self.pos + self.batch_size > len(self.order):
            self.order = self.indices[torch.randperm(len(self.indices), generator=self.generator)]
            self.pos = 0
        batch = self.order[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return batch

    def state_dict(self):
        return {"generator": self.generator.get_state(), "order": self.order, "pos": self.pos}

    def load_state_dict(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.order, self.pos = state["order"].cpu(), state["pos"]


def learning_rate(cfg, step):
    """Tasa de aprendizaje del paso `step` (1..steps)."""
    t = cfg["train"]
    if t["scheduler"] == "constant":
        return t["lr"]
    if t["scheduler"] == "cosine":                      # de lr a 0 a lo largo del presupuesto
        return t["lr"] * 0.5 * (1 + math.cos(math.pi * (step - 1) / t["steps"]))
    raise ValueError(f"scheduler desconocido: {t['scheduler']!r}")


# --------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------

def operator_tag(o):
    """Partes del nombre que identifican al operador de medida."""
    if o["type"] == "blur":
        return [f"blur{o['sigma']}", f"rc{o['rcond']}"]
    if o["type"] == "kspace":
        return [f"f{o['fraction']}", ("mask" if o["mask"] == "uniform" else "vdmask") + str(o["mask_seed"])]
    if o["type"] == "sr":
        return [f"sr{o['factor']}" + ("" if o["sr_mode"] == "average" else "dec")]
    if o["type"] == "mosaic":
        return ["mosaic"]
    if o["type"] == "cs":
        return [f"cs{o['cs_ratio']}"]
    return [f"pts{o['fraction']}", f"mask{o['mask_seed']}"]


def input_matters(o):
    """True si A^T y y A^+ y son entradas distintas para la red (A no es una isometría parcial)."""
    return o["type"] == "blur" or (o["type"] == "sr" and o["sr_mode"] == "average")


def run_name(cfg):
    """Nombre de la carpeta: método, datos, tamaño, red, operador y semillas."""
    d, o, m, t = cfg["data"], cfg["operator"], cfg["model"], cfg["train"]
    parts = [cfg["method"], d["kind"], f"n{d['size']}", f"tr{d['n_train'] or 'all'}",
             f"w{m['base_channel']}", m["padding"], *operator_tag(o)]
    if o["noise_std"]:
        parts.append(f"noise{o['noise_std']}")
    if m["input"] == "pinv" and input_matters(o):
        parts.append("pinvin")
    if cfg["method"] == "G":
        parts.append(f"p{cfg['gsnr']['p']}")
        if o["type"] not in ("blur", "kspace") and cfg["gsnr"]["graph"] != "periodic":
            parts.append(cfg["gsnr"]["graph"])
    if cfg["loss"]["lam"]:
        parts.append(f"lam{cfg['loss']['lam']}")
    return "_".join(parts + [f"seed{t['seed']}"])


def run_dir(cfg):
    return Path(cfg["out"]) / run_name(cfg)


def _same_experiment(a, b):
    strip = lambda c: {k: v for k, v in complete_config(c).items() if k not in ("device", "out")}
    return strip(a) == strip(b)


def save_curves(path, history, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [h["step"] for h in history]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    axs[0].plot(steps, [h["train_loss"] for h in history], label="entrenamiento")
    axs[0].plot(steps, [h["val_loss"] for h in history], label="validación")
    axs[0].set(xlabel="paso", ylabel="pérdida", yscale="log", title="Pérdida")
    axs[1].plot(steps, [h["val_nrmse"] for h in history], label="total")
    axs[1].plot(steps, [h["val_nrmse_null"] for h in history], label="espacio nulo")
    best = min(history, key=lambda h: h["val_nrmse"])
    axs[1].axvline(best["step"], color="gray", ls=":", lw=1)
    axs[1].set(xlabel="paso", ylabel="NRMSE de validación", title="Error de reconstrucción")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def say(text):
    """Imprime una línea sin romper la barra de progreso, y vacía la salida (logs)."""
    tqdm.write(text)
    sys.stdout.flush()


def fit(cfg, fields=None, resume=False):
    """Entrena `cfg["method"]` y devuelve el historial de validación.

    fields : dict opcional {"train": tensor, "val": tensor} (N, 2, n, n) para no
             leer CIFAR-10 (tests).
    resume : si la corrida ya terminó, devuelve su historial sin entrenar; si
             hay un punto de control, continúa desde él. Sin `resume`, empieza
             de cero aunque existan archivos.
    """
    validate(cfg)
    t = cfg["train"]
    device = pick_device(cfg["device"])
    if fields is not None:
        cfg = _merge(cfg, {"data": {"size": fields["train"].shape[-1]}})
    out = run_dir(cfg)
    if resume and (out / "summary.yaml").exists():
        with open(out / "config.yaml", encoding="utf-8") as f:
            if not _same_experiment(yaml.safe_load(f), cfg):
                raise ValueError(f"{out} contiene una corrida con otra configuración")
        print(f"ya terminada, se salta: {out}")
        with open(out / "history.yaml", encoding="utf-8") as f:
            return yaml.safe_load(f)

    torch.manual_seed(t["seed"])
    if fields is None:
        fields = {s: load_fields(cfg, s, device) for s in ("train", "val")}
    x_train, x_val = fields["train"].to(device), fields["val"].to(device)
    subset = train_subset(len(x_train), cfg["data"]["n_train"], t["seed"])

    op, hodge, S = build_operator(cfg, device)
    model = build_net(cfg, op, hodge, S).to(device)
    criterion = build_loss(cfg, op, hodge, S)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"], fused=device.type == "cuda")
    noise = cfg["operator"]["noise_std"]
    sampler = BatchSampler(subset, t["batch_size"], t["seed"])
    noise_gen = torch.Generator(device=device).manual_seed(t["seed"])

    state = {"step": 0, "history": [], "best_step": 0, "best_val": math.inf, "bad_evals": 0,
             "running": 0.0, "n_running": 0, "seconds": 0.0}
    out.mkdir(parents=True, exist_ok=True)
    if resume and (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location=device, weights_only=False)
        if not _same_experiment(ckpt["config"], cfg):
            raise ValueError(f"{out} contiene un punto de control con otra configuración")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        sampler.load_state_dict(ckpt["sampler"])
        noise_gen.set_state(ckpt["noise_gen"].cpu())
        state = ckpt["state"]
        print(f"se reanuda desde el paso {state['step']}: {out}")
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    n_params = count_parameters(model)
    print(f"{cfg['method']} | {cfg['data']['kind']} | {len(subset)} campos de entrenamiento | "
          f"{n_params / 1e6:.3f} M parámetros | {device} | {out}", flush=True)

    history, t0, stopped = state["history"], time.time() - state["seconds"], False
    running = torch.as_tensor(state["running"], device=device)
    # disable=None: la barra solo se dibuja si la salida de errores es una terminal
    bar = tqdm(total=t["steps"], initial=state["step"], desc=f"{cfg['method']} {cfg['data']['kind']}",
               unit="paso", dynamic_ncols=True, disable=None)
    for step in range(state["step"] + 1, t["steps"] + 1):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(cfg, step)
        x = x_train[sampler.next().to(device)]
        loss = criterion(model(measure(op, x, noise, noise_gen)), x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running = running + loss.detach()
        state["n_running"] += 1
        bar.update()
        if step % t["eval_every"] and step != t["steps"]:
            continue

        val = evaluate(cfg["method"], model, op, hodge, x_val, noise, criterion=criterion)
        history.append({"step": step, "lr": learning_rate(cfg, step), "seconds": time.time() - t0,
                        "train_loss": float(running) / state["n_running"],
                        **{f"val_{k}": v for k, v in val.items()}})
        running, state["n_running"] = torch.zeros((), device=device), 0
        improved = val["nrmse"] < state["best_val"]
        if improved:
            state.update(best_val=val["nrmse"], best_step=step, bad_evals=0)
            torch.save(model.state_dict(), out / "best.pt")
        else:
            state["bad_evals"] += 1
        say(f"paso {step}/{t['steps']} | pérdida {history[-1]['train_loss']:.5f} / val {val['loss']:.5f} | "
            f"NRMSE val {val['nrmse']:.4f} (nulo {val['nrmse_null']:.4f}) | PSNR {val['psnr']:.2f} dB | "
            f"SSIM {val['ssim']:.4f}{' *' if improved else ''}")
        bar.set_postfix_str(f"NRMSE val {val['nrmse']:.4f}, mejor {state['best_val']:.4f}")
        state.update(step=step, seconds=time.time() - t0, running=0.0)
        torch.save({"config": cfg, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "sampler": sampler.state_dict(), "noise_gen": noise_gen.get_state(), "state": state},
                   out / "last.pt")
        with open(out / "history.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(history, f, sort_keys=False)
        if t["patience"] is not None and state["bad_evals"] >= t["patience"]:
            say(f"parada temprana en el paso {step}: {t['patience']} evaluaciones sin mejorar")
            stopped = True
            break
    bar.close()

    best = next(h for h in history if h["step"] == state["best_step"])
    summary = {"run": out.name, "method": cfg["method"], "kind": cfg["data"]["kind"],
               "n_train": int(len(subset)), "seed": t["seed"], "n_params": n_params,
               "steps_budget": t["steps"], "steps_run": history[-1]["step"], "stopped_early": stopped,
               "best_step": state["best_step"], "seconds": history[-1]["seconds"],
               "best_val": {k[4:]: v for k, v in best.items() if k.startswith("val_")},
               "final_val": {k[4:]: v for k, v in history[-1].items() if k.startswith("val_")}}
    save_curves(out / "curves.png", history, out.name)
    with open(out / "summary.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    (out / "last.pt").unlink(missing_ok=True)
    print(f"mejor modelo: paso {state['best_step']}, NRMSE val {state['best_val']:.4f} | "
          f"{history[-1]['seconds']:.0f} s", flush=True)
    return history


def build_parser():
    parser = argparse.ArgumentParser(description="Entrena un método de la comparación TSNR.")
    parser.add_argument("--config", type=str, default=None, help="YAML de configs/ (por defecto, base.yaml)")
    parser.add_argument("--set", nargs="*", default=[], metavar="CLAVE=VALOR",
                        help="Sustituciones, por ejemplo data.kind=coupled train.seed=1")
    parser.add_argument("--resume", action="store_true",
                        help="Continúa desde el último punto de control (o salta si ya terminó)")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    fit(load_config(args.config, args.set), resume=args.resume)
