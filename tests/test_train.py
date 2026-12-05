import pytest
import torch
import yaml

import eval as ev
import train as tr
from conftest import blob_fields
from tsnr.hodge.projectors import TorusHodge
from tsnr.metrics import NAMES
from tsnr.models.heads import TRAINED
from tsnr.operators.kspace import KSpaceMask, random_mask

FAST = ["model.base_channel=8", "train.steps=120", "train.eval_every=60", "train.batch_size=16", "device=cpu"]


def config(tmp_path, method="T2", *extra):
    return tr.load_config(tr.CONFIGS / f"{method}.yaml", [*FAST, f"out={tmp_path.as_posix()}", *extra])


def toy(mixed=False):
    return {"train": blob_fields(256, 1, mixed=mixed), "val": blob_fields(64, 2, mixed=mixed)}


def test_load_config_inherits_and_overrides():
    base = tr.load_config()
    assert base["method"] == "T2" and base["train"]["steps"] == 10000 and base["train"]["batch_size"] == 32
    assert base["model"] == {"base_channel": 32, "padding": "circular"} and base["operator"]["fraction"] == 0.25
    cfg = tr.load_config(tr.CONFIGS / "B1.yaml", ["data.kind=coupled", "train.seed=3", "data.n_train=100"])
    assert cfg["method"] == "B1" and cfg["data"]["kind"] == "coupled"
    assert cfg["train"]["seed"] == 3 and cfg["data"]["n_train"] == 100
    assert cfg["train"]["lr"] == base["train"]["lr"]                 # lo demás se hereda
    assert base["data"]["kind"] == "sol"                              # sin efectos colaterales
    for method in TRAINED:
        assert tr.load_config(tr.CONFIGS / f"{method}.yaml")["method"] == method


def test_load_config_rejects_bad_input():
    for bad in ("train.pasos=3", "nada.aqui=1", "method=B2", "method=B0", "data.kind=vortices"):
        with pytest.raises((KeyError, ValueError)):
            tr.load_config(None, [bad])


def test_train_subset_depends_only_on_seed():
    assert torch.equal(tr.train_subset(1000, None, 0), torch.arange(1000))
    assert torch.equal(tr.train_subset(1000, 5000, 0), torch.arange(1000))
    a = tr.train_subset(1000, 100, 0)
    assert len(a) == 100 == len(set(a.tolist())) and torch.equal(a, tr.train_subset(1000, 100, 0))
    assert not torch.equal(a, tr.train_subset(1000, 100, 1))


def test_batch_sampler_covers_each_epoch_without_repetition():
    idx = torch.arange(100, 110)
    sampler = tr.BatchSampler(idx, 4, seed=0)
    epoch = torch.cat([sampler.next(), sampler.next()])
    assert len(set(epoch.tolist())) == 8 and set(epoch.tolist()) <= set(idx.tolist())
    assert len(tr.BatchSampler(idx, 64, seed=0).next()) == 10                # lote > datos
    # el estado guardado reproduce la secuencia
    state = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sampler.state_dict().items()}
    following = [sampler.next() for _ in range(5)]
    other = tr.BatchSampler(idx, 4, seed=99)
    other.load_state_dict(state)
    assert all(torch.equal(a, other.next()) for a in following)


def test_learning_rate_schedule():
    cfg = tr.load_config(None, ["train.steps=100"])
    assert cfg["train"]["scheduler"] == "cosine" and cfg["train"]["patience"] is None
    lrs = [tr.learning_rate(cfg, s) for s in range(1, 101)]
    assert lrs[0] == cfg["train"]["lr"] and all(a > b for a, b in zip(lrs, lrs[1:])) and 0 < lrs[-1] < 1e-6
    assert abs(lrs[50] - 0.5 * cfg["train"]["lr"]) < 1e-9
    const = tr.load_config(None, ["train.scheduler=constant"])
    assert {tr.learning_rate(const, s) for s in (1, 5000, 10000)} == {const["train"]["lr"]}
    with pytest.raises(ValueError):
        tr.learning_rate(tr.load_config(None, ["train.scheduler=lineal"]), 1)


def test_run_name_identifies_the_experiment():
    base = tr.load_config()
    name = tr.run_name(base)
    assert name == "T2_sol_n32_trall_w32_circular_f0.25_mask0_seed0"
    variants = ["method=B1", "data.kind=indep", "data.n_train=100", "model.base_channel=64",
                "model.padding=zeros", "operator.fraction=0.5", "operator.mask_seed=3",
                "operator.noise_std=0.1", "loss.lam=0.01", "train.seed=2", "method=G",
                "operator.mask=variable"]
    names = {tr.run_name(tr.load_config(None, [v])) for v in variants}
    assert len(names) == len(variants) and name not in names
    assert tr.run_name(tr.load_config(tr.CONFIGS / "G.yaml")).endswith("_p0.6_seed0")
    assert tr.run_dir(base).name == name
    assert "_vdmask0_" in tr.run_name(tr.load_config(None, ["operator.mask=variable"]))
    assert tr.build_mask(tr.load_config(None, ["operator.mask=variable"])).shape == (32, 32)
    with pytest.raises(ValueError):
        tr.build_mask(tr.load_config(None, ["operator.mask=radial"]))


def test_measure_adds_noise_seen_by_the_operator():
    op = KSpaceMask(random_mask(16, 16, 0.25, seed=0))
    x = blob_fields(8, 0)
    assert torch.equal(tr.measure(op, x), op(x))
    g = lambda: torch.Generator().manual_seed(5)
    noisy = tr.measure(op, x, 0.1, g())
    assert torch.equal(noisy, tr.measure(op, x, 0.1, g()))
    err = op.pinv(noisy - op(x))                                     # ruido que pasa la máscara
    assert 0.03 < float(err.pow(2).mean().sqrt()) < 0.07             # ~ 0.1 * sqrt(0.25)


def test_evaluate_b0(tmp_path):
    op, hodge, x = KSpaceMask(random_mask(16, 16, 0.25, seed=0)), TorusHodge(16, 16), blob_fields(64, 2)
    m = tr.evaluate("B0", None, op, hodge, x, batch_size=20)
    assert set(m) == set(NAMES) and abs(m["nrmse_null"] - 1) < 1e-5 and m["residual"] < 1e-5
    noisy = tr.evaluate("B0", None, op, hodge, x, noise_std=0.2)
    assert noisy["nrmse_range"] > 0.05 and noisy == tr.evaluate("B0", None, op, hodge, x, noise_std=0.2)


def test_fit_learns_and_saves(tmp_path):
    cfg = config(tmp_path, "T2", "train.steps=400", "train.eval_every=100", "train.lr=0.003")
    history = tr.fit(cfg, toy())
    assert [h["step"] for h in history] == [100, 200, 300, 400]
    assert history[-1]["val_nrmse_null"] < 0.8                       # B0 deja 1.0 en el espacio nulo
    assert history[-1]["val_loss"] < 0.7 * history[0]["val_loss"]
    assert history[-1]["val_residual"] < 1e-4                        # A x_hat = y
    assert history[0]["lr"] > history[-1]["lr"] > 0                  # coseno
    run = tmp_path / "T2_sol_n16_trall_w8_circular_f0.25_mask0_seed0"
    assert run.is_dir()
    saved = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert saved["method"] == "T2" and saved["data"]["size"] == 16
    assert len(yaml.safe_load((run / "history.yaml").read_text(encoding="utf-8"))) == 4
    assert (run / "curves.png").stat().st_size > 0 and not (run / "last.pt").exists()
    # el resumen apunta al mejor modelo por validación, y best.pt es ese modelo
    summary = yaml.safe_load((run / "summary.yaml").read_text(encoding="utf-8"))
    best = min(history, key=lambda h: h["val_nrmse"])
    assert summary["best_step"] == best["step"] and summary["best_val"]["nrmse"] == best["val_nrmse"]
    assert summary["steps_run"] == 400 and not summary["stopped_early"] and summary["n_train"] == 256
    val = toy()["val"]
    again = ev.evaluate_run(run, device="cpu", fields=val)
    assert abs(again["nrmse"] - best["val_nrmse"]) < 1e-5 and again["n_params"] == summary["n_params"]
    b0 = ev.evaluate_run(run, method="B0", device="cpu", fields=val)
    assert b0["n_params"] == 0 and b0["nrmse"] > again["nrmse"]
    with pytest.raises(ValueError):
        ev.evaluate_run(run, method="B2", device="cpu", fields=val)  # B2 necesita pesos de B1


@pytest.mark.parametrize("method", [m for m in TRAINED if m != "T2"])
def test_every_method_trains(tmp_path, method):
    mixed = method == "G"            # B1, B3 y T1 con datos solenoidales
    cfg = config(tmp_path, method, "gsnr.p=0.5")
    history = tr.fit(cfg, toy(mixed))
    assert len(history) == 2 and all(torch.isfinite(torch.tensor(h["val_loss"])) for h in history)
    assert history[-1]["val_nrmse_null"] < 1.0
    if method == "B1":
        run = next(tmp_path.iterdir())
        b2 = ev.evaluate_run(run, method="B2", device="cpu", fields=toy(mixed)["val"])
        # en datos solenoidales A^+ y ya es solenoidal: B2 no deja parte gradiente
        assert b2["grad_ratio"] < 1e-5 and b2["residual"] < 1e-4
        assert history[-1]["val_grad_ratio"] > 1e-4                  # B1 sin proyectar sí la tiene
    if method in ("B3", "T1"):
        assert history[-1]["val_grad_ratio"] < 1e-5 and history[-1]["val_div"] < 1e-5


def test_fit_with_regularizer_and_noise(tmp_path):
    cfg = config(tmp_path, "T2", "loss.lam=0.1", "loss.tau=0.5", "operator.noise_std=0.05")
    history = tr.fit(cfg, toy(mixed=True))
    assert history[-1]["val_nrmse_range"] > 0                        # el ruido queda en el rango
    assert torch.isfinite(torch.tensor(history[-1]["val_loss"]))


def test_best_model_is_not_the_last_when_validation_gets_worse(tmp_path):
    """Con 16 campos la red memoriza: la validación empeora y best.pt se queda atrás."""
    cfg = config(tmp_path, "B1", "data.n_train=16", "train.steps=600", "train.eval_every=50",
                 "train.lr=0.01", "train.scheduler=constant")
    data = {"train": blob_fields(256, 1, mixed=True), "val": blob_fields(64, 2, mixed=True)}
    history = tr.fit(cfg, data)
    summary = yaml.safe_load((next(tmp_path.iterdir()) / "summary.yaml").read_text(encoding="utf-8"))
    assert summary["n_train"] == 16
    assert summary["best_step"] < history[-1]["step"]
    assert summary["best_val"]["nrmse"] < summary["final_val"]["nrmse"]
    assert summary["best_val"]["nrmse"] == min(h["val_nrmse"] for h in history)


def test_resume_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    args = ("train.steps=180", "train.eval_every=60", "operator.noise_std=0.05")
    straight = tr.fit(config(tmp_path / "a", "T2", *args), toy())

    calls, original = {"n": 0}, tr.evaluate

    def interrupted(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(*a, **k)

    cfg = config(tmp_path / "b", "T2", *args)
    monkeypatch.setattr(tr, "evaluate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tr.fit(cfg, toy())
    monkeypatch.setattr(tr, "evaluate", original)
    run = tr.run_dir(tr._merge(cfg, {"data": {"size": 16}}))
    assert (run / "last.pt").exists() and not (run / "summary.yaml").exists()
    assert len(yaml.safe_load((run / "history.yaml").read_text(encoding="utf-8"))) == 2

    resumed = tr.fit(cfg, toy(), resume=True)
    assert [h["step"] for h in resumed] == [60, 120, 180]
    for a, b in zip(straight, resumed):
        for k in ("train_loss", "val_loss", "val_nrmse", "val_nrmse_null", "lr"):
            assert a[k] == pytest.approx(b[k], rel=1e-6), k
    wa = torch.load(next((tmp_path / "a").iterdir()) / "best.pt", weights_only=True)
    wb = torch.load(run / "best.pt", weights_only=True)
    assert all(torch.allclose(wa[k], wb[k], atol=1e-7) for k in wa)
    assert not (run / "last.pt").exists()


def test_resume_skips_finished_runs_and_checks_the_config(tmp_path, capsys, monkeypatch):
    cfg = config(tmp_path, "B1")
    history = tr.fit(cfg, toy())
    monkeypatch.setattr(tr, "build_model", lambda *a, **k: pytest.fail("no debía volver a entrenar"))
    assert tr.fit(cfg, toy(), resume=True) == history
    assert "ya terminada" in capsys.readouterr().out
    with pytest.raises(ValueError):                       # misma carpeta, otra configuración
        tr.fit(config(tmp_path, "B1", "train.lr=0.5"), toy(), resume=True)


def test_without_resume_starts_from_scratch(tmp_path):
    cfg = config(tmp_path, "B1")
    first = tr.fit(cfg, toy())
    again = tr.fit(cfg, toy())
    assert [h["val_nrmse"] for h in first] == pytest.approx([h["val_nrmse"] for h in again], rel=1e-6)


def test_early_stopping(tmp_path):
    # con tasa 0 la validación no mejora nunca después de la primera evaluación
    cfg = config(tmp_path, "T2", "train.lr=0.0", "train.steps=600", "train.eval_every=50", "train.patience=3")
    history = tr.fit(cfg, toy())
    summary = yaml.safe_load((next(tmp_path.iterdir()) / "summary.yaml").read_text(encoding="utf-8"))
    assert [h["step"] for h in history] == [50, 100, 150, 200]
    assert summary["stopped_early"] and summary["steps_run"] == 200 and summary["best_step"] == 50
    assert summary["steps_budget"] == 600
    # apagada (por defecto): corre todo el presupuesto aunque no mejore
    full = tr.fit(config(tmp_path / "full", "T2", "train.lr=0.0", "train.steps=300", "train.eval_every=50"), toy())
    assert full[-1]["step"] == 300


def test_cuda_falls_back_to_cpu(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert tr.pick_device("cuda").type == "cpu" and "CUDA no está disponible" in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA")
def test_fit_on_cuda(tmp_path):
    history = tr.fit(config(tmp_path, "T2", "device=cuda"), toy())
    assert all(torch.isfinite(torch.tensor(h["val_loss"])) for h in history)


@pytest.mark.usefixtures("cifar_data")
def test_load_fields_from_cifar():
    cfg = tr.load_config(None, ["data.kind=indep"])
    x = tr.load_fields(cfg, "val")
    assert x.shape == (5000, 2, 32, 32)
    with pytest.raises(ValueError):
        tr.load_fields(tr.load_config(None, ["data.size=64"]), "val")


def test_report_aggregates_seeds(tmp_path):
    """Tabla final: media ± desviación por semillas, con B0 y B2 derivados."""
    data = toy()
    for method in ("B1", "T1"):
        for seed in (0, 1):
            tr.fit(config(tmp_path / "runs", method, f"train.seed={seed}", "train.steps=60", "train.eval_every=30"),
                   data)
    fields = {"sol": data["val"]}
    rows = ev.collect(tmp_path / "runs", "val", "cpu", fields)
    assert sorted(r["method"] for r in rows) == ["B0"] + ["B1"] * 2 + ["B2"] * 2 + ["T1"] * 2
    assert all((p / "metrics_val.yaml").exists() for p in (tmp_path / "runs").iterdir())
    assert ev.collect(tmp_path / "runs", "val", "cpu", fields) == rows          # reutiliza lo guardado

    table = ev.aggregate(rows)
    (key, methods), = table.items()
    assert key[0] == "sol" and key[2] == 256 and list(methods) == ["B0", "B1", "B2", "T1"]
    b1 = [r["metrics"]["nrmse"] for r in rows if r["method"] == "B1"]
    mean, std = methods["B1"]["nrmse"]
    assert methods["B1"]["n"] == 2 and methods["B1"]["seeds"] == [0, 1]
    assert mean == pytest.approx(sum(b1) / 2) and std == pytest.approx(abs(b1[0] - b1[1]) / 2 ** 0.5)
    assert methods["B0"]["nrmse"][1] == 0 and methods["B0"]["n_params"][0] == 0
    assert methods["T1"]["grad_ratio"][0] < 1e-5 < methods["B1"]["grad_ratio"][0]

    diffs = ev.paired_differences(rows)[key]
    t1 = {r["seed"]: r["metrics"]["nrmse"] for r in rows if r["method"] == "T1"}
    b2 = {r["seed"]: r["metrics"]["nrmse"] for r in rows if r["method"] == "B2"}
    assert diffs["T1 - B2"][0] == pytest.approx(((t1[0] - b2[0]) + (t1[1] - b2[1])) / 2) and diffs["T1 - B2"][2] == 2
    assert "T2 - B1" not in diffs

    _, _, files = ev.write_report(tmp_path / "runs", tmp_path / "informe", "val", "cpu", fields=fields)
    text = (tmp_path / "informe" / "tabla_val.md").read_text(encoding="utf-8")
    assert "(a) solenoidal" in text and "| B2 | 2 |" in text and "T1 - B2" in text and "±" in text
    assert all(f.exists() for f in files) and {f.name for f in files} >= {"curvas_sol.png", "ejemplos_sol_rotacional.png"}
    assert ev.mean_std([1.0]) == (1.0, 0.0)
