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


def test_batches_cover_each_epoch_without_repetition():
    idx = torch.arange(100, 110)
    stream = tr.batches(idx, 4, torch.Generator().manual_seed(0))
    epoch = torch.cat([next(stream), next(stream)])
    assert len(set(epoch.tolist())) == 8 and set(epoch.tolist()) <= set(idx.tolist())
    assert len(next(tr.batches(idx, 64, torch.Generator().manual_seed(0)))) == 10   # lote > datos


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
    run = tr.run_dir(cfg)
    saved = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert saved["method"] == "T2" and saved["data"]["size"] == 16
    assert len(yaml.safe_load((run / "history.yaml").read_text(encoding="utf-8"))) == 4
    # eval.py reproduce la validación y evalúa B0 con la misma corrida
    val = toy()["val"]
    again = ev.evaluate_run(run, device="cpu", fields=val)
    assert abs(again["nrmse"] - history[-1]["val_nrmse"]) < 1e-5 and again["n_params"] > 0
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
        b2 = ev.evaluate_run(tr.run_dir(cfg), method="B2", device="cpu", fields=toy(mixed)["val"])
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
