import pytest
import torch
import yaml

from conftest import rand_field, rand_scalar
from tsnr.complex.grid import d1T
from tsnr.models.unet import UNetLeon
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.nullmodes import SmoothNullModes
from tsnr.train import predict_sx as ps

N = 16


class Vortices:
    """Un vórtice gaussiano por campo, con la interfaz de CIFARFields.

    Está localizado en el espacio, así que sus frecuencias no medidas se pueden
    predecir desde las medidas. (Un campo gaussiano estacionario no serviría:
    sus coeficientes de Fourier son independientes y no hay nada que aprender.)
    """

    def __init__(self, count, seed):
        g = torch.Generator().manual_seed(seed)
        center = torch.rand(count, 2, generator=g) * N
        width = 1.5 + 1.5 * torch.rand(count, generator=g)
        sign = torch.randn(count, generator=g)
        r = torch.arange(N, dtype=torch.float32)
        dy = (r[None, :, None] - center[:, 0, None, None] + N / 2) % N - N / 2
        dx = (r[None, None, :] - center[:, 1, None, None] + N / 2) % N - N / 2
        psi = sign[:, None, None] * torch.exp(-(dx ** 2 + dy ** 2) / (2 * width[:, None, None] ** 2))
        u = d1T(psi)
        self.fields = u / u.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()

    def __len__(self):
        return len(self.fields)

    def batch(self, idx, device=None):
        return self.fields[torch.as_tensor(idx)].to(device)


def make_args(tmp_path, *extra):
    return ps.parse_args(["--n", str(N), "--base_channel", "8", "--batch_size", "16",
                          "--device", "cpu", "--p", "0.25", "--out", str(tmp_path), *extra])


@pytest.fixture
def setup():
    mask = random_mask(N, N, 0.25, seed=0)
    return KSpaceMask(mask), SmoothNullModes(mask, 0.25, ("g", "c"))


def test_predict_backprojects_measurements(gen, setup):
    A, _ = setup
    x = rand_field(gen, N, N).float()
    x0, x_hat = ps.predict(UNetLeon(2, 4), A, x)
    assert torch.allclose(x0, A.pinv(A(x))) and x_hat.shape == x.shape
    assert x_hat.dtype == torch.float32


def test_loss_gradient_lives_in_S(gen, setup):
    """La pérdida solo mira S x_hat: su gradiente está en el subespacio de S."""
    _, S = setup
    x = rand_field(gen, N, N)
    x_hat = rand_field(gen, N, N).requires_grad_()
    (grad,) = torch.autograd.grad(S.mse(x_hat, x), x_hat)
    assert grad.abs().max() > 1e-6
    assert (S.project(grad) - grad).abs().max() < 1e-12


def test_batch_metrics(gen, setup):
    A, S = setup
    x = d1T(rand_scalar(gen, N, N, B=4))
    x0 = A.pinv(A(x))
    perfect = ps.batch_metrics(A, S, x, x0, x)          # red perfecta: x_hat = x
    useless = ps.batch_metrics(A, S, x, x0, x0)         # red identidad: S x0 = 0
    B = x.shape[0]
    assert abs(perfect["snr_rec"] - perfect["snr_oracle"]) < 1e-6 * B
    assert perfect["snr_sx"] / B > 100
    assert abs(useless["snr_rec"] - useless["snr_x0"]) < 1e-6 * B
    assert abs(useless["snr_sx"]) < 1e-6 * B
    assert perfect["snr_oracle"] > perfect["snr_x0"]
    assert 0 < perfect["coverage"] / B <= 1 + 1e-9


def test_oracle_is_exact_when_S_spans_the_null_space(gen):
    """Datos solenoidales + todos los modos rotacionales nulos: x0 + S^T S x = x."""
    mask = random_mask(N, N, 0.25, seed=0)
    A, S = KSpaceMask(mask), SmoothNullModes(mask, 1.0, ("c",))
    x = d1T(rand_scalar(gen, N, N, B=4))
    x0 = A.pinv(A(x))
    assert (x0 + S.project(x) - x).abs().max() < 1e-9
    assert abs(ps.batch_metrics(A, S, x, x0, x)["coverage"] / 4 - 1) < 1e-9


def test_run_epoch_trains_only_with_optimizer(setup):
    A, S = setup
    data, order = Vortices(32, seed=1), torch.arange(32)
    torch.manual_seed(0)
    model = UNetLeon(2, 4)
    before = [p.clone() for p in model.parameters()]
    stats = ps.run_epoch(model, A, S, data, order, 16, torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert set(stats) == {"loss", "snr_sx", "snr_x0", "snr_rec", "snr_oracle", "coverage"}
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ps.run_epoch(model, A, S, data, order, 16, torch.device("cpu"), opt)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_fit_learns_and_saves(tmp_path):
    args = make_args(tmp_path, "--epochs", "6", "--lr", "0.003", "--modes", "c")
    history = ps.fit(args, Vortices(512, seed=1), Vortices(64, seed=2))
    assert len(history) == 6
    assert history[-1]["val_loss"] < 0.5 * history[0]["val_loss"]
    assert history[-1]["val_snr_rec"] > history[-1]["val_snr_x0"] + 3
    assert history[-1]["val_snr_rec"] <= history[-1]["val_snr_oracle"] + 1e-6

    out = ps.run_dir(args)
    assert out.parent.parent == tmp_path
    config = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))
    assert config["modes"] == ["c"] and config["rank"] > 0 and config["n_train"] == 512
    assert len(yaml.safe_load((out / "metrics.yaml").read_text(encoding="utf-8"))) == 6
    assert (out / "reconstruction_epoch_6.png").stat().st_size > 0
    model = UNetLeon(2, 8)
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))


def test_fit_limits_and_debug(tmp_path):
    args = make_args(tmp_path, "--epochs", "5", "--debug", "--no_figures",
                     "--num_train_images", "48", "--num_val_images", "16")
    history = ps.fit(args, Vortices(64, seed=1), Vortices(32, seed=2))
    assert len(history) == 2                                # --debug recorta a 2 épocas
    config = yaml.safe_load((ps.run_dir(args) / "config.yaml").read_text(encoding="utf-8"))
    assert config["n_train"] == 48 and config["n_val"] == 16
    assert not list(ps.run_dir(args).glob("*.png"))


def test_cuda_falls_back_to_cpu(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = make_args(tmp_path, "--epochs", "1", "--no_figures", "--device", "cuda", "--amp")
    ps.fit(args, Vortices(16, seed=1), Vortices(16, seed=2))
    assert args.device == "cpu" and "CUDA no está disponible" in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sin CUDA")
def test_fit_on_cuda_with_amp(tmp_path):
    args = make_args(tmp_path, "--epochs", "2", "--no_figures", "--device", "cuda", "--amp")
    history = ps.fit(args, Vortices(64, seed=1), Vortices(32, seed=2))
    assert all(torch.isfinite(torch.tensor(h["val_loss"])) for h in history)


def test_parse_modes():
    assert ps.parse_args(["--modes", "gc"]).modes == ("g", "c")
    assert ps.parse_args([]).modes == ("c",)
    with pytest.raises(SystemExit):
        ps.parse_args(["--modes", "h"])
