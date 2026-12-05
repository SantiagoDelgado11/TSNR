import pytest
import torch

from conftest import rand_scalar
from tsnr.complex.grid import d1T
from tsnr.hodge.projectors import TorusHodge
from tsnr.metrics import count_parameters, norm
from tsnr.models import heads
from tsnr.operators.kspace import KSpaceMask, random_mask
from tsnr.spectral.nullmodes import SmoothNullModes

N = 16


@pytest.fixture
def parts():
    mask = random_mask(N, N, 0.25, seed=0)
    return KSpaceMask(mask).double(), TorusHodge(N, N), SmoothNullModes(mask, 0.3, ("g", "c")).double()


def build(method, parts, base=4):
    op, hodge, S = parts
    torch.manual_seed(0)
    return heads.build_model(method, op, hodge, S, base_channel=base).double()


def fields(gen, B=4):
    return d1T(rand_scalar(gen, N, N, B=B))


def test_all_methods_have_the_same_parameters(parts):
    counts = {m: count_parameters(build(m, parts, base=32)) for m in heads.TRAINED}
    assert len(set(counts.values())) == 1
    # UNetLeon(2, 32) con la última 1x1 de 6 canales: 1 946 626 - 66 + 198
    assert counts["T2"] == 1_946_758
    names = {m: [k for k, _ in build(m, parts).named_parameters()] for m in heads.TRAINED}
    assert all(v == names["T2"] for v in names.values())


@pytest.mark.parametrize("method", heads.TRAINED)
def test_data_consistency(method, parts, gen):
    op, _, _ = parts
    x = fields(gen)
    y = op(x)
    x_hat = build(method, parts)(y)
    assert x_hat.shape == x.shape
    assert (norm(torch.view_as_real(op(x_hat) - y)) / norm(torch.view_as_real(y))).max() < 1e-9
    assert (x_hat - op.pinv(y)).abs().max() > 1e-6          # la red aporta algo al espacio nulo


@pytest.mark.parametrize("method", ["B3", "T1"])
def test_solenoidal_methods_add_no_gradient(method, parts, gen):
    op, hodge, _ = parts
    x_hat = build(method, parts)(op(fields(gen)))
    assert (norm(hodge.project("g", x_hat)) / norm(x_hat)).max() < 1e-9


def test_single_head_is_the_mean_of_the_three_outputs(parts, gen):
    op = parts[0]
    model, y = build("B1", parts), op(fields(gen))
    out = model.head_outputs(y)
    assert set(out) == {"g", "c", "h"} and out["c"].shape == (4, 2, N, N)
    assert torch.allclose(model.single_head(y), (out["g"] + out["c"] + out["h"]) / 3, atol=1e-12)
    assert torch.allclose(model(y), op.pinv(y) + op.null_proj(model.single_head(y)), atol=1e-12)


def test_b2_is_b1_projected_only_at_inference(parts, gen):
    op, hodge, _ = parts
    model, y = build("B1", parts), op(fields(gen))
    assert heads.WEIGHTS_FROM == {"B2": "B1"}
    assert isinstance(heads.build_model("B2", op, hodge), heads.NullSpaceNet)
    b1, b2 = heads.reconstruct("B1", model, op, y), heads.reconstruct("B2", model, op, y)
    g = model.single_head(y)
    sol = hodge.project("c", g) + hodge.project("h", g)
    assert torch.allclose(b2, op.pinv(y) + op.null_proj(sol), atol=1e-12)
    assert (norm(hodge.project("g", b2)) / norm(b2)).max() < 1e-9
    assert (norm(hodge.project("g", b1)) / norm(b1)).min() > 1e-6
    # B3 hace la misma proyección, pero también al entrenar
    b3 = build("B3", parts)
    assert torch.allclose(heads.reconstruct("B3", b3, op, y), b3(y, project=("c", "h")), atol=1e-12)


def test_b0_is_the_backprojection(parts, gen):
    op = parts[0]
    y = op(fields(gen))
    assert torch.equal(heads.reconstruct("B0", None, op, y), op.pinv(y))


def test_gsnr_correction_lives_in_S(parts, gen):
    op, _, S = parts
    model, y = build("G", parts), op(fields(gen))
    x_hat, g = model(y), model.single_head(y)
    corr = x_hat - op.pinv(y)
    assert (S.project(corr) - corr).abs().max() < 1e-9          # corrección dentro de S
    assert (S(x_hat) - S(g)).abs().max() < 1e-9                 # S x_hat = S G


def test_t1_equals_t2_without_the_g_head(parts, gen):
    op, hodge, _ = parts
    t1, t2 = build("T1", parts), build("T2", parts)
    t2.load_state_dict(t1.state_dict())
    y = op(fields(gen))
    diff = t2(y) - t1(y)
    assert (diff - op.null_proj(hodge.project("g", t2.head_outputs(y)["g"]))).abs().max() < 1e-9


def test_build_model_errors(parts):
    op, hodge, _ = parts
    for method in ("B0", "X9"):
        with pytest.raises(ValueError):
            heads.build_model(method, op, hodge)
    with pytest.raises(ValueError):
        heads.build_model("G", op, hodge)                       # falta S
    with pytest.raises(ValueError):
        heads.NullSpaceNet(op, None, project=("c",))
