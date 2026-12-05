import torch

from conftest import TOL, rand_field, rand_scalar
from tsnr.complex.grid import d0, d1T
from tsnr.hodge.projectors import TorusHodge
from tsnr.metrics import NAMES, MetricMeter, count_parameters, field_metrics, norm
from tsnr.operators.kspace import KSpaceMask, random_mask


def setup(shape):
    return KSpaceMask(random_mask(*shape, fraction=0.25, seed=2)).double(), TorusHodge(*shape)


def test_perfect_and_backprojection(shape, gen):
    op, hodge = setup(shape)
    x = d1T(rand_scalar(gen, *shape)) + d0(rand_scalar(gen, *shape))
    y = op(x)
    perfect = field_metrics(op, hodge, x, x, y)
    assert set(perfect) == set(NAMES)
    for k in ("nrmse", "nrmse_null", "nrmse_range", "err_g", "err_c", "err_h", "div_err", "residual"):
        assert perfect[k].max() < TOL, k
    b0 = field_metrics(op, hodge, op.pinv(y), x, y)
    assert (b0["nrmse_null"] - 1).abs().max() < TOL          # no recupera nada del espacio nulo
    assert b0["nrmse_range"].max() < TOL and b0["residual"].max() < TOL
    assert (b0["nrmse"] - norm(op.null_proj(x)) / norm(x)).abs().max() < TOL


def test_component_errors_add_up(shape, gen):
    op, hodge = setup(shape)
    x, x_hat = rand_field(gen, *shape), rand_field(gen, *shape)
    m = field_metrics(op, hodge, x_hat, x, op(x))
    assert (m["err_g"] ** 2 + m["err_c"] ** 2 + m["err_h"] ** 2 - m["nrmse"] ** 2).abs().max() < TOL
    e = x_hat - x
    assert (m["nrmse_range"] - norm(e - op.null_proj(e)) / norm(x - op.null_proj(x))).abs().max() < TOL
    assert m["residual"].min() > 1e-3                         # x_hat no respeta las medidas


def test_divergence_and_gradient_ratio(shape, gen):
    op, hodge = setup(shape)
    sol, grad = d1T(rand_scalar(gen, *shape)), d0(rand_scalar(gen, *shape))
    m_sol = field_metrics(op, hodge, sol, sol, op(sol))
    assert m_sol["div"].max() < TOL and m_sol["grad_ratio"].max() < TOL
    m_grad = field_metrics(op, hodge, grad, sol, op(sol))
    assert (m_grad["grad_ratio"] - 1).abs().max() < TOL and m_grad["div"].min() > 1e-2
    assert (m_grad["div_err"] - m_grad["div"] * norm(grad) / norm(sol)).abs().max() < TOL


def test_meter_and_parameter_count():
    meter = MetricMeter()
    meter.update({"a": torch.tensor([1.0, 3.0]), "b": torch.tensor([0.0, 0.0])})
    meter.update({"a": torch.tensor([5.0]), "b": torch.tensor([3.0])})
    assert meter.count == 3 and meter.mean() == {"a": 3.0, "b": 1.0}
    assert count_parameters(torch.nn.Linear(3, 2)) == 8
