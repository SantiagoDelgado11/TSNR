"""Métricas de reconstrucción, por muestra.

Todas son cocientes de normas euclídeas sobre el campo (B, 2, H, W):

    nrmse        |x_hat - x| / |x|                    error total
    nrmse_null   |P_N (x_hat - x)| / |P_N x|          error solo en el espacio nulo
    nrmse_range  |P_R (x_hat - x)| / |P_R x|          error en el rango (P_R = A^+ A);
                                                      es 0 sin ruido en las medidas
    err_g, err_c, err_h   |Pi_j (x_hat - x)| / |x|    error por componente de Hodge;
                                                      err_g^2 + err_c^2 + err_h^2 = nrmse^2
    grad_ratio   |Pi_g x_hat| / |x_hat|               parte gradiente de la reconstrucción
    div          |d0T x_hat| / |x_hat|                divergencia de la reconstrucción
    div_err      |d0T (x_hat - x)| / |x|              error en la divergencia
    residual     |A x_hat - y| / |y|                  consistencia con las medidas

Los errores por componente se normalizan con |x| y no con |Pi_j x| porque hay
componentes nulas en los datos (la gradiente en el conjunto solenoidal, la
armónica en todos).
"""
import torch

from tsnr.complex.grid import d0T

EPS = 1e-12
NAMES = ("nrmse", "nrmse_null", "nrmse_range", "err_g", "err_c", "err_h",
         "grad_ratio", "div", "div_err", "residual")


def norm(u):
    """Norma euclídea por muestra (B,), sobre todas las demás dimensiones."""
    return torch.linalg.vector_norm(u.reshape(u.shape[0], -1), dim=1)


def _ratio(num, den):
    return num / den.clamp_min(EPS)


@torch.no_grad()
def field_metrics(op, hodge, x_hat, x, y):
    """-> dict {nombre: tensor (B,)} con las métricas de `NAMES`."""
    e = x_hat - x
    e_null, x_null = op.null_proj(e), op.null_proj(x)
    nx, parts = norm(x), hodge.split(e)
    return {
        "nrmse": _ratio(norm(e), nx),
        "nrmse_null": _ratio(norm(e_null), norm(x_null)),
        "nrmse_range": _ratio(norm(e - e_null), norm(x - x_null)),
        "err_g": _ratio(norm(parts["g"]), nx),
        "err_c": _ratio(norm(parts["c"]), nx),
        "err_h": _ratio(norm(parts["h"]), nx),
        "grad_ratio": _ratio(norm(hodge.project("g", x_hat)), norm(x_hat)),
        "div": _ratio(norm(d0T(x_hat)), norm(x_hat)),
        "div_err": _ratio(norm(d0T(e)), nx),
        "residual": _ratio(norm(op(x_hat) - y), norm(y)),
    }


class MetricMeter:
    """Acumula métricas por muestra y devuelve su media."""

    def __init__(self):
        self.sums, self.count = {}, 0

    def update(self, values):
        for k, v in values.items():
            self.sums[k] = self.sums.get(k, 0.0) + v.double().sum()
        self.count += len(next(iter(values.values())))

    def mean(self):
        return {k: float(v) / self.count for k, v in self.sums.items()}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
