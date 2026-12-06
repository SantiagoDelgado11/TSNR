"""Pérdida por componente de Hodge en el espacio nulo y regularizador espectral.

    pérdida = sum_j w_j * mean(|P_N Pi_j (x_hat - x)|^2) + lam * reg

    reg = sum_{j in {g, c}} mean(v_j * P_N h_j(T) P_N v_j),   v_j = Pi_j x_hat,
    T = P_N L_1 P_N

`h_j` es un filtro con `h_j(0) = 0` (por defecto `1 - exp(-tau_j * l)`), aplicado
con Chebyshev sin matrices. La cabeza armónica no lleva regularizador: L_1 es
cero sobre el espacio armónico, así que no hay suavidad que pedirle.

La pérdida de la línea base GSNR es el mismo error restringido a los modos de
S: mean(|S^T S (x_hat - x)|^2).
"""
import math

import torch
from torch import nn

from tsnr.spectral.chebyshev import cheb_apply, cheb_coeffs

MODES = ("g", "c", "h")
REG_MODES = ("g", "c")


def exp_filter(tau):
    """h(l) = 1 - exp(-tau * l): 0 en l = 0 y tiende a 1 en las frecuencias altas."""
    return lambda lam: 1.0 - torch.exp(-tau * lam)


class HodgeNullLoss(nn.Module):
    """sum_j w_j * mean(|P_N Pi_j (x_hat - x)|^2), media sobre todas las entradas.

    Si P_N y los Pi_j conmutan (operador compatible) y w_j = 1, es el error
    cuadrático medio de la parte nula.
    """

    def __init__(self, op, hodge, weights=None):
        super().__init__()
        self.modes = tuple(getattr(hodge, "modes", MODES))       # (g, c, h) con k = 1; (c, h) con k = 0
        weights = {j: 1.0 for j in self.modes} if weights is None else dict(weights)
        if set(weights) - set(self.modes):
            raise ValueError(f"pesos de modos desconocidos: {sorted(set(weights) - set(self.modes))}")
        self.op, self.hodge = op, hodge
        self.weights = {j: float(weights.get(j, 0.0)) for j in self.modes}

    def components(self, x_hat, x):
        """-> {j: mean(|P_N Pi_j (x_hat - x)|^2)} de los modos con peso no nulo."""
        parts = self.hodge.split(x_hat - x)
        return {j: self.op.null_proj(parts[j]).pow(2).mean() for j in self.modes if self.weights[j] != 0}

    def forward(self, x_hat, x):
        return sum(self.weights[j] * v for j, v in self.components(x_hat, x).items())


class CoefficientLoss(nn.Module):
    """mean(|S^T S (x_hat - x)|^2): la pérdida de GSNR en unidades de campo.

    Es mean((S x_hat - S x)^2) de GSNR salvo una constante (el cociente entre el
    número de coeficientes y el de entradas del campo).
    """

    def __init__(self, S):
        super().__init__()
        self.S = S

    def forward(self, x_hat, x):
        n = x[0].numel()
        return self.S.energy(self.S(x_hat - x)).mean() / n


class FilteredLoss(nn.Module):
    """mean(|P_N x_hat - F x|^2), con F = P_N h(T) P_N un filtro fijo (`ChebNullFilter`).

    Es la pérdida de GSNR sin autovectores. Con x_hat = A^+ y + F G se tiene
    P_N x_hat = F G, así que el error es F (G - x): el de predecir x visto a
    través del filtro, igual que `CoefficientLoss` es S^T S (G - x). El
    objetivo F x se calcula sin gradiente: el filtro no se entrena con esta
    pérdida (con coeficientes aprendibles el objetivo se movería hacia F = 0;
    para eso está `NullLoss`).
    """

    def __init__(self, op, filt):
        super().__init__()
        if getattr(filt, "learnable", False):
            raise ValueError("FilteredLoss necesita un filtro fijo; con coeficientes aprendibles usa NullLoss")
        self.op, self.filt = op, filt

    def forward(self, x_hat, x):
        with torch.no_grad():
            target = self.filt(x)
        return (self.op.null_proj(x_hat) - target).pow(2).mean()


class NullLoss(nn.Module):
    """mean(|P_N (x_hat - x)|^2): el error cuadrático medio de la parte nula, sin separar componentes."""

    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x_hat, x):
        return self.op.null_proj(x_hat - x).pow(2).mean()


class SmoothReg(nn.Module):
    """reg = sum_{j in modes} mean(v_j * P_N h_j(T) P_N v_j), v_j = Pi_j x_hat.

    tau     : escala del filtro por defecto; un número o un dict por modo.
    h       : dict opcional {modo: función} para cambiar la forma del filtro.
              Cada función recibe y devuelve un tensor float64 y debe valer 0 en 0.
    degree  : grado de Chebyshev en [0, lmax] (el espectro de L_1 está en [0, 8]).

    El polinomio se corrige para valer exactamente 0 en l = 0 y `h(T)` va
    envuelto con P_N: T es 0 sobre ran(A^T), y esas direcciones no deben pesar.
    """

    def __init__(self, op, hodge, tau=1.0, modes=REG_MODES, degree=30, lmax=8.0, h=None):
        super().__init__()
        modes = tuple(modes)
        if any(j not in REG_MODES for j in modes):
            raise ValueError(f"el regularizador solo admite los modos {REG_MODES}: {modes!r}")
        self.op, self.hodge, self.modes, self.lmax = op, hodge, modes, float(lmax)
        tau = tau if isinstance(tau, dict) else {j: tau for j in modes}
        self.coeffs = {}
        for j in modes:
            hj = (h or {}).get(j) or exp_filter(float(tau[j]))
            h0 = float(hj(torch.zeros(1, dtype=torch.float64)))
            if abs(h0) > 1e-12:
                raise ValueError(f"el filtro del modo {j!r} debe cumplir h(0) = 0 (vale {h0:.3g})")
            c = cheb_coeffs(hj, degree, 0.0, self.lmax)
            signs = torch.tensor([(-1.0) ** k for k in range(len(c))], dtype=c.dtype)
            c[0] = c[0] - (c * signs).sum()          # el polinomio vale 0 en l = 0
            self.coeffs[j] = c

    def T(self, v):
        """T v = P_N L_k P_N v."""
        return self.op.null_proj(self.hodge.laplacian(self.op.null_proj(v)))

    def filtered(self, j, v):
        """P_N h_j(T) P_N v."""
        w = self.op.null_proj(v)
        return self.op.null_proj(cheb_apply(self.T, w, self.coeffs[j], 0.0, self.lmax))

    def forward(self, x_hat):
        parts = self.hodge.split(x_hat)
        return sum((parts[j] * self.filtered(j, parts[j])).mean() for j in self.modes)


class TotalLoss(nn.Module):
    """`data(x_hat, x) + lam * reg(x_hat)`; con lam = 0 no se evalúa el regularizador."""

    def __init__(self, data, reg=None, lam=0.0):
        super().__init__()
        self.data, self.reg, self.lam = data, reg, float(lam)
        if self.lam != 0 and reg is None:
            raise ValueError("lam != 0 necesita un regularizador")
        if not math.isfinite(self.lam) or self.lam < 0:
            raise ValueError(f"lam debe ser finito y no negativo: {lam!r}")

    def forward(self, x_hat, x):
        loss = self.data(x_hat, x)
        if self.lam != 0:
            loss = loss + self.lam * self.reg(x_hat)
        return loss
