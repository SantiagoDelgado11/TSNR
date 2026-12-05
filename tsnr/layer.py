"""Capa TSNR (ec. 2): reconstrucción por modos de Hodge en el espacio nulo.

    x_hat = A^+ y + sum_{j in modes} P_N Pi_j G_j

Sin parámetros. `A x_hat = y` se cumple por construcción (si `y` está en el
rango de A), sea cual sea la salida de las cabezas.
"""
from torch import nn


class TSNRLayer(nn.Module):
    def __init__(self, op, hodge, modes=("g", "c", "h")):
        super().__init__()
        modes = tuple(modes)
        if not modes or any(j not in ("g", "c", "h") for j in modes) or len(set(modes)) != len(modes):
            raise ValueError(f"modes debe ser un subconjunto no vacío de (g, c, h): {modes!r}")
        self.op, self.hodge, self.modes = op, hodge, modes

    def forward(self, y, head_outputs):
        x = self.op.pinv(y)
        for j in self.modes:
            x = x + self.op.null_proj(self.hodge.project(j, head_outputs[j]))
        return x
