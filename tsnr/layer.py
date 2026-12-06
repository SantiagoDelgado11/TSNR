"""Capa TSNR (ec. 2): reconstrucción por modos de Hodge en el espacio nulo.

    x_hat = A^+ y + sum_{j in modes} P_N Pi_j G_j

Sin parámetros. `A x_hat = y` se cumple por construcción (si `y` está en el
rango de A), sea cual sea la salida de las cabezas.

Los modos son los de la descomposición de Hodge que se le pase: (g, c, h) para
un campo en las aristas (`TorusHodge`, k = 1) y (c, h) para una imagen
(`ScalarHodge`, k = 0).
"""
from torch import nn

DEFAULT_MODES = ("g", "c", "h")


class TSNRLayer(nn.Module):
    def __init__(self, op, hodge, modes=None):
        super().__init__()
        known = tuple(getattr(hodge, "modes", DEFAULT_MODES))
        modes = known if modes is None else tuple(modes)
        if not modes or any(j not in known for j in modes) or len(set(modes)) != len(modes):
            raise ValueError(f"modes debe ser un subconjunto no vacío de {known}: {modes!r}")
        self.op, self.hodge, self.modes = op, hodge, modes

    def forward(self, y, head_outputs):
        x = self.op.pinv(y)
        for j in self.modes:
            x = x + self.op.null_proj(self.hodge.project(j, head_outputs[j]))
        return x
