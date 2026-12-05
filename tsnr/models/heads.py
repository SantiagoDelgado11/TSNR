"""Modelos de la comparación: mismo tronco y mismo número de parámetros.

La red es la de GSNR: la `UNetLeon` de `predict_sx.py` (cuatro niveles, C = 64,
relleno con ceros) alimentada con la retroproyección x0 = H^T y. Lo que es de
TSNR es la salida: en vez de los canales de la señal, la última convolución 1x1
da 6 canales, es decir, tres cabezas de 2 canales sobre el tronco compartido, y
la reconstrucción no se deja a un solver iterativo sino a la capa de la ec. 2.
Lo único que cambia entre métodos es cómo se usan esas tres salidas:

    TSNRNet       x_hat = A^+ y + sum_j P_N Pi_j G_j        (ec. 2, TSNRLayer)
    NullSpaceNet  x_hat = A^+ y + P_N G,   G = media de las tres salidas
    GSNRNet       x_hat = A^+ y + S^T S G, G = media de las tres salidas

Promediar las tres salidas equivale a una sola cabeza 1x1 (la media de tres
convoluciones 1x1 es una convolución 1x1), así que `NullSpaceNet` es la red de
espacio nulo sin estructura de la especificación, pero con exactamente los
mismos parámetros que `TSNRNet`.

Entrada de la red (`net_input`):

    "adjoint"  x0 = A^T y, la de GSNR (por defecto)
    "pinv"     x0 = A^+ y

Coinciden cuando A es una isometría parcial (espacio k, muestreo de aristas,
Hadamard); difieren en el desenfoque y en la super-resolución por promedio.

Métodos de la tabla (`METHODS`):

    B1  NullSpaceNet
    B2  B1 + proyección Pi_c + Pi_h de la corrección, solo en inferencia
    B3  NullSpaceNet entrenada con esa proyección (divergencia nula al final)
    T1  TSNRNet con cabezas c, h (g apagada)
    T2  TSNRNet con cabezas g, c, h
    G   GSNRNet: línea base GSNR (predecir S x) con la S topológica

B0 (`A^+ y`) no tiene red. B2 no se entrena: usa los pesos de B1.
"""
from torch import nn

from tsnr.layer import TSNRLayer
from tsnr.models.unet import UNetLeon

HEAD_MODES = ("g", "c", "h")
SOLENOIDAL = ("c", "h")
METHODS = ("B0", "B1", "B2", "B3", "T1", "T2", "G")
TRAINED = ("B1", "B3", "T1", "T2", "G")
WEIGHTS_FROM = {"B2": "B1"}          # métodos que reutilizan los pesos de otro
INPUTS = ("adjoint", "pinv")


class _HeadsNet(nn.Module):
    def __init__(self, op, base_channel=64, padding_mode="zeros", net_input="adjoint"):
        super().__init__()
        if net_input not in INPUTS:
            raise ValueError(f"entrada de la red desconocida: {net_input!r} (opciones: {INPUTS})")
        self.op, self.net_input = op, net_input
        self.unet = UNetLeon(2, base_channel, padding_mode, out_channels=2 * len(HEAD_MODES))

    def backproject(self, y):
        """x0: lo que ve la red, A^T y (GSNR) o A^+ y."""
        return self.op.adjoint(y) if self.net_input == "adjoint" else self.op.pinv(y)

    def head_outputs(self, y):
        """y -> {"g", "c", "h"}: las tres salidas (B, 2, H, W) de la red sobre x0."""
        out = self.unet(self.backproject(y))
        return {j: out[:, 2 * i:2 * i + 2] for i, j in enumerate(HEAD_MODES)}

    def single_head(self, y):
        """Media de las tres salidas: una sola cabeza 1x1."""
        out = self.unet(self.backproject(y))
        return out.reshape(out.shape[0], len(HEAD_MODES), 2, *out.shape[2:]).mean(dim=1)


class TSNRNet(_HeadsNet):
    """x_hat = A^+ y + sum_{j in modes} P_N Pi_j G_j(x0)."""

    def __init__(self, op, hodge, modes=HEAD_MODES, **kw):
        super().__init__(op, **kw)
        self.layer = TSNRLayer(op, hodge, modes)

    def forward(self, y):
        return self.layer(y, self.head_outputs(y))


class NullSpaceNet(_HeadsNet):
    """x_hat = A^+ y + P_N G(x0), sin estructura de Hodge.

    `project`: modos de Hodge sobre los que se proyecta la corrección antes de
    P_N (vacío = sin proyección). Se puede fijar al construir (B3) o pasar solo
    en inferencia (B2).
    """

    def __init__(self, op, hodge=None, project=(), **kw):
        super().__init__(op, **kw)
        self.hodge, self.project = hodge, tuple(project)
        if self.project and hodge is None:
            raise ValueError("la proyección necesita el operador de Hodge")

    def forward(self, y, project=None):
        g = self.single_head(y)
        project = self.project if project is None else tuple(project)
        if project:
            g = sum(self.hodge.project(j, g) for j in project)
        return self.op.pinv(y) + self.op.null_proj(g)


class GSNRNet(_HeadsNet):
    """Línea base GSNR: x_hat = A^+ y + S^T S G(x0).

    `S` son los modos nulos más suaves (`SmoothNullModes` o `GraphNullModes`).
    Como S (A^+ y) = 0 y S S^T = I, se cumple S x_hat = S G: entrenar con el
    error de S x_hat es entrenar el predictor G(y) ~ S x de GSNR.
    """

    def __init__(self, op, S, **kw):
        super().__init__(op, **kw)
        self.S = S

    def forward(self, y):
        return self.op.pinv(y) + self.S.project(self.single_head(y))


def build_model(method, op, hodge, S=None, base_channel=64, padding_mode="zeros", net_input="adjoint"):
    """Red del método `method` (uno de `TRAINED`, o B2, que es la red de B1)."""
    kw = {"base_channel": base_channel, "padding_mode": padding_mode, "net_input": net_input}
    method = WEIGHTS_FROM.get(method, method)
    if method == "B1":
        return NullSpaceNet(op, hodge, **kw)
    if method == "B3":
        return NullSpaceNet(op, hodge, project=SOLENOIDAL, **kw)
    if method == "T1":
        return TSNRNet(op, hodge, modes=SOLENOIDAL, **kw)
    if method == "T2":
        return TSNRNet(op, hodge, modes=HEAD_MODES, **kw)
    if method == "G":
        if S is None:
            raise ValueError("el método G necesita la matriz S (SmoothNullModes o GraphNullModes)")
        return GSNRNet(op, S, **kw)
    raise ValueError(f"método sin red o desconocido: {method!r}")


def reconstruct(method, model, op, y):
    """x_hat del método `method` a partir de las medidas `y`."""
    if method == "B0":
        return op.pinv(y)
    if method == "B2":
        return model(y, project=SOLENOIDAL)
    return model(y)
