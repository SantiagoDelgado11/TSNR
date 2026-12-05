"""Muestreo de aristas: se observa un subconjunto de las aristas de la malla.

    A x = mask * x,   mask de 0/1 con forma (2, H, W)

Las medidas conservan la forma del campo, con ceros en las aristas no
observadas (como el operador de inpainting de deepinv). A es un proyector
ortogonal: A^+ = A^T = A y P_N x = (1 - mask) * x.

Dos patrones:

    mosaic_mask       análogo del demosaicing de GSNR. Allí cada píxel observa
                      uno solo de sus tres canales (patrón Bayer, la matriz
                      `Demosaicing_A_matrix_<n>.pt` de n^2 x 3 n^2); aquí cada
                      sitio observa una sola de sus dos aristas, en tablero de
                      ajedrez: u_x donde i + j es par y u_y donde es impar.
    random_edge_mask  subconjunto aleatorio de aristas (el `PointSampling` de
                      la especificación).

No conmuta con los proyectores de Hodge. Tampoco mide entera la parte
armónica: un campo constante no queda determinado por sus muestras, así que
aquí P_N Pi_h != 0 y la cabeza armónica sí tiene trabajo.
"""
import torch

from tsnr.operators.base import LinearOperator


def mosaic_mask(H, W):
    """Tablero de ajedrez: u_x en los sitios con i + j par, u_y en los impares.

    Con H y W pares el patrón es periódico en el toro y observa la mitad de
    las aristas.
    """
    if H % 2 or W % 2:
        raise ValueError(f"el mosaico necesita una malla de lados pares: {(H, W)}")
    even = (torch.arange(H)[:, None] + torch.arange(W)[None, :]) % 2 == 0
    return torch.stack([even, ~even]).to(torch.float32)


def random_edge_mask(H, W, fraction, seed=0):
    """Subconjunto aleatorio uniforme con `round(fraction * 2 H W)` aristas."""
    if not 0 < fraction < 1:
        raise ValueError(f"fraction debe estar en (0, 1): {fraction!r}")
    n = 2 * H * W
    keep = max(1, min(n - 1, round(fraction * n)))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    mask = torch.zeros(n)
    mask[perm[:keep]] = 1.0
    return mask.reshape(2, H, W)


class PointSampling(LinearOperator):
    """A x = mask * x, con `mask` de 0/1 y forma (2, H, W)."""

    def __init__(self, mask):
        super().__init__()
        mask = torch.as_tensor(mask)
        if mask.ndim != 3 or mask.shape[0] != 2:
            raise ValueError("la máscara debe tener forma (2, H, W)")
        mask = (mask != 0).to(torch.float32)
        if not 0 < float(mask.sum()) < mask.numel():
            raise ValueError("la máscara debe observar alguna arista y dejar alguna sin observar")
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        return self.mask.to(x.dtype) * x

    def adjoint(self, y):
        return self.mask.to(y.dtype) * y

    def pinv(self, y):
        return self.adjoint(y)

    def null_proj(self, x):
        return (1 - self.mask.to(x.dtype)) * x

    def noise(self, y, generator=None):
        """Ruido blanco solo en las aristas observadas (las demás no son medidas)."""
        return self.forward(super().noise(y, generator))
