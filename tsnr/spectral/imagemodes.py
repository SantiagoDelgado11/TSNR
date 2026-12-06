"""S de GSNR para imágenes (k = 0): modos nulos más suaves del grafo, canal a canal.

Lo mismo que `graphmodes.GraphNullModes` (autovectores de T = P_N L P_N dentro
de ker A, los `p` más suaves), para una imagen de C canales. En GSNR el
laplaciano es L = I_C (x) L_malla; si además el operador de medida no mezcla
canales (super-resolución, desenfoque y Hadamard actúan igual en cada uno; el
mosaico de Bayer es una máscara, distinta por canal pero diagonal), T es
diagonal por bloques y la autodescomposición de C HW x C HW se parte en C de
HW x HW. El corte `p` se aplica al espectro conjunto, así que el subespacio es
el mismo que saldría de la matriz entera.

Sigue siendo una matriz densa por canal (HW x HW): cabe a 64 x 64 (4 096) y a
128 x 128 ya no es razonable (16 384: 2 GB por matriz en float64 y una
autodescomposición de muchos minutos). Para esa escala está el filtro
polinomial sin matrices de `tsnr.spectral.chebfilter` (GSNR-Chebyshev).
"""
import torch

from tsnr.complex.graph import graph_laplacian, spectral_bound
from tsnr.operators.base import LinearOperator

MAX_DENSE = 8192          # lado máximo HW de la autodescomposición densa por canal


@torch.no_grad()
def channel_null_spectrum(op, shape, channels, neighbors=4, boundary="open", chunk=1024):
    """Autodescomposición de T = P_N L P_N restringida a ker A, canal a canal.

    -> lista de C pares (lam, V): autovalores crecientes (q_c,) y autovectores
    en filas (q_c, HW), ortonormales y contenidos en ker A. En float64 y CPU.
    Falla si el operador mezcla canales (P_N no es diagonal por bloques).
    """
    H, W = shape
    n = H * W
    if n > MAX_DENSE:
        raise ValueError(f"la S densa de GSNR necesita autodescomponer una matriz de {n} x {n} por canal; "
                         f"a partir de {MAX_DENSE} usa el filtro sin matrices (method: GC, GSNR-Chebyshev)")
    device = next(op.buffers(), torch.zeros(1)).device
    eye = torch.eye(n, dtype=torch.float64)
    L = graph_laplacian(eye.reshape(n, H, W), neighbors, boundary).reshape(n, n)
    lmax = spectral_bound(neighbors)
    out, done = [], []
    for c in range(channels):
        PN = torch.empty(n, n, dtype=torch.float64)
        for s in range(0, n, chunk):
            basis = torch.zeros(min(chunk, n - s), channels, H, W, dtype=torch.float64)
            basis[:, c] = eye[s:s + chunk].reshape(-1, H, W)
            P = op.null_proj(basis.to(device)).cpu().double()
            others = [k for k in range(channels) if k != c]
            if others and float(P[:, others].abs().max()) > 1e-9:
                raise ValueError("el operador mezcla canales: la S por canal no vale para él")
            PN[s:s + chunk] = P[:, c].reshape(-1, n)
        PN = 0.5 * (PN + PN.T)
        same = next((k for k, Q in done if torch.equal(Q, PN)), None)
        if same is not None:                      # mismo operador en este canal: se reutiliza
            out.append(out[same])
            continue
        # Fuera de ker A se suma una constante mayor que todo el espectro de L
        # (como en `graphmodes.null_spectrum`): los autovectores del rango quedan al final.
        M = PN @ L @ PN + 2 * lmax * (eye - PN)
        lam, V = torch.linalg.eigh(0.5 * (M + M.T))
        q = int(round(float(torch.trace(PN))))
        out.append((lam[:q].clamp_min(0.0), V[:, :q].T.contiguous()))
        done.append((c, PN))
    return out


class ChannelNullModes(LinearOperator):
    """Coeficientes de una imagen (B, C, H, W) en los modos nulos más suaves del grafo.

    op        : operador de medida (se usa su `null_proj`); no debe mezclar canales.
    shape     : (H, W).
    channels  : C.
    p         : fracción de los modos nulos (de todos los canales juntos) que se conserva.
    neighbors : 4 u 8 vecinos (`grid_4nn` / `grid_8nn` de GSNR).
    boundary  : "open" (imagen con bordes, como GSNR) o "periodic".
    spectrum  : resultado de `channel_null_spectrum`, para no repetirla.

    `forward` = S x -> (B, rank);  `adjoint` = S^T c -> imagen (B, C, H, W).
    S S^T = I y S^T S (`project`) es el proyector ortogonal sobre el subespacio
    elegido, dentro de ker A. Los autovalores empatados en el corte entran
    todos: `p_eff` es la fracción usada y `rank` su dimensión.
    """

    def __init__(self, op, shape, channels, p, neighbors=4, boundary="open", dtype=torch.float32, spectrum=None):
        super().__init__()
        if not 0 < p <= 1:
            raise ValueError(f"p debe estar en (0, 1]: {p!r}")
        if spectrum is None:
            spectrum = channel_null_spectrum(op, shape, channels, neighbors, boundary)
        if len(spectrum) != channels:
            raise ValueError(f"el espectro tiene {len(spectrum)} canales y la imagen {channels}")
        lam = torch.sort(torch.cat([l for l, _ in spectrum])).values
        n_null = len(lam)
        if n_null == 0:
            raise ValueError("el operador no tiene espacio nulo")
        target = max(1, min(n_null, round(p * n_null)))
        tau = float(lam[target - 1])
        self.ranks = [int((l <= tau * (1 + 1e-9) + 1e-12).sum()) for l, _ in spectrum]
        self.shape, self.channels = tuple(shape), channels
        self.neighbors, self.boundary = neighbors, boundary
        self.p, self.tau = float(p), tau
        self.n_null, self.rank = n_null, sum(self.ranks)
        self.p_eff = self.rank / n_null
        for c, ((_, V), r) in enumerate(zip(spectrum, self.ranks)):
            self.register_buffer(f"V{c}", V[:r].to(dtype), persistent=False)

    def _V(self, c):
        return getattr(self, f"V{c}")

    def forward(self, x):
        return torch.cat([x[:, c].reshape(x.shape[0], -1) @ self._V(c).T for c in range(self.channels)], dim=1)

    def adjoint(self, c):
        parts = torch.split(c, self.ranks, dim=1)
        return torch.stack([(part @ self._V(k)).reshape(c.shape[0], *self.shape)
                            for k, part in enumerate(parts)], dim=1)

    def pinv(self, c):
        return self.adjoint(c)

    def project(self, x):
        """S^T S x: la parte de x en los modos nulos suaves elegidos."""
        return self.adjoint(self.forward(x))

    def energy(self, c):
        """||c||^2 por muestra (B,), con c = S x."""
        return c.pow(2).sum(dim=1)

    def mse(self, x_hat, x):
        """mean((S x_hat - S x)^2) sobre lote y coeficientes: la pérdida de GSNR."""
        return self.energy(self.forward(x_hat) - self.forward(x)).mean() / self.rank
