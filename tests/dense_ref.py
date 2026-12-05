"""Referencia densa en numpy, construida arista por arista desde las convenciones.

OJO: esto NO es `tests/oracle/tsnr_toy.py` (que no estaba en el repositorio
cuando se escribió M1). Es una referencia independiente del código de `tsnr/`:
matrices de incidencia por bucles, proyectores por pinv/autodescomposición y
DFT explícita. Sirve de sustituto hasta enlazar el oráculo real.

Orden del vector denso: u.reshape(-1) = [ux (fila-mayor), uy (fila-mayor)].
"""
import numpy as np

RCOND = 1e-10


def _idx(i, j, H, W):
    return (i % H) * W + (j % W)


def incidence(H, W):
    """D0 (aristas x vértices) y D1 (caras x aristas)."""
    N = H * W
    D0 = np.zeros((2 * N, N))
    D1 = np.zeros((N, 2 * N))
    for i in range(H):
        for j in range(W):
            p = _idx(i, j, H, W)
            # h(i,j): v(i,j) -> v(i,j+1)
            D0[p, _idx(i, j + 1, H, W)] += 1
            D0[p, p] -= 1
            # v(i,j): v(i,j) -> v(i+1,j)
            D0[N + p, _idx(i + 1, j, H, W)] += 1
            D0[N + p, p] -= 1
            # frontera de la cara (i,j): h(i,j) + v(i,j+1) - h(i+1,j) - v(i,j)
            D1[p, p] += 1
            D1[p, N + _idx(i, j + 1, H, W)] += 1
            D1[p, _idx(i + 1, j, H, W)] -= 1
            D1[p, N + p] -= 1
    return D0, D1


def hodge_laplacian(H, W):
    D0, D1 = incidence(H, W)
    return D0 @ D0.T + D1.T @ D1


def hodge_projectors(H, W):
    """Pi_g, Pi_c por pinv; Pi_h desde el núcleo de L_1 (independiente)."""
    D0, D1 = incidence(H, W)
    Pg = D0 @ np.linalg.pinv(D0, rcond=RCOND)
    Pc = D1.T @ np.linalg.pinv(D1.T, rcond=RCOND)
    lam, V = np.linalg.eigh(D0 @ D0.T + D1.T @ D1)
    Vh = V[:, lam < 1e-9]
    return {"g": Pg, "c": Pc, "h": Vh @ Vh.T}


def kspace_matrix(mask):
    """A complejo (2N x 2N): diag(mask) * DFT2 ortonormal, por componente."""
    H, W = mask.shape
    Fy = np.exp(-2j * np.pi * np.outer(np.arange(H), np.arange(H)) / H) / np.sqrt(H)
    Fx = np.exp(-2j * np.pi * np.outer(np.arange(W), np.arange(W)) / W) / np.sqrt(W)
    A1 = mask.reshape(-1, 1) * np.kron(Fy, Fx)
    Z = np.zeros_like(A1)
    return np.block([[A1, Z], [Z, A1]])


def realify(A):
    """Operador real-lineal equivalente: x -> [Re(Ax); Im(Ax)]."""
    return np.vstack([A.real, A.imag])


def kspace_gram(mask):
    """A^T A como matriz real (2N x 2N)."""
    Ar = realify(kspace_matrix(mask))
    return Ar.T @ Ar
