"""Diagnósticos densos del acoplamiento entre el espacio nulo y los modos de Hodge.

Solo para mallas pequeñas (16 x 16, o 32 x 32 con paciencia): aquí sí se
construyen matrices densas, aplicando cada operador a la base canónica.

Para cada modo j (con P_N el proyector al espacio nulo y Pi_j el de Hodge):

    mu_op_j    = ||[P_N, Pi_j]||_2                 mezcla, por norma de operador
    mu_tr_j    = ||[P_N, Pi_j]||_F^2 / N           mezcla, promedio por traza
    kappa_op_j = ||Pi_j P_N Pi_j||_2               parte invisible del modo (peor caso)
    kappa_tr_j = tr(Pi_j P_N Pi_j) / tr(Pi_j)      parte invisible del modo (promedio)

con N el número de aristas (dimensión del campo). `mu_op` se satura en 0.5
(es la norma del conmutador de dos proyectores), así que no distingue «algo de
mezcla» de «mucha»; `mu_tr` sí. Si P_N y Pi_j conmutan, mu = 0 y kappa_op es
0 o 1.

Además, como en la especificación:

    dim N_j   = nº de valores singulares de Pi_j P_N iguales a 1
              = dim(ker A ∩ ran Pi_j)
    mix_fraction = dim R_mix / dim ker A,  dim R_mix = dim ker A - sum_j dim N_j

Uso:
    python -m tsnr.diagnostics --n 16 --fraction 0.25
"""
import argparse

import torch

from tsnr.hodge.projectors import MODES, TorusHodge
from tsnr.operators.kspace import KSpaceMask, random_mask

SV_TOL = 1e-8


def dense_matrix(fn, H, W, dtype=torch.float64):
    """Matriz (2HW x 2HW) de un operador lineal sobre campos (B, 2, H, W)."""
    n = 2 * H * W
    basis = torch.eye(n, dtype=dtype).reshape(n, 2, H, W)
    return fn(basis).reshape(n, n).T.contiguous()


def projector_matrices(op, hodge):
    """-> (P_N, {j: Pi_j}) densos."""
    H, W = hodge.H, hodge.W
    PN = dense_matrix(op.null_proj, H, W)
    return PN, {j: dense_matrix(lambda u, j=j: hodge.project(j, u), H, W) for j in MODES}


def coupling(PN, P, tol=SV_TOL):
    """Diagnósticos a partir de las matrices densas; ver el docstring del módulo."""
    n = PN.shape[0]
    dim_null = int(round(float(torch.trace(PN))))
    out = {"n_edges": n, "dim_null": dim_null, "modes": {}}
    total = 0
    for j, Pj in P.items():
        comm = PN @ Pj - Pj @ PN
        M = Pj @ PN @ Pj
        rank_j = float(torch.trace(Pj))
        sv = torch.linalg.svdvals(Pj @ PN)
        dim_nj = int((sv > 1 - tol).sum())
        total += dim_nj
        out["modes"][j] = {
            "mu_op": float(torch.linalg.matrix_norm(comm, ord=2)),
            "mu_tr": float(comm.pow(2).sum() / n),
            "kappa_op": float(torch.linalg.matrix_norm(M, ord=2)),
            "kappa_tr": float(torch.trace(M) / rank_j) if rank_j > 0.5 else 0.0,
            "dim_mode": int(round(rank_j)),
            "dim_null_mode": dim_nj,
        }
    out["dim_mix"] = dim_null - total
    out["mix_fraction"] = out["dim_mix"] / dim_null if dim_null else 0.0
    return out


def diagnose(op, hodge):
    return coupling(*projector_matrices(op, hodge))


def format_report(d):
    lines = [f"aristas N = {d['n_edges']}, dim ker A = {d['dim_null']}, "
             f"dim R_mix = {d['dim_mix']} (fracción de mezcla {d['mix_fraction']:.4f})",
             "modo  mu_op   mu_tr     kappa_op  kappa_tr  dim Pi_j  dim N_j"]
    for j, m in d["modes"].items():
        lines.append(f"  {j}   {m['mu_op']:.4f}  {m['mu_tr']:.2e}  {m['kappa_op']:.4f}    "
                     f"{m['kappa_tr']:.4f}    {m['dim_mode']:<8}  {m['dim_null_mode']}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Acoplamiento entre el espacio nulo y los modos de Hodge.")
    parser.add_argument("--n", type=int, default=16, help="Lado de la malla")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--mask_seed", type=int, default=0)
    args = parser.parse_args()
    mask = random_mask(args.n, args.n, args.fraction, seed=args.mask_seed)
    print(f"KSpaceMask {args.n} x {args.n}, {args.fraction:.0%} de frecuencias (semilla {args.mask_seed})")
    print(format_report(diagnose(KSpaceMask(mask).double(), TorusHodge(args.n, args.n))))
