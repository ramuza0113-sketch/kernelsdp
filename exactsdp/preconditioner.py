"""Diagonal Congruence Equilibration & Exact-Replayable Arnoldi-Fekete Preconditioning.

Provides two complementary conditioning layers that preserve 100% exact rational
certifiability:
  1. `compute_variable_and_cut_scales(prob)`:
     Computes positive floating-point variable scales `v_scale[vid]` and cut row norms
     `cut_norms[j]` so numerical solvers see O(1)-scaled columns and rows while dual
     multipliers map back cleanly to the unscaled rational `ExactBlockSDP`.
  2. `build_rational_chebyshev_arnoldi_basis(d, s_rat, R_inv_np, bits=44)`:
     Replays an upper-triangular Arnoldi-Fekete basis recurrence (`R_inv_np`, computed
     in float64 to compress Vandermonde/Gegenbauer condition numbers from ~10^{17} to ~1.00)
     in 100% exact `fractions.Fraction` arithmetic, returning both the exact basis
     polynomials `p_0(u)..p_d(u) in Q[u]_{<=d}` and the exact rational inverse change-of-basis
     matrix `M_u2p in Q^{(d+1)x(d+1)}`.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from exactsdp.ir import ExactBlockSDP


def float_to_dyadic(val: float, bits: int = 53) -> Fraction:
    """Convert IEEE-754 float to exact dyadic rational m / 2^e (optionally truncated to `bits` mantissa bits)."""
    fv = float(val)
    if fv == 0.0:
        return Fraction(0, 1)
    if bits >= 53:
        return Fraction(fv)
    _, exp = math.frexp(abs(fv))
    shift = max(0, bits - exp)
    scale = 1 << shift
    return Fraction(int(round(fv * scale)), scale)


def poly1d_add_q(p: list[Fraction], q: list[Fraction], scale: Fraction = Fraction(1, 1)) -> list[Fraction]:
    if scale == 0:
        return list(p)
    n_len = max(len(p), len(q))
    out = [Fraction(0, 1)] * n_len
    for i, c in enumerate(p):
        out[i] += c
    for i, c in enumerate(q):
        out[i] += scale * c
    return out


def poly1d_mul_q(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    if not p or not q:
        return [Fraction(0, 1)]
    out = [Fraction(0, 1)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a != 0:
            for j, b in enumerate(q):
                if b != 0:
                    out[i + j] += a * b
    return out


def compute_variable_and_cut_scales(prob: ExactBlockSDP) -> tuple[np.ndarray, list[float]]:
    """Compute column scales `v_scale` and cut row norms `cut_norms` for numerical IPM stability."""
    v_scale = np.array(
        [vs.solver_scale if vs.solver_scale > 0.0 else 1.0 for vs in prob.vars],
        dtype=np.float64,
    )
    # If caller left all solver_scales == 1.0, equilibrate columns with extreme dynamic range
    if prob.num_vars > 0 and np.all(v_scale == 1.0):
        col_max = np.zeros(prob.num_vars, dtype=np.float64)
        for blk in prob.psd_blocks:
            d_vec = blk.d_scale
            ie = 0
            for col in range(blk.dim):
                for row in range(col + 1):
                    cell = blk.upper_tri[ie]
                    ie += 1
                    if not cell:
                        continue
                    denom = (d_vec[row] * d_vec[col]) if d_vec is not None else 1.0
                    for vid, coeff in cell.items():
                        if vid >= 0:
                            av = abs(float(coeff)) / denom
                            if av > col_max[vid]:
                                col_max[vid] = av
        for cut in prob.linear_cuts:
            for vid, coeff in cut.coeffs.items():
                av = abs(float(coeff))
                if av > col_max[vid]:
                    col_max[vid] = av
        for vid in range(prob.num_vars):
            if col_max[vid] > 1e4 or (0.0 < col_max[vid] < 1e-4):
                # Power-of-two scaling avoids rounding noise
                exp2 = int(round(math.log2(col_max[vid])))
                v_scale[vid] = 2.0 ** (-exp2)

    cut_norms: list[float] = []
    for cut in prob.linear_cuts:
        sq = sum((float(cv) * v_scale[vid]) ** 2 for vid, cv in cut.coeffs.items())
        cut_norms.append(math.sqrt(sq) if sq > 0.0 else 1.0)
    return v_scale, cut_norms


def build_fekete_chebyshev_qr(d: int, s_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Build float64 Chebyshev-Lobatto / Fekete QR preconditioner on [-1, s_max] compressing kappa -> 1.00."""
    m_pts = max(4 * (d + 1), 32)
    k_idx = np.arange(m_pts, dtype=np.float64)
    cheb_nodes = np.cos(np.pi * k_idx / (m_pts - 1))
    # Affine map [-1, 1] -> [-1, s_max]
    u_pts = 0.5 * (s_max + 1.0) * cheb_nodes + 0.5 * (s_max - 1.0)
    alpha = 2.0 / (s_max + 1.0)
    beta = -(s_max - 1.0) / (s_max + 1.0)
    t_pts = alpha * u_pts + beta
    T = np.zeros((m_pts, d + 1), dtype=np.float64)
    T[:, 0] = 1.0
    if d >= 1:
        T[:, 1] = t_pts
    for k in range(1, d):
        T[:, k + 1] = 2.0 * t_pts * T[:, k] - T[:, k - 1]
    Q, R = np.linalg.qr(T / math.sqrt(float(m_pts)), mode="reduced")
    # Force positive diagonal on R
    signs = np.where(np.diag(R) >= 0.0, 1.0, -1.0)
    R = R * signs[:, None]
    R_inv = np.linalg.solve(R, np.eye(d + 1, dtype=np.float64))
    cond_after = float(np.linalg.cond(T @ R_inv / math.sqrt(float(m_pts))))
    return R_inv, np.array([cond_after], dtype=np.float64)


def replay_rational_chebyshev_basis(
    d: int,
    s_rat: Fraction,
    R_inv_np: np.ndarray,
    bits: int = 44,
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Replay upper-triangular preconditioner `R_inv_np` over `fractions.Fraction` on `[-1, s_rat]`.

    Returns `(p_polys, M_u2p)` where:
      - `p_polys[j]` is `[c_0, ..., c_d]` for `p_j(u) = sum_{i=0}^j c_i u^i in Q[u]_{<=d}`,
      - `M_u2p[k][j]` satisfies `u^k == sum_{j=0}^k M_u2p[k][j] * p_j(u)` IDENTICALLY over Q!
    """
    alpha = Fraction(2, 1) / (s_rat + 1)
    beta = -(s_rat - 1) / (s_rat + 1)
    u_sc = [beta, alpha]
    T_polys: list[list[Fraction]] = [[Fraction(1, 1)]]
    if d >= 1:
        T_polys.append(list(u_sc))
    for k in range(1, d):
        two_u_Tk = poly1d_mul_q([Fraction(0, 1), 2 * alpha], T_polys[-1])
        two_b_Tk = [2 * beta * c for c in T_polys[-1]]
        nxt = poly1d_add_q(poly1d_add_q(two_u_Tk, two_b_Tk), T_polys[-2], Fraction(-1, 1))
        T_polys.append(nxt)

    p_polys: list[list[Fraction]] = []
    for j in range(d + 1):
        pj = [Fraction(0, 1)] * (j + 1)
        for i in range(j + 1):
            r_ij = float_to_dyadic(float(R_inv_np[i, j]), bits)
            if i == j and r_ij == 0:
                r_ij = Fraction(1, 1)
            pj = poly1d_add_q(pj, T_polys[i], r_ij)
        pj += [Fraction(0, 1)] * (d + 1 - len(pj))
        p_polys.append(pj)

    # Exact triangular inversion: u^k = (1 / p_k[k]) * (p_k(u) - sum_{i=0}^{k-1} p_k[i] * u^i)
    M_u2p = [[Fraction(0, 1)] * (d + 1) for _ in range(d + 1)]
    for k in range(d + 1):
        diag_c = p_polys[k][k]
        if diag_c == 0:
            raise ValueError(f"Singular rational Chebyshev basis at degree {k}")
        inv_d = Fraction(1, 1) / diag_c
        M_u2p[k][k] = inv_d
        for i in range(k):
            c_ik = p_polys[k][i]
            if c_ik != 0:
                fac = -c_ik * inv_d
                for j in range(i + 1):
                    M_u2p[k][j] += fac * M_u2p[i][j]
    return p_polys, M_u2p
