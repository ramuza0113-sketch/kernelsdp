"""CPU Interior-Point Solvers for ExactBlockSDP (Clarabel Conic IPM)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import clarabel
import numpy as np
import scipy.sparse as sp

from exactsdp.ir import ExactBlockSDP
from exactsdp.preconditioner import compute_variable_and_cut_scales
from exactsdp.throttle import configure_gentle_threads


@dataclass
class ConicSolveResult:
    """Numerical primal-dual solution mapped back to ExactBlockSDP block/cut indexing."""

    status: str
    primal_obj: float
    dual_obj: float
    x_unscaled: np.ndarray
    y_cuts: np.ndarray  # length == len(prob.linear_cuts), >= 0
    mu_eqs: np.ndarray  # length == len(prob.linear_eqs), free
    y_var_nonneg: dict[int, float]  # dual multipliers on x_v >= 0
    y_var_ub: dict[int, float]  # dual multipliers on x_v <= ub_v
    S_blocks_orthonormal: list[np.ndarray]  # dual PSD blocks in solver congruence coordinates
    v_scale: np.ndarray
    cut_norms: list[float]


def solve_clarabel(
    prob: ExactBlockSDP,
    *,
    tol: float = 1e-12,
    max_iter: int = 600,
    verbose: bool = False,
) -> ConicSolveResult:
    """Solve `ExactBlockSDP` in float64 via Clarabel sparse conic interior-point solver."""
    configure_gentle_threads()
    n_vars = prob.num_vars
    v_scale, cut_norms = compute_variable_and_cut_scales(prob)

    rows_r: list[int] = []
    rows_c: list[int] = []
    rows_v: list[float] = []
    rhs_b: list[float] = []
    cones: list = []
    rc = 0

    # 1. Linear equalities: A_eq * (v_scale .* z) == eq_rhs  <=>  (-A_eq_sc) * z + s = -eq_rhs, s in ZeroConeT
    eq_offset = rc
    eq_norms: list[float] = []
    if prob.linear_eqs:
        for eq in prob.linear_eqs:
            sq = sum((float(cv) * v_scale[vid]) ** 2 for vid, cv in eq.coeffs.items())
            enorm = math.sqrt(sq) if sq > 0.0 else 1.0
            eq_norms.append(enorm)
            rhs_b.append(float(eq.rhs) / enorm)
            for vid, cv in eq.coeffs.items():
                rows_r.append(rc)
                rows_c.append(vid)
                rows_v.append((float(cv) * v_scale[vid]) / enorm)
            rc += 1
        cones.append(clarabel.ZeroConeT(len(prob.linear_eqs)))

    # 2. Variable nonnegativity: x_v = v_scale[v] * z_v >= 0  <=>  -z_v + s = 0, s >= 0
    nonneg_vids = [vid for vid, vs in enumerate(prob.vars) if vs.nonnegative]
    nonneg_offset = rc
    if nonneg_vids:
        for vid in nonneg_vids:
            rhs_b.append(0.0)
            rows_r.append(rc)
            rows_c.append(vid)
            rows_v.append(-1.0)
            rc += 1
        cones.append(clarabel.NonnegativeConeT(len(nonneg_vids)))

    # 3. Variable upper bounds: v_scale[v] * z_v <= ub_v  <=>  z_v + s = ub_v / v_scale[v], s >= 0
    ub_vids = [(vid, vs.upper_bound) for vid, vs in enumerate(prob.vars) if vs.upper_bound is not None]
    ub_offset = rc
    if ub_vids:
        for vid, ub in ub_vids:
            assert ub is not None
            rhs_b.append(float(ub) / v_scale[vid])
            rows_r.append(rc)
            rows_c.append(vid)
            rows_v.append(1.0)
            rc += 1
        cones.append(clarabel.NonnegativeConeT(len(ub_vids)))

    # 4. Linear inequality cuts: sum G_{j,v} x_v <= rhs_j  <=>  ((G .* v_scale)/norm) z + s = rhs_j / norm, s >= 0
    cut_offset = rc
    if prob.linear_cuts:
        for j, cut in enumerate(prob.linear_cuts):
            cnorm = cut_norms[j]
            rhs_b.append(float(cut.rhs) / cnorm)
            for vid, cv in cut.coeffs.items():
                rows_r.append(rc)
                rows_c.append(vid)
                rows_v.append((float(cv) * v_scale[vid]) / cnorm)
            rc += 1
        cones.append(clarabel.NonnegativeConeT(len(prob.linear_cuts)))

    # 5. PSD blocks: C_0 + sum x_v C_{v+1} >= 0  <=>  (-sum (C_{v+1} v_scale[v]) z_v) + s = C_0, s in PSDTriangleConeT
    psd_offsets: list[int] = []
    sqrt2 = math.sqrt(2.0)
    for blk in prob.psd_blocks:
        psd_offsets.append(rc)
        d_vec = blk.d_scale
        ie = 0
        for col in range(blk.dim):
            for row in range(col + 1):
                denom = (d_vec[row] * d_vec[col]) if d_vec is not None else 1.0
                fac = (1.0 if row == col else sqrt2) / denom
                cell = blk.upper_tri[ie]
                ie += 1
                rhs_b.append(float(cell.get(-1, 0)) * fac)
                for vid, coeff in cell.items():
                    if vid >= 0 and coeff != 0:
                        rows_r.append(rc)
                        rows_c.append(vid)
                        rows_v.append(-float(coeff) * v_scale[vid] * fac)
                rc += 1
        cones.append(clarabel.PSDTriangleConeT(blk.dim))

    A_csc = sp.csc_matrix((rows_v, (rows_r, rows_c)), shape=(rc, n_vars))
    # Clarabel minimizes q^T z; we want to maximize obj_offset + obj_scale * sum c_v x_v!
    q_obj = np.zeros(n_vars, dtype=np.float64)
    obj_scale_flt = float(prob.obj_scale)
    obj_offset_flt = float(prob.obj_offset)
    for vid, c_val in prob.objective.items():
        q_obj[vid] = -obj_scale_flt * float(c_val) * v_scale[vid]

    settings = clarabel.DefaultSettings()
    settings.verbose = bool(verbose)
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.max_iter = max_iter
    settings.chordal_decomposition_enable = False

    sol = clarabel.DefaultSolver(
        sp.csc_matrix((n_vars, n_vars)),
        q_obj,
        A_csc,
        np.array(rhs_b, dtype=np.float64),
        cones,
        settings,
    ).solve()

    x_z = np.array(sol.x, dtype=np.float64) if sol.x is not None else np.zeros(n_vars, dtype=np.float64)
    z_dual = np.array(sol.z, dtype=np.float64) if sol.z is not None else np.zeros(rc, dtype=np.float64)
    x_unscaled = x_z * v_scale

    # Dual sign check in Clarabel:
    # Clarabel solves min q^T z s.t. A z + s = b, s in K; dual max -b^T w s.t. A^T w + q = 0, w in K*!
    # Therefore:
    #   sum_row w_row * (b_row - (A z)_row) = w^T b + q^T z = w^T b - obj_scale * sum c_v x_v >= 0!
    # Dividing w by `obj_scale_flt` normalizes the objective multiplier to `lam == 1`!
    inv_oscale = 1.0 / obj_scale_flt if obj_scale_flt != 0.0 else 1.0

    mu_eqs = np.zeros(len(prob.linear_eqs), dtype=np.float64)
    for i in range(len(prob.linear_eqs)):
        mu_eqs[i] = float(z_dual[eq_offset + i]) * inv_oscale / eq_norms[i]

    y_var_nonneg: dict[int, float] = {}
    for k_i, vid in enumerate(nonneg_vids):
        y_var_nonneg[vid] = max(0.0, float(z_dual[nonneg_offset + k_i]) * inv_oscale) / v_scale[vid]

    y_var_ub: dict[int, float] = {}
    for k_i, (vid, _) in enumerate(ub_vids):
        y_var_ub[vid] = max(0.0, float(z_dual[ub_offset + k_i]) * inv_oscale) / v_scale[vid]

    y_cuts = np.zeros(len(prob.linear_cuts), dtype=np.float64)
    for j in range(len(prob.linear_cuts)):
        y_cuts[j] = max(0.0, float(z_dual[cut_offset + j]) * inv_oscale) / cut_norms[j]

    S_blocks_on: list[np.ndarray] = []
    for k_idx, blk in enumerate(prob.psd_blocks):
        off = psd_offsets[k_idx]
        dim = blk.dim
        S_on = np.zeros((dim, dim), dtype=np.float64)
        ie = 0
        for col in range(dim):
            for row in range(col + 1):
                val_z = float(z_dual[off + ie]) * inv_oscale
                ie += 1
                if row == col:
                    S_on[row, col] = val_z
                else:
                    S_on[row, col] = S_on[col, row] = val_z / sqrt2
        S_blocks_on.append(S_on)

    p_obj = obj_offset_flt - float(sol.obj_val)
    d_obj = obj_offset_flt - float(sol.obj_val_dual)
    return ConicSolveResult(
        status=str(sol.status),
        primal_obj=p_obj,
        dual_obj=d_obj,
        x_unscaled=x_unscaled,
        y_cuts=y_cuts,
        mu_eqs=mu_eqs,
        y_var_nonneg=y_var_nonneg,
        y_var_ub=y_var_ub,
        S_blocks_orthonormal=S_blocks_on,
        v_scale=v_scale,
        cut_norms=cut_norms,
    )
