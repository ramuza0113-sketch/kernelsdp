"""Zero-Float Exact Rational Certifier (`LDL^T`, `SDD-SOS`, DAG Dominance Cascade & Rational Nullspace Projection).

Implements Stage 3 of ExactSDP:
  1. `exact_rational_ldlt_pivoted(M_frac)`:
     100% zero-float symmetric-pivoted `LDL^T` over `fractions.Fraction` verifying `M_frac >= 0`
     (including exact rank-deficient PSD blocks when remaining block is identically `0/1`) and returning
     the explicit permutation `perm`, unit lower-triangular `L`, and diagonal `D >= 0`.
  2. `decompose_sdd_sos(M_frac, sig_bits=40)`:
     Decomposes strictly SPD rational matrix `M_frac == L_0 @ diag(D_0) @ L_0^T + M_rem` where `(L_0, D_0)`
     is dyadic (`Z[1/2]`) and `M_rem` is strictly diagonally dominant (`SDD`) over Q (`slack_i >= 0`),
     ideal for ultra-fast Cholesky-free Lean 4 kernel proofs!
  3. `certify_conic_dual_ldlt(prob, sol, ...)`:
     Converts a floating-point / 106-bit / 212-bit interior-point dual solution into a 100% exact rational
     dual certificate (`schema = "exactsdp.conic_dual.v1"`):
       - Shifts active dual PSD blocks slightly into the strict PD cone and maps back via inverse congruence
         `D_k^{-1} S_k D_k^{-1}`, rounding entries to compact dyadic rationals in `Q`.
       - Eliminates positive dual residuals `r_v + c_v > 0` in topological order via:
           (a) **DAG 2-variable dominance cuts** (`L_v x_v - U_v x_{lo} <= 0`, zero Gaussian elimination!),
           (b) **Exact rational Gauss-Jordan equality projection** (when `prob.linear_eqs` or free variables exist),
           (c) **Variable upper-bound absorption** (`x_v <= ub_v` -> adds `(r_v + c_v) * ub_v` to `dual_const`).
       - Optionally emits compressed `.json.xz` certificate ready for `standalone_verifier.py` and `lean4_emit.py`!
"""

from __future__ import annotations

import json
import lzma
import math
import operator
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg as la

from exactsdp.cpu_solver import ConicSolveResult
from exactsdp.ir import ExactBlockSDP
from exactsdp.preconditioner import float_to_dyadic


def exact_rational_ldlt_pivoted(
    M_frac: list[list[Fraction]],
) -> tuple[bool, Fraction, list[int], list[list[Fraction]], list[Fraction]]:
    """Exact symmetric-pivoted `P M P^T = L D L^T` over `fractions.Fraction` (ZERO float!).

    Returns `(is_psd, min_positive_or_zero_pivot, perm, L, D)`.
    """
    dim = len(M_frac)
    if dim == 0:
        return True, Fraction(0, 1), [], [], []

    A = [[M_frac[r][c] for c in range(dim)] for r in range(dim)]
    for r in range(dim):
        for c in range(r + 1, dim):
            if A[r][c] != A[c][r]:
                return False, Fraction(-1, 1), [], [], []

    perm = list(range(dim))
    den_lcm = 1
    for r in range(dim):
        for c in range(r, dim):
            x = M_frac[r][c]
            if x != 0:
                den_lcm = math.lcm(den_lcm, x.denominator)

    A = [[0] * dim for _ in range(dim)]
    for r in range(dim):
        for c in range(r, dim):
            x = M_frac[r][c]
            if M_frac[c][r] != x:
                raise ValueError("Matrix passed to exact_rational_ldlt_pivoted is not symmetric")
            iv = x.numerator * (den_lcm // x.denominator)
            A[r][c] = iv
            A[c][r] = iv

    L = [[Fraction(1 if r == c else 0, 1) for c in range(dim)] for r in range(dim)]
    D = [Fraction(0, 1) for _ in range(dim)]
    prev_piv = 1
    min_piv = Fraction(A[0][0], den_lcm)

    for k in range(dim):
        piv_i = k
        piv_val = A[k][k]
        for i in range(k + 1, dim):
            if A[i][i] > piv_val:
                piv_val = A[i][i]
                piv_i = i
        if piv_val < 0:
            return False, Fraction(piv_val, den_lcm * prev_piv), perm, L, D
        if piv_i != k:
            perm[k], perm[piv_i] = perm[piv_i], perm[k]
            A[k], A[piv_i] = A[piv_i], A[k]
            for row in A:
                row[k], row[piv_i] = row[piv_i], row[k]
            for c_prev in range(k):
                L[k][c_prev], L[piv_i][c_prev] = L[piv_i][c_prev], L[k][c_prev]
        if piv_val == 0:
            for i in range(k, dim):
                for j in range(k, dim):
                    if A[i][j] != 0:
                        return False, Fraction(-1, 1), perm, L, D
            return True, Fraction(0, 1), perm, L, D

        dk = Fraction(piv_val, den_lcm * prev_piv)
        D[k] = dk
        if k == 0 or dk < min_piv:
            min_piv = dk

        row_k = A[k]
        for i in range(k + 1, dim):
            row_i = A[i]
            mik = row_i[k]
            if mik != 0:
                L[i][k] = Fraction(mik, piv_val)
            if prev_piv == 1:
                for j in range(i, dim):
                    val = piv_val * row_i[j] - mik * row_k[j]
                    row_i[j] = val
                    A[j][i] = val
            else:
                for j in range(i, dim):
                    num = piv_val * row_i[j] - mik * row_k[j]
                    val, rem = divmod(num, prev_piv)
                    if rem != 0:
                        raise AssertionError("Bareiss exact division invariant violated")
                    row_i[j] = val
                    A[j][i] = val
        prev_piv = piv_val
    return True, min_piv, perm, L, D


def factor_frac_mat_fp_ldlt(
    M_frac: list[list[Fraction]],
    out_bits: int = 96,
    eta_sub: Fraction = Fraction(0, 1),
) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Pure-`int` high-precision fixed-point dyadic `LDL^T` of `M_frac - eta_sub * I`."""
    s = len(M_frac)
    max_exp = 0
    for row in M_frac:
        for x in row:
            if x != 0:
                max_exp = max(max_exp, x.numerator.bit_length() - x.denominator.bit_length())
    fb_bits = max(out_bits + 96, max_exp + out_bits + 64)
    sh_round = fb_bits - out_bits
    half_r = 1 << (sh_round - 1) if sh_round >= 1 else 0
    den_out = 1 << out_bits
    eta_int = (eta_sub.numerator << fb_bits) // eta_sub.denominator if eta_sub != 0 else 0

    W = [
        [
            ((M_frac[i][j].numerator << fb_bits) // M_frac[i][j].denominator) - (eta_int if i == j else 0)
            for j in range(s)
        ]
        for i in range(s)
    ]
    for i in range(s):
        for j in range(i + 1, s):
            avg = (W[i][j] + W[j][i]) >> 1
            W[i][j] = avg
            W[j][i] = avg

    L_rat = [[Fraction(1 if i == j else 0, 1) for j in range(s)] for i in range(s)]
    D_rat = [Fraction(0, 1)] * s
    for j in range(s):
        dj = W[j][j]
        if dj <= 0:
            raise ValueError(f"Fixed-point LDL^T non-positive pivot at col {j}: {dj}")
        dj_q = (dj + half_r) >> sh_round if sh_round > 0 else dj
        if dj_q <= 0:
            raise ValueError(f"Rounded dyadic pivot non-positive at col {j}")
        D_rat[j] = Fraction(dj_q, den_out)
        for i in range(j + 1, s):
            wij = W[i][j]
            lij = (wij << fb_bits) // dj
            lij_q = (lij + half_r) >> sh_round if sh_round > 0 else lij
            if lij_q != 0:
                L_rat[i][j] = Fraction(lij_q, den_out)
            row_wi = W[i]
            for k_c in range(j + 1, i + 1):
                row_wi[k_c] -= (lij * W[k_c][j]) >> fb_bits

    L_i = [[int(x * den_out) for x in row] for row in L_rat]
    D_i = [int(x * den_out) for x in D_rat]
    LD_i = [[L_i[r][c] * D_i[c] for c in range(s)] for r in range(s)]
    den_core = den_out * den_out * den_out
    M_out = [[Fraction(sum(map(operator.mul, LD_i[i], L_i[j])), den_core) for j in range(s)] for i in range(s)]
    return M_out, L_rat, D_rat


def decompose_sdd_sos(M_rat: list[list[Fraction]], sig_bits: int = 40) -> dict[str, Any]:
    """Decompose strictly SPD rational matrix `M_rat == L0 @ diag(D0) @ L0^T + M_rem` with `M_rem` SDD over Q."""
    s = len(M_rat)
    M_fl = np.array([[float(x) for x in row] for row in M_rat], dtype=np.float64)
    M_fl = 0.5 * (M_fl + M_fl.T)
    eigs = la.eigvalsh(M_fl)
    lam_min = float(eigs[0])
    if lam_min <= 0.0:
        raise ValueError(f"Matrix not strictly SPD for SDD-SOS: lam_min={lam_min}")
    eta_sh = max(4, int(math.ceil(-math.log2(0.35 * lam_min))))
    eta_rat = Fraction(1, 1 << eta_sh)
    need_bits = max(sig_bits, eta_sh + int(math.ceil(math.log2(max(1.0, float(eigs[-1]) * s * 128.0)))) + 8)
    M_core, L0, D0 = factor_frac_mat_fp_ldlt(M_rat, out_bits=need_bits, eta_sub=eta_rat)

    M_rem = [[M_rat[i][j] - M_core[i][j] for j in range(s)] for i in range(s)]
    slacks: list[Fraction] = []
    off_terms: list[tuple[int, int, int, Fraction]] = []
    for i in range(s):
        off_abs = Fraction(0, 1)
        for j in range(s):
            if i != j and M_rem[i][j] != 0:
                av = abs(M_rem[i][j])
                off_abs += av
                if i < j:
                    sgn = 1 if M_rem[i][j] > 0 else -1
                    off_terms.append((i, j, sgn, av))
        slk = M_rem[i][i] - off_abs
        if slk < 0:
            raise ValueError(f"SDD-SOS diagonal slack negative at row {i}: {float(slk):.3e}")
        slacks.append(slk)
    return {
        "dim": s,
        "L0": L0,
        "D0": D0,
        "slacks": slacks,
        "off_terms": off_terms,
    }


def _solve_rational_least_norm_eq(
    eq_rows: list[dict[int, Fraction]],
    rhs_vec: list[Fraction],
    n_vars: int,
) -> list[Fraction] | None:
    """Exact Gauss-Jordan solver over `fractions.Fraction` for `E^T delta_mu == rhs_vec`."""
    n_eq = len(eq_rows)
    if n_eq == 0:
        return [] if all(v == 0 for v in rhs_vec) else None
    # Build matrix M of shape (n_vars, n_eq) where M[vid, i] = eq_rows[i].get(vid, 0)
    aug = [
        [eq_rows[i].get(vid, Fraction(0, 1)) for i in range(n_eq)] + [rhs_vec[vid]]
        for vid in range(n_vars)
    ]
    piv_cols: list[tuple[int, int]] = []
    r_cur = 0
    for col in range(n_eq):
        piv_r = None
        for r in range(r_cur, n_vars):
            if aug[r][col] != 0:
                piv_r = r
                break
        if piv_r is None:
            continue
        aug[r_cur], aug[piv_r] = aug[piv_r], aug[r_cur]
        inv_p = Fraction(1, 1) / aug[r_cur][col]
        aug[r_cur] = [x * inv_p for x in aug[r_cur]]
        for r in range(n_vars):
            if r != r_cur and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][k] - fac * aug[r_cur][k] for k in range(n_eq + 1)]
        piv_cols.append((r_cur, col))
        r_cur += 1
        if r_cur == n_vars:
            break

    for r in range(r_cur, n_vars):
        if aug[r][n_eq] != 0:
            return None
    sol = [Fraction(0, 1)] * n_eq
    for r_idx, c_idx in piv_cols:
        sol[c_idx] = aug[r_idx][n_eq]
    return sol


def certify_conic_dual_ldlt(
    prob: ExactBlockSDP,
    sol: ConicSolveResult,
    *,
    dyadic_bits: int = 53,
    pd_rel_shift: float = 1e-12,
    include_ldlt_factors: bool = False,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract, round, and zero-float `LDL^T`-certify an exact rational upper bound for `prob`.

    Handles BOTH:
      - Graded combinatorial hierarchies (`c = e_0` with DAG 2-variable dominance cuts `L_v x_v - U_v x_lo <= 0`,
        as in binary codes `A(18, 6) <= 672` and constant-weight codes `A(n, d, w)`), AND
      - General multi-variable SDPs (`c^T x` with linear equalities, free variables, or variable box bounds `[0, ub_v]`,
        as in Lovasz theta and general SDPA-sparse `.dat-s` problems)!
    """
    n_vars = prob.num_vars
    single_var_mode = len(prob.objective) == 1 and (0 in prob.objective) and prob.objective[0] == 1 and not prob.linear_eqs

    # 1. Round cut and equality multipliers to exact dyadic rationals
    y_cuts_q = [float_to_dyadic(max(0.0, float(val)), dyadic_bits) for val in sol.y_cuts]
    mu_eqs_q = [float_to_dyadic(float(val), dyadic_bits) for val in sol.mu_eqs]

    # 2. Interior-shift, inverse-congruence-scale, round, and exact-rational LDL^T check every PSD block
    S_blocks_q: list[list[list[Fraction]]] = []
    ldlt_factors_data: list[dict[str, Any] | None] = []
    n_active_blocks = 0

    for k_idx, blk in enumerate(prob.psd_blocks):
        dim = blk.dim
        S_on = sol.S_blocks_orthonormal[k_idx]
        eig_vals, eig_vecs = np.linalg.eigh(0.5 * (S_on + S_on.T))
        max_ev = float(np.max(np.abs(eig_vals))) if dim > 0 else 0.0
        if max_ev < 1e-12:
            S_blocks_q.append([[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)])
            ldlt_factors_data.append(None)
            continue

        n_active_blocks += 1
        eig_clamped = np.maximum(eig_vals, 0.0) + pd_rel_shift * max(1.0, max_ev)
        S_on_pd = (eig_vecs * eig_clamped) @ eig_vecs.T
        if blk.d_scale is not None:
            d_arr = np.asarray(blk.d_scale, dtype=np.float64)
            S_exact_flt = S_on_pd / (d_arr[:, None] * d_arr[None, :])
        else:
            S_exact_flt = S_on_pd

        M_f = [[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)]
        for col in range(dim):
            for row in range(col + 1):
                qv = float_to_dyadic(float(S_exact_flt[row, col]), dyadic_bits)
                M_f[row][col] = qv
                M_f[col][row] = qv

        ok_psd, min_piv, perm, L_f, D_f = exact_rational_ldlt_pivoted(M_f)
        if not ok_psd:
            raise RuntimeError(f"PSD block #{k_idx} ({blk.tag}) failed exact rational LDL^T! min_piv={min_piv}")
        S_blocks_q.append(M_f)
        if include_ldlt_factors:
            ldlt_factors_data.append(
                {
                    "perm": perm,
                    "D": [[str(d.numerator), str(d.denominator)] for d in D_f],
                    "L_lower": [
                        [r, c, str(L_f[r][c].numerator), str(L_f[r][c].denominator)]
                        for r in range(dim)
                        for c in range(r)
                        if L_f[r][c] != 0
                    ],
                }
            )
        else:
            ldlt_factors_data.append(None)

    # 3. Accumulate exact zero-float dual identity:
    #    0 <= dual_const + sum_{v=0}^{n_vars-1} r_vec[v] * x_v
    dual_const = Fraction(0, 1)
    r_vec = [Fraction(0, 1) for _ in range(n_vars)]

    for k_idx, blk in enumerate(prob.psd_blocks):
        M_f = S_blocks_q[k_idx]
        ie = 0
        for col in range(blk.dim):
            for row in range(col + 1):
                s_rc = M_f[row][col]
                cell = blk.upper_tri[ie]
                ie += 1
                if s_rc == 0 or not cell:
                    continue
                mult_sym = s_rc if row == col else (2 * s_rc)
                c0 = cell.get(-1, Fraction(0, 1))
                if c0 != 0:
                    dual_const += mult_sym * c0
                for vid, coeff in cell.items():
                    if vid >= 0:
                        r_vec[vid] += mult_sym * coeff

    for j, cut in enumerate(prob.linear_cuts):
        yj = y_cuts_q[j]
        if yj != 0:
            dual_const += yj * cut.rhs
            for vid, gv in cut.coeffs.items():
                r_vec[vid] -= yj * gv

    for i, eq in enumerate(prob.linear_eqs):
        mui = mu_eqs_q[i]
        if mui != 0:
            dual_const += mui * eq.rhs
            for vid, av in eq.coeffs.items():
                r_vec[vid] -= mui * av

    y_ub_q: dict[int, Fraction] = {
        vid: float_to_dyadic(max(0.0, float(val)), dyadic_bits)
        for vid, val in sol.y_var_ub.items()
        if val > 0.0 and prob.vars[vid].upper_bound is not None
    }
    for vid, yuv in y_ub_q.items():
        if yuv > 0:
            ub_val = prob.vars[vid].upper_bound
            assert ub_val is not None
            dual_const += yuv * ub_val
            r_vec[vid] -= yuv

    # Pre-index tightest 2-variable dominance cuts (`lhs * x_hi - ub * x_lo <= 0`, `hi > lo`)
    # and tightest 1-variable upper-bound cuts (`lhs * x_v <= rhs`, `lhs > 0, rhs >= 0`)!
    dom_cut_for_vid: dict[int, tuple[int, Fraction, Fraction, int]] = {}
    single_cut_for_vid: dict[int, tuple[int, Fraction, Fraction]] = {}
    for j, cut in enumerate(prob.linear_cuts):
        if cut.rhs == 0 and len(cut.coeffs) == 2:
            items = list(cut.coeffs.items())
            if items[0][1] > 0 and items[1][1] < 0:
                hi_v, lhs_v = items[0]
                lo_v, neg_ub = items[1]
            elif items[1][1] > 0 and items[0][1] < 0:
                hi_v, lhs_v = items[1]
                lo_v, neg_ub = items[0]
            else:
                continue
            ub_v = -neg_ub
            if hi_v > lo_v:
                prev = dom_cut_for_vid.get(hi_v)
                if prev is None or ub_v * prev[1] < prev[2] * lhs_v:
                    dom_cut_for_vid[hi_v] = (j, lhs_v, ub_v, lo_v)
        elif cut.rhs >= 0 and len(cut.coeffs) == 1:
            vid_c, lhs_v = next(iter(cut.coeffs.items()))
            if lhs_v > 0:
                prev1 = single_cut_for_vid.get(vid_c)
                if prev1 is None or cut.rhs * prev1[1] < prev1[2] * lhs_v:
                    single_cut_for_vid[vid_c] = (j, lhs_v, cut.rhs)

    if single_var_mode:
        # Graded DAG dominance cascade (`vid = n_vars-1 .. 1 -> 0`):
        for vid in range(n_vars - 1, 0, -1):
            if r_vec[vid] > 0:
                if vid in dom_cut_for_vid:
                    j_cut, lhs_v, ub_v, lo_v = dom_cut_for_vid[vid]
                    delta_y = r_vec[vid] / lhs_v
                    y_cuts_q[j_cut] += delta_y
                    r_vec[vid] = Fraction(0, 1)
                    r_vec[lo_v] += delta_y * ub_v
                elif vid in single_cut_for_vid:
                    j_cut, lhs_v, rhs_v = single_cut_for_vid[vid]
                    delta_y = r_vec[vid] / lhs_v
                    y_cuts_q[j_cut] += delta_y
                    dual_const += delta_y * rhs_v
                    r_vec[vid] = Fraction(0, 1)
                elif prob.vars[vid].upper_bound is not None:
                    ub_val = prob.vars[vid].upper_bound
                    assert ub_val is not None
                    y_ub_q[vid] = y_ub_q.get(vid, Fraction(0, 1)) + r_vec[vid]
                    dual_const += r_vec[vid] * ub_val
                    r_vec[vid] = Fraction(0, 1)
            elif r_vec[vid] < 0 and not prob.vars[vid].nonnegative:
                raise RuntimeError(f"Free variable x_{vid} has negative residual {r_vec[vid]} without equality repair!")

        for vid in range(1, n_vars):
            if r_vec[vid] > 0:
                raise RuntimeError(f"Unabsorbed positive residual r[{vid}] = {float(r_vec[vid]):.3e}!")
        lam_obj = -r_vec[0]
        if lam_obj <= 0:
            raise RuntimeError(f"Effective objective multiplier lam_obj = {float(lam_obj)} <= 0!")
    else:
        # General multi-variable objective `sum c_v x_v` (`lam_obj = 1`):
        # Need `r_vec[v] + c_v <= 0` for `x_v >= 0` and `r_vec[v] + c_v == 0` for free `x_v`.
        lam_obj = Fraction(1, 1)

        # First repair via linear equalities if present
        if prob.linear_eqs:
            defects_eq = [r_vec[v] + prob.objective.get(v, Fraction(0, 1)) for v in range(n_vars)]
            eq_dicts = [eq.coeffs for eq in prob.linear_eqs]
            delta_mu = _solve_rational_least_norm_eq(eq_dicts, defects_eq, n_vars)
            if delta_mu is not None:
                for i, dmu in enumerate(delta_mu):
                    if dmu != 0:
                        mu_eqs_q[i] += dmu
                        dual_const += dmu * prob.linear_eqs[i].rhs
                        for vid, av in prob.linear_eqs[i].coeffs.items():
                            r_vec[vid] -= dmu * av

        # Graded DAG dominance + 1-variable cut + box upper-bound cascade (`vid = n_vars-1 .. 0`):
        for vid in range(n_vars - 1, -1, -1):
            df = r_vec[vid] + prob.objective.get(vid, Fraction(0, 1))
            if df > 0:
                if vid in dom_cut_for_vid:
                    j_cut, lhs_v, ub_v, lo_v = dom_cut_for_vid[vid]
                    delta_y = df / lhs_v
                    y_cuts_q[j_cut] += delta_y
                    r_vec[vid] -= df
                    r_vec[lo_v] += delta_y * ub_v
                elif vid in single_cut_for_vid:
                    j_cut, lhs_v, rhs_v = single_cut_for_vid[vid]
                    delta_y = df / lhs_v
                    y_cuts_q[j_cut] += delta_y
                    dual_const += delta_y * rhs_v
                    r_vec[vid] -= df
                elif prob.vars[vid].upper_bound is not None:
                    ub_val = prob.vars[vid].upper_bound
                    assert ub_val is not None
                    y_ub_q[vid] = y_ub_q.get(vid, Fraction(0, 1)) + df
                    dual_const += df * ub_val
                    r_vec[vid] -= df

        defects = [r_vec[v] + prob.objective.get(v, Fraction(0, 1)) for v in range(n_vars)]

        for vid in range(n_vars):
            df = defects[vid]
            if df > 0:
                raise RuntimeError(
                    f"Variable x_{vid} ({prob.vars[vid].name}) has positive dual defect {float(df):.3e} "
                    "and no finite upper_bound or equality repair!"
                )
            if df < 0 and not prob.vars[vid].nonnegative:
                raise RuntimeError(
                    f"Free variable x_{vid} ({prob.vars[vid].name}) has nonzero dual defect {float(df):.3e}!"
                )

    exact_bound = prob.obj_offset + (prob.obj_scale * dual_const) / lam_obj
    proved_floor_int = int(exact_bound.numerator // exact_bound.denominator)

    cert_dict: dict[str, Any] = {
        "schema": "exactsdp.conic_dual.v1",
        "problem": prob.to_problem_json(),
        "exact_rational_bound": [str(exact_bound.numerator), str(exact_bound.denominator)],
        "exact_rational_bound_decimal": f"{float(exact_bound):.12f}",
        "proved_integer_floor": proved_floor_int,
        "lam_obj": [str(lam_obj.numerator), str(lam_obj.denominator)],
        "num_psd_blocks_total": len(prob.psd_blocks),
        "num_psd_blocks_active": n_active_blocks,
        "num_linear_cuts_total": len(prob.linear_cuts),
        "num_linear_cuts_active": sum(1 for y in y_cuts_q if y > 0),
        "y_cuts_nonzero": [
            {"idx": j, "tag": prob.linear_cuts[j].tag, "q": [str(y.numerator), str(y.denominator)]}
            for j, y in enumerate(y_cuts_q)
            if y > 0
        ],
        "mu_eqs_nonzero": [
            {"idx": i, "tag": prob.linear_eqs[i].tag, "q": [str(m.numerator), str(m.denominator)]}
            for i, m in enumerate(mu_eqs_q)
            if m != 0
        ],
        "y_var_ub_nonzero": [
            {"vid": vid, "q": [str(y.numerator), str(y.denominator)]}
            for vid, y in sorted(y_ub_q.items())
            if y > 0
        ],
        "S_blocks_nonzero": [
            {
                "idx": k_idx,
                "tag": prob.psd_blocks[k_idx].tag,
                "dim": prob.psd_blocks[k_idx].dim,
                "upper_tri": [
                    [str(S_blocks_q[k_idx][r][c].numerator), str(S_blocks_q[k_idx][r][c].denominator)]
                    for c in range(prob.psd_blocks[k_idx].dim)
                    for r in range(c + 1)
                ],
                "ldlt_hint": ldlt_factors_data[k_idx],
            }
            for k_idx in range(len(prob.psd_blocks))
            if any(
                S_blocks_q[k_idx][r][c] != 0
                for c in range(prob.psd_blocks[k_idx].dim)
                for r in range(c + 1)
            )
        ],
    }

    if save_path is not None:
        out_p = Path(save_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = json.dumps(cert_dict, separators=(",", ":")).encode("utf-8")
        if out_p.suffix == ".xz":
            out_p.write_bytes(lzma.compress(raw_bytes, preset=6))
        else:
            out_p.write_bytes(raw_bytes)

    return cert_dict
