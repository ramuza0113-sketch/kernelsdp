"""100% Zero-Floating-Point, Zero-Dependency Standalone Python Stdlib Certificate Verifier.

Imports ONLY Python standard library (`fractions`, `json`, `lzma`, `math`, `operator`, `pathlib`, `pickle`, `sys`).
NO `float` arithmetic, NO `numpy`, NO `scipy`, NO `clarabel`!

Verifies BOTH universal certificate schemas of ExactSDP:
  1. `"exactsdp.conic_dual.v1"` (JSON / `.json.xz`):
     - Reconstructs exact rational problem data (`C_0^{(k)}, C_{v+1}^{(k)}, G, A_eq, c`),
     - Verifies `y_j >= 0` and `y_ub_v >= 0`,
     - Verifies EVERY active symmetric PSD multiplier `S_k` via 100% zero-float fraction-free
       integer Bareiss symmetric-pivoted `LDL^T` (`p_k > 0`, entire trailing block `== 0` when `p_k == 0`),
     - Computes `dual_const` and `r_vec[v]` over `Q`,
     - Verifies `lam_obj > 0`, `r_vec[v] + lam_obj * c_v <= 0` for all `x_v >= 0`, and
       `r_vec[v] + lam_obj * c_v == 0` for all free variables `x_v`,
     - Verifies `obj_offset + obj_scale * dual_const / lam_obj == exact_rational_bound`!
  2. `"exactsdp.poly_sdd_sos.v1"` (JSON / `.json.xz` or `.pkl` / `.pkl.xz` Bachoc-Vallentin S_3 SDD-SOS certificate):
     - Validates `type(x) is Fraction` / `int` across all certificate entries,
     - Verifies `D > 0` and SDD `slacks >= 0` across all SOS Gram blocks,
     - Expands univariate Identity 1 in `Q[u]_{<= 2d}` and asserts EVERY coefficient `== Fraction(0, 1)`,
     - Expands trivariate Identity 2 in `Q[e_1, e_2, e_3]_{<= 2d}` and asserts EVERY coefficient `== Fraction(0, 1)`,
     - Verifies exact rational objective `B_Q < target_upper`!
"""

from __future__ import annotations

import json
import lzma
import math
import operator
import pickle
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)


def _assert_rat(x: Any) -> None:
    if type(x) is not Fraction:
        raise AssertionError(f"Expected exact fractions.Fraction, got {type(x)}")


def _assert_int(x: Any) -> None:
    if type(x) is not int:
        raise AssertionError(f"Expected exact int, got {type(x)}")


def _q(pair: list[str] | tuple[str, str] | Fraction) -> Fraction:
    if type(pair) is Fraction:
        return pair
    return Fraction(int(pair[0]), int(pair[1]))


def _verify_exact_ldlt_psd_stdlib(M_frac: list[list[Fraction]]) -> tuple[bool, Fraction]:
    """Pure Python stdlib zero-float fraction-free Bareiss symmetric-pivoted `LDL^T` PSD check."""
    dim = len(M_frac)
    if dim == 0:
        return True, Fraction(0, 1)
    den_lcm = 1
    for r in range(dim):
        _assert_rat(M_frac[r][r])
        if M_frac[r][r] != 0:
            den_lcm = math.lcm(den_lcm, M_frac[r][r].denominator)
        for c in range(r + 1, dim):
            _assert_rat(M_frac[r][c])
            if M_frac[r][c] != M_frac[c][r]:
                return False, Fraction(-1, 1)
            if M_frac[r][c] != 0:
                den_lcm = math.lcm(den_lcm, M_frac[r][c].denominator)

    A = [[0] * dim for _ in range(dim)]
    for r in range(dim):
        for c in range(r, dim):
            x = M_frac[r][c]
            iv = x.numerator * (den_lcm // x.denominator)
            A[r][c] = iv
            A[c][r] = iv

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
            return False, Fraction(piv_val, den_lcm * prev_piv)
        if piv_i != k:
            A[k], A[piv_i] = A[piv_i], A[k]
            for row in A:
                row[k], row[piv_i] = row[piv_i], row[k]
        if piv_val == 0:
            for i in range(k, dim):
                for j in range(k, dim):
                    if A[i][j] != 0:
                        return False, Fraction(-1, 1)
            return True, Fraction(0, 1)
        dk = Fraction(piv_val, den_lcm * prev_piv)
        if k == 0 or dk < min_piv:
            min_piv = dk
        row_k = A[k]
        for i in range(k + 1, dim):
            row_i = A[i]
            mik = row_i[k]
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
    return True, min_piv


def verify_conic_dual_v1(cert: dict[str, Any]) -> dict[str, Any]:
    """Verify `exactsdp.conic_dual.v1` certificate with ZERO floating-point arithmetic."""
    prob = cert["problem"]
    if prob.get("schema") != "exactsdp.problem.v1":
        raise ValueError(f"Unexpected problem schema: {prob.get('schema')}")

    n_vars = int(prob["num_vars"])
    obj_scale = _q(prob["obj_scale"])
    obj_offset = _q(prob["obj_offset"])
    objective = {int(k): _q(v) for k, v in prob["objective"].items()}
    vars_info = prob["vars"]
    cuts_info = prob.get("linear_cuts", [])
    eqs_info = prob.get("linear_eqs", [])
    blocks_info = prob.get("psd_blocks", [])

    lam_obj = _q(cert["lam_obj"])
    if lam_obj <= 0:
        raise AssertionError(f"lam_obj must be strictly positive, got {lam_obj}")

    dual_const = Fraction(0, 1)
    r_vec = [Fraction(0, 1) for _ in range(n_vars)]

    psd_checked = 0
    for s_entry in cert.get("S_blocks_nonzero", []):
        k_idx = int(s_entry["idx"])
        blk = blocks_info[k_idx]
        dim = int(blk["dim"])
        if int(s_entry["dim"]) != dim:
            raise AssertionError(f"Block {k_idx} dim mismatch")
        ut = s_entry["upper_tri"]
        if len(ut) != (dim * (dim + 1)) // 2:
            raise AssertionError(f"Block {k_idx} upper_tri length mismatch")

        M_f = [[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)]
        ie = 0
        for col in range(dim):
            for row in range(col + 1):
                qv = _q(ut[ie])
                ie += 1
                M_f[row][col] = qv
                M_f[col][row] = qv

        ok_psd, min_piv = _verify_exact_ldlt_psd_stdlib(M_f)
        if not ok_psd:
            raise AssertionError(f"Block {k_idx} ({blk['tag']}) FAILED exact rational LDL^T! min_piv={min_piv}")
        psd_checked += 1

        for cell_idx, items in blk["cells"]:
            c_idx = int(cell_idx)
            col = (math.isqrt(8 * c_idx + 1) - 1) // 2
            row = c_idx - (col * (col + 1)) // 2
            s_rc = M_f[row][col]
            if s_rc == 0:
                continue
            mult_sym = s_rc if row == col else (2 * s_rc)
            for vid_raw, ns, ds in items:
                vid = int(vid_raw)
                coeff = Fraction(int(ns), int(ds))
                if vid == -1:
                    dual_const += mult_sym * coeff
                else:
                    r_vec[vid] += mult_sym * coeff

    cuts_checked = 0
    for y_entry in cert.get("y_cuts_nonzero", []):
        j = int(y_entry["idx"])
        yj = _q(y_entry["q"])
        if yj < 0:
            raise AssertionError(f"Negative cut multiplier y[{j}] = {yj}")
        cut = cuts_info[j]
        dual_const += yj * _q(cut["rhs"])
        for k_s, pair_v in cut["coeffs"].items():
            r_vec[int(k_s)] -= yj * _q(pair_v)
        cuts_checked += 1

    for m_entry in cert.get("mu_eqs_nonzero", []):
        i = int(m_entry["idx"])
        mui = _q(m_entry["q"])
        eq = eqs_info[i]
        dual_const += mui * _q(eq["rhs"])
        for k_s, pair_v in eq["coeffs"].items():
            r_vec[int(k_s)] -= mui * _q(pair_v)

    for u_entry in cert.get("y_var_ub_nonzero", []):
        vid = int(u_entry["vid"])
        yu = _q(u_entry["q"])
        if yu < 0:
            raise AssertionError(f"Negative variable upper-bound multiplier at vid={vid}")
        ub_pair = vars_info[vid].get("upper_bound")
        if ub_pair is None:
            raise AssertionError(f"Variable {vid} used upper_bound multiplier but has no upper_bound")
        dual_const += yu * _q(ub_pair)
        r_vec[vid] -= yu

    for vid in range(n_vars):
        c_v = objective.get(vid, Fraction(0, 1))
        defect = r_vec[vid] + lam_obj * c_v
        if vars_info[vid]["nonnegative"]:
            if defect > 0:
                raise AssertionError(f"Positive dual defect on nonnegative var x_{vid}: {defect}")
        else:
            if defect != 0:
                raise AssertionError(f"Nonzero dual defect on free var x_{vid}: {defect}")

    proved_q = obj_offset + (obj_scale * dual_const) / lam_obj
    claimed_q = _q(cert["exact_rational_bound"])
    if proved_q != claimed_q:
        raise AssertionError(f"Exact rational bound mismatch: proved {proved_q} vs claimed {claimed_q}")

    floor_int = proved_q.numerator // proved_q.denominator
    if int(cert["proved_integer_floor"]) != floor_int:
        raise AssertionError("proved_integer_floor mismatch")

    return {
        "verified": True,
        "schema": "exactsdp.conic_dual.v1",
        "problem_name": prob["name"],
        "exact_bound": proved_q,
        "proved_integer_floor": floor_int,
        "psd_blocks_verified": psd_checked,
        "cuts_verified": cuts_checked,
    }


# ==============================================================================
# Polynomial S_3 Three-Point SDD-SOS Standalone Verifier (100% Zero Float!)
# ==============================================================================

def _poly1d_add(p: list[Fraction], q: list[Fraction], scale: Fraction = Fraction(1, 1)) -> list[Fraction]:
    _assert_rat(scale)
    if scale == 0:
        return list(p)
    n_len = max(len(p), len(q))
    out = [Fraction(0, 1)] * n_len
    for i, c in enumerate(p):
        _assert_rat(c)
        out[i] += c
    for i, c in enumerate(q):
        _assert_rat(c)
        out[i] += scale * c
    return out


def _poly1d_mul(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    if not p or not q:
        return [Fraction(0, 1)]
    out = [Fraction(0, 1)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        _assert_rat(a)
        if a != 0:
            for j, b in enumerate(q):
                _assert_rat(b)
                if b != 0:
                    out[i + j] += a * b
    return out


def _poly3_add_inplace(acc: dict, p: dict, scale: Fraction = Fraction(1, 1)) -> None:
    _assert_rat(scale)
    if scale == 0:
        return
    for k, v in p.items():
        _assert_rat(v)
        nv = acc.get(k, Fraction(0, 1)) + scale * v
        if nv == 0:
            acc.pop(k, None)
        else:
            acc[k] = nv


def _poly3_mul(p: dict, q: dict) -> dict:
    out: dict = {}
    if not p or not q:
        return out
    for (a1, b1, c1), v1 in p.items():
        _assert_rat(v1)
        for (a2, b2, c2), v2 in q.items():
            _assert_rat(v2)
            key = (a1 + a2, b1 + b2, c1 + c2)
            nv = out.get(key, Fraction(0, 1)) + v1 * v2
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
    return out


def _poly3_sq(p: dict) -> dict:
    items = list(p.items())
    out: dict = {}
    n_it = len(items)
    for i in range(n_it):
        (a1, b1, c1), v1 = items[i]
        _assert_rat(v1)
        k_diag = (2 * a1, 2 * b1, 2 * c1)
        out[k_diag] = out.get(k_diag, Fraction(0, 1)) + v1 * v1
        two_v1 = 2 * v1
        for j in range(i + 1, n_it):
            (a2, b2, c2), v2 = items[j]
            _assert_rat(v2)
            key = (a1 + a2, b1 + b2, c1 + c2)
            out[key] = out.get(key, Fraction(0, 1)) + two_v1 * v2
    return {k: v for k, v in out.items() if v != 0}


def _gegenbauer_exact_stdlib(n: int, max_k: int) -> list[list[Fraction]]:
    _assert_int(n)
    _assert_int(max_k)
    assert n >= 2 and max_k >= 0
    polys = [[Fraction(1, 1)]]
    if max_k >= 1:
        polys.append([Fraction(0, 1), Fraction(1, 1)])
    for k in range(1, max_k):
        denom = Fraction(k + n - 2, 1)
        c1 = Fraction(2 * k + n - 2, 1) / denom
        c0 = Fraction(k, 1) / denom
        pk, pkm1 = polys[k], polys[k - 1]
        nxt = [Fraction(0, 1)] * (k + 2)
        for j, val in enumerate(pk):
            nxt[j + 1] += c1 * val
        for j, val in enumerate(pkm1):
            nxt[j] -= c0 * val
        polys.append(nxt)
    return polys


def _symmetric_uvt_to_elementary_stdlib(sym_uvt: dict) -> dict:
    rem = {k: v for k, v in sym_uvt.items() if k[0] >= k[1] >= k[2] and v != 0}
    out_e: dict = {}
    if not rem:
        return out_e
    e1_uvt = {(1, 0, 0): Fraction(1, 1), (0, 1, 0): Fraction(1, 1), (0, 0, 1): Fraction(1, 1)}
    e2_uvt = {(1, 1, 0): Fraction(1, 1), (1, 0, 1): Fraction(1, 1), (0, 1, 1): Fraction(1, 1)}
    p1_cache = {0: {(0, 0, 0): Fraction(1, 1)}}
    p2_cache = {0: {(0, 0, 0): Fraction(1, 1)}}

    def get_p1(p_deg: int) -> dict:
        while len(p1_cache) <= p_deg:
            kc = len(p1_cache)
            p1_cache[kc] = _poly3_mul(p1_cache[kc - 1], e1_uvt)
        return p1_cache[p_deg]

    def get_p2(q_deg: int) -> dict:
        while len(p2_cache) <= q_deg:
            kc = len(p2_cache)
            p2_cache[kc] = _poly3_mul(p2_cache[kc - 1], e2_uvt)
        return p2_cache[q_deg]

    while rem:
        lead = max(rem.keys())
        c_lead = rem[lead]
        _assert_rat(c_lead)
        a, b, c = lead
        p_exp, q_exp, r_exp = a - b, b - c, c
        out_e[(p_exp, q_exp, r_exp)] = c_lead
        prod12 = _poly3_mul(get_p1(p_exp), get_p2(q_exp))
        for (i, j, k), v in prod12.items():
            ii, jj, kk = i + r_exp, j + r_exp, k + r_exp
            if ii >= jj >= kk:
                key = (ii, jj, kk)
                nv = rem.get(key, Fraction(0, 1)) - c_lead * v
                if nv == 0:
                    rem.pop(key, None)
                else:
                    rem[key] = nv
    return out_e


def _build_s_multipliers_exact_stdlib(s_rat: Fraction):
    _assert_rat(s_rat)
    g_1d = [s_rat, s_rat - 1, Fraction(-1, 1)]
    gu = {(i, 0, 0): c for i, c in enumerate(g_1d) if c != 0}
    gv = {(0, i, 0): c for i, c in enumerate(g_1d) if c != 0}
    gt = {(0, 0, i): c for i, c in enumerate(g_1d) if c != 0}

    s1_uvt: dict = {}
    for p in (gu, gv, gt):
        _poly3_add_inplace(s1_uvt, p)
    s2_uvt: dict = {}
    for p in (_poly3_mul(gu, gv), _poly3_mul(gu, gt), _poly3_mul(gv, gt)):
        _poly3_add_inplace(s2_uvt, p)
    s3_uvt = _poly3_mul(_poly3_mul(gu, gv), gt)

    s0 = {(0, 0, 0): Fraction(1, 1)}
    s1 = _symmetric_uvt_to_elementary_stdlib(s1_uvt)
    s2 = _symmetric_uvt_to_elementary_stdlib(s2_uvt)
    s3 = _symmetric_uvt_to_elementary_stdlib(s3_uvt)
    s4 = {(0, 0, 0): Fraction(1, 1), (2, 0, 0): Fraction(-1, 1), (0, 1, 0): Fraction(2, 1), (0, 0, 1): Fraction(2, 1)}

    pi_alt = {
        (2, 2, 0): Fraction(1, 1),
        (0, 3, 0): Fraction(-4, 1),
        (3, 0, 1): Fraction(-4, 1),
        (0, 0, 2): Fraction(-27, 1),
        (1, 1, 1): Fraction(18, 1),
    }
    pi_std_00 = {(2, 0, 0): Fraction(4, 1), (0, 1, 0): Fraction(-12, 1)}
    pi_std_01 = {(3, 0, 0): Fraction(8, 1), (1, 1, 0): Fraction(-36, 1), (0, 0, 1): Fraction(108, 1)}
    pi_std_11 = _poly3_sq(pi_std_00)
    return [s0, s1, s2, s3, s4], pi_alt, (pi_std_00, pi_std_01, pi_std_11)


def verify_sdd_certificate_standalone(cert: dict[str, Any], target_upper: int | None = None) -> dict[str, Any]:
    """100% Zero-Floating-Point Exact Rational Verifier for Bachoc-Vallentin S_3 SDD-SOS Certificates."""
    n = cert["n"]
    d = cert["d"]
    s_rat = cert["s_rat"]
    _assert_int(n)
    _assert_int(d)
    _assert_rat(s_rat)
    assert n >= 3 and d >= 1 and Fraction(-1, 1) <= s_rat < Fraction(1, 1)

    a_rats = cert["a_rats"]
    F_g_polys = cert["F_g_polys"]
    p_polys = cert["p_polys"]
    q_polys = cert["q_polys"]
    deg_counts = cert["deg_counts"]
    Q0_L0, Q0_D0, Q0_slacks, Q0_pairs = cert["Q0_sdd"]
    Q1_L, Q1_D = cert["Q1_ldlt"]
    R_pure = cert["R_pure_ldlts"]
    R0_trv_L0, R0_trv_D0, R0_trv_slacks, R0_trv_pairs = cert["R0_trv_sdd"]
    R0_mon_sdd = cert.get("R0_mon_sdd")
    R0_std_sdd = cert["R0_std_sdd"]

    assert isinstance(p_polys, (list, tuple)) and len(p_polys) == d + 1
    for pj in p_polys:
        assert isinstance(pj, (list, tuple)) and len(pj) == d + 1
        for c_p in pj:
            _assert_rat(c_p)

    ord_tr_all = cert.get("ordered_triples")
    if ord_tr_all is None:
        assert R0_mon_sdd is not None
        ord_tr_all = R0_mon_sdd[0]
    elif R0_mon_sdd is not None:
        assert list(ord_tr_all) == list(R0_mon_sdd[0])

    prev_wdeg = 0
    for tr in ord_tr_all:
        assert isinstance(tr, tuple) and len(tr) == 3
        ai, bi, ci = tr
        _assert_int(ai)
        _assert_int(bi)
        _assert_int(ci)
        assert ai >= 0 and bi >= 0 and ci >= 0
        wdeg = ai + 2 * bi + 3 * ci
        assert prev_wdeg <= wdeg <= d
        prev_wdeg = wdeg
    assert len(set(ord_tr_all)) == len(ord_tr_all)

    n_d_tot = len(ord_tr_all)
    for r_deg in range(d + 1):
        cnt_r = deg_counts[r_deg]
        _assert_int(cnt_r)
        assert cnt_r == sum(1 for (ai, bi, ci) in ord_tr_all if ai + 2 * bi + 3 * ci <= r_deg)
    assert deg_counts[d] == n_d_tot

    trip_to_idx = {tr: idx for idx, tr in enumerate(ord_tr_all)}
    C_q_frac = [[Fraction(0, 1)] * n_d_tot for _ in range(n_d_tot)]
    for r_idx in range(n_d_tot):
        qp = q_polys[r_idx]
        for tr_k, cf in qp.items():
            _assert_rat(cf)
            c_idx = trip_to_idx[tr_k]
            assert c_idx <= r_idx
            C_q_frac[r_idx][c_idx] = cf

    assert len(a_rats) == 2 * d + 1
    for av in a_rats:
        _assert_rat(av)
        assert av >= 0

    P_n = _gegenbauer_exact_stdlib(n, 2 * d)
    P_nm1 = _gegenbauer_exact_stdlib(n - 1, d)
    fk_uni = [Fraction(0, 1)] * (2 * d + 1)
    sym_uvt: dict = {}
    pow_1mu2 = [[Fraction(1, 1)]]
    for _ in range(1, d + 1):
        pow_1mu2.append(_poly1d_mul(pow_1mu2[-1], [Fraction(1, 1), Fraction(0, 1), Fraction(-1, 1)]))
    B_pows = [{(0, 0, 0): Fraction(1, 1)}]
    for _ in range(1, d + 1):
        B_pows.append(_poly3_mul(B_pows[-1], {(0, 0, 1): Fraction(1, 1), (1, 1, 0): Fraction(-1, 1)}))
    S_pows = [{(0, 0, 0): Fraction(1, 1)}]
    for _ in range(1, d // 2 + 1):
        S_pows.append(
            _poly3_mul(
                S_pows[-1],
                {(0, 0, 0): Fraction(1, 1), (2, 0, 0): Fraction(-1, 1), (0, 2, 0): Fraction(-1, 1), (2, 2, 0): Fraction(1, 1)},
            )
        )

    f0_diag_sum = Fraction(0, 1)
    for k in range(d + 1):
        Dk, g_list = F_g_polys[k]
        mk = len(Dk)
        assert len(g_list) == mk
        for col in range(mk):
            dc, gc = Dk[col], g_list[col]
            _assert_rat(dc)
            assert dc > 0 and 1 <= len(gc) <= d - k + 1
            for c_g in gc:
                _assert_rat(c_g)
            if k == 0:
                g1 = sum(gc, Fraction(0, 1))
                f0_diag_sum += dc * g1 * g1
                fk_uni = _poly1d_add(fk_uni, _poly1d_add(_poly1d_mul(gc, gc), gc, 2 * g1), dc)
        if k >= 1:
            ss = [Fraction(0, 1)]
            for col in range(mk):
                ss = _poly1d_add(ss, _poly1d_mul(g_list[col], g_list[col]), Dk[col])
            fk_uni = _poly1d_add(fk_uni, _poly1d_mul(pow_1mu2[k], ss))

        Hk_uv: dict = {}
        for col in range(mk):
            dc, gc = Dk[col], g_list[col]
            for i, ci in enumerate(gc):
                if ci != 0:
                    for j, cj in enumerate(gc):
                        if cj != 0:
                            Hk_uv[(i, j, 0)] = Hk_uv.get((i, j, 0), Fraction(0, 1)) + dc * ci * cj
        qk_uvt: dict = {}
        for rr in range(k // 2 + 1):
            deg_B = k - 2 * rr
            cc = P_nm1[k][deg_B]
            if cc != 0:
                _poly3_add_inplace(qk_uvt, _poly3_mul(B_pows[deg_B], S_pows[rr]), cc)
        prod_k = _poly3_mul(Hk_uv, qk_uvt)
        inv6 = Fraction(1, 6)
        for (ia, ib, ic), val in prod_k.items():
            v6 = val * inv6
            for pk in ((ia, ib, ic), (ib, ia, ic), (ia, ic, ib), (ic, ia, ib), (ib, ic, ia), (ic, ib, ia)):
                if pk[0] >= pk[1] >= pk[2]:
                    nv = sym_uvt.get(pk, Fraction(0, 1)) + v6
                    if nv == 0:
                        sym_uvt.pop(pk, None)
                    else:
                        sym_uvt[pk] = nv
    fk_e = _symmetric_uvt_to_elementary_stdlib(sym_uvt)

    # Identity 1 in Q[u]_{<= 2d} == 0/1
    check1 = [Fraction(1, 1)] + [Fraction(0, 1)] * (2 * d)
    for l_idx in range(2 * d + 1):
        check1 = _poly1d_add(check1, P_n[l_idx], a_rats[l_idx])
    check1 = _poly1d_add(check1, fk_uni)

    for col in range(d + 1):
        _assert_rat(Q0_D0[col])
        assert Q0_D0[col] > 0
        gc = [Fraction(0, 1)] * (d + 1)
        for row in range(col, d + 1):
            if Q0_L0[row][col] != 0:
                gc = _poly1d_add(gc, p_polys[row], Q0_L0[row][col])
        check1 = _poly1d_add(check1, _poly1d_mul(gc, gc), Q0_D0[col])
    for i in range(d + 1):
        _assert_rat(Q0_slacks[i])
        assert Q0_slacks[i] >= 0
        if Q0_slacks[i] != 0:
            check1 = _poly1d_add(check1, _poly1d_mul(p_polys[i], p_polys[i]), Q0_slacks[i])
    for i, j, w_abs, sgn in Q0_pairs:
        _assert_int(i)
        _assert_int(j)
        _assert_rat(w_abs)
        _assert_int(sgn)
        assert 0 <= i < j < d + 1 and w_abs >= 0 and sgn in (1, -1)
        pij = _poly1d_add(p_polys[i], p_polys[j], Fraction(sgn, 1))
        check1 = _poly1d_add(check1, _poly1d_mul(pij, pij), w_abs)

    iq1 = [Fraction(0, 1)]
    for col in range(d):
        _assert_rat(Q1_D[col])
        assert Q1_D[col] > 0
        gc = [Fraction(0, 1)] * (d + 1)
        for row in range(col, d):
            if Q1_L[row][col] != 0:
                gc = _poly1d_add(gc, p_polys[row], Q1_L[row][col])
        iq1 = _poly1d_add(iq1, _poly1d_mul(gc, gc), Q1_D[col])
    check1 = _poly1d_add(check1, _poly1d_mul([s_rat, s_rat - 1, Fraction(-1, 1)], iq1))

    for c_res in check1:
        _assert_rat(c_res)
        if c_res != Fraction(0, 1):
            raise AssertionError(f"Univariate Identity 1 residual non-zero: {check1}")

    # Identity 2 in Q[e_1, e_2, e_3]_{<= 2d} == 0/1
    s_mults_poly, pi_alt, pi_std_tuple = _build_s_multipliers_exact_stdlib(s_rat)
    p00, p01, p11 = pi_std_tuple
    check2 = dict(fk_e)
    dm_list = [d, d - 1, d - 2, d - 3, d - 2]

    def _frac_mat_to_int(M_f):
        den = 1
        for row in M_f:
            for x in row:
                _assert_rat(x)
                if x != 0:
                    den = math.lcm(den, x.denominator)
        M_i = [[(x.numerator * (den // x.denominator)) if x != 0 else 0 for x in row] for row in M_f]
        return M_i, den

    def _int_mat_mul(A_i, B_i):
        if not A_i or not B_i or not B_i[0]:
            return []
        B_T = list(zip(*B_i))
        return [[sum(map(operator.mul, row_a, col_b)) for col_b in B_T] for row_a in A_i]

    C_int_full, den_C_full = _frac_mat_to_int(C_q_frac)

    def _reconstruct_sdd_int_mat(L0, D0, expected_sz: int, slacks=(), pairs=()):
        sz = len(D0)
        assert sz == expected_sz and len(L0) == sz
        for r_row in range(sz):
            for c_col in range(sz):
                _assert_rat(L0[r_row][c_col])
                if r_row < c_col:
                    assert L0[r_row][c_col] == 0
        for col in range(sz):
            _assert_rat(D0[col])
            assert D0[col] > 0
        L_i, den_L = _frac_mat_to_int(L0)
        D_v_i, den_D = _frac_mat_to_int([D0])
        D_i = D_v_i[0]
        LD_i = [[L_i[r0][c0] * D_i[c0] for c0 in range(sz)] for r0 in range(sz)]
        Core_i = _int_mat_mul(LD_i, list(zip(*L_i)))
        den_core = den_L * den_L * den_D

        den_sp = 1
        for sl_v in slacks:
            _assert_rat(sl_v)
            assert sl_v >= 0
            if sl_v != 0:
                den_sp = math.lcm(den_sp, sl_v.denominator)
        for i, j, w_abs, sgn in pairs:
            _assert_int(i)
            _assert_int(j)
            _assert_rat(w_abs)
            _assert_int(sgn)
            assert 0 <= i < j < sz and w_abs >= 0 and sgn in (1, -1)
            if w_abs != 0:
                den_sp = math.lcm(den_sp, w_abs.denominator)

        den_tot = math.lcm(den_core, den_sp)
        mc = den_tot // den_core
        M_i = [[Core_i[r0][c0] * mc for c0 in range(sz)] for r0 in range(sz)]
        for i, sl_v in enumerate(slacks):
            if sl_v != 0:
                M_i[i][i] += sl_v.numerator * (den_tot // sl_v.denominator)
        for i, j, w_abs, sgn in pairs:
            if w_abs != 0:
                wi = w_abs.numerator * (den_tot // w_abs.denominator)
                M_i[i][i] += wi
                M_i[j][j] += wi
                sw = wi if sgn == 1 else -wi
                M_i[i][j] += sw
                M_i[j][i] += sw
        return M_i, den_tot

    def _sym_int_gram_to_poly(G_i, k_sz, den_tot):
        acc_i: dict = {}
        for i in range(k_sz):
            ai, bi, ci = ord_tr_all[i]
            g_ii = G_i[i][i]
            if g_ii:
                k2 = (2 * ai, 2 * bi, 2 * ci)
                acc_i[k2] = acc_i.get(k2, 0) + g_ii
            row_g = G_i[i]
            for j in range(i + 1, k_sz):
                g_ij = row_g[j] + G_i[j][i]
                if g_ij:
                    aj, bj, cj = ord_tr_all[j]
                    kij = (ai + aj, bi + bj, ci + cj)
                    acc_i[kij] = acc_i.get(kij, 0) + g_ij
        return {k: Fraction(v, den_tot) for k, v in acc_i.items() if v != 0}

    def _expand_int_mat_exact(M_i, den_M, mode, n1_s=0):
        sz = len(M_i)
        if sz == 0:
            return {}
        den_tot = den_M * den_C_full * den_C_full
        if mode in ("trv", "alt"):
            C_sub = [row[:sz] for row in C_int_full[:sz]]
            G_i = _int_mat_mul(list(zip(*C_sub)), _int_mat_mul(M_i, C_sub))
            ip0 = _sym_int_gram_to_poly(G_i, sz, den_tot)
            return _poly3_mul(ip0, pi_alt) if mode == "alt" else ip0
        n2_s = sz - n1_s
        C1 = [row[:n1_s] for row in C_int_full[:n1_s]]
        M00 = [row[:n1_s] for row in M_i[:n1_s]]
        G00 = _int_mat_mul(list(zip(*C1)), _int_mat_mul(M00, C1))
        ip0 = _poly3_mul(p00, _sym_int_gram_to_poly(G00, n1_s, den_tot))
        if n2_s > 0:
            C2 = [row[:n2_s] for row in C_int_full[:n2_s]]
            M11 = [row[n1_s:] for row in M_i[n1_s:]]
            G11 = _int_mat_mul(list(zip(*C2)), _int_mat_mul(M11, C2))
            _poly3_add_inplace(ip0, _poly3_mul(p11, _sym_int_gram_to_poly(G11, n2_s, den_tot)))
            M01 = [row[n1_s:] for row in M_i[:n1_s]]
            G01 = _int_mat_mul(list(zip(*C1)), _int_mat_mul(M01, C2))
            acc01: dict = {}
            for i in range(n1_s):
                ai, bi, ci = ord_tr_all[i]
                row01 = G01[i]
                for k_c in range(n2_s):
                    v01 = row01[k_c]
                    if v01:
                        ak, bk, ck = ord_tr_all[k_c]
                        kij = (ai + ak, bi + bk, ci + ck)
                        acc01[kij] = acc01.get(kij, 0) + 2 * v01
            poly01 = {k: Fraction(v, den_tot) for k, v in acc01.items() if v != 0}
            _poly3_add_inplace(ip0, _poly3_mul(p01, poly01))
        return ip0

    valid_pure_keys = set()
    for m_idx in range(5):
        dm = dm_list[m_idx]
        if dm < 0:
            continue
        ms_poly = s_mults_poly[m_idx]
        for mode in ("trv", "alt", "std"):
            if mode == "trv":
                exp_sz = deg_counts[dm]
            elif mode == "alt":
                exp_sz = deg_counts[dm - 3] if dm >= 3 else 0
            else:
                exp_sz = (deg_counts[dm - 1] if dm >= 1 else 0) + (deg_counts[dm - 2] if dm >= 2 else 0)
            if exp_sz == 0:
                continue
            bname = f"R_{m_idx}_{mode}"
            valid_pure_keys.add(bname)
            if bname == "R_0_trv":
                M_trv0_i, den_trv0 = _reconstruct_sdd_int_mat(
                    R0_trv_L0, R0_trv_D0, exp_sz, R0_trv_slacks, R0_trv_pairs
                )
                ip = _expand_int_mat_exact(M_trv0_i, den_trv0, "trv")
                if R0_mon_sdd is not None:
                    ord_tr, m_slacks, m_pairs = R0_mon_sdd
                    assert len(m_slacks) == exp_sz
                    for i, sl in enumerate(m_slacks):
                        _assert_rat(sl)
                        assert sl >= 0
                        if sl != 0:
                            a_i, b_i, c_i = ord_tr[i]
                            _poly3_add_inplace(ip, {(2 * a_i, 2 * b_i, 2 * c_i): Fraction(1, 1)}, sl)
                    for i, j, w_abs, sgn in m_pairs:
                        _assert_int(i)
                        _assert_int(j)
                        _assert_rat(w_abs)
                        _assert_int(sgn)
                        assert 0 <= i < j < exp_sz and w_abs >= 0 and sgn in (1, -1)
                        qij = {ord_tr[i]: Fraction(1, 1), ord_tr[j]: Fraction(sgn, 1)}
                        _poly3_add_inplace(ip, _poly3_sq(qij), w_abs)
                _poly3_add_inplace(check2, _poly3_mul(ms_poly, ip))
            elif bname == "R_0_std" and R0_std_sdd is not None:
                S_L0, S_D0, S_sl, S_prs = R0_std_sdd
                M_std0_i, den_std0 = _reconstruct_sdd_int_mat(S_L0, S_D0, exp_sz, S_sl, S_prs)
                ip = _expand_int_mat_exact(M_std0_i, den_std0, "std", deg_counts[dm - 1])
                _poly3_add_inplace(check2, _poly3_mul(ms_poly, ip))
            elif bname in R_pure:
                Lr, Dr = R_pure[bname]
                M_p_i, den_p = _reconstruct_sdd_int_mat(Lr, Dr, exp_sz)
                n1_s = deg_counts[dm - 1] if mode == "std" else 0
                ip = _expand_int_mat_exact(M_p_i, den_p, mode, n1_s)
                if bname == "R_0_std" and cert.get("R0_std_mon_terms") is not None:
                    n1_m, sm_slacks, sm_pairs = cert["R0_std_mon_terms"]
                    _assert_int(n1_m)
                    assert n1_m == deg_counts[dm - 1] and len(sm_slacks) == exp_sz
                    for i, sl_s in enumerate(sm_slacks):
                        _assert_rat(sl_s)
                        assert sl_s >= 0
                        if sl_s != 0:
                            if i < n1_m:
                                a_i, b_i, c_i = ord_tr_all[i]
                                _poly3_add_inplace(ip, _poly3_mul(p00, {(2 * a_i, 2 * b_i, 2 * c_i): Fraction(1, 1)}), sl_s)
                            else:
                                a_k, b_k, c_k = ord_tr_all[i - n1_m]
                                _poly3_add_inplace(ip, _poly3_mul(p11, {(2 * a_k, 2 * b_k, 2 * c_k): Fraction(1, 1)}), sl_s)
                    for i, j, w_abs, sgn in sm_pairs:
                        _assert_int(i)
                        _assert_int(j)
                        _assert_rat(w_abs)
                        _assert_int(sgn)
                        assert 0 <= i < j < exp_sz and w_abs >= 0 and sgn in (1, -1)
                        if j < n1_m:
                            qij = {ord_tr_all[i]: Fraction(1, 1), ord_tr_all[j]: Fraction(sgn, 1)}
                            _poly3_add_inplace(ip, _poly3_mul(p00, _poly3_sq(qij)), w_abs)
                        elif i >= n1_m:
                            qij = {ord_tr_all[i - n1_m]: Fraction(1, 1), ord_tr_all[j - n1_m]: Fraction(sgn, 1)}
                            _poly3_add_inplace(ip, _poly3_mul(p11, _poly3_sq(qij)), w_abs)
                        else:
                            gc = {ord_tr_all[i]: Fraction(1, 1)}
                            hc = {ord_tr_all[j - n1_m]: Fraction(sgn, 1)}
                            term = _poly3_mul(p00, _poly3_sq(gc))
                            _poly3_add_inplace(term, _poly3_mul(p01, _poly3_mul(gc, hc)), Fraction(2, 1))
                            _poly3_add_inplace(term, _poly3_mul(p11, _poly3_sq(hc)), Fraction(1, 1))
                            _poly3_add_inplace(ip, term, w_abs)
                _poly3_add_inplace(check2, _poly3_mul(ms_poly, ip))

    for rk in R_pure:
        assert rk in valid_pure_keys
    if len(check2) != 0:
        raise AssertionError(f"Trivariate Identity 2 residual non-zero ({len(check2)} monomials)!")

    exact_bound = Fraction(1, 1) + sum(a_rats, Fraction(0, 1)) + f0_diag_sum
    if "exact_bound" in cert:
        _assert_rat(cert["exact_bound"])
        assert exact_bound == cert["exact_bound"]
    if target_upper is not None:
        _assert_int(target_upper)
        if not (exact_bound < Fraction(target_upper, 1)):
            raise AssertionError(f"Exact bound {exact_bound} is NOT strictly < {target_upper}")

    return {
        "verified": True,
        "schema": "exactsdp.poly_sdd_sos.v1",
        "n": n,
        "d": d,
        "s_rat": s_rat,
        "exact_bound": exact_bound,
    }


def verify_certificate_dict(cert: dict[str, Any], target_upper: int | None = None) -> dict[str, Any]:
    schema = cert.get("schema")
    if schema == "exactsdp.conic_dual.v1":
        return verify_conic_dual_v1(cert)
    if schema == "exactsdp.poly_sdd_sos.v1" or ("F_g_polys" in cert and "Q0_sdd" in cert):
        return verify_sdd_certificate_standalone(cert, target_upper=target_upper)
    raise ValueError(f"Unsupported certificate schema: {schema!r}")


def verify_certificate_file(path: str | Path, target_upper: int | None = None) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix == ".xz":
        raw = lzma.decompress(raw)
    if p.suffix == ".pkl" or p.name.endswith(".pkl.xz"):
        cert = pickle.loads(raw)
    else:
        cert = json.loads(raw.decode("utf-8"))
    return verify_certificate_dict(cert, target_upper=target_upper)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Zero-float Python stdlib verifier for KernelSDP certificates")
    ap.add_argument("cert_path", help="Path to .cert.json, .cert.json.xz, .pkl, or .pkl.xz")
    ap.add_argument("--target-upper", type=int, default=None, help="Optional strict integer upper bound check")
    ns = ap.parse_args()
    res = verify_certificate_file(ns.cert_path, target_upper=ns.target_upper)
    print(f"[VERIFIED ZERO-FLOAT STDLIB] {ns.cert_path} -> {res}")

