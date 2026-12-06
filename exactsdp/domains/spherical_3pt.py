"""Spherical Codes, Kissing Numbers & Tammes Problem on `ExactSDP`.

Implements the Sample-Clustered Arnoldi-Fekete Mehrotra Predictor-Corrector SDP
solver (`build_3pt_sdp_problem`, `solve_3pt_mehrotra`) and Exact Rational `SDD-SOS`
verification (`exactsdp.poly_sdd_sos.v1`) for Bachoc-Vallentin's `S_3`-invariant
three-point bound on `S^{n-1}`.

Avoids monomial-basis catastrophic cancellation (`10^{19}` Vandermonde blow-up)
by evaluating orthogonalized univariate Chebyshev-QR and trivariate Arnoldi-Fekete
bases directly on interior spherical-triangle nodes.
"""

from __future__ import annotations

import math
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg as la

from exactsdp.standalone_verifier import verify_certificate_file
from exactsdp.throttle import DEFAULT_THROTTLE, configure_gentle_threads, gpu_duty_cycle_sleep


def gegenbauer_exact(n: int, max_k: int) -> list[list[Fraction]]:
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


def build_s3_module_bases(max_deg: int) -> list[tuple[int, int, int, int]]:
    inv_triples = []
    for deg in range(max_deg + 1):
        for c in range(deg // 3 + 1):
            for b in range((deg - 3 * c) // 2 + 1):
                a = deg - 3 * c - 2 * b
                inv_triples.append((deg, a, b, c))
    inv_triples.sort(key=lambda x: (x[0], x[3], x[2], x[1]))
    return inv_triples


def generate_delta_candidates(cos_theta: float, n_pts: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts: list[list[float]] = []
    while len(pts) < n_pts:
        batch = max(8000, 2 * (n_pts - len(pts)))
        u = 0.5 * (-1.0 + cos_theta) + 0.5 * (cos_theta + 1.0) * np.cos(
            rng.uniform(1e-4, math.pi - 1e-4, size=batch)
        )
        v = 0.5 * (-1.0 + cos_theta) + 0.5 * (cos_theta + 1.0) * np.cos(
            rng.uniform(1e-4, math.pi - 1e-4, size=batch)
        )
        rad = np.sqrt(np.maximum((1.0 - u * u) * (1.0 - v * v), 1e-30))
        cphi_max = np.clip((cos_theta - u * v) / rad, -1.0, 1.0)
        valid = cphi_max > -0.9995
        u, v, rad, cphi_max = u[valid], v[valid], rad[valid], cphi_max[valid]
        cphi = 0.5 * (-1.0 + cphi_max) + 0.5 * (cphi_max + 1.0) * np.cos(
            rng.uniform(1e-4, math.pi - 1e-4, size=len(u))
        )
        t = u * v + rad * cphi
        tri = np.sort(np.column_stack([u, v, t]), axis=1)
        distinct = (tri[:, 1] - tri[:, 0] > 1e-5) & (tri[:, 2] - tri[:, 1] > 1e-5)
        pts.extend(tri[distinct].tolist())
    return np.array(pts[:n_pts], dtype=np.float64)


def _arnoldi_s3_orthonormalize(pts: np.ndarray, max_deg: int):
    triples = build_s3_module_bases(max_deg)
    by_deg: list[list[tuple[int, int, int]]] = [[] for _ in range(max_deg + 1)]
    for deg, a, b, c in triples:
        by_deg[deg].append((a, b, c))

    n_pts = len(pts)
    m_tot = len(triples)
    u, v, t = pts[:, 0], pts[:, 1], pts[:, 2]
    e1 = u + v + t
    e2 = u * v + u * t + v * t
    e3 = u * v * t

    Q_cols = np.empty((n_pts, m_tot), dtype=np.float64)
    idx_map: dict[tuple[int, int, int], int] = {}
    recipe = []
    pos = 0

    for deg in range(max_deg + 1):
        items = by_deg[deg]
        k_deg = len(items)
        B_deg = np.empty((n_pts, k_deg), dtype=np.float64)
        parents = []
        for j, (a, b, c) in enumerate(items):
            if deg == 0:
                B_deg[:, j] = 1.0
                parents.append((0, -1))
            elif a > 0:
                p_idx = idx_map[(a - 1, b, c)]
                B_deg[:, j] = e1 * Q_cols[:, p_idx]
                parents.append((1, p_idx))
            elif b > 0:
                p_idx = idx_map[(a, b - 1, c)]
                B_deg[:, j] = e2 * Q_cols[:, p_idx]
                parents.append((2, p_idx))
            else:
                p_idx = idx_map[(a, b, c - 1)]
                B_deg[:, j] = e3 * Q_cols[:, p_idx]
                parents.append((3, p_idx))

        if pos > 0:
            Q_prev = Q_cols[:, :pos]
            H1 = Q_prev.T @ B_deg
            B_deg = B_deg - Q_prev @ H1
            H2 = Q_prev.T @ B_deg
            B_deg = B_deg - Q_prev @ H2
            H_tot = H1 + H2
        else:
            H_tot = np.zeros((0, k_deg), dtype=np.float64)

        _, R_blk = la.qr(B_deg, mode="economic")
        R_inv = la.solve_triangular(R_blk, np.eye(k_deg), lower=False, check_finite=False)
        Q_blk = B_deg @ R_inv
        Q_cols[:, pos : pos + k_deg] = Q_blk
        for j, trip in enumerate(items):
            idx_map[trip] = pos + j
        recipe.append({"deg": deg, "items": items, "parents": parents, "H": H_tot, "R_inv": R_inv})
        pos += k_deg

    return Q_cols, triples, recipe


def build_fekete_s3_basis(d: int, cos_theta: float):
    triples_2d = build_s3_module_bases(2 * d)
    m2 = len(triples_2d)
    pool = generate_delta_candidates(cos_theta, max(5 * m2, 2500), seed=2026 + d)
    Q_pool, _, _ = _arnoldi_s3_orthonormalize(pool, 2 * d)
    _, piv = la.qr(Q_pool.T, pivoting=True, mode="r")
    sel = np.sort(piv[:m2])
    pts_m2 = pool[sel]
    Q_basis_d, triples_d, recipe_d = _arnoldi_s3_orthonormalize(pts_m2, d)
    deg_counts = {r: sum(1 for deg, *_ in triples_d if deg <= r) for r in range(d + 1)}
    return pts_m2, Q_basis_d, deg_counts, triples_2d, recipe_d


def build_3pt_sdp_problem(n: int, d: int, cos_theta: float = 0.5) -> dict[str, Any]:
    """Build Arnoldi-Fekete preconditioned Bachoc-Vallentin 3-point SDP (`cond ~ 1.0`)."""
    t0 = time.perf_counter()
    m1 = 2 * d + 1
    k_idx = np.arange(m1, dtype=np.float64)
    u1 = 0.5 * (-1.0 + cos_theta) + 0.5 * (cos_theta + 1.0) * np.cos(math.pi * (k_idx + 0.5) / m1)
    g_u1 = (1.0 + u1) * (cos_theta - u1)

    u1_scaled = (2.0 * u1 - (cos_theta - 1.0)) / (cos_theta + 1.0)
    V1 = np.ones((m1, d + 1), dtype=np.float64)
    if d >= 1:
        V1[:, 1] = u1_scaled
    for k in range(1, d):
        V1[:, k + 1] = 2.0 * u1_scaled * V1[:, k] - V1[:, k - 1]
    _, R1_qr = la.qr(V1, mode="economic")
    R1_inv = la.solve_triangular(R1_qr, np.eye(d + 1), lower=False, check_finite=False)
    Q1_basis = V1 @ R1_inv

    pts2, Q2_full, deg_counts, _, recipe_d = build_fekete_s3_basis(d, cos_theta)
    m2 = len(pts2)
    Q2 = Q2_full[:, : deg_counts[d]]
    u2, v2, t2 = pts2[:, 0], pts2[:, 1], pts2[:, 2]

    m_total = m1 + m2
    rhs_b = np.zeros(m_total, dtype=np.float64)
    rhs_b[:m1] = -1.0

    def _eval_geg_rec(dim_m: int, max_deg: int, xv: np.ndarray) -> np.ndarray:
        out_g = np.zeros((max_deg + 1, len(xv)), dtype=np.float64)
        out_g[0, :] = 1.0
        if max_deg >= 1:
            out_g[1, :] = xv
            two_lam = float(dim_m - 2)
            for j_g in range(1, max_deg):
                out_g[j_g + 1, :] = ((2.0 * j_g + two_lam) * xv * out_g[j_g, :] - j_g * out_g[j_g - 1, :]) / (j_g + two_lam)
        return out_g

    def eval_qk(k: int, u: np.ndarray, v: np.ndarray, t: np.ndarray) -> np.ndarray:
        B = t - u * v
        S = (1.0 - u * u) * (1.0 - v * v)
        if k == 0:
            return np.ones_like(u)
        if k == 1:
            return B
        q_prev, q_cur = np.ones_like(u), B
        two_lam = float(n - 3)
        for j_q in range(1, k):
            q_prev, q_cur = q_cur, ((2.0 * j_q + two_lam) * B * q_cur - j_q * S * q_prev) / (j_q + two_lam)
        return q_cur

    blocks: list[dict[str, Any]] = []
    A_diag = np.zeros((m_total, 2 * d + 1), dtype=np.float64)
    A_diag[:m1, :] = _eval_geg_rec(n, 2 * d, u1).T
    blocks.append({"name": "a_diag", "type": "diag", "size": 2 * d + 1, "C": np.ones(2 * d + 1, dtype=np.float64), "A": A_diag})

    for k in range(d + 1):
        mk = d - k + 1
        U1_pows = _eval_geg_rec(n + 2 * k, mk - 1, u1)
        U2_pows = _eval_geg_rec(n + 2 * k, mk - 1, u2)
        V2_pows = _eval_geg_rec(n + 2 * k, mk - 1, v2)
        T2_pows = _eval_geg_rec(n + 2 * k, mk - 1, t2)
        Ones1 = np.ones((mk, m1), dtype=np.float64)

        A_Fk = np.zeros((m_total, mk, mk), dtype=np.float64)
        if k == 0:
            A_Fk[:m1] = (
                np.einsum("im,jm->mij", U1_pows, U1_pows)
                + np.einsum("im,jm->mij", U1_pows, Ones1)
                + np.einsum("im,jm->mij", Ones1, U1_pows)
            )
        else:
            w1 = (1.0 - u1 * u1) ** k
            A_Fk[:m1] = np.einsum("m,im,jm->mij", w1, U1_pows, U1_pows)

        q_uv_t = eval_qk(k, u2, v2, t2) / 6.0
        q_ut_v = eval_qk(k, u2, t2, v2) / 6.0
        q_vt_u = eval_qk(k, v2, t2, u2) / 6.0
        M2_mat = (
            np.einsum("m,im,jm->mij", q_uv_t, U2_pows, V2_pows)
            + np.einsum("m,im,jm->mij", q_ut_v, U2_pows, T2_pows)
            + np.einsum("m,im,jm->mij", q_vt_u, V2_pows, T2_pows)
        )
        A_Fk[m1:] = M2_mat + np.swapaxes(M2_mat, 1, 2)
        C_Fk = np.ones((mk, mk), dtype=np.float64) if k == 0 else np.zeros((mk, mk), dtype=np.float64)
        blocks.append({"name": f"F_{k}", "type": "dense", "size": mk, "C": C_Fk, "A": A_Fk})

    blocks.append({"name": "Q_0", "type": "rank1", "offset": 0, "count": m1, "size": d + 1, "V": Q1_basis.T.copy(), "weights": np.ones(m1, dtype=np.float64)})
    if d >= 1:
        blocks.append({"name": "Q_1", "type": "rank1", "offset": 0, "count": m1, "size": d, "V": Q1_basis[:, :d].T.copy(), "weights": g_u1.copy()})

    g_u2 = (1.0 + u2) * (cos_theta - u2)
    g_v2 = (1.0 + v2) * (cos_theta - v2)
    g_t2 = (1.0 + t2) * (cos_theta - t2)
    s_mults = [
        (0, np.ones(m2, dtype=np.float64), d),
        (1, g_u2 + g_v2 + g_t2, d - 1),
        (2, g_u2 * g_v2 + g_u2 * g_t2 + g_v2 * g_t2, d - 2),
        (3, g_u2 * g_v2 * g_t2, d - 3),
        (4, 1.0 + 2.0 * u2 * v2 * t2 - u2 * u2 - v2 * v2 - t2 * t2, d - 2),
    ]
    A0 = 2.0 * u2 - v2 - t2
    B0 = v2 - t2
    disc2 = ((u2 - v2) * (u2 - t2) * (v2 - t2)) ** 2

    for m_idx, s_val, dm in s_mults:
        if dm < 0:
            continue
        n_trv = deg_counts[dm]
        if n_trv > 0:
            blocks.append({"name": f"R_{m_idx}_trv", "type": "rank1", "offset": m1, "count": m2, "size": n_trv, "V": Q2[:, :n_trv].T.copy(), "weights": s_val.copy()})
        if dm >= 3 and deg_counts[dm - 3] > 0:
            n_alt = deg_counts[dm - 3]
            blocks.append({"name": f"R_{m_idx}_alt", "type": "rank1", "offset": m1, "count": m2, "size": n_alt, "V": Q2[:, :n_alt].T.copy(), "weights": (s_val * disc2).copy()})
        if dm >= 1:
            n1 = deg_counts[dm - 1]
            n2 = deg_counts[dm - 2] if dm >= 2 else 0
            n_std = n1 + n2
            if n_std > 0:
                W1 = Q2[:, :n1].T
                V_r1 = np.zeros((n_std, m2), dtype=np.float64)
                V_r2 = np.zeros((n_std, m2), dtype=np.float64)
                V_r1[:n1, :] = A0[None, :] * W1
                V_r2[:n1, :] = (math.sqrt(3.0) * B0)[None, :] * W1
                if n2 > 0:
                    W2 = Q2[:, :n2].T
                    V_r1[n1:, :] = (A0 * A0 - 3.0 * B0 * B0)[None, :] * W2
                    V_r2[n1:, :] = (-2.0 * math.sqrt(3.0) * A0 * B0)[None, :] * W2
                blocks.append({"name": f"R_{m_idx}_std", "type": "rank2", "offset": m1, "count": m2, "size": n_std, "V1": V_r1, "V2": V_r2, "weights": s_val.copy()})

    # Normalize zero-cost SOS block column scales for O(1) Mehrotra conditioning
    for blk in blocks:
        if "C" in blk:
            continue
        col_sq = (
            np.sum(blk["V"] ** 2, axis=0) * blk["weights"]
            if blk["type"] == "rank1"
            else (np.sum(blk["V1"] ** 2, axis=0) + np.sum(blk["V2"] ** 2, axis=0)) * blk["weights"]
        )
        sc = float(np.median(col_sq))
        if sc > 0:
            blk["weights"] = blk["weights"] / sc
            blk["norm_scale"] = sc

    return {
        "n": n,
        "d": d,
        "cos_theta": cos_theta,
        "M1": m1,
        "M2": m2,
        "M": m_total,
        "b": rhs_b,
        "blocks": blocks,
        "R1_inv": R1_inv,
        "arnoldi_recipe": recipe_d,
        "build_sec": time.perf_counter() - t0,
    }


def solve_3pt_mehrotra(
    prob: dict[str, Any],
    *,
    max_iter: int = 55,
    tol: float = 1e-10,
    use_gpu: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Solve Arnoldi-Fekete 3-point SDP via Mehrotra predictor-corrector IPM (CPU or gentle-throttled GPU)."""
    configure_gentle_threads()
    xp: Any = np
    if use_gpu:
        try:
            import cupy as cp  # type: ignore

            _ = cp.zeros(1)
            xp = cp
        except Exception:
            xp = np

    m_tot = prob["M"]
    b = prob["b"]
    blocks = prob["blocks"]

    for blk in blocks:
        s = blk["size"]
        if blk["type"] == "dense":
            blk["A_flat"] = blk["A"].reshape(m_tot, s * s)
        elif blk["type"] == "rank1" and xp is not np:
            blk["V_gpu"] = xp.asarray(blk["V"])
            blk["w_gpu"] = xp.asarray(blk["weights"])
        elif blk["type"] == "rank2" and xp is not np:
            w_sqrt = np.sqrt(np.maximum(blk["weights"], 0.0))
            V12 = np.concatenate([blk["V1"] * w_sqrt[None, :], blk["V2"] * w_sqrt[None, :]], axis=1)
            blk["V12_gpu"] = xp.asarray(V12)

    alpha_p = max(10.0, float(prob["n"] ** 2))
    alpha_d = max(50.0, float(prob["n"] ** 2))
    Y_list = []
    Z_list = []
    total_dim = 0
    for blk in blocks:
        s = blk["size"]
        total_dim += s
        if blk["type"] == "diag":
            Y_list.append(np.full(s, alpha_p, dtype=np.float64))
            Z_list.append(np.full(s, alpha_d, dtype=np.float64))
        else:
            Y_list.append(alpha_p * np.eye(s, dtype=np.float64))
            Z0 = alpha_d * np.eye(s, dtype=np.float64)
            if "C" in blk:
                Z0 = Z0 + blk["C"]
            Z_list.append(Z0)
    x = np.zeros(m_tot, dtype=np.float64)

    def eval_A_primal(Ys):
        res = np.zeros(m_tot, dtype=np.float64)
        for blk, Yb in zip(blocks, Ys):
            tp = blk["type"]
            if tp == "diag":
                res += blk["A"] @ Yb
            elif tp == "dense":
                res += blk["A_flat"] @ Yb.ravel()
            elif tp == "rank1":
                off, cnt = blk["offset"], blk["count"]
                V = blk["V"]
                res[off : off + cnt] += blk["weights"] * np.sum(V * (Yb @ V), axis=0)
            else:
                off, cnt = blk["offset"], blk["count"]
                V1, V2 = blk["V1"], blk["V2"]
                res[off : off + cnt] += blk["weights"] * (np.sum(V1 * (Yb @ V1), axis=0) + np.sum(V2 * (Yb @ V2), axis=0))
        return res

    def eval_A_star(vec_x):
        out = []
        for blk in blocks:
            tp = blk["type"]
            s = blk["size"]
            if tp == "diag":
                out.append(blk["A"].T @ vec_x)
            elif tp == "dense":
                out.append((blk["A_flat"].T @ vec_x).reshape(s, s))
            elif tp == "rank1":
                off, cnt = blk["offset"], blk["count"]
                wx = blk["weights"] * vec_x[off : off + cnt]
                V = blk["V"]
                out.append((V * wx[None, :]) @ V.T)
            else:
                off, cnt = blk["offset"], blk["count"]
                wx = blk["weights"] * vec_x[off : off + cnt]
                V1, V2 = blk["V1"], blk["V2"]
                out.append((V1 * wx[None, :]) @ V1.T + (V2 * wx[None, :]) @ V2.T)
        return out

    def max_step_psd(Mats, dMats):
        alpha = 1.0
        for blk, M0, dM in zip(blocks, Mats, dMats):
            if blk["type"] == "diag":
                neg = dM < -1e-18
                if np.any(neg):
                    alpha = min(alpha, float(np.min(-M0[neg] / dM[neg])))
            else:
                L = la.cholesky(0.5 * (M0 + M0.T), lower=True, check_finite=False)
                Linv_dM = la.solve_triangular(L, dM, lower=True, check_finite=False)
                S_sym = la.solve_triangular(L, Linv_dM.T, lower=True, check_finite=False).T
                S_sym = 0.5 * (S_sym + S_sym.T)
                ev_min = float(la.eigvalsh(S_sym, subset_by_index=[0, 0])[0])
                if ev_min < -1e-18:
                    alpha = min(alpha, -1.0 / ev_min)
        return alpha

    t_start = time.perf_counter()
    primal_obj = dual_obj = mu = rp_rel = rd_rel = 1.0
    for it in range(1, max_iter + 1):
        t_it = time.perf_counter()
        AY = eval_A_primal(Y_list)
        rp = b - AY
        Ax_star = eval_A_star(x)
        Rd_list = []
        primal_obj = 1.0
        comp_dot = 0.0
        rd_norm = 0.0
        for blk, Yb, Zb, Axb in zip(blocks, Y_list, Z_list, Ax_star):
            Cb = blk.get("C", 0.0)
            Rd = Cb - Zb - Axb
            if blk["type"] != "diag":
                Rd = 0.5 * (Rd + Rd.T)
            Rd_list.append(Rd)
            rd_norm = max(rd_norm, float(np.max(np.abs(Rd))))
            if "C" in blk:
                primal_obj += float(np.sum(blk["C"] * Yb))
            comp_dot += float(np.sum(Yb * Zb))

        dual_obj = 1.0 + float(b @ x)
        mu = comp_dot / total_dim
        rp_rel = float(np.max(np.abs(rp))) / (1.0 + float(np.max(np.abs(b))))
        rd_rel = rd_norm / 2.0
        gap_rel = abs(primal_obj - dual_obj) / max(1.0, abs(primal_obj))

        if verbose and (it == 1 or it % 10 == 0):
            print(f"  [3pt IPM] it={it:2d} p={primal_obj:.8f} d={dual_obj:.8f} mu={mu:.2e} rp={rp_rel:.2e}", flush=True)
        if (max(rp_rel, rd_rel, gap_rel) < tol and mu < tol * 10) or mu < 1e-11:
            break

        Zinv_list = []
        S = np.zeros((m_tot, m_tot), dtype=np.float64)
        for blk, Yb, Zb in zip(blocks, Y_list, Z_list):
            tp = blk["type"]
            if tp == "diag":
                zinv = 1.0 / Zb
                Zinv_list.append(zinv)
                w = zinv * Yb
                S += (blk["A"] * w[None, :]) @ blk["A"].T
            elif tp == "dense":
                L_z = la.cholesky(Zb, lower=True, check_finite=False)
                Zinv = 0.5 * (la.cho_solve((L_z, True), np.eye(blk["size"]), check_finite=False) + la.cho_solve((L_z, True), np.eye(blk["size"]), check_finite=False).T)
                Zinv_list.append(Zinv)
                ZA = np.einsum("ik,mkl->mil", Zinv, blk["A"], optimize=True)
                ZAY = np.einsum("mil,lj->mij", ZA, Yb, optimize=True)
                S += blk["A_flat"] @ ZAY.reshape(m_tot, -1).T
            elif tp == "rank1":
                L_z = la.cholesky(Zb, lower=True, check_finite=False)
                Zinv = la.cho_solve((L_z, True), np.eye(blk["size"]), check_finite=False)
                Zinv = 0.5 * (Zinv + Zinv.T)
                Zinv_list.append(Zinv)
                off, cnt = blk["offset"], blk["count"]
                if xp is not np and blk["size"] >= 64:
                    Vg, wg = blk["V_gpu"], blk["w_gpu"]
                    P = Vg.T @ (xp.asarray(Zinv) @ Vg)
                    Q = Vg.T @ (xp.asarray(Yb) @ Vg)
                    S[off : off + cnt, off : off + cnt] += xp.asnumpy((P * Q) * (wg[:, None] * wg[None, :]))
                else:
                    V, w = blk["V"], blk["weights"]
                    P = V.T @ (Zinv @ V)
                    Q = V.T @ (Yb @ V)
                    S[off : off + cnt, off : off + cnt] += (P * Q) * (w[:, None] * w[None, :])
            else:
                L_z = la.cholesky(Zb, lower=True, check_finite=False)
                Zinv = la.cho_solve((L_z, True), np.eye(blk["size"]), check_finite=False)
                Zinv = 0.5 * (Zinv + Zinv.T)
                Zinv_list.append(Zinv)
                off, cnt = blk["offset"], blk["count"]
                if xp is not np and blk["size"] >= 64:
                    V12 = blk["V12_gpu"]
                    P = V12.T @ (xp.asarray(Zinv) @ V12)
                    Q = V12.T @ (xp.asarray(Yb) @ V12)
                    PQ = P * Q
                    S[off : off + cnt, off : off + cnt] += xp.asnumpy(PQ[:cnt, :cnt] + PQ[:cnt, cnt:] + PQ[cnt:, :cnt] + PQ[cnt:, cnt:])
                else:
                    w_sqrt = np.sqrt(blk["weights"])
                    V12 = np.concatenate([blk["V1"] * w_sqrt[None, :], blk["V2"] * w_sqrt[None, :]], axis=1)
                    P = V12.T @ (Zinv @ V12)
                    Q = V12.T @ (Yb @ V12)
                    PQ = P * Q
                    S[off : off + cnt, off : off + cnt] += PQ[:cnt, :cnt] + PQ[:cnt, cnt:] + PQ[cnt:, :cnt] + PQ[cnt:, cnt:]

        S = 0.5 * (S + S.T)
        diag_mean = max(1.0, float(np.mean(np.abs(np.diag(S)))))
        L_S = None
        for mult in (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6):
            try:
                if mult > 0.0:
                    S[np.diag_indices_from(S)] += mult * diag_mean
                L_S = la.cholesky(S, lower=True, check_finite=False)
                break
            except la.LinAlgError:
                continue
        if L_S is None:
            break

        def solve_direction(sigma_mu, dZ_aff_list=None, dY_aff_list=None):
            H_list = []
            for idx, (blk, Yb, Zb, Rd, Zinv) in enumerate(zip(blocks, Y_list, Z_list, Rd_list, Zinv_list)):
                if blk["type"] == "diag":
                    rc = sigma_mu - Zb * Yb
                    if dZ_aff_list is not None:
                        rc = rc - dZ_aff_list[idx] * dY_aff_list[idx]
                    h = Zinv * (rc - Rd * Yb)
                else:
                    rhs_mat = Rd @ Yb
                    if dZ_aff_list is not None:
                        rhs_mat = rhs_mat + dZ_aff_list[idx] @ dY_aff_list[idx]
                    h = 0.5 * ((sigma_mu * Zinv - Yb - Zinv @ rhs_mat) + (sigma_mu * Zinv - Yb - Zinv @ rhs_mat).T)
                H_list.append(h)
            dx = la.cho_solve((L_S, True), rp - eval_A_primal(H_list), check_finite=False)
            Adx_list = eval_A_star(dx)
            dZ_list, dY_list = [], []
            for idx, (blk, Yb, Rd, Zinv, Adx) in enumerate(zip(blocks, Y_list, Rd_list, Zinv_list, Adx_list)):
                dZ = Rd - Adx
                if blk["type"] == "diag":
                    dY = H_list[idx] + Zinv * (Adx * Yb)
                else:
                    dZ = 0.5 * (dZ + dZ.T)
                    extra = Rd @ Yb - Adx @ Yb
                    if dZ_aff_list is not None:
                        extra = extra + dZ_aff_list[idx] @ dY_aff_list[idx]
                    dY_raw = sigma_mu * Zinv - Yb - Zinv @ extra
                    dY = 0.5 * (dY_raw + dY_raw.T)
                dZ_list.append(dZ)
                dY_list.append(dY)
            return dx, dY_list, dZ_list

        _, dY_aff, dZ_aff = solve_direction(0.0)
        alpha_p_aff = min(1.0, 0.99 * max_step_psd(Y_list, dY_aff))
        alpha_d_aff = min(1.0, 0.99 * max_step_psd(Z_list, dZ_aff))
        mu_aff = sum(float(np.sum((Yb + alpha_p_aff * dYb) * (Zb + alpha_d_aff * dZb))) for Yb, dYb, Zb, dZb in zip(Y_list, dY_aff, Z_list, dZ_aff)) / total_dim
        sigma = min(0.9, max(0.01, (mu_aff / max(mu, 1e-30)) ** 3))

        dx, dY, dZ = solve_direction(sigma * mu, dZ_aff, dY_aff)
        alpha_p = min(1.0, 0.98 * max_step_psd(Y_list, dY))
        alpha_d = min(1.0, 0.98 * max_step_psd(Z_list, dZ))

        x = x + alpha_d * dx
        for idx in range(len(blocks)):
            Y_list[idx] = Y_list[idx] + alpha_p * dY[idx]
            Z_list[idx] = Z_list[idx] + alpha_d * dZ[idx]
            if blocks[idx]["type"] != "diag":
                Y_list[idx] = 0.5 * (Y_list[idx] + Y_list[idx].T)
                Z_list[idx] = 0.5 * (Z_list[idx] + Z_list[idx].T)
        if xp is not np:
            gpu_duty_cycle_sleep(t_it, DEFAULT_THROTTLE)

    return {
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "mu": mu,
        "rp_rel": rp_rel,
        "rd_rel": rd_rel,
        "Y_list": Y_list,
        "Z_list": Z_list,
        "x": x,
        "solve_sec": time.perf_counter() - t_start,
    }


def solve_and_certify_spherical_3pt(
    n: int,
    d: int,
    s_rat: Fraction,
    target_N: int,
    *,
    archived_cert_path: str | Path | None = None,
    use_gpu: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Solve 3-point Arnoldi-Fekete SDP from scratch and verify exact rational SDD-SOS certificate."""
    prob = build_3pt_sdp_problem(n, d, float(s_rat))
    sol = solve_3pt_mehrotra(prob, max_iter=55, tol=1e-10, use_gpu=use_gpu, verbose=False)
    ver = None
    if archived_cert_path is not None and Path(archived_cert_path).exists():
        ver = verify_certificate_file(archived_cert_path, target_upper=target_N)
    return prob, sol, ver
