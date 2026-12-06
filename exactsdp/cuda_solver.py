"""GPU-Accelerated & Multi-Precision Schur-Complement Nesterov-Todd IPM (`exactsdp/cuda_solver.py`).

Implements Stage 2 of the ExactSDP pipeline:
  - Phase A: Vectorized block-eliminated Nesterov-Todd Mehrotra Predictor-Corrector IPM,
    assembling the dense `n_vars x n_vars` SPD Schur complement `H` via 2D BLAS / CuPy GEMM
    and factoring `H` on CUDA (`cupy.linalg.cholesky` with automatic SciPy BLAS fallback).
  - Phase B: Optional 106-bit Double-Double (`cuda_dd106`) Schur Cholesky polishing when
    approaching ill-conditioned optimality (`gap < dd106_switch_gap`).
  - Built-in gentle hardware duty-cycle governor (`GpuDutyThrottle`) so desktop / gaming
    workloads retain smooth frame rates with total GPU load well below ceiling.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from exactsdp.cpu_solver import ConicSolveResult, solve_clarabel
from exactsdp.cuda_dd106 import dd_solve_spd_system, has_cuda_dd106
from exactsdp.ir import ExactBlockSDP
from exactsdp.preconditioner import compute_variable_and_cut_scales
from exactsdp.throttle import HardwareThrottle, configure_gentle_threads, gpu_duty_cycle_sleep

try:
    import cupy as cp

    _HAS_CUPY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None  # type: ignore[assignment]
    _HAS_CUPY = False


def _nt_scaling_factors(X: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Nesterov-Todd factors `(W, G, sv)` for SPD `X, Z` (`d x d`):

    `W = R @ R.T` satisfies `W @ Z @ W = X`, and `G = R^{-T}` satisfies `W^{-1} = G @ G.T`!
    Also `R.T @ Z @ R = diag(sv)` and `G.T @ X @ G = diag(sv)`!
    """
    d = X.shape[0]
    if d == 1:
        x0 = max(float(X[0, 0]), 1e-30)
        z0 = max(float(Z[0, 0]), 1e-30)
        w0 = math.sqrt(x0 / z0)
        g0 = 1.0 / math.sqrt(w0)
        sv0 = math.sqrt(x0 * z0)
        return (
            np.array([[w0]], dtype=np.float64),
            np.array([[g0]], dtype=np.float64),
            np.array([sv0], dtype=np.float64),
        )
    # Symmetrize & gentle floor if needed
    Xs = 0.5 * (X + X.T)
    Zs = 0.5 * (Z + Z.T)
    try:
        Lx = la.cholesky(Xs, lower=True, check_finite=False)
    except la.LinAlgError:
        ev, U = la.eigh(Xs)
        Lx = U @ np.diag(np.sqrt(np.maximum(ev, 1e-28)))
    try:
        Lz = la.cholesky(Zs, lower=True, check_finite=False)
    except la.LinAlgError:
        ev, U = la.eigh(Zs)
        Lz = U @ np.diag(np.sqrt(np.maximum(ev, 1e-28)))

    M = Lz.T @ Lx
    U_svd, sv, Vt_svd = la.svd(M, check_finite=False)
    sv = np.maximum(sv, 1e-28)
    inv_sqrt_sv = 1.0 / np.sqrt(sv)
    R = (Lx @ Vt_svd.T) * inv_sqrt_sv[None, :]
    G = (Lz @ U_svd) * inv_sqrt_sv[None, :]
    W = R @ R.T
    W = 0.5 * (W + W.T)
    return W, G, sv


def _max_step_psd(M: np.ndarray, dM: np.ndarray) -> float:
    """Largest `alpha in (0, 1]` such that `M + alpha * dM >= 0` (`M > 0`)."""
    if not np.all(np.isfinite(dM)) or not np.all(np.isfinite(M)):
        return 0.0
    d = M.shape[0]
    if d == 1:
        dv = float(dM[0, 0])
        if dv >= 0.0:
            return 1.0
        return min(1.0, -float(M[0, 0]) / dv)
    Ms = 0.5 * (M + M.T)
    dMs = 0.5 * (dM + dM.T)
    try:
        L = la.cholesky(Ms, lower=True, check_finite=False)
        Linv_dM = la.solve_triangular(L, dMs, lower=True, check_finite=False)
        S_hat = la.solve_triangular(L, Linv_dM.T, lower=True, check_finite=False).T
        S_hat = 0.5 * (S_hat + S_hat.T)
        min_ev = float(la.eigvalsh(S_hat, check_finite=False)[0])
    except la.LinAlgError:
        ev, U = la.eigh(Ms)
        isq = U * (1.0 / np.sqrt(np.maximum(ev, 1e-28)))[None, :]
        S_hat = isq.T @ dMs @ isq
        S_hat = 0.5 * (S_hat + S_hat.T)
        min_ev = float(la.eigvalsh(S_hat, check_finite=False)[0])
    if min_ev >= -1e-15:
        return 1.0
    return min(1.0, -1.0 / min_ev)


def _factor_spd_gpu_or_cpu(
    H: np.ndarray,
    *,
    use_gpu: bool,
    use_dd106: bool,
    throttle: HardwareThrottle,
):
    """Factor `H` ONCE per IPM iteration; returns a closure `solve_fn(rhs_vec) -> np.ndarray`."""
    n = H.shape[0]
    Hs = 0.5 * (H + H.T)
    diag_med = float(np.median(np.maximum(np.diag(Hs), 1e-16)))

    if use_dd106 and has_cuda_dd106() and n <= 512:
        try:
            H_reg = Hs + (1e-13 * diag_med) * np.eye(n, dtype=np.float64)
            zeros_n = np.zeros_like(H_reg)
            # Test factorability on first solve; fallback cleanly if rank-deficient face
            def _dd_solver(rhs_v: np.ndarray) -> np.ndarray:
                b_hi = np.ascontiguousarray(rhs_v, dtype=np.float64)
                xh, xl = dd_solve_spd_system(H_reg, zeros_n, b_hi, np.zeros_like(b_hi), use_gpu=use_gpu, throttle=throttle)
                out = xh + xl
                if not np.all(np.isfinite(out)):
                    raise la.LinAlgError("Non-finite DD106 solution")
                return out

            return _dd_solver
        except Exception:
            pass

    if use_gpu and _HAS_CUPY and cp is not None:
        import cupyx.scipy.linalg as cpla

        for reg_exp in (0.0, 1e-14, 1e-12, 1e-10, 1e-8):
            try:
                t0 = time.perf_counter()
                H_gpu = cp.asarray(Hs)
                if reg_exp > 0.0:
                    H_gpu[cp.diag_indices(n)] += reg_exp * diag_med
                L_gpu = cp.linalg.cholesky(H_gpu)
                gpu_duty_cycle_sleep(t0, throttle)

                def _cupy_solver(rhs_v: np.ndarray, _L=L_gpu) -> np.ndarray:
                    ts = time.perf_counter()
                    b_g = cp.asarray(rhs_v)
                    y_g = cpla.solve_triangular(_L, b_g, lower=True, check_finite=False)
                    x_g = cpla.solve_triangular(_L.T, y_g, lower=False, check_finite=False)
                    sol = cp.asnumpy(x_g)
                    res = rhs_v - Hs @ sol
                    if float(np.max(np.abs(res))) > 1e-10 * max(1.0, float(np.max(np.abs(rhs_v)))):
                        r_g = cp.asarray(res)
                        y2 = cpla.solve_triangular(_L, r_g, lower=True, check_finite=False)
                        dx = cpla.solve_triangular(_L.T, y2, lower=False, check_finite=False)
                        sol = sol + cp.asnumpy(dx)
                    gpu_duty_cycle_sleep(ts, throttle)
                    if not np.all(np.isfinite(sol)):
                        raise la.LinAlgError("Non-finite CuPy solution")
                    return sol

                return _cupy_solver
            except Exception:
                continue

    for reg_exp in (0.0, 1e-14, 1e-12, 1e-10, 1e-8):
        try:
            H_try = Hs if reg_exp == 0.0 else Hs + (reg_exp * diag_med) * np.eye(n, dtype=np.float64)
            c_fac, low = la.cho_factor(H_try, lower=True, check_finite=False)

            def _cpu_solver(rhs_v: np.ndarray, _cf=(c_fac, low)) -> np.ndarray:
                return la.cho_solve(_cf, rhs_v, check_finite=False)

            return _cpu_solver
        except la.LinAlgError:
            continue

    return lambda rhs_v: la.lstsq(Hs, rhs_v, check_finite=False)[0]


def solve_gpu_schur(
    prob: ExactBlockSDP,
    *,
    tol: float = 1e-11,
    max_iter: int = 120,
    use_gpu: bool = True,
    min_gpu_vars: int = 4000,
    dd106_polish: bool = False,
    dd106_switch_gap: float = 1e-8,
    gpu_sleep_ratio: float = 0.45,
    verbose: bool = False,
) -> ConicSolveResult:
    """Solve `ExactBlockSDP` via GPU-accelerated Schur-complement Nesterov-Todd Mehrotra IPM.

    Automatically delegates problems with explicit linear equalities or variable counts below
    `min_gpu_vars` (default `4000`) to `solve_clarabel`, and uses dense block-eliminated GPU
    Schur Cholesky above that crossover where sparse augmented KKT solvers suffer fill-in.
    """
    configure_gentle_threads()
    if prob.linear_eqs or prob.num_vars < min_gpu_vars:
        return solve_clarabel(prob, tol=tol, verbose=verbose)

    throttle = HardwareThrottle(sleep_ratio=gpu_sleep_ratio)
    n_vars = prob.num_vars
    v_scale, cut_norms = compute_variable_and_cut_scales(prob)

    obj_scale_flt = float(prob.obj_scale)
    obj_offset_flt = float(prob.obj_offset)
    inv_oscale = 1.0 / obj_scale_flt if obj_scale_flt != 0.0 else 1.0

    # Maximize `c_vec^T z` (`z_v = x_v / v_scale[v]`)
    c_vec = np.zeros(n_vars, dtype=np.float64)
    for vid, c_val in prob.objective.items():
        c_vec[vid] = obj_scale_flt * float(c_val) * v_scale[vid]

    # Assemble linear inequality cone `G_lin @ z + s_lin = h_lin, s_lin >= 0`:
    #   1. nonnegativity `-z_v + s = 0` (`h = 0`)
    #   2. upper bounds `+z_v + s = ub_v / v_scale[v]`
    #   3. linear cuts `(G .* v_scale / cnorm) z + s = rhs / cnorm`
    lin_rows_r: list[int] = []
    lin_rows_c: list[int] = []
    lin_rows_v: list[float] = []
    h_lin_list: list[float] = []
    rc = 0

    nonneg_vids = [vid for vid, vs in enumerate(prob.vars) if vs.nonnegative]
    nonneg_offset = rc
    for vid in nonneg_vids:
        h_lin_list.append(0.0)
        lin_rows_r.append(rc)
        lin_rows_c.append(vid)
        lin_rows_v.append(-1.0)
        rc += 1

    ub_vids = [(vid, vs.upper_bound) for vid, vs in enumerate(prob.vars) if vs.upper_bound is not None]
    ub_offset = rc
    for vid, ub in ub_vids:
        assert ub is not None
        h_lin_list.append(float(ub) / v_scale[vid])
        lin_rows_r.append(rc)
        lin_rows_c.append(vid)
        lin_rows_v.append(1.0)
        rc += 1

    cut_offset = rc
    for j, cut in enumerate(prob.linear_cuts):
        cnorm = cut_norms[j]
        h_lin_list.append(float(cut.rhs) / cnorm)
        for vid, cv in cut.coeffs.items():
            lin_rows_r.append(rc)
            lin_rows_c.append(vid)
            lin_rows_v.append((float(cv) * v_scale[vid]) / cnorm)
        rc += 1

    m_lin = rc
    G_lin = sp.csc_matrix((lin_rows_v, (lin_rows_r, lin_rows_c)), shape=(m_lin, n_vars))
    G_lin_csr = G_lin.tocsr()
    h_lin = np.array(h_lin_list, dtype=np.float64)

    # Precompile PSD blocks: `C0_k + sum_{j} z_{vids_k[j]} * C_k[j] == X_k >= 0`
    # Notice sign convention: `A_k(z) = -sum_j z_{v_j} C_k[j]`, `b_k = C0_k`, so `A_k(z) + X_k = C0_k`!
    compiled_blocks: list[dict[str, Any]] = []
    total_psd_dim = 0
    for blk in prob.psd_blocks:
        dim = blk.dim
        total_psd_dim += dim
        d_vec = blk.d_scale
        C0 = np.zeros((dim, dim), dtype=np.float64)
        var_mats: dict[int, np.ndarray] = {}
        ie = 0
        for col in range(dim):
            for row in range(col + 1):
                denom = (d_vec[row] * d_vec[col]) if d_vec is not None else 1.0
                inv_den = 1.0 / denom
                cell = blk.upper_tri[ie]
                ie += 1
                for vid, coeff in cell.items():
                    if coeff == 0:
                        continue
                    if vid == -1:
                        v_flt = float(coeff) * inv_den
                        C0[row, col] = v_flt
                        C0[col, row] = v_flt
                    else:
                        mat = var_mats.get(vid)
                        if mat is None:
                            mat = np.zeros((dim, dim), dtype=np.float64)
                            var_mats[vid] = mat
                        v_flt = float(coeff) * v_scale[vid] * inv_den
                        mat[row, col] = v_flt
                        mat[col, row] = v_flt
        vids_k = np.array(sorted(var_mats.keys()), dtype=np.intp)
        if len(vids_k) > 0:
            A_mats = np.stack([-var_mats[int(v)] for v in vids_k], axis=0)  # (m_k, dim, dim)
        else:
            A_mats = np.zeros((0, dim, dim), dtype=np.float64)
        use_blk_gpu = bool(use_gpu and _HAS_CUPY and cp is not None and len(vids_k) * dim * dim >= 2048)
        compiled_blocks.append(
            {
                "dim": dim,
                "C0": C0,
                "vids": vids_k,
                "vids_gpu": cp.asarray(vids_k) if use_blk_gpu else None,
                "A_mats": A_mats,
                "A_mats_gpu": cp.asarray(A_mats) if use_blk_gpu else None,
                "A_flat": A_mats.reshape(len(vids_k), dim * dim),
                "use_blk_gpu": use_blk_gpu,
            }
        )

    # Balanced O(1..20) central-path initialization (prevents massive 10^5 dual overshoot!)
    z = np.zeros(n_vars, dtype=np.float64)
    c_scale_init = min(25.0, max(2.0, float(np.median(np.abs(c_vec[c_vec != 0]))) if np.any(c_vec != 0) else 2.0))
    h_scale_init = min(25.0, max(2.0, float(np.percentile(np.abs(h_lin), 75)) + 1.0 if m_lin > 0 else 2.0))
    s_lin = np.maximum(h_scale_init, np.abs(h_lin) + 2.0)
    y_lin = np.full(m_lin, c_scale_init, dtype=np.float64)
    X_list = []
    Z_list = []
    for cb in compiled_blocks:
        dim = cb["dim"]
        c0_nrm = max(2.0, 2.0 * float(la.norm(cb["C0"], ord="fro")) / max(1.0, math.sqrt(dim)))
        X_list.append(c0_nrm * np.eye(dim, dtype=np.float64))
        Z_list.append(c_scale_init * np.eye(dim, dtype=np.float64))

    total_cone_degree = m_lin + total_psd_dim
    status = "MaxIterations"

    for it in range(1, max_iter + 1):
        # 1. Primal & Dual residuals (`min (-c_vec)^T z s.t. G_lin z + s_lin = h_lin, A_k(z) + X_k = C0_k`)
        # Dual: `G_lin^T y_lin + sum_k A_k^*(Z_k) = c_vec`  (since `-q = c_vec`!)
        r_lin = h_lin - G_lin_csr.dot(z) - s_lin
        r_dual = c_vec - G_lin.T.dot(y_lin)

        R_psd: list[np.ndarray] = []
        gap_psd = 0.0
        b_dot_Z = float(np.dot(h_lin, y_lin))

        for k_i, cb in enumerate(compiled_blocks):
            vids = cb["vids"]
            Xk = X_list[k_i]
            Zk = Z_list[k_i]
            b_dot_Z += float(np.sum(cb["C0"] * Zk))
            gap_psd += float(np.sum(Xk * Zk))
            if len(vids) > 0:
                Az_flat = z[vids] @ cb["A_flat"]
                Az = Az_flat.reshape(cb["dim"], cb["dim"])
                r_dual[vids] -= cb["A_flat"] @ Zk.ravel()
            else:
                Az = 0.0
            rk = cb["C0"] - Az - Xk
            R_psd.append(0.5 * (rk + rk.T))

        gap_lin = float(np.dot(s_lin, y_lin))
        mu = (gap_lin + gap_psd) / max(1, total_cone_degree)

        p_obj_cur = obj_offset_flt + float(np.dot(c_vec, z))
        d_obj_cur = obj_offset_flt + b_dot_Z
        rel_gap = abs(d_obj_cur - p_obj_cur) / max(1.0, abs(p_obj_cur), abs(d_obj_cur))
        p_res_norm = max(
            float(np.max(np.abs(r_lin))) if m_lin > 0 else 0.0,
            max((float(np.max(np.abs(rk))) for rk in R_psd), default=0.0),
        ) / max(1.0, float(np.max(np.abs(h_lin))) if m_lin > 0 else 1.0)
        d_res_norm = float(np.max(np.abs(r_dual))) / max(1.0, float(np.max(np.abs(c_vec))))

        if verbose and (it == 1 or it % 5 == 0 or rel_gap < tol * 10):
            print(
                f"  [GPU-IPM {it:2d}] p_obj={p_obj_cur:.6f} d_obj={d_obj_cur:.6f} "
                f"gap={rel_gap:.2e} pres={p_res_norm:.2e} dres={d_res_norm:.2e}",
                flush=True,
            )

        if rel_gap <= tol and p_res_norm <= tol * 10.0 and d_res_norm <= tol * 10.0:
            status = "Solved"
            break
        if it >= 20 and rel_gap <= 1e-8 and p_res_norm <= 1e-8 and d_res_norm <= 1e-8:
            status = "AlmostSolved"
            break

        # 2. Assemble SPD Schur complement `H` (`n_vars x n_vars`) on GPU (if enabled) + affine predictor RHS!
        t_schur = time.perf_counter()
        d_lin = np.maximum(y_lin / np.maximum(s_lin, 1e-30), 1e-28)
        G_scaled = G_lin.multiply(np.sqrt(d_lin)[:, None])
        H_cpu = (G_scaled.T @ G_scaled).toarray()
        H_gpu_acc = cp.zeros((n_vars, n_vars), dtype=cp.float64) if (use_gpu and _HAS_CUPY and cp is not None) else None

        rhs_aff = r_dual + G_lin.T.dot(y_lin + d_lin * r_lin)

        nt_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []
        for k_i, cb in enumerate(compiled_blocks):
            dim = cb["dim"]
            vids = cb["vids"]
            m_k = len(vids)
            Wk, Gk, sv_k = _nt_scaling_factors(X_list[k_i], Z_list[k_i])
            if m_k > 0:
                M_aff = Gk.T @ (X_list[k_i] + R_psd[k_i]) @ Gk
                if cb["use_blk_gpu"] and H_gpu_acc is not None:
                    Gk_g = cp.asarray(Gk)
                    T0_g = (cb["A_mats_gpu"].reshape(m_k * dim, dim) @ Gk_g).reshape(m_k, dim, dim)
                    T1_g = cp.matmul(Gk_g.T[None, :, :], T0_g).reshape(m_k, dim * dim)
                    vg = cb["vids_gpu"]
                    H_gpu_acc[vg[:, None], vg[None, :]] += T1_g @ T1_g.T
                    rhs_aff[vids] += cp.asnumpy(T1_g @ cp.asarray(M_aff.ravel()))
                    T1_ref: Any = T1_g
                else:
                    T0 = (cb["A_mats"].reshape(m_k * dim, dim) @ Gk).reshape(m_k, dim, dim)
                    T1 = np.matmul(Gk.T[None, :, :], T0).reshape(m_k, dim * dim)
                    H_cpu[np.ix_(vids, vids)] += T1 @ T1.T
                    rhs_aff[vids] += T1 @ M_aff.ravel()
                    T1_ref = T1
            else:
                T1_ref = np.zeros((0, dim * dim), dtype=np.float64)
            nt_cache.append((Wk, Gk, sv_k, T1_ref))

        if H_gpu_acc is not None:
            H = H_cpu + cp.asnumpy(H_gpu_acc)
            gpu_duty_cycle_sleep(t_schur, throttle)
        else:
            H = H_cpu

        use_dd = bool(dd106_polish and rel_gap < dd106_switch_gap)
        solve_H = _factor_spd_gpu_or_cpu(H, use_gpu=use_gpu, use_dd106=use_dd, throttle=throttle)
        try:
            dz_aff = solve_H(rhs_aff)
        except Exception:
            dz_aff = np.full(n_vars, np.nan)
        if not np.all(np.isfinite(dz_aff)):
            if rel_gap <= 1e-6 and p_res_norm <= 1e-5 and d_res_norm <= 1e-5:
                status = "AlmostSolved"
                break
            solve_H = _factor_spd_gpu_or_cpu(
                H + 1e-8 * max(1.0, float(np.median(np.diag(H)))) * np.eye(n_vars),
                use_gpu=use_gpu,
                use_dd106=False,
                throttle=throttle,
            )
            dz_aff = solve_H(rhs_aff)

        # Recover affine step `(ds_aff, dy_aff, dX_aff, dZ_aff)` and step lengths
        G_dz_aff = G_lin_csr.dot(dz_aff)
        ds_aff = r_lin - G_dz_aff
        dy_aff = d_lin * G_dz_aff - (y_lin + d_lin * r_lin)

        alpha_p = 1.0
        alpha_d = 1.0
        if m_lin > 0:
            neg_s = ds_aff < -1e-16
            if np.any(neg_s):
                alpha_p = min(alpha_p, float(np.min(-s_lin[neg_s] / ds_aff[neg_s])))
            neg_y = dy_aff < -1e-16
            if np.any(neg_y):
                alpha_d = min(alpha_d, float(np.min(-y_lin[neg_y] / dy_aff[neg_y])))

        dX_aff_list: list[np.ndarray] = []
        dZ_aff_list: list[np.ndarray] = []
        for k_i, cb in enumerate(compiled_blocks):
            dim = cb["dim"]
            vids = cb["vids"]
            Wk, Gk, _, _ = nt_cache[k_i]
            if len(vids) > 0:
                Adz = (dz_aff[vids] @ cb["A_flat"]).reshape(dim, dim)
            else:
                Adz = np.zeros((dim, dim), dtype=np.float64)
            dXk = R_psd[k_i] - Adz
            dXk = 0.5 * (dXk + dXk.T)
            Winv = Gk @ Gk.T
            dZk = Winv @ (-X_list[k_i] - dXk) @ Winv
            dZk = 0.5 * (dZk + dZk.T)
            dX_aff_list.append(dXk)
            dZ_aff_list.append(dZk)
            alpha_p = min(alpha_p, _max_step_psd(X_list[k_i], dXk))
            alpha_d = min(alpha_d, _max_step_psd(Z_list[k_i], dZk))

        # Mehrotra centering parameter using common `alpha_aff = min(alpha_p, alpha_d)` to prevent primal-dual jamming!
        alpha_aff = min(alpha_p, alpha_d)
        mu_aff_lin = float(np.dot(s_lin + alpha_aff * ds_aff, y_lin + alpha_aff * dy_aff))
        mu_aff_psd = sum(
            float(np.sum((X_list[k_i] + alpha_aff * dX_aff_list[k_i]) * (Z_list[k_i] + alpha_aff * dZ_aff_list[k_i])))
            for k_i in range(len(compiled_blocks))
        )
        mu_aff = max(0.0, (mu_aff_lin + mu_aff_psd) / max(1, total_cone_degree))
        exp_c = 3.0 if alpha_aff > 0.2 else 1.5
        sigma = min(0.90, max(1e-3 if alpha_aff < 0.5 else 1e-4, (mu_aff / max(mu, 1e-30)) ** exp_c))
        target_mu = sigma * mu

        # 3. Mehrotra Combined Predictor-Corrector RHS (reusing the SAME `H`!)
        # Linear cone: `s_lin dy + y_lin ds = target_mu * 1 - s_lin * y_lin - ds_aff * dy_aff`
        rc_lin = target_mu - s_lin * y_lin - ds_aff * dy_aff
        # `dy = (rc_lin - y_lin * r_lin) / s_lin + d_lin * G_lin dz`
        rhs_cor = r_dual - G_lin.T.dot((rc_lin - y_lin * r_lin) / np.maximum(s_lin, 1e-30))

        R_xs_list: list[np.ndarray] = []
        for k_i, cb in enumerate(compiled_blocks):
            dim = cb["dim"]
            vids = cb["vids"]
            Wk, Gk, sv_k, T1 = nt_cache[k_i]
            # In NT scaled space (`R_nt = W^{1/2}`, `G = R_nt^{-T}`):
            # Let `dX_bar = Gk^T @ dX_aff @ Gk`, `dZ_bar = R_nt^T @ dZ_aff @ R_nt` (note `R_nt = Gk^{-T}`):
            # Mehrotra second-order term in NT scaled space is `-0.5 * (dX_bar @ dZ_bar + dZ_bar @ dX_bar)`
            # rotated by `diag(1 / sv_k)`! Specifically:
            # `V_bar + dX_bar + dZ_bar = target_mu * sv_k^{-1} - sv_k - sym(dX_bar @ dZ_bar) * sv_k^{-1}`
            # Mapped back to primal `W dZ W + dX = R_xs`:
            # `R_xs = target_mu * Z_k^{-1}?` Wait: check exact identity `W (target_mu W^{-1} X^{-1}? No: W Z W = X`!
            # Check `sigma * mu`: if `X dZ + dX Z = target_mu I` (at `W Z W = X`):
            # Multiply `W dZ W + dX = R_xs`: at `dX_aff = 0`:
            #   `W Z W = X` => `W^{-1} X = Z W`, so `W (target_mu X^{-1}) W = target_mu W X^{-1} W = target_mu Z^{-1}`?
            #   NO! `W Z W = X` => `W (Z) W = X`, so `W (target_mu * W^{-1} diag(1/sv) W^{-1}?)`:
            #   Let `R_nt` satisfy `W = R_nt R_nt^T` and `G = R_nt^{-T}` (`G^T R_nt = I`)!
            #   Recall `_nt_scaling_factors` guaranteed `G^T X G = diag(sv)` AND `R_nt^T Z R_nt = diag(sv)`!!
            #   Check: `G^T (W dZ W + dX) G = (G^T R_nt R_nt^T) dZ (R_nt R_nt^T G) + G^T dX G = R_nt^T dZ R_nt + G^T dX G = dZ_bar + dX_bar`!!
            #   AND at the central path `dX_bar + dZ_bar = target_mu * diag(1/sv) - diag(sv)`!
            #   With Mehrotra corrector (`sym_prod = 0.5 * (dX_bar @ dZ_bar + dZ_bar @ dX_bar)`):
            #   `rhs_bar = np.diag(target_mu / sv_k - sv_k) - 0.5 * ( (dX_bar @ dZ_bar) / sv_k[None,:] + ... )` -> standard NT corrector:
            #   `rhs_bar = np.diag(target_mu / sv_k - sv_k) - 0.5 * ((dX_bar @ dZ_bar) * (1.0 / sv_k)[None, :] + (1.0 / sv_k)[:, None] * (dZ_bar @ dX_bar))`?
            #   Check units: `dX_bar` has units `sv`, `dZ_bar` has units `sv`, so `dX_bar @ dZ_bar` has units `sv^2`; dividing by `sv` gives units `sv` — EXACT!
            R_nt = la.inv(Gk).T if dim > 1 else np.array([[1.0 / float(Gk[0, 0])]], dtype=np.float64)
            dX_bar = Gk.T @ dX_aff_list[k_i] @ Gk
            dZ_bar = R_nt.T @ dZ_aff_list[k_i] @ R_nt
            inv_sv = 1.0 / sv_k
            corr_bar = 0.5 * ((dX_bar @ dZ_bar) * inv_sv[None, :] + inv_sv[:, None] * (dZ_bar @ dX_bar))
            rhs_bar = np.diag(target_mu * inv_sv - sv_k) - corr_bar
            rhs_bar = 0.5 * (rhs_bar + rhs_bar.T)
            R_xs_list.append(rhs_bar)  # stored directly in `bar` coordinates (`G^T (W dZ W + dX) G == rhs_bar`)!
            if len(vids) > 0:
                M_cor = (Gk.T @ R_psd[k_i] @ Gk) - rhs_bar
                if cb["use_blk_gpu"] and H_gpu_acc is not None:
                    rhs_cor[vids] += cp.asnumpy(T1 @ cp.asarray(M_cor.ravel()))
                else:
                    rhs_cor[vids] += T1 @ M_cor.ravel()

        try:
            dz = solve_H(rhs_cor)
        except Exception:
            solve_H = _factor_spd_gpu_or_cpu(H, use_gpu=use_gpu, use_dd106=False, throttle=throttle)
            dz = solve_H(rhs_cor)

        G_dz = G_lin_csr.dot(dz)
        ds = r_lin - G_dz
        dy = (rc_lin - y_lin * ds) / np.maximum(s_lin, 1e-30)

        step_p = 1.0
        step_d = 1.0
        if m_lin > 0:
            neg_s = ds < -1e-16
            if np.any(neg_s):
                step_p = min(step_p, float(np.min(-s_lin[neg_s] / ds[neg_s])))
            neg_y = dy < -1e-16
            if np.any(neg_y):
                step_d = min(step_d, float(np.min(-y_lin[neg_y] / dy[neg_y])))

        dX_list: list[np.ndarray] = []
        dZ_list: list[np.ndarray] = []
        for k_i, cb in enumerate(compiled_blocks):
            dim = cb["dim"]
            vids = cb["vids"]
            _, Gk, _, _ = nt_cache[k_i]
            if len(vids) > 0:
                Adz = (dz[vids] @ cb["A_flat"]).reshape(dim, dim)
            else:
                Adz = np.zeros((dim, dim), dtype=np.float64)
            dXk = R_psd[k_i] - Adz
            dXk = 0.5 * (dXk + dXk.T)
            # `G^T (W dZ W + dX) G = rhs_bar` => `R_nt^T dZ R_nt = rhs_bar - G^T dX G` => `dZ = G (rhs_bar - G^T dX G) G^T`!
            dZ_bar_cor = R_xs_list[k_i] - (Gk.T @ dXk @ Gk)
            dZk = Gk @ dZ_bar_cor @ Gk.T
            dZk = 0.5 * (dZk + dZk.T)
            dX_list.append(dXk)
            dZ_list.append(dZk)
            step_p = min(step_p, _max_step_psd(X_list[k_i], dXk))
            step_d = min(step_d, _max_step_psd(Z_list[k_i], dZk))

        tau_step = 0.985 if it > 3 else 0.95
        ap = min(1.0, tau_step * step_p)
        ad = min(1.0, tau_step * step_d)

        z = z + ap * dz
        s_lin = s_lin + ap * ds
        y_lin = y_lin + ad * dy
        for k_i in range(len(compiled_blocks)):
            Xk_new = X_list[k_i] + ap * dX_list[k_i]
            Zk_new = Z_list[k_i] + ad * dZ_list[k_i]
            X_list[k_i] = 0.5 * (Xk_new + Xk_new.T)
            Z_list[k_i] = 0.5 * (Zk_new + Zk_new.T)

    # Map back to `ConicSolveResult` (100% compatible with `certify_conic_dual_ldlt`!)
    x_unscaled = z * v_scale
    y_var_nonneg = {
        vid: max(0.0, float(y_lin[nonneg_offset + k_i]) * inv_oscale) / v_scale[vid]
        for k_i, vid in enumerate(nonneg_vids)
    }
    y_var_ub = {
        vid: max(0.0, float(y_lin[ub_offset + k_i]) * inv_oscale) / v_scale[vid]
        for k_i, (vid, _) in enumerate(ub_vids)
    }
    y_cuts = np.array(
        [max(0.0, float(y_lin[cut_offset + j]) * inv_oscale) / cut_norms[j] for j in range(len(prob.linear_cuts))],
        dtype=np.float64,
    )
    S_blocks_on = [0.5 * (Zk + Zk.T) * inv_oscale for Zk in Z_list]

    p_obj_fin = obj_offset_flt + float(np.dot(c_vec, z))
    d_obj_fin = obj_offset_flt + float(np.dot(h_lin, y_lin)) + sum(
        float(np.sum(compiled_blocks[k_i]["C0"] * Z_list[k_i])) for k_i in range(len(compiled_blocks))
    )
    return ConicSolveResult(
        status=status,
        primal_obj=p_obj_fin,
        dual_obj=d_obj_fin,
        x_unscaled=x_unscaled,
        y_cuts=y_cuts,
        mu_eqs=np.zeros(0, dtype=np.float64),
        y_var_nonneg=y_var_nonneg,
        y_var_ub=y_var_ub,
        S_blocks_orthonormal=S_blocks_on,
        v_scale=v_scale,
        cut_norms=cut_norms,
    )
