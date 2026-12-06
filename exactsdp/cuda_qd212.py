"""212-Bit Quad-Double (`qd_real`, ~64 decimal digits) CUDA Engine with CPU Fallback.

Implements Hida-Li-Bailey hardware `__fma_rn` 212-bit Quad-Double matrix multiply,
blocked Cholesky factorization, and triangular solve on NVIDIA GPUs for severely
ill-conditioned SDPs (`kappa` up to `10^58`), governed by `ExactSDP`'s gentle
duty-cycle throttle and equipped with automatic high-precision CPU fallback.
"""

from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

import numpy as np

from exactsdp.throttle import DEFAULT_THROTTLE, HardwareThrottle, gpu_duty_cycle_sleep

CUDA_QD_SRC = r"""
extern "C" {

struct qd_real {
    double x0, x1, x2, x3;
};

__device__ __forceinline__ void quick_two_sum(double a, double b, double &s, double &e) {
    s = __dadd_rn(a, b);
    e = __dsub_rn(b, __dsub_rn(s, a));
}

__device__ __forceinline__ void two_sum(double a, double b, double &s, double &e) {
    s = __dadd_rn(a, b);
    double v = __dsub_rn(s, a);
    e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, v)), __dsub_rn(b, v));
}

__device__ __forceinline__ void two_prod(double a, double b, double &p, double &e) {
    p = __dmul_rn(a, b);
    e = __fma_rn(a, b, -p);
}

__device__ __forceinline__ void three_sum(double &a, double &b, double &c) {
    double t1, t2, t3;
    two_sum(a, b, t1, t2);
    two_sum(c, t1, a, t3);
    two_sum(t2, t3, b, c);
}

__device__ __forceinline__ void three_sum2(double &a, double &b, double &c) {
    double t1, t2, t3;
    two_sum(a, b, t1, t2);
    two_sum(c, t1, a, t3);
    b = __dadd_rn(t2, t3);
}

__device__ __forceinline__ qd_real renorm5(double c0, double c1, double c2, double c3, double c4) {
    double s0, s1, s2 = 0.0, s3 = 0.0;
    quick_two_sum(c3, c4, s0, c4);
    quick_two_sum(c2, s0, s0, c3);
    quick_two_sum(c1, s0, s0, c2);
    quick_two_sum(c0, s0, c0, c1);
    quick_two_sum(c0, c1, s0, s1);
    if (s1 != 0.0) {
        quick_two_sum(s1, c2, s1, s2);
        if (s2 != 0.0) {
            quick_two_sum(s2, c3, s2, s3);
            if (s3 != 0.0) s3 = __dadd_rn(s3, c4);
            else quick_two_sum(s2, c4, s2, s3);
        } else {
            quick_two_sum(s1, c3, s1, s2);
            if (s2 != 0.0) quick_two_sum(s2, c4, s2, s3);
            else quick_two_sum(s1, c4, s1, s2);
        }
    } else {
        quick_two_sum(s0, c2, s0, s1);
        if (s1 != 0.0) {
            quick_two_sum(s1, c3, s1, s2);
            if (s2 != 0.0) quick_two_sum(s2, c4, s2, s3);
            else quick_two_sum(s1, c4, s1, s2);
        } else {
            quick_two_sum(s0, c3, s0, s1);
            if (s1 != 0.0) quick_two_sum(s1, c4, s1, s2);
            else quick_two_sum(s0, c4, s0, s1);
        }
    }
    return {s0, s1, s2, s3};
}

__device__ __forceinline__ qd_real qd_add(qd_real a, qd_real b) {
    double s0, s1, s2, s3, t0, t1, t2, t3;
    two_sum(a.x0, b.x0, s0, t0);
    two_sum(a.x1, b.x1, s1, t1);
    two_sum(a.x2, b.x2, s2, t2);
    two_sum(a.x3, b.x3, s3, t3);
    two_sum(s1, t0, s1, t0);
    three_sum(s2, t0, t1);
    three_sum2(s3, t0, t2);
    t0 = __dadd_rn(__dadd_rn(t0, t1), t3);
    return renorm5(s0, s1, s2, s3, t0);
}

__device__ __forceinline__ qd_real qd_sub(qd_real a, qd_real b) {
    return qd_add(a, {-b.x0, -b.x1, -b.x2, -b.x3});
}

__device__ __forceinline__ qd_real qd_mul(qd_real a, qd_real b) {
    double p0, p1, p2, p3, p4, p5, q0, q1, q2, q3, q4, q5, t0, t1;
    two_prod(a.x0, b.x0, p0, q0);
    two_prod(a.x0, b.x1, p1, q1);
    two_prod(a.x1, b.x0, p2, q2);
    two_prod(a.x0, b.x2, p3, q3);
    two_prod(a.x1, b.x1, p4, q4);
    two_prod(a.x2, b.x0, p5, q5);

    three_sum(p1, p2, q0);
    three_sum(p2, q1, q2);
    three_sum(p3, p4, p5);
    two_sum(p2, p3, p2, t0);
    two_sum(q1, p4, q1, t1);
    double s1 = __dadd_rn(p5, q2);
    double s2 = __dadd_rn(t0, t1);
    two_sum(p2, q0, p2, t0);
    q1 = __dadd_rn(__dadd_rn(q1, t0), s1);

    double c3 = __fma_rn(a.x0, b.x3, __fma_rn(a.x1, b.x2, __fma_rn(a.x2, b.x1, __dmul_rn(a.x3, b.x0))));
    q1 = __dadd_rn(q1, __dadd_rn(__dadd_rn(q3, q4), __dadd_rn(q5, c3)));
    return renorm5(p0, p1, p2, q1, s2);
}

__device__ __forceinline__ qd_real qd_from_d(double a) {
    return {a, 0.0, 0.0, 0.0};
}

__device__ __forceinline__ qd_real qd_div(qd_real a, qd_real b) {
    double q0 = __ddiv_rn(a.x0, b.x0);
    qd_real r = qd_sub(a, qd_mul(b, qd_from_d(q0)));
    double q1 = __ddiv_rn(r.x0, b.x0);
    r = qd_sub(r, qd_mul(b, qd_from_d(q1)));
    double q2 = __ddiv_rn(r.x0, b.x0);
    r = qd_sub(r, qd_mul(b, qd_from_d(q2)));
    double q3 = __ddiv_rn(r.x0, b.x0);
    r = qd_sub(r, qd_mul(b, qd_from_d(q3)));
    double q4 = __ddiv_rn(r.x0, b.x0);
    return renorm5(q0, q1, q2, q3, q4);
}

__device__ __forceinline__ qd_real qd_sqrt(qd_real a) {
    if (a.x0 <= 0.0) return {0.0, 0.0, 0.0, 0.0};
    qd_real r = qd_from_d(rsqrt(a.x0));
    qd_real half = {0.5, 0.0, 0.0, 0.0};
    for (int it = 0; it < 3; ++it) {
        qd_real r2 = qd_mul(r, r);
        qd_real one_m = qd_sub({1.0, 0.0, 0.0, 0.0}, qd_mul(a, r2));
        r = qd_add(r, qd_mul(half, qd_mul(r, one_m)));
    }
    return qd_mul(a, r);
}

__global__ void qd_gemm_nn_kernel(
    const double* __restrict__ A, const double* __restrict__ B, double* __restrict__ C,
    int M, int N, int K
) {
    __shared__ qd_real sA[8][8];
    __shared__ qd_real sB[8][8];
    int row = blockIdx.y * 8 + threadIdx.y;
    int col = blockIdx.x * 8 + threadIdx.x;
    int sA_str = M * K, sB_str = K * N, sC_str = M * N;
    qd_real acc = {0.0, 0.0, 0.0, 0.0};
    for (int t = 0; t < K; t += 8) {
        int ac = t + threadIdx.x;
        if (row < M && ac < K) {
            int idx = row * K + ac;
            sA[threadIdx.y][threadIdx.x] = {A[idx], A[sA_str + idx], A[2*sA_str + idx], A[3*sA_str + idx]};
        } else {
            sA[threadIdx.y][threadIdx.x] = {0.0, 0.0, 0.0, 0.0};
        }
        int br = t + threadIdx.y;
        if (br < K && col < N) {
            int idx = br * N + col;
            sB[threadIdx.y][threadIdx.x] = {B[idx], B[sB_str + idx], B[2*sB_str + idx], B[3*sB_str + idx]};
        } else {
            sB[threadIdx.y][threadIdx.x] = {0.0, 0.0, 0.0, 0.0};
        }
        __syncthreads();
        for (int k = 0; k < 8; ++k) {
            acc = qd_add(acc, qd_mul(sA[threadIdx.y][k], sB[k][threadIdx.x]));
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        int o = row * N + col;
        C[o] = acc.x0; C[sC_str + o] = acc.x1; C[2*sC_str + o] = acc.x2; C[3*sC_str + o] = acc.x3;
    }
}

__global__ void qd_chol_panel_fused(double* __restrict__ L, int n, int k0, int k_end, int* __restrict__ info) {
    __shared__ qd_real inv_d;
    __shared__ qd_real lk_row[32];
    __shared__ int stop_flag;
    int st = n * n;
    if (threadIdx.x == 0) stop_flag = (*info != 0) ? 1 : 0;
    __syncthreads();
    if (stop_flag) return;
    for (int k = k0; k < k_end; ++k) {
        if (threadIdx.x == 0) {
            int kk = k * n + k;
            qd_real d = {L[kk], L[st+kk], L[2*st+kk], L[3*st+kk]};
            if (d.x0 <= 0.0) {
                *info = k + 1;
                stop_flag = 1;
            } else {
                qd_real sd = qd_sqrt(d);
                L[kk] = sd.x0; L[st+kk] = sd.x1; L[2*st+kk] = sd.x2; L[3*st+kk] = sd.x3;
                inv_d = qd_div({1.0, 0.0, 0.0, 0.0}, sd);
            }
        }
        __syncthreads();
        if (stop_flag) return;
        qd_real id = inv_d;
        for (int i = k + 1 + threadIdx.x; i < n; i += blockDim.x) {
            int ik = i * n + k;
            qd_real v = qd_mul({L[ik], L[st+ik], L[2*st+ik], L[3*st+ik]}, id);
            L[ik] = v.x0; L[st+ik] = v.x1; L[2*st+ik] = v.x2; L[3*st+ik] = v.x3;
        }
        __syncthreads();
        int rem_p = k_end - (k + 1);
        if (rem_p > 0) {
            if (threadIdx.x < rem_p) {
                int jk = (k + 1 + threadIdx.x) * n + k;
                lk_row[threadIdx.x] = {L[jk], L[st+jk], L[2*st+jk], L[3*st+jk]};
            }
            __syncthreads();
            for (int i = k + 1 + threadIdx.x; i < n; i += blockDim.x) {
                int ik = i * n + k;
                qd_real lik = {L[ik], L[st+ik], L[2*st+ik], L[3*st+ik]};
                int max_jj = (i < k_end - 1) ? i : (k_end - 1);
                for (int j = k + 1; j <= max_jj; ++j) {
                    int ij = i * n + j;
                    qd_real cur = {L[ij], L[st+ij], L[2*st+ij], L[3*st+ij]};
                    qd_real res = qd_sub(cur, qd_mul(lik, lk_row[j - (k + 1)]));
                    L[ij] = res.x0; L[st+ij] = res.x1; L[2*st+ij] = res.x2; L[3*st+ij] = res.x3;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void qd_chol_trailing_syrk(double* __restrict__ L, int n, int k0, int B) {
    __shared__ qd_real sI[8][8];
    __shared__ qd_real sJ[8][8];
    int k_end = k0 + B;
    int bi = blockIdx.y, bj = blockIdx.x;
    if (bj > bi) return;
    int row = k_end + bi * 8 + threadIdx.y;
    int col = k_end + bj * 8 + threadIdx.x;
    int st = n * n;
    qd_real acc = {0.0, 0.0, 0.0, 0.0};
    for (int t = 0; t < B; t += 8) {
        int c_i = k0 + t + threadIdx.x;
        if (row < n && (t + threadIdx.x) < B) {
            int idx = row * n + c_i;
            sI[threadIdx.y][threadIdx.x] = {L[idx], L[st+idx], L[2*st+idx], L[3*st+idx]};
        } else {
            sI[threadIdx.y][threadIdx.x] = {0.0, 0.0, 0.0, 0.0};
        }
        int r_j = k_end + bj * 8 + threadIdx.y;
        int c_j = k0 + t + threadIdx.x;
        if (r_j < n && (t + threadIdx.x) < B) {
            int idx = r_j * n + c_j;
            sJ[threadIdx.y][threadIdx.x] = {L[idx], L[st+idx], L[2*st+idx], L[3*st+idx]};
        } else {
            sJ[threadIdx.y][threadIdx.x] = {0.0, 0.0, 0.0, 0.0};
        }
        __syncthreads();
        int lim = (B - t < 8) ? (B - t) : 8;
        for (int k = 0; k < lim; ++k) {
            acc = qd_add(acc, qd_mul(sI[threadIdx.y][k], sJ[threadIdx.x][k]));
        }
        __syncthreads();
    }
    if (row < n && col < n && row >= col) {
        int ij = row * n + col;
        qd_real cur = {L[ij], L[st+ij], L[2*st+ij], L[3*st+ij]};
        qd_real res = qd_sub(cur, acc);
        L[ij] = res.x0; L[st+ij] = res.x1; L[2*st+ij] = res.x2; L[3*st+ij] = res.x3;
    }
}

__global__ void qd_cho_solve_1d_fused(const double* __restrict__ L, double* __restrict__ x, int n) {
    __shared__ qd_real xj_sh;
    int st = n * n;
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0) {
            int jj = j * n + j;
            qd_real d = {L[jj], L[st+jj], L[2*st+jj], L[3*st+jj]};
            qd_real xv = {x[j], x[n+j], x[2*n+j], x[3*n+j]};
            qd_real xj = qd_div(xv, d);
            x[j] = xj.x0; x[n+j] = xj.x1; x[2*n+j] = xj.x2; x[3*n+j] = xj.x3;
            xj_sh = xj;
        }
        __syncthreads();
        qd_real xj = xj_sh;
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) {
            int ij = i * n + j;
            qd_real lij = {L[ij], L[st+ij], L[2*st+ij], L[3*st+ij]};
            qd_real xi = {x[i], x[n+i], x[2*n+i], x[3*n+i]};
            qd_real res = qd_sub(xi, qd_mul(lij, xj));
            x[i] = res.x0; x[n+i] = res.x1; x[2*n+i] = res.x2; x[3*n+i] = res.x3;
        }
        __syncthreads();
    }
    for (int j = n - 1; j >= 0; --j) {
        if (threadIdx.x == 0) {
            int jj = j * n + j;
            qd_real d = {L[jj], L[st+jj], L[2*st+jj], L[3*st+jj]};
            qd_real xv = {x[j], x[n+j], x[2*n+j], x[3*n+j]};
            qd_real xj = qd_div(xv, d);
            x[j] = xj.x0; x[n+j] = xj.x1; x[2*n+j] = xj.x2; x[3*n+j] = xj.x3;
            xj_sh = xj;
        }
        __syncthreads();
        qd_real xj = xj_sh;
        for (int i = threadIdx.x; i < j; i += blockDim.x) {
            int ji = j * n + i;
            qd_real lji = {L[ji], L[st+ji], L[2*st+ji], L[3*st+ji]};
            qd_real xi = {x[i], x[n+i], x[2*n+i], x[3*n+i]};
            qd_real res = qd_sub(xi, qd_mul(lji, xj));
            x[i] = res.x0; x[n+i] = res.x1; x[2*n+i] = res.x2; x[3*n+i] = res.x3;
        }
        __syncthreads();
    }
}

} // extern "C"
"""

_QD_KERNELS: dict[str, Any] | None = None


def has_cuda_qd212() -> bool:
    try:
        import cupy as cp  # type: ignore

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _get_qd_kernels() -> dict[str, Any]:
    global _QD_KERNELS
    if _QD_KERNELS is None:
        import cupy as cp  # type: ignore

        mod = cp.RawModule(code=CUDA_QD_SRC)
        _QD_KERNELS = {
            "cp": cp,
            "gemm_nn": mod.get_function("qd_gemm_nn_kernel"),
            "chol_pan": mod.get_function("qd_chol_panel_fused"),
            "chol_syrk": mod.get_function("qd_chol_trailing_syrk"),
            "cho_solve_1d": mod.get_function("qd_cho_solve_1d_fused"),
        }
    return _QD_KERNELS


def frac_to_qd(q: Fraction) -> tuple[float, float, float, float]:
    x0 = float(q)
    r1 = q - Fraction(x0)
    x1 = float(r1)
    r2 = r1 - Fraction(x1)
    x2 = float(r2)
    x3 = float(r2 - Fraction(x2))
    return x0, x1, x2, x3


def qd_to_frac(x0: float, x1: float, x2: float, x3: float) -> Fraction:
    return Fraction(float(x0)) + Fraction(float(x1)) + Fraction(float(x2)) + Fraction(float(x3))


def qd_solve_spd_system(
    S_qd: np.ndarray,
    rhs_qd: np.ndarray,
    *,
    use_gpu: bool = True,
    block_size: int = 24,
    throttle: HardwareThrottle | None = None,
) -> np.ndarray:
    """Solve `S x = rhs` for SPD `S` (`(4, n, n)`) and `rhs` (`(4, n)`) in 212-bit Quad-Double precision."""
    n = S_qd.shape[1]
    if use_gpu and has_cuda_qd212():
        ker = _get_qd_kernels()
        cp = ker["cp"]
        gov = throttle or DEFAULT_THROTTLE
        t0 = time.perf_counter()
        L = cp.asarray(np.ascontiguousarray(S_qd, dtype=np.float64))
        info = cp.zeros(1, dtype=cp.int32)
        for blk_idx, k0 in enumerate(range(0, n, block_size)):
            B = min(block_size, n - k0)
            k_end = k0 + B
            ker["chol_pan"]((1,), (256,), (L, np.int32(n), np.int32(k0), np.int32(k_end), info))
            rem = n - k_end
            if rem > 0:
                g = (rem + 7) // 8
                ker["chol_syrk"]((g, g), (8, 8), (L, np.int32(n), np.int32(k0), np.int32(B)))
            if (blk_idx & 3) == 3:
                gpu_duty_cycle_sleep(t0, gov)
                t0 = time.perf_counter()
        err = int(info.get()[0])
        if err != 0:
            raise np.linalg.LinAlgError(f"212-bit CUDA Cholesky failed at minor {err}")
        x = cp.asarray(np.ascontiguousarray(rhs_qd, dtype=np.float64))
        ker["cho_solve_1d"]((1,), (256,), (L, x, np.int32(n)))
        gpu_duty_cycle_sleep(t0, gov)
        return cp.asnumpy(x)

    # Software 240-bit fixed-point Cholesky/LDL^T fallback on CPU
    shift = 240
    S_int = [
        [
            int((qd_to_frac(*S_qd[:, i, j]).numerator << shift) // qd_to_frac(*S_qd[:, i, j]).denominator)
            for j in range(n)
        ]
        for i in range(n)
    ]
    b_int = [
        int((qd_to_frac(*rhs_qd[:, i]).numerator << shift) // qd_to_frac(*rhs_qd[:, i]).denominator)
        for i in range(n)
    ]
    L_int = [[(1 << shift) if i == j else 0 for j in range(n)] for i in range(n)]
    D_int = [0] * n
    for j in range(n):
        dj = S_int[j][j]
        for k in range(j):
            dj -= (D_int[k] * L_int[j][k] * L_int[j][k]) >> (2 * shift)
        if dj <= 0:
            raise np.linalg.LinAlgError(f"CPU 240-bit LDL^T failed at pivot {j}")
        D_int[j] = dj
        for i in range(j + 1, n):
            s = S_int[i][j]
            for k in range(j):
                s -= (D_int[k] * L_int[i][k] * L_int[j][k]) >> (2 * shift)
            L_int[i][j] = (s << shift) // dj
    y_int = list(b_int)
    for j in range(n):
        for i in range(j + 1, n):
            y_int[i] -= (L_int[i][j] * y_int[j]) >> shift
    x_int = [(y_int[j] << shift) // D_int[j] for j in range(n)]
    for j in range(n - 1, -1, -1):
        for i in range(j):
            x_int[i] -= (L_int[j][i] * x_int[j]) >> shift
    out = np.zeros((4, n), dtype=np.float64)
    for i in range(n):
        out[:, i] = frac_to_qd(Fraction(x_int[i], 1 << shift))
    return out
