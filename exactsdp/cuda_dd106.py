"""106-Bit Double-Double (`dd_real`, ~32 decimal digits) CUDA Engine with CPU Fallback.

Provides hardware `__fma_rn` 106-bit Double-Double linear algebra on NVIDIA GPUs
(tiled 16x16 GEMM, Schur-complement accumulation, fused panel Cholesky, and
triangular solves) governed by `ExactSDP`'s gentle duty-cycle throttle, with
automatic software Double-Double / exact fixed-point fallback on CPU-only hosts.
"""

from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

import numpy as np

from exactsdp.throttle import DEFAULT_THROTTLE, HardwareThrottle, gpu_duty_cycle_sleep

CUDA_DD_SRC = r"""
extern "C" {

struct dd_real {
    double hi;
    double lo;
};

__device__ __forceinline__ dd_real quick_two_sum(double a, double b) {
    double s = __dadd_rn(a, b);
    double e = __dsub_rn(b, __dsub_rn(s, a));
    return {s, e};
}

__device__ __forceinline__ dd_real two_sum(double a, double b) {
    double s = __dadd_rn(a, b);
    double v = __dsub_rn(s, a);
    double e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, v)), __dsub_rn(b, v));
    return {s, e};
}

__device__ __forceinline__ dd_real two_prod(double a, double b) {
    double p = __dmul_rn(a, b);
    double e = __fma_rn(a, b, -p);
    return {p, e};
}

__device__ __forceinline__ dd_real dd_add(dd_real a, dd_real b) {
    dd_real s = two_sum(a.hi, b.hi);
    double e = __dadd_rn(s.lo, __dadd_rn(a.lo, b.lo));
    return quick_two_sum(s.hi, e);
}

__device__ __forceinline__ dd_real dd_sub(dd_real a, dd_real b) {
    return dd_add(a, {-b.hi, -b.lo});
}

__device__ __forceinline__ dd_real dd_mul(dd_real a, dd_real b) {
    dd_real p = two_prod(a.hi, b.hi);
    p.lo = __fma_rn(a.hi, b.lo, __fma_rn(a.lo, b.hi, p.lo));
    return quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ dd_real dd_div(dd_real a, dd_real b) {
    double q1 = __ddiv_rn(a.hi, b.hi);
    dd_real r = dd_sub(a, dd_mul({q1, 0.0}, b));
    double q2 = __ddiv_rn(r.hi, b.hi);
    r = dd_sub(r, dd_mul({q2, 0.0}, b));
    double q3 = __ddiv_rn(r.hi, b.hi);
    dd_real s = quick_two_sum(q1, q2);
    return dd_add(s, {q3, 0.0});
}

__device__ __forceinline__ dd_real dd_sqrt(dd_real a) {
    if (a.hi <= 0.0) return {0.0, 0.0};
    double x = sqrt(a.hi);
    dd_real x2 = two_prod(x, x);
    double rem = __dadd_rn(__dsub_rn(a.hi, x2.hi), __dsub_rn(a.lo, x2.lo));
    double dx = __ddiv_rn(rem, __dmul_rn(2.0, x));
    return quick_two_sum(x, dx);
}

__global__ void dd_gemm_nn_kernel(
    const double* __restrict__ A_hi, const double* __restrict__ A_lo,
    const double* __restrict__ B_hi, const double* __restrict__ B_lo,
    double* __restrict__ C_hi, double* __restrict__ C_lo,
    int M, int N, int K
) {
    __shared__ double sA_hi[16][17];
    __shared__ double sA_lo[16][17];
    __shared__ double sB_hi[16][17];
    __shared__ double sB_lo[16][17];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    dd_real acc = {0.0, 0.0};

    for (int t = 0; t < K; t += 16) {
        int a_col = t + threadIdx.x;
        if (row < M && a_col < K) {
            int idx = row * K + a_col;
            sA_hi[threadIdx.y][threadIdx.x] = A_hi[idx];
            sA_lo[threadIdx.y][threadIdx.x] = A_lo[idx];
        } else {
            sA_hi[threadIdx.y][threadIdx.x] = 0.0;
            sA_lo[threadIdx.y][threadIdx.x] = 0.0;
        }
        int b_row = t + threadIdx.y;
        if (b_row < K && col < N) {
            int idx = b_row * N + col;
            sB_hi[threadIdx.y][threadIdx.x] = B_hi[idx];
            sB_lo[threadIdx.y][threadIdx.x] = B_lo[idx];
        } else {
            sB_hi[threadIdx.y][threadIdx.x] = 0.0;
            sB_lo[threadIdx.y][threadIdx.x] = 0.0;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = dd_add(acc, dd_mul({sA_hi[threadIdx.y][k], sA_lo[threadIdx.y][k]}, {sB_hi[k][threadIdx.x], sB_lo[k][threadIdx.x]}));
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        int out_idx = row * N + col;
        C_hi[out_idx] = acc.hi;
        C_lo[out_idx] = acc.lo;
    }
}

__global__ void dd_gemm_tn_kernel(
    const double* __restrict__ A_hi, const double* __restrict__ A_lo,
    const double* __restrict__ B_hi, const double* __restrict__ B_lo,
    double* __restrict__ C_hi, double* __restrict__ C_lo,
    int M, int N, int K
) {
    __shared__ double sA_hi[16][17];
    __shared__ double sA_lo[16][17];
    __shared__ double sB_hi[16][17];
    __shared__ double sB_lo[16][17];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    dd_real acc = {0.0, 0.0};

    for (int t = 0; t < K; t += 16) {
        int a_row = t + threadIdx.y;
        int a_col = blockIdx.y * 16 + threadIdx.x;
        if (a_row < K && a_col < M) {
            int idx = a_row * M + a_col;
            sA_hi[threadIdx.y][threadIdx.x] = A_hi[idx];
            sA_lo[threadIdx.y][threadIdx.x] = A_lo[idx];
        } else {
            sA_hi[threadIdx.y][threadIdx.x] = 0.0;
            sA_lo[threadIdx.y][threadIdx.x] = 0.0;
        }
        int b_row = t + threadIdx.y;
        if (b_row < K && col < N) {
            int idx = b_row * N + col;
            sB_hi[threadIdx.y][threadIdx.x] = B_hi[idx];
            sB_lo[threadIdx.y][threadIdx.x] = B_lo[idx];
        } else {
            sB_hi[threadIdx.y][threadIdx.x] = 0.0;
            sB_lo[threadIdx.y][threadIdx.x] = 0.0;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = dd_add(acc, dd_mul({sA_hi[k][threadIdx.y], sA_lo[k][threadIdx.y]}, {sB_hi[k][threadIdx.x], sB_lo[k][threadIdx.x]}));
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        int out_idx = row * N + col;
        C_hi[out_idx] = acc.hi;
        C_lo[out_idx] = acc.lo;
    }
}

__global__ void dd_chol_panel_fused(
    double* __restrict__ A_hi, double* __restrict__ A_lo, int n, int k0, int k_end, int* __restrict__ info
) {
    __shared__ dd_real inv_diag;
    __shared__ int bad;
    if (threadIdx.x == 0) bad = (*info != 0) ? 1 : 0;
    __syncthreads();
    if (bad) return;

    for (int k = k0; k < k_end; ++k) {
        if (threadIdx.x == 0) {
            int kk = k * n + k;
            dd_real d = {A_hi[kk], A_lo[kk]};
            if (d.hi <= 0.0) {
                *info = k + 1;
                bad = 1;
                inv_diag = {0.0, 0.0};
            } else {
                dd_real sq = dd_sqrt(d);
                A_hi[kk] = sq.hi;
                A_lo[kk] = sq.lo;
                inv_diag = dd_div({1.0, 0.0}, sq);
            }
        }
        __syncthreads();
        if (bad) return;

        for (int i = k + 1 + threadIdx.x; i < n; i += blockDim.x) {
            int ik = i * n + k;
            dd_real v = dd_mul({A_hi[ik], A_lo[ik]}, inv_diag);
            A_hi[ik] = v.hi;
            A_lo[ik] = v.lo;
        }
        __syncthreads();

        int rows = n - (k + 1);
        int cols = k_end - (k + 1);
        int total = rows * cols;
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            int r = idx / cols;
            int c = idx % cols;
            int i = (k + 1) + r;
            int j = (k + 1) + c;
            if (i >= j) {
                int ij = i * n + j;
                int ik = i * n + k;
                int jk = j * n + k;
                dd_real res = dd_sub({A_hi[ij], A_lo[ij]}, dd_mul({A_hi[ik], A_lo[ik]}, {A_hi[jk], A_lo[jk]}));
                A_hi[ij] = res.hi;
                A_lo[ij] = res.lo;
            }
        }
        __syncthreads();
    }
}

__global__ void dd_chol_trailing_syrk(
    double* __restrict__ A_hi, double* __restrict__ A_lo, int n, int k0, int B
) {
    __shared__ double sI_hi[16][33];
    __shared__ double sI_lo[16][33];
    __shared__ double sJ_hi[16][33];
    __shared__ double sJ_lo[16][33];

    if (blockIdx.y < blockIdx.x) return;
    int k_end = k0 + B;
    int i = k_end + blockIdx.y * 16 + threadIdx.y;
    int j = k_end + blockIdx.x * 16 + threadIdx.x;

    for (int p = threadIdx.x; p < B; p += 16) {
        int row_i = k_end + blockIdx.y * 16 + threadIdx.y;
        if (row_i < n) {
            sI_hi[threadIdx.y][p] = A_hi[row_i * n + (k0 + p)];
            sI_lo[threadIdx.y][p] = A_lo[row_i * n + (k0 + p)];
        } else {
            sI_hi[threadIdx.y][p] = 0.0;
            sI_lo[threadIdx.y][p] = 0.0;
        }
        int row_j = k_end + blockIdx.x * 16 + threadIdx.y;
        if (row_j < n) {
            sJ_hi[threadIdx.y][p] = A_hi[row_j * n + (k0 + p)];
            sJ_lo[threadIdx.y][p] = A_lo[row_j * n + (k0 + p)];
        } else {
            sJ_hi[threadIdx.y][p] = 0.0;
            sJ_lo[threadIdx.y][p] = 0.0;
        }
    }
    __syncthreads();

    if (i < n && j < n && i >= j) {
        dd_real sum = {0.0, 0.0};
        for (int p = 0; p < B; ++p) {
            sum = dd_add(sum, dd_mul({sI_hi[threadIdx.y][p], sI_lo[threadIdx.y][p]}, {sJ_hi[threadIdx.x][p], sJ_lo[threadIdx.x][p]}));
        }
        int ij = i * n + j;
        dd_real res = dd_sub({A_hi[ij], A_lo[ij]}, sum);
        A_hi[ij] = res.hi;
        A_lo[ij] = res.lo;
    }
}

__global__ void dd_cho_solve_1d_fused(
    const double* __restrict__ L_hi, const double* __restrict__ L_lo,
    double* __restrict__ x_hi, double* __restrict__ x_lo, int n
) {
    __shared__ dd_real xj_sh;
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x == 0) {
            dd_real diag = {L_hi[j * n + j], L_lo[j * n + j]};
            dd_real xj = dd_div({x_hi[j], x_lo[j]}, diag);
            x_hi[j] = xj.hi;
            x_lo[j] = xj.lo;
            xj_sh = xj;
        }
        __syncthreads();
        dd_real xj = xj_sh;
        for (int i = j + 1 + threadIdx.x; i < n; i += blockDim.x) {
            dd_real lij = {L_hi[i * n + j], L_lo[i * n + j]};
            dd_real res = dd_sub({x_hi[i], x_lo[i]}, dd_mul(lij, xj));
            x_hi[i] = res.hi;
            x_lo[i] = res.lo;
        }
        __syncthreads();
    }
    for (int j = n - 1; j >= 0; --j) {
        if (threadIdx.x == 0) {
            dd_real diag = {L_hi[j * n + j], L_lo[j * n + j]};
            dd_real xj = dd_div({x_hi[j], x_lo[j]}, diag);
            x_hi[j] = xj.hi;
            x_lo[j] = xj.lo;
            xj_sh = xj;
        }
        __syncthreads();
        dd_real xj = xj_sh;
        for (int i = threadIdx.x; i < j; i += blockDim.x) {
            dd_real lji = {L_hi[j * n + i], L_lo[j * n + i]};
            dd_real res = dd_sub({x_hi[i], x_lo[i]}, dd_mul(lji, xj));
            x_hi[i] = res.hi;
            x_lo[i] = res.lo;
        }
        __syncthreads();
    }
}

} // extern "C"
"""

_DD_KERNELS: dict[str, Any] | None = None


def has_cuda_dd106() -> bool:
    try:
        import cupy as cp  # type: ignore

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _get_dd_kernels() -> dict[str, Any]:
    global _DD_KERNELS
    if _DD_KERNELS is None:
        import cupy as cp  # type: ignore

        mod = cp.RawModule(code=CUDA_DD_SRC)
        _DD_KERNELS = {
            "cp": cp,
            "gemm_nn": mod.get_function("dd_gemm_nn_kernel"),
            "gemm_tn": mod.get_function("dd_gemm_tn_kernel"),
            "chol_pan": mod.get_function("dd_chol_panel_fused"),
            "chol_syrk": mod.get_function("dd_chol_trailing_syrk"),
            "cho_solve_1d": mod.get_function("dd_cho_solve_1d_fused"),
        }
    return _DD_KERNELS


def frac_to_dd(q: Fraction) -> tuple[float, float]:
    hi = float(q)
    lo = float(q - Fraction(hi))
    return hi, lo


def dd_to_frac(hi: float, lo: float) -> Fraction:
    return Fraction(float(hi)) + Fraction(float(lo))


def dd_gemm_nn_host_or_gpu(
    A_hi: np.ndarray,
    A_lo: np.ndarray,
    B_hi: np.ndarray,
    B_lo: np.ndarray,
    *,
    use_gpu: bool = True,
    throttle: HardwareThrottle | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `C = A @ B` in 106-bit Double-Double precision on GPU (or software fallback on CPU)."""
    M, K = A_hi.shape
    K2, N = B_hi.shape
    assert K == K2
    if use_gpu and has_cuda_dd106():
        ker = _get_dd_kernels()
        cp = ker["cp"]
        t0 = time.perf_counter()
        dAh = cp.asarray(np.ascontiguousarray(A_hi, dtype=np.float64))
        dAl = cp.asarray(np.ascontiguousarray(A_lo, dtype=np.float64))
        dBh = cp.asarray(np.ascontiguousarray(B_hi, dtype=np.float64))
        dBl = cp.asarray(np.ascontiguousarray(B_lo, dtype=np.float64))
        dCh = cp.empty((M, N), dtype=cp.float64)
        dCl = cp.empty((M, N), dtype=cp.float64)
        grid = ((N + 15) // 16, (M + 15) // 16)
        ker["gemm_nn"](grid, (16, 16), (dAh, dAl, dBh, dBl, dCh, dCl, np.int32(M), np.int32(N), np.int32(K)))
        gpu_duty_cycle_sleep(t0, throttle or DEFAULT_THROTTLE)
        return cp.asnumpy(dCh), cp.asnumpy(dCl)

    # Exact rational / fixed-point CPU fallback
    C_hi = np.zeros((M, N), dtype=np.float64)
    C_lo = np.zeros((M, N), dtype=np.float64)
    A_q = [[dd_to_frac(A_hi[i, k], A_lo[i, k]) for k in range(K)] for i in range(M)]
    B_q = [[dd_to_frac(B_hi[k, j], B_lo[k, j]) for j in range(N)] for k in range(K)]
    for i in range(M):
        for j in range(N):
            acc = sum((A_q[i][k] * B_q[k][j] for k in range(K)), Fraction(0, 1))
            C_hi[i, j], C_lo[i, j] = frac_to_dd(acc)
    return C_hi, C_lo


def dd_solve_spd_system(
    S_hi: np.ndarray,
    S_lo: np.ndarray,
    rhs_hi: np.ndarray,
    rhs_lo: np.ndarray,
    *,
    use_gpu: bool = True,
    block_size: int = 32,
    throttle: HardwareThrottle | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve `S x = rhs` for SPD `S` in 106-bit Double-Double precision on CUDA (or CPU fallback)."""
    n = S_hi.shape[0]
    if use_gpu and has_cuda_dd106():
        ker = _get_dd_kernels()
        cp = ker["cp"]
        gov = throttle or DEFAULT_THROTTLE
        t0 = time.perf_counter()
        Lh = cp.asarray(np.ascontiguousarray(S_hi, dtype=np.float64))
        Ll = cp.asarray(np.ascontiguousarray(S_lo, dtype=np.float64))
        info = cp.zeros(1, dtype=cp.int32)
        for blk_idx, k0 in enumerate(range(0, n, block_size)):
            B = min(block_size, n - k0)
            k_end = k0 + B
            ker["chol_pan"]((1,), (256,), (Lh, Ll, np.int32(n), np.int32(k0), np.int32(k_end), info))
            rem = n - k_end
            if rem > 0:
                g = (rem + 15) // 16
                ker["chol_syrk"]((g, g), (16, 16), (Lh, Ll, np.int32(n), np.int32(k0), np.int32(B)))
            if (blk_idx & 3) == 3:
                gpu_duty_cycle_sleep(t0, gov)
                t0 = time.perf_counter()
        err = int(info.get()[0])
        if err != 0:
            raise np.linalg.LinAlgError(f"106-bit CUDA Cholesky failed at minor {err}")
        xh = cp.asarray(np.ascontiguousarray(rhs_hi, dtype=np.float64))
        xl = cp.asarray(np.ascontiguousarray(rhs_lo, dtype=np.float64))
        ker["cho_solve_1d"]((1,), (256,), (Lh, Ll, xh, xl, np.int32(n)))
        gpu_duty_cycle_sleep(t0, gov)
        return cp.asnumpy(xh), cp.asnumpy(xl)

    # Software 112-bit fixed-point Cholesky/LDL^T fallback on CPU
    shift = 112
    S_int = [
        [
            int(((dd_to_frac(S_hi[i, j], S_lo[i, j])).numerator << shift) // (dd_to_frac(S_hi[i, j], S_lo[i, j])).denominator)
            for j in range(n)
        ]
        for i in range(n)
    ]
    b_int = [
        int(((dd_to_frac(rhs_hi[i], rhs_lo[i])).numerator << shift) // (dd_to_frac(rhs_hi[i], rhs_lo[i])).denominator)
        for i in range(n)
    ]
    L_int = [[(1 << shift) if i == j else 0 for j in range(n)] for i in range(n)]
    D_int = [0] * n
    for j in range(n):
        dj = S_int[j][j]
        for k in range(j):
            dj -= (D_int[k] * L_int[j][k] * L_int[j][k]) >> (2 * shift)
        if dj <= 0:
            raise np.linalg.LinAlgError(f"CPU 112-bit LDL^T failed at pivot {j}")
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
    xh = np.zeros(n, dtype=np.float64)
    xl = np.zeros(n, dtype=np.float64)
    for i in range(n):
        xh[i], xl[i] = frac_to_dd(Fraction(x_int[i], 1 << shift))
    return xh, xl
