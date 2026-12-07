"""Nonbinary Error-Correcting Codes `A_q(n, d)` (`q >= 3`) on `ExactSDP` / `KernelSDP`.

Implements a unified family of pure-integer semidefinite programming hierarchies
for unrestricted `q`-ary codes `C subseteq [q]^n` of minimum Hamming distance `d`:
  - `"GST"`: Gijswijt-Schrijver-Tanaka (*J. Combin. Theory Ser. A* 113:1719-1731, 2006)
             3-codeword Terwilliger bound (`M_{2,empty}` + `M_{3,{v_1}}`).
  - `"B3+"`: `"GST"` strengthened with first-principles multi-block mixed-alphabet
             constant-composition fiber, clique, and `(z, s)`-shortened subcode cuts on `Omega_{<= 3}`.
  - `"LPS"`: Litjens-Polak-Schrijver (*Designs, Codes and Cryptography* 84:87-100, 2017)
             unconditioned quadruple bound (`M_{4,empty}` on `C_2^d x C_2^d`).
  - `"B4"` : Anchor-conditioned quadruple hierarchy (`M_{2,empty}` + `B_1`-isotypic blocks of `M_{4,empty}`
             + `M_{3,{v_1}}` + `M_{4,{v_1,v_2}}` with exact `+-1` pair-swap involution splitting).
  - `"B4+"`: `"B4"` strengthened with multi-block mixed-alphabet constant-composition fiber,
             pair-clique, and shortened subcode cutting planes across `Omega_2, Omega_3, Omega_4`
             (supports optional selective anchor set `anchor_t_set` for large `n` up to `16`).
  - `"A4"` / `"A4+"`: Full conditioned quadruple hierarchy combining all blocks of `"LPS"` (`M_{4,empty}`)
             with `"B4"` / `"B4+"` and common-nullspace principal-submatrix reduction.
"""

from __future__ import annotations

import functools
import itertools
import math
from fractions import Fraction
from typing import Iterable, Literal

import numpy as np

from exactsdp.domains.constant_weight import (
    PolyDict,
    _apply_col_op,
    _apply_row_op,
    _base_P_lambda,
    _finalize_psd_blocks,
    enumerate_partitions,
    enumerate_semistandard_row_counts,
    gijswijt_poly_m2,
)
from exactsdp.ir import ExactBlockSDP, LinearCutSpec, PSDBlockSpec, VarSpec

QaryLevel = Literal["GST", "B3+", "LPS", "B4", "B4+", "A4", "A4+"]

# ---------------------------------------------------------------------------
# Canonical ordering of the 15 Bell set partitions of `{0, 1, 2, 3}`
# ---------------------------------------------------------------------------
# Indices 0..4 have `0` and `1` in the SAME block (Block B: `w_0 == w_1 == 0`):
#   0: {{0,1,2,3}}       <-> LPS 1234
#   1: {{0,1,2},{3}}     <-> LPS 123,4
#   2: {{0,1,3},{2}}     <-> LPS 124,3
#   3: {{0,1},{2,3}}     <-> LPS 12,34
#   4: {{0,1},{2},{3}}   <-> LPS 12,3,4
# Indices 5..14 have `0` and `1` in DIFFERENT blocks (Block A: `w_0 = 0, w_1 = 1`):
#   5: {{0,2,3},{1}}     <-> LPS 134,2
#   6: {{0,2},{1,3}}     <-> LPS 13,24
#   7: {{0,2},{1},{3}}   <-> LPS 13,2,4
#   8: {{0,3},{1,2}}     <-> LPS 14,23
#   9: {{0},{1,2,3}}     <-> LPS 1,234
#  10: {{0},{1,2},{3}}   <-> LPS 1,23,4
#  11: {{0,3},{1},{2}}   <-> LPS 14,2,3
#  12: {{0},{1,3},{2}}   <-> LPS 1,24,3
#  13: {{0},{1},{2,3}}   <-> LPS 1,2,34
#  14: {{0},{1},{2},{3}} <-> LPS 1,2,3,4  (present iff q >= 4)

PARTS_15: tuple[tuple[tuple[int, ...], ...], ...] = tuple(
    tuple(sorted(tuple(sorted(blk)) for blk in p))
    for p in (
        ((0, 1, 2, 3),),
        ((0, 1, 2), (3,)),
        ((0, 1, 3), (2,)),
        ((0, 1), (2, 3)),
        ((0, 1), (2,), (3,)),
        ((0, 2, 3), (1,)),
        ((0, 2), (1, 3)),
        ((0, 2), (1,), (3,)),
        ((0, 3), (1, 2)),
        ((0,), (1, 2, 3)),
        ((0,), (1, 2), (3,)),
        ((0, 3), (1,), (2,)),
        ((0,), (1, 3), (2,)),
        ((0,), (1,), (2, 3)),
        ((0,), (1,), (2,), (3,)),
    )
)

PAIRS_6: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _part_diff_masks() -> tuple[tuple[int, ...], ...]:
    out = []
    for p in PARTS_15:
        b_of = {x: bi for bi, blk in enumerate(p) for x in blk}
        out.append(tuple(1 if b_of[a] != b_of[b] else 0 for a, b in PAIRS_6))
    return tuple(out)


PART_DIFF_6 = _part_diff_masks()


@functools.lru_cache(maxsize=None)
def _s4_perm_maps(num_parts: int) -> tuple[tuple[int, ...], ...]:
    pts = PARTS_15[:num_parts]
    p_idx = {p: i for i, p in enumerate(pts)}
    maps = []
    for perm in itertools.permutations(range(4)):
        mp = [0] * num_parts
        for i, p in enumerate(pts):
            np_p = tuple(sorted(tuple(sorted(perm[x] for x in blk)) for blk in p))
            mp[p_idx[np_p]] = i
        maps.append(tuple(mp))
    return tuple(maps)


def canon_orb3(b0: int, c01: int, c02: int, c12: int, a2: int) -> tuple[int, tuple[int, int, int], int]:
    """Canonical `S_3`-invariant 3-word orbit `(n_{012}, sorted(n_{01,2}, n_{02,1}, n_{12,0}), n_{0,1,2})`."""
    if c01 > c02:
        c01, c02 = c02, c01
    if c02 > c12:
        c02, c12 = c12, c02
    if c01 > c02:
        c01, c02 = c02, c01
    return (b0, (c01, c02, c12), a2)


def canon_orb4(vec: tuple[int, ...], num_parts: int) -> tuple[int, ...]:
    return min(tuple(vec[p] for p in mp) for mp in _s4_perm_maps(num_parts))


def orbit_from_part_counts(vec: tuple[int, ...], d: int, num_parts: int) -> tuple | None:
    """Classify a `num_parts`-tuple of column partition counts into `("1",)`, `("2", t)`, `("3", ...)`, or `("4", ...)`."""
    dists = [0] * 6
    for idx, cnt in enumerate(vec):
        if cnt:
            dm = PART_DIFF_6[idx]
            dists[0] += cnt * dm[0]
            dists[1] += cnt * dm[1]
            dists[2] += cnt * dm[2]
            dists[3] += cnt * dm[3]
            dists[4] += cnt * dm[4]
            dists[5] += cnt * dm[5]
    for dv in dists:
        if 0 < dv < d:
            return None

    # Determine distinct words among {0, 1, 2, 3}
    # Pair indices: (0,1)->0, (0,2)->1, (0,3)->2, (1,2)->3, (1,3)->4, (2,3)->5
    d_mat = (
        (0, dists[0], dists[1], dists[2]),
        (dists[0], 0, dists[3], dists[4]),
        (dists[1], dists[3], 0, dists[5]),
        (dists[2], dists[4], dists[5], 0),
    )
    reps = [0]
    for w in (1, 2, 3):
        if all(d_mat[r][w] > 0 for r in reps):
            reps.append(w)

    sz = len(reps)
    if sz == 1:
        return ("1",)
    if sz == 2:
        return ("2", d_mat[reps[0]][reps[1]])
    if sz == 3:
        i0, i1, i2 = reps
        # Project each partition `p` onto `{i0, i1, i2}`:
        b0 = c01 = c02 = c12 = a2 = 0
        for idx, cnt in enumerate(vec):
            if not cnt:
                continue
            p = PARTS_15[idx]
            b_of = {x: bi for bi, blk in enumerate(p) for x in blk}
            e01 = b_of[i0] == b_of[i1]
            e02 = b_of[i0] == b_of[i2]
            e12 = b_of[i1] == b_of[i2]
            if e01 and e02:
                b0 += cnt
            elif e01:
                c01 += cnt
            elif e02:
                c02 += cnt
            elif e12:
                c12 += cnt
            else:
                a2 += cnt
        return ("3", canon_orb3(b0, c01, c02, c12, a2))
    return ("4", canon_orb4(vec, num_parts))


# ---------------------------------------------------------------------------
# Pure-Integer Krawtchouk & Multi-Block Mixed-Alphabet Fiber Bounds
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def krawtchouk_qary_int(q: int, n: int, k: int, x: int) -> int:
    """Exact integer `q`-ary Krawtchouk polynomial `K_k^{(q)}(x; n)`."""
    qm1 = q - 1
    total = 0
    for j in range(k + 1):
        if j <= x and (k - j) <= (n - x):
            term = math.comb(x, j) * math.comb(n - x, k - j) * (qm1 ** (k - j))
            total = total - term if (j & 1) else total + term
    return total


@functools.lru_cache(maxsize=None)
def beta_binary_terwilliger_int(m: int, i: int, j: int, k: int, t: int) -> int:
    """Exact symmetric integer coefficient `beta_{i, j, k}^{m, t}` (Gijswijt thesis Eq. 1092)."""
    if not (0 <= k <= i <= m - k and 0 <= k <= j <= m - k):
        return 0
    u_lo = max(t, k)
    u_hi = min(i, j, m - k)
    total = 0
    for u in range(u_lo, u_hi + 1):
        term = math.comb(u, t) * math.comb(m - 2 * k, u - k) * math.comb(m - k - u, i - u) * math.comb(m - k - u, j - u)
        total = total - term if ((u - t) & 1) else total + term
    return total


@functools.lru_cache(maxsize=None)
def alpha_qary_terwilliger_int(q: int, n: int, i: int, j: int, t: int, p: int, a: int, k: int) -> int:
    """Exact integer `(q-1)^{(i+j)/2} * alpha(i, j, t, p, a, k)` for `M_{3,{v_1}}` (`0 <= a <= k <= i, j <= n+a-k`)."""
    if t < a or i < k or j < k or i > n + a - k or j > n + a - k:
        return 0
    bv = beta_binary_terwilliger_int(n - a, i - a, j - a, k - a, t - a)
    if bv == 0:
        return 0
    g_lo = max(0, p - (t - a))
    g_hi = min(a, p)
    s_val = 0
    qm2 = q - 2
    for g in range(g_lo, g_hi + 1):
        e_qm2 = t - a - p + g
        pw = 1 if e_qm2 == 0 else (qm2**e_qm2)
        term = math.comb(a, g) * math.comb(t - a, p - g) * pw
        s_val = s_val - term if ((a - g) & 1) else s_val + term
    if s_val == 0:
        return 0
    return bv * ((q - 1) ** (i + j - t)) * s_val


def _finalize_qary_blocks(
    blocks: list[PSDBlockSpec],
    vars_spec: list[VarSpec],
) -> list[PSDBlockSpec]:
    """Exact modular `GF(2^61 - 1)` row-basis pruning + integer GCD reduction + geometric scaling.

    Unlike float64 Gram-Schmidt, modular Gaussian elimination over `p = 2^61 - 1` never suffers
    from dynamic-range cancellation when unnormalized Terwilliger rows span `1` to `10^{20}`,
    while still removing exact algebraic linear dependencies on `D0_` blocks in `< 1 ms`.
    """
    MOD_P = (1 << 61) - 1  # Mersenne prime 2305843009213693951
    n_vars = len(vars_spec)
    rng = np.random.default_rng(20261207)
    rand_x_mod = [
        [int(v) for v in rng.integers(1, 10**15, size=n_vars, dtype=np.int64)],
        [int(v) for v in rng.integers(1, 10**15, size=n_vars, dtype=np.int64)],
    ]

    final_blocks: list[PSDBlockSpec] = []
    seen_sigs: set[tuple] = set()

    for blk in blocks:
        dim = blk.dim
        if dim == 0:
            continue
        full: list[list[dict[int, Fraction]]] = [[{} for _ in range(dim)] for _ in range(dim)]
        is_homog = True
        has_any = False
        for cj in range(dim):
            base = (cj * (cj + 1)) // 2
            for ri in range(cj + 1):
                cell = {vid: qv for vid, qv in blk.upper_tri[base + ri].items() if qv != 0}
                if cell:
                    has_any = True
                    if -1 in cell:
                        is_homog = False
                    full[ri][cj] = cell
                    if ri != cj:
                        full[cj][ri] = cell
        if not has_any:
            continue

        keep_rows: list[int] = list(range(dim))
        if dim >= 2 and is_homog:
            # Build `(2 * dim) x dim` matrix over `GF(MOD_P)` (`col j` across both random evaluations)
            n_r = 2 * dim
            cols_mod: list[list[int]] = [[0] * n_r for _ in range(dim)]
            for k_s, rx in enumerate(rand_x_mod):
                off = k_s * dim
                for r in range(dim):
                    for c in range(r, dim):
                        cell = full[r][c]
                        if cell:
                            acc = 0
                            for vid, qv in cell.items():
                                num = qv.numerator % MOD_P
                                if qv.denominator != 1:
                                    num = (num * pow(qv.denominator % MOD_P, MOD_P - 2, MOD_P)) % MOD_P
                                acc = (acc + num * rx[vid]) % MOD_P
                            cols_mod[c][off + r] = acc
                            if r != c:
                                cols_mod[r][off + c] = acc

            # Incremental row-pivot basis selection on `cols_mod[0..dim-1]`
            pivots: list[tuple[int, list[int]]] = []  # (pivot_row_idx, monic_vec)
            basis_rows: list[int] = []
            for c in range(dim):
                vec = list(cols_mod[c])
                for p_idx, p_vec in pivots:
                    fac = vec[p_idx]
                    if fac:
                        for idx_v in range(p_idx, n_r):
                            vec[idx_v] = (vec[idx_v] - fac * p_vec[idx_v]) % MOD_P
                nz_idx = next((idx_v for idx_v, val in enumerate(vec) if val != 0), None)
                if nz_idx is not None:
                    inv_pv = pow(vec[nz_idx], MOD_P - 2, MOD_P)
                    for idx_v in range(nz_idx, n_r):
                        vec[idx_v] = (vec[idx_v] * inv_pv) % MOD_P
                    pivots.append((nz_idx, vec))
                    basis_rows.append(c)
            if not basis_rows:
                continue
            keep_rows = basis_rows

        new_dim = len(keep_rows)
        g_int = 0
        if is_homog:
            for ri in range(new_dim):
                r_old = keep_rows[ri]
                for rj in range(ri, new_dim):
                    c_old = keep_rows[rj]
                    for qv in full[r_old][c_old].values():
                        if qv.denominator != 1:
                            g_int = 1
                            break
                        g_int = math.gcd(g_int, abs(qv.numerator))
                    if g_int == 1:
                        break
                if g_int == 1:
                    break
        if g_int <= 0:
            g_int = 1

        new_blk = PSDBlockSpec.empty(blk.tag, new_dim)
        sig_cells: list[tuple] = []
        for cj in range(new_dim):
            c_old = keep_rows[cj]
            for ri in range(cj + 1):
                r_old = keep_rows[ri]
                cell = full[r_old][c_old]
                if cell:
                    if g_int > 1:
                        ncell = {vid: Fraction(qv.numerator // g_int, 1) for vid, qv in cell.items()}
                    else:
                        ncell = dict(cell)
                    new_blk.upper_tri[(cj * (cj + 1)) // 2 + ri] = ncell
                    sig_cells.append(tuple(sorted(ncell.items())))
                else:
                    sig_cells.append(())

        sig = (new_dim, tuple(sig_cells))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        if blk.d_scale is not None and new_dim == dim:
            inv_sqrt_g = 1.0 / math.sqrt(float(g_int)) if g_int > 1 else 1.0
            new_blk.d_scale = [s * inv_sqrt_g for s in blk.d_scale]
        else:
            d_sc: list[float] = []
            for ri in range(new_dim):
                diag_cell = new_blk.upper_tri[(ri * (ri + 1)) // 2 + ri]
                nrm = sum(
                    abs(float(qv)) * (1.0 if vid == -1 else vars_spec[vid].solver_scale)
                    for vid, qv in diag_cell.items()
                )
                if nrm <= 1e-30:
                    for cj in range(new_dim):
                        a, b = (ri, cj) if ri <= cj else (cj, ri)
                        c_cell = new_blk.upper_tri[(b * (b + 1)) // 2 + a]
                        nrm = max(
                            nrm,
                            sum(
                                abs(float(qv)) * (1.0 if vid == -1 else vars_spec[vid].solver_scale)
                                for vid, qv in c_cell.items()
                            ),
                        )
                d_sc.append(math.sqrt(max(1e-12, nrm)))
            new_blk.d_scale = d_sc
        final_blocks.append(new_blk)
    return final_blocks


def min_binom2_sum_int(num_bins: int, total_items: int) -> int:
    """Exact minimum of `sum_{i=1}^{num_bins} comb(n_i, 2)` subject to `sum n_i == total_items`, `n_i in Z_{>=0}`."""
    if total_items <= 1 or num_bins <= 0:
        return 0
    quo, rem = divmod(total_items, num_bins)
    return (num_bins - rem) * (quo * (quo - 1) // 2) + rem * ((quo + 1) * quo // 2)


@functools.lru_cache(maxsize=None)
def qary_fp_ub_int(q: int, n: int, d: int) -> int:
    """First-principles recursive integer upper bound on `A_q(n, d)` via Plotkin column convexity and shortening."""
    if n <= 0:
        return 1
    if d <= 1:
        return q**n
    if d == 2:
        return q ** (n - 1)
    if d > n:
        return 1
    if d == n:
        return q
    ub = q * qary_fp_ub_int(q, n - 1, d)
    if q * d > (q - 1) * n:
        # Exact integer column-pair convexity (Polak 2016 Prop. 1.1)
        plotkin_rat = (q * d) // (q * d - (q - 1) * n)
        ub = min(ub, plotkin_rat)
        for M in range(2, ub + 1):
            lhs = (M * (M - 1) // 2) * (n - d)
            rhs = n * min_binom2_sum_int(q, M)
            if lhs < rhs:
                ub = M - 1
                break
    return ub


def mixed_fiber_concavity_ub_int(
    blocks: tuple[tuple[int, tuple[int, ...], int, int], ...],
    n_tot: int,
    d: int,
    max_k: int = 256,
) -> int:
    """Exact integer multi-block mixed-alphabet constant-composition Plotkin/variance bound.

    Each block in `blocks` is `(m_b, fixed_counts, u_new, q_new)` where:
      - `m_b` is block length (`sum(fixed_counts) + u_new == m_b`),
      - `fixed_counts` are counts of anchor-singleton letters on `I_b`,
      - `u_new` is total count of letters from the `q_new` fresh symbols on `I_b` (`u_new == 0` if `q_new == 0`).
    """
    # Maximum possible distance between ANY two words in this fiber:
    max_pair_agree_min = 0
    for m_b, f_cnts, u_new, q_new in blocks:
        if m_b <= 0:
            continue
        # Lower bound on agreement between 2 words on block `b`:
        ag_b = max([0] + [2 * c - m_b for c in f_cnts])
        if q_new == 1:
            ag_b = max(ag_b, 2 * u_new - m_b)
        max_pair_agree_min += ag_b
    if n_tot - max_pair_agree_min < d:
        return 1

    for K in range(2, max_k + 1):
        min_agree = 0
        for m_b, f_cnts, u_new, q_new in blocks:
            for c in f_cnts:
                if c > 0:
                    min_agree += min_binom2_sum_int(m_b, K * c)
            if u_new > 0 and q_new >= 1:
                min_agree += min_binom2_sum_int(q_new * m_b, K * u_new)
        if (K * (K - 1) // 2) * (n_tot - d) < min_agree:
            return K - 1
    return 10**9


def _canon_mixed_blocks(
    blocks: Iterable[tuple[int, tuple[int, ...], int, int]],
) -> tuple[tuple[int, tuple[int, ...], int, int], ...]:
    out = []
    for m_b, f_cnts, u_new, q_new in blocks:
        if m_b <= 0:
            continue
        if q_new == 0 and u_new > 0:
            return ((-1, (), 0, 0),)
        # When `q_new == 1`, the single fresh letter behaves identically to a fixed letter!
        if q_new == 1:
            fc = list(f_cnts) + ([u_new] if u_new > 0 else [])
            u_n, q_n = 0, 0
        else:
            fc = [c for c in f_cnts if c > 0]
            u_n, q_n = u_new, (q_new if u_new > 0 else 0)
        # If one fixed letter occupies all `m_b` coordinates, two words agree on all `m_b` coordinates
        # (contributes 0 distance on block `b`, so we can drop block `b` while reducing `n_tot` by `m_b`!).
        if len(fc) == 1 and fc[0] == m_b and u_n == 0:
            continue
        fc.sort(reverse=True)
        out.append((m_b, tuple(fc), u_n, q_n))
    out.sort(reverse=True)
    return tuple(out)


@functools.lru_cache(maxsize=None)
def mixed_fiber_ub_int(
    canon_blocks: tuple[tuple[int, tuple[int, ...], int, int], ...],
    d: int,
    depth: int = 2,
    cap: int = 128,
) -> int:
    """100% first-principles recursive integer upper bound on a multi-block mixed-alphabet fiber."""
    if canon_blocks == ((-1, (), 0, 0),):
        return 0
    if not canon_blocks or cap <= 1:
        return 1
    n_eff = sum(b[0] for b in canon_blocks)
    if n_eff < d:
        return 1

    ub = mixed_fiber_concavity_ub_int(canon_blocks, n_eff, d, max_k=min(cap, 128))
    if ub <= 1:
        return ub

    # Sub-block projection: if all blocks except `idx` have total length `< d` (or max distance `< d`),
    # project onto block `idx` with reduced minimum distance!
    if len(canon_blocks) >= 2:
        max_d_each = []
        for m_b, f_cnts, u_new, q_new in canon_blocks:
            min_ag = max([0] + [2 * c - m_b for c in f_cnts])
            max_d_each.append(m_b - min_ag)
        tot_max_d = sum(max_d_each)
        for idx, b_keep in enumerate(canon_blocks):
            other_d = tot_max_d - max_d_each[idx]
            if other_d < d:
                ub = min(ub, mixed_fiber_ub_int(_canon_mixed_blocks((b_keep,)), d - other_d, depth=min(depth, 2), cap=min(ub, cap)))

    if depth > 0 and ub > 1:
        # Branch / double-count on up to the first 3 active blocks
        for idx in range(min(len(canon_blocks), 3)):
            m_b, f_cnts, u_new, q_new = canon_blocks[idx]
            # 1. Fix one of the `f_cnts` symbols at a coordinate of block `idx`
            seen_c = set()
            for ci, c_val in enumerate(f_cnts):
                if c_val <= 0 or c_val in seen_c:
                    continue
                seen_c.add(c_val)
                nf = list(f_cnts)
                nf[ci] = c_val - 1
                nb = list(canon_blocks)
                nb[idx] = (m_b - 1, tuple(nf), u_new, q_new)
                sub_cap = (ub * c_val + m_b - 1) // m_b
                sub = mixed_fiber_ub_int(_canon_mixed_blocks(nb), d, depth - 1, cap=min(128, sub_cap))
                ub = min(ub, (m_b * sub) // c_val)
            # 2. Fix a specific fresh symbol from `{beta_1, ..., beta_{q_new}}` at a coordinate of block `idx`:
            if u_new > 0 and q_new >= 2:
                nb = list(canon_blocks)
                nb[idx] = (m_b - 1, f_cnts, u_new - 1, q_new)
                sub_cap = (ub * u_new + q_new * m_b - 1) // (q_new * m_b)
                sub = mixed_fiber_ub_int(_canon_mixed_blocks(nb), d, depth - 1, cap=min(128, sub_cap))
                ub = min(ub, (q_new * m_b * sub) // u_new)
    return ub


# ---------------------------------------------------------------------------
# Gijswijt Polynomial Helpers for `m = 3` and Exact Row-Swap Involution
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def gijswijt_states_and_polys(
    m: int,
    lam: tuple[int, ...],
) -> tuple[tuple[tuple[tuple[int, ...], ...], ...], tuple[PolyDict, ...]]:
    """Precompute `(ssyt_list, row_op_polys)` for shape `lam` over `m` symbols."""
    ssyt = tuple(enumerate_semistandard_row_counts(lam, m))
    if not lam:
        return ssyt, ({(0,) * (m * m): 1},)
    base = _base_P_lambda(m, lam)
    h = len(lam)
    out: list[PolyDict] = []
    for tau in ssyt:
        p = base
        for j in range(min(m - 1, h) - 1, -1, -1):
            for i in range(j + 1, m):
                cnt = tau[j][i]
                if cnt > 0:
                    for _ in range(cnt):
                        p = _apply_row_op(p, m, i, j)
                    fac = math.factorial(cnt)
                    p = {ek: cv // fac for ek, cv in p.items() if cv != 0}
        out.append(p)
    return ssyt, tuple(out)


@functools.lru_cache(maxsize=None)
def gijswijt_cell_poly(
    m: int,
    lam: tuple[int, ...],
    bi: int,
    bj: int,
) -> PolyDict:
    """Exact integer Gijswijt polynomial `p_{tau_bi, tau_bj}(X) / (|C_lam| prod (k!)^{lam_k - lam_{k+1}})`."""
    ssyt, row_polys = gijswijt_states_and_polys(m, lam)
    if not lam:
        return {(0,) * (m * m): 1}
    p = row_polys[bi]
    sigma = ssyt[bj]
    h = len(sigma)
    for j in range(min(m - 1, h) - 1, -1, -1):
        for i in range(j + 1, m):
            cnt = sigma[j][i]
            if cnt > 0:
                for _ in range(cnt):
                    p = _apply_col_op(p, m, j, i)
                fac = math.factorial(cnt)
                p = {ek: cv // fac for ek, cv in p.items() if cv != 0}
    return p


@functools.lru_cache(maxsize=None)
def m3_swap01_involution(lam: tuple[int, ...]) -> tuple[tuple[Fraction, ...], ...]:
    """Exact rational involution matrix `Q` (`Q^2 = I`) on `T_{lam, 3}` induced by swapping symbol `0 <-> 1`.

    In `row_polys[bi] = u_{tau_bi}(X)`, row `r` of the `3 x 3` indeterminate matrix `X` corresponds to
    basis vector `B(r)` in `[e_0, e_1, sum_{a>=2} e_a]`. Transposing symbols `0 <-> 1` therefore swaps
    row `0` and row `1` of `X` (`x_{0, c} <-> x_{1, c}` for `c = 0, 1, 2`), inducing the linear involution
    `u_{tau_j}(swap_01(X)) = sum_i Q_{i, j} u_{tau_i}(X)` with `Q^2 = I`.
    """
    ssyt, row_polys = gijswijt_states_and_polys(3, lam)
    dim = len(ssyt)
    if dim == 0:
        return ()
    if not lam:
        return ((Fraction(1, 1),),)

    def _swap_x_rows_01(poly: PolyDict) -> PolyDict:
        out: PolyDict = {}
        for ex, cv in poly.items():
            # `ex` is length 9: row 0 is ex[0..2], row 1 is ex[3..5], row 2 is ex[6..8]
            nex = (ex[3], ex[4], ex[5], ex[0], ex[1], ex[2], ex[6], ex[7], ex[8])
            out[nex] = cv
        return out

    swapped = [_swap_x_rows_01(rp) for rp in row_polys]
    all_keys = sorted({k for rp in row_polys for k in rp} | {k for sp in swapped for k in sp})
    key_idx = {k: idx for idx, k in enumerate(all_keys)}
    # Solve `A * Q = B_swapped` over `Fraction` where col `j` of `A` is `row_polys[j]`
    n_rows = len(all_keys)
    aug = [[Fraction(0, 1)] * (2 * dim) for _ in range(n_rows)]
    for j in range(dim):
        for k, cv in row_polys[j].items():
            aug[key_idx[k]][j] = Fraction(cv, 1)
        for k, cv in swapped[j].items():
            aug[key_idx[k]][dim + j] = Fraction(cv, 1)

    piv_row = 0
    for col in range(dim):
        sel = None
        for r in range(piv_row, n_rows):
            if aug[r][col] != 0:
                sel = r
                break
        if sel is None:
            raise AssertionError(f"Linearly dependent Gijswijt polynomials for lam={lam}")
        aug[piv_row], aug[sel] = aug[sel], aug[piv_row]
        pv = aug[piv_row][col]
        aug[piv_row] = [x / pv for x in aug[piv_row]]
        for r in range(n_rows):
            if r != piv_row and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[piv_row][c] for c in range(2 * dim)]
        piv_row += 1

    Q = tuple(tuple(aug[r][dim + c] for c in range(dim)) for r in range(dim))
    # Verify exact involution `Q^2 == I`
    for i in range(dim):
        for j in range(dim):
            s_ij = sum(Q[i][k] * Q[k][j] for k in range(dim))
            if s_ij != (Fraction(1, 1) if i == j else Fraction(0, 1)):
                raise AssertionError(f"Q^2 != I at ({i},{j}) for lam={lam}: got {s_ij}")
    return Q


def _int_eigenspace_bases_pm1(
    Q: tuple[tuple[Fraction, ...], ...],
    keep_indices: list[int],
) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]]]:
    """Given `Q` (`Q^2 = I`) preserving `span(keep_indices)`, return integer basis vectors for `+1` and `-1` eigenspaces."""
    m_sub = len(keep_indices)
    if m_sub == 0:
        return [], []
    idx_pos = {orig: pos for pos, orig in enumerate(keep_indices)}
    # Restrict `Q` to `keep_indices`
    Q_sub = [[Fraction(0, 1)] * m_sub for _ in range(m_sub)]
    for r_pos, r_orig in enumerate(keep_indices):
        for c_orig, qv in enumerate(Q[r_orig]):
            if qv != 0:
                c_pos = idx_pos.get(c_orig)
                if c_pos is None:
                    raise AssertionError("Involution Q leaked outside distance-filtered subspace")
                Q_sub[r_pos][c_pos] = qv

    def _row_space_int_basis(sign: int) -> list[list[tuple[int, int]]]:
        # Columns of `I + sign * Q_sub` span the `sign`-eigenspace (`sign in {+1, -1}`)
        mat = [
            [(Fraction(1, 1) if r == c else Fraction(0, 1)) + sign * Q_sub[c][r] for c in range(m_sub)]
            for r in range(m_sub)
        ]
        # RREF over `Fraction`
        prow = 0
        for col in range(m_sub):
            sel = None
            for r in range(prow, m_sub):
                if mat[r][col] != 0:
                    sel = r
                    break
            if sel is None:
                continue
            mat[prow], mat[sel] = mat[sel], mat[prow]
            pv = mat[prow][col]
            mat[prow] = [x / pv for x in mat[prow]]
            for r in range(m_sub):
                if r != prow and mat[r][col] != 0:
                    fac = mat[r][col]
                    mat[r] = [mat[r][c] - fac * mat[prow][c] for c in range(m_sub)]
            prow += 1
        vecs: list[list[tuple[int, int]]] = []
        for r in range(prow):
            den = 1
            for x in mat[r]:
                if x != 0:
                    den = math.lcm(den, x.denominator)
            iv = [(c, x.numerator * (den // x.denominator)) for c, x in enumerate(mat[r]) if x != 0]
            g = 0
            for _, v in iv:
                g = math.gcd(g, abs(v))
            if g > 1:
                iv = [(c, v // g) for c, v in iv]
            vecs.append(iv)
        return vecs

    return _row_space_int_basis(1), _row_space_int_basis(-1)


# ---------------------------------------------------------------------------
# Pruned Polynomial Multiplication in `Z[d^*_P]` (`14` or `15` variables)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _cached_form_pow(
    form_tuple: tuple[tuple[int, int], ...],
    exp: int,
    num_parts: int,
    max_agree_if_diff: int,
    pair_mask: tuple[bool, bool, bool, bool, bool, bool] = (True, True, True, True, True, True),
) -> PolyDict:
    if exp == 0:
        return {(0,) * num_parts: 1}
    base: PolyDict = {}
    for p_i, cv in form_tuple:
        if cv != 0:
            ek = [0] * num_parts
            ek[p_i] = 1
            base[tuple(ek)] = cv
    if not base:
        return {}
    res = base
    for _ in range(exp - 1):
        res = _mul_part_polys_pruned(res, base, max_agree_if_diff, pair_mask)
        if not res:
            break
    return res


def _eval_xpoly_to_part_poly(
    x_poly: PolyDict,
    var_forms: list[list[tuple[int, int]]],
    num_parts: int,
    n_tot: int,
    d_min: int,
    pair_mask: tuple[bool, bool, bool, bool, bool, bool] = (True, True, True, True, True, True),
) -> PolyDict:
    """Substitute linear forms `var_forms[v] = [(part_idx, coeff), ...]` into `x_poly`, pruning dead distance branches."""
    max_agree_if_diff = n_tot - d_min
    forms_tup = [tuple(vf) for vf in var_forms]

    total_out: PolyDict = {}
    for x_exps, x_coeff in x_poly.items():
        if x_coeff == 0:
            continue
        cur: PolyDict = {(0,) * num_parts: x_coeff}
        for v_idx, e_val in enumerate(x_exps):
            if e_val > 0:
                fp = _cached_form_pow(forms_tup[v_idx], e_val, num_parts, max_agree_if_diff, pair_mask)
                if not fp:
                    cur = {}
                    break
                cur = _mul_part_polys_pruned(cur, fp, max_agree_if_diff, pair_mask)
                if not cur:
                    break
        for k_p, cv in cur.items():
            nv = total_out.get(k_p, 0) + cv
            if nv:
                total_out[k_p] = nv
            elif k_p in total_out:
                del total_out[k_p]
    return total_out


def _mul_part_polys_pruned(
    p1: PolyDict,
    p2: PolyDict,
    max_agree_if_diff: int,
    pair_mask: tuple[bool, bool, bool, bool, bool, bool] = (True, True, True, True, True, True),
) -> PolyDict:
    """Multiply two polynomials in `Z[d^*_P]`, dropping any monomial that already violates `0 < d_ab < d_min` on masked pairs."""
    if not p1 or not p2:
        return {}
    if len(p1) > len(p2):
        p1, p2 = p2, p1
    num_parts = len(next(iter(p1)))
    diff6 = PART_DIFF_6[:num_parts]
    m0, m1, m2, m3, m4, m5 = pair_mask

    def _stats(ex: tuple[int, ...]) -> tuple[int, tuple[int, int, int, int, int, int]]:
        deg = sum(ex)
        d0 = d1 = d2 = d3 = d4 = d5 = 0
        for idx, c in enumerate(ex):
            if c:
                dm = diff6[idx]
                d0 += c * dm[0]
                d1 += c * dm[1]
                d2 += c * dm[2]
                d3 += c * dm[3]
                d4 += c * dm[4]
                d5 += c * dm[5]
        return deg, (d0, d1, d2, d3, d4, d5)

    items1 = [(e1, c1, *_stats(e1)) for e1, c1 in p1.items()]
    items2 = [(e2, c2, *_stats(e2)) for e2, c2 in p2.items()]

    out: PolyDict = {}
    for e1, c1, deg1, ds1 in items1:
        for e2, c2, deg2, ds2 in items2:
            deg = deg1 + deg2
            if m0:
                nd0 = ds1[0] + ds2[0]
                if nd0 > 0 and deg - nd0 > max_agree_if_diff:
                    continue
            if m1:
                nd1 = ds1[1] + ds2[1]
                if nd1 > 0 and deg - nd1 > max_agree_if_diff:
                    continue
            if m2:
                nd2 = ds1[2] + ds2[2]
                if nd2 > 0 and deg - nd2 > max_agree_if_diff:
                    continue
            if m3:
                nd3 = ds1[3] + ds2[3]
                if nd3 > 0 and deg - nd3 > max_agree_if_diff:
                    continue
            if m4:
                nd4 = ds1[4] + ds2[4]
                if nd4 > 0 and deg - nd4 > max_agree_if_diff:
                    continue
            if m5:
                nd5 = ds1[5] + ds2[5]
                if nd5 > 0 and deg - nd5 > max_agree_if_diff:
                    continue
            ek = tuple(e1[k] + e2[k] for k in range(num_parts))
            nv = out.get(ek, 0) + c1 * c2
            if nv:
                out[ek] = nv
            elif ek in out:
                del out[ek]
    return out


# ---------------------------------------------------------------------------
# Main Builder: `build_qary_code_sdp`
# ---------------------------------------------------------------------------


def build_qary_code_sdp(
    q: int,
    n: int,
    d: int,
    *,
    level: QaryLevel = "B4+",
    anchor_t_set: set[int] | None = None,
    conditioned_x1: bool = False,
) -> ExactBlockSDP:
    """Build exact pure-integer `ExactBlockSDP` for `A_q(n, d)` (`q >= 3`, `1 <= d <= n`).

    Variables `Y(omega) := q^n * y(omega)` so that `Y(("1",)) = |C|` directly (`obj_scale = 1`, `obj_offset = 0`).
    """
    if q < 3:
        raise ValueError(f"Use binary_codes for q=2; got q={q}")
    if not (1 <= d <= n):
        raise ValueError(f"Expected 1 <= d <= n, got n={n}, d={d}")

    num_parts = 14 if q == 3 else 15
    s4_maps = _s4_perm_maps(num_parts)
    use_3word = level in ("GST", "B3+", "B4", "B4+", "A4", "A4+")
    use_4word_d2 = level in ("B4", "B4+", "A4", "A4+")
    use_lps_d0 = level in ("LPS", "A4", "A4+")
    use_b1_d0 = level in ("B4", "B4+")
    use_cuts = level in ("B3+", "B4+", "A4+")

    d_list = list(range(d, n + 1))
    d_set_with_0 = {0} | set(d_list)
    active_t_d2 = sorted(d_list if anchor_t_set is None else (set(d_list) & set(anchor_t_set)))

    # 1. Enumerate orbits `Omega_1`, `Omega_2`, `Omega_3`, and (if 4-word level) `Omega_4`:
    orbits_1 = [("1",)]
    orbits_2 = [("2", t) for t in d_list]
    orbits_3_set: set[tuple] = set()
    orbits_4_set: set[tuple] = set()

    # Single-word fibers around `(v_1, v_2)` at distance `t in d_list`:
    t_single_fibers: dict[int, list[tuple[int, int, int, int]]] = {}
    for t in d_list:
        nb = n - t
        fibs = []
        for b0 in range(min(nb, n - d) + 1):
            max_a = min(t, n - d - b0)
            for a0 in range(max_a + 1):
                for a1 in range(min(t - a0, max_a) + 1):
                    a2 = t - a0 - a1
                    fibs.append((a0, a1, a2, b0))
                    if use_3word or use_lps_d0:
                        orbits_3_set.add(("3", canon_orb3(b0, nb - b0, a0, a1, a2)))
        t_single_fibers[t] = fibs

    # Enumerate `Omega_4`!
    # Notice:
    # - If `use_lps_d0` (`LPS` / `A4` / `A4+`) or `use_b1_d0` (`B4` / `B4+` with `anchor_t_set is None`),
    #   we include ALL `Omega_4` orbits (or when `anchor_t_set` is explicitly restricted for large `n`,
    #   note that `B_1`-blocks of `M_{4,empty}` can reference 4-word orbits outside `anchor_t_set` UNLESS
    #   `anchor_t_set` is None! So if `anchor_t_set is not None`, we omit `B_1`-blocks of `M_{4,empty}` and keep
    #   `Delsarte_V0` + Krawtchouk so ONLY `Omega_4` orbits appearing in `active_t_d2` are created!!).
    full_omega4 = use_lps_d0 or (use_4word_d2 and anchor_t_set is None)
    if full_omega4 or (use_4word_d2 and active_t_d2):
        t_enum_list = d_list if full_omega4 else active_t_d2
        for t in t_enum_list:
            nb = n - t
            # If `full_omega4`, we can require `d_min(quad) == t` (`d1 >= t, d2 >= t, d_ab >= t`);
            # if selective `anchor_t_set`, `t` is the anchor distance (not necessarily minimal pair), so use all `fibs` (`>= d`)!
            fibs_use = (
                [(a0, a1, a2, b0) for (a0, a1, a2, b0) in t_single_fibers[t] if n - (a0 + b0) >= t and n - (a1 + b0) >= t]
                if full_omega4
                else t_single_fibers[t]
            )
            max_ag_ab = (n - t) if full_omega4 else (n - d)
            nf = len(fibs_use)
            for i in range(nf):
                ua0, ua1, ua2, ub0 = fibs_use[i]
                for j in range(i, nf):
                    va0, va1, va2, vb0 = fibs_use[j]
                    min_b00 = max(0, ub0 + vb0 - nb)
                    min_a00 = max(0, ua0 + va0 - t)
                    if min_b00 + min_a00 > max_ag_ab:
                        continue
                    for b00 in range(min_b00, min(ub0, vb0) + 1):
                        b10 = ub0 - b00
                        b01 = vb0 - b00
                        b_rem = nb - b00 - b10 - b01
                        for b_eq in range(min(b_rem, max_ag_ab - b00) + 1):
                            b_neq = b_rem - b_eq
                            rem_ag = max_ag_ab - (b00 + b_eq)
                            for m00 in range(max(0, ua0 + va0 - t), min(ua0, va0, rem_ag) + 1):
                                for m01 in range(max(0, ua0 - m00 - va2), min(ua0 - m00, va1) + 1):
                                    m02 = ua0 - m00 - m01
                                    r_va0, r_va1, r_va2 = va0 - m00, va1 - m01, va2 - m02
                                    for m10 in range(max(0, ua1 - r_va1 - r_va2), min(ua1, r_va0) + 1):
                                        for m11 in range(
                                            max(0, ua1 - m10 - r_va2),
                                            min(ua1 - m10, r_va1, rem_ag - m00) + 1,
                                        ):
                                            m12 = ua1 - m10 - m11
                                            m20, m21, m22 = r_va0 - m10, r_va1 - m11, r_va2 - m12
                                            if m20 < 0 or m21 < 0 or m22 < 0:
                                                continue
                                            max_aeq = min(m22, rem_ag - m00 - m11)
                                            min_aeq = m22 if q == 3 else 0
                                            for a_eq in range(min_aeq, max_aeq + 1):
                                                # Must have `d(alpha, beta) > 0`, i.e. total agreement `< n`
                                                if b00 + b_eq + m00 + m11 + a_eq == n:
                                                    continue
                                                if q == 3:
                                                    vec = (
                                                        b00, b10, b01, b_eq, b_neq,
                                                        m00, m01, m02, m10, m11, m12, m20, m21, a_eq,
                                                    )
                                                else:
                                                    vec = (
                                                        b00, b10, b01, b_eq, b_neq,
                                                        m00, m01, m02, m10, m11, m12, m20, m21, a_eq, m22 - a_eq,
                                                    )
                                                orbits_4_set.add(("4", canon_orb4(vec, num_parts)))

    var_orbits: list[tuple] = orbits_1 + orbits_2 + sorted(orbits_3_set) + sorted(orbits_4_set)
    orb_to_vid: dict[tuple, int] = {o: idx for idx, o in enumerate(var_orbits)}
    vid_1 = 0

    # Compute orbit sizes divided by `q^n` (`|Orb_G(S)| / q^n`, rational -> float) for geometric solver scaling!
    # Remember `Y(omega) = N_omega(C) / (|Orb_G(S)| / q^n)`, so at optimum `Y(omega)` is around `|C|^|S| / q^{(|S|-1)n}`!
    # Even simpler: `Y(omega) <= Y(omega_1) = |C|`, and `Y(omega_2, t) <= U_t * |C| / (comb(n,t)(q-1)^t)`.
    est_M = float(qary_fp_ub_int(q, n, d))
    orb_scale_est: list[float] = []
    for o in var_orbits:
        if o[0] == "1":
            orb_scale_est.append(max(1.0, est_M))
        elif o[0] == "2":
            t_v = o[1]
            wt_sz = float(math.comb(n, t_v) * ((q - 1) ** t_v))
            orb_scale_est.append(max(1e-6, est_M * min(est_M, wt_sz) / wt_sz))
        elif o[0] == "3":
            b0, (c01, c02, c12), a2 = o[1]
            mult = (
                math.comb(n, b0)
                * math.comb(n - b0, c01)
                * math.comb(n - b0 - c01, c02)
                * math.comb(n - b0 - c01 - c02, c12)
                * ((q - 1) ** (c01 + c02 + c12))
                * (((q - 1) * (q - 2)) ** a2)
            )
            n_sym = len(set(itertools.permutations((c01, c02, c12))))
            rel_sz = max(1.0, float(mult * n_sym) / 6.0)
            orb_scale_est.append(max(1e-7, min(est_M, (est_M**3) / rel_sz)))
        else:
            vec = o[1]
            rem, mult_f = n, 1.0
            for idx_p, cnt in enumerate(vec):
                if cnt:
                    n_blocks = len(PARTS_15[idx_p])
                    col_ways = 1
                    for b_k in range(1, n_blocks):
                        col_ways *= q - b_k
                    mult_f *= float(math.comb(rem, cnt)) * (float(col_ways) ** cnt)
                    rem -= cnt
            n_sym = len({tuple(vec[p] for p in mp) for mp in s4_maps})
            rel_sz = max(1.0, mult_f * float(n_sym) / 24.0)
            orb_scale_est.append(max(1e-8, min(est_M, (est_M**4) / rel_sz)))

    vars_spec = [
        VarSpec(
            name=f"q{q}_{idx}_{o[0]}",
            nonnegative=True,
            upper_bound=None,
            solver_scale=max(1e-8, min(1e6, orb_scale_est[idx])),
        )
        for idx, o in enumerate(var_orbits)
    ]

    cuts: list[LinearCutSpec] = []
    seen_cut_sigs: set[tuple[tuple[tuple[int, int], ...], int]] = set()

    def add_cut(tag: str, coeffs: dict[int, int], rhs: int = 0) -> None:
        clean = {vid: val for vid, val in coeffs.items() if val != 0}
        if not clean:
            return
        if rhs == 0:
            g = 0
            for val in clean.values():
                g = math.gcd(g, abs(val))
            if g > 1:
                clean = {vid: val // g for vid, val in clean.items()}
        sig = (tuple(sorted(clean.items())), rhs)
        if sig in seen_cut_sigs:
            return
        seen_cut_sigs.add(sig)
        cuts.append(LinearCutSpec(tag=tag, coeffs=clean, rhs=rhs))

    # Always include Delsarte Krawtchouk inequalities (`1 <= k <= n`) when not using full LPS D0 (and harmless there too!):
    for k in range(1, n + 1):
        c_kr: dict[int, int] = {vid_1: -(((q - 1) ** k) * math.comb(n, k))}
        for t in d_list:
            kv = krawtchouk_qary_int(q, n, k, t)
            if kv != 0:
                c_kr[orb_to_vid[("2", t)]] = -kv * math.comb(n, t) * ((q - 1) ** t)
        add_cut(f"krawtchouk_k{k}", c_kr, rhs=0)

    # -----------------------------------------------------------------------
    # Cutting Planes (`B3+`, `B4+`, `A4+`) vs Box Dominance (`GST`, `LPS`, `B4`, `A4`)
    # -----------------------------------------------------------------------
    if use_cuts:
        # 1. `Omega_2 -> Omega_1`: 1-anchor `(q-1)`-ary constant-Hamming-weight sphere cuts
        for t in d_list:
            ub_2 = mixed_fiber_ub_int(_canon_mixed_blocks(((n, (n - t,), t, q - 1),)), d, depth=2)
            lhs_2 = math.comb(n, t) * ((q - 1) ** t)
            add_cut(f"sphere2_t{t}", {orb_to_vid[("2", t)]: lhs_2, vid_1: -ub_2}, rhs=0)

        # 2. `Omega_2 -> Omega_1`: `(z, s)` fixed-zeros + fixed-nonzero-prefix shortened subcode cuts
        for z in range(0, min(8, n) + 1):
            for s in range(0, min(8 - z, n - z) + 1):
                if z == 0 and s == 0:
                    continue
                n_rem = n - z - s
                ub_sub = qary_fp_ub_int(q, n_rem, d)
                # If `s == 0`, `v_1 = 0^n` itself lies in `C_{Z, empty}`, so `|C_{Z, empty} \ {v_1}| <= ub_sub - 1`!
                cap_other = ub_sub - (1 if s == 0 else 0)
                rhs_coeff = math.comb(n, z) * math.comb(n - z, s) * ((q - 1) ** s) * cap_other
                c_sub: dict[int, int] = {vid_1: -rhs_coeff}
                active_terms = 0
                for t in d_list:
                    if s <= t <= n - z:
                        w_t = math.comb(n - t, z) * math.comb(t, s) * math.comb(n, t) * ((q - 1) ** t)
                        if w_t > 0:
                            c_sub[orb_to_vid[("2", t)]] = w_t
                            active_terms += 1
                if active_terms >= 2 or (active_terms == 1 and cap_other == 0):
                    add_cut(f"subcode_z{z}_s{s}", c_sub, rhs=0)

        # 3. `Omega_3 -> Omega_2`: 2-anchor mixed-alphabet constant-composition fiber cuts + pair-fiber cliques!
        if orbits_3_set:
            best_f3: dict[tuple[int, int], tuple[int, int]] = {}
            fallback_f3: dict[int, tuple[int, int, int]] = {}
            seen_cliques: set[tuple[int, tuple[tuple[int, int], ...]]] = set()

            for t in d_list:
                nb = n - t
                vid_2t = orb_to_vid[("2", t)]
                fibs_t = t_single_fibers[t]
                for a0, a1, a2, b0 in fibs_t:
                    orb3 = ("3", canon_orb3(b0, nb - b0, a0, a1, a2))
                    if orb3 not in orb_to_vid:
                        continue
                    vid_3 = orb_to_vid[orb3]
                    # Number of words in `F_{(v_1, v_2)}(a0, a1, a2, b0)`:
                    # On Block A (length t): choose `a0` coords for `0`, `a1` coords for `1`, and `a2` coords in `{2..q-1}` (`(q-2)^a2`)
                    # On Block B (length nb): choose `b0` coords for `0`, and `nb - b0` coords in `{1..q-1}` (`(q-1)^(nb-b0)`)
                    lhs_3 = (
                        math.comb(t, a0)
                        * math.comb(t - a0, a1)
                        * ((q - 2) ** a2)
                        * math.comb(nb, b0)
                        * ((q - 1) ** (nb - b0))
                    )
                    blocks_3 = _canon_mixed_blocks(
                        (
                            (t, (a0, a1), a2, q - 2),
                            (nb, (b0,), nb - b0, q - 1),
                        )
                    )
                    ub_3 = mixed_fiber_ub_int(blocks_3, d, depth=2)
                    g3 = math.gcd(lhs_3, ub_3)
                    l3_r, u3_r = lhs_3 // g3, ub_3 // g3
                    if vid_3 not in fallback_f3 or u3_r * fallback_f3[vid_3][1] < fallback_f3[vid_3][2] * l3_r:
                        fallback_f3[vid_3] = (vid_2t, l3_r, u3_r)
                    if ub_3 < lhs_3:
                        prev = best_f3.get((vid_3, vid_2t))
                        if prev is None or u3_r * prev[0] < prev[1] * l3_r:
                            best_f3[(vid_3, vid_2t)] = (l3_r, u3_r)

                # Pair-fiber clique cuts around `(v_1, v_2)` at distance `t`:
                if len(fibs_t) >= 2:

                    def _max_dist_pair(u: tuple[int, int, int, int], v: tuple[int, int, int, int]) -> int:
                        ua0, ua1, ua2, ub0 = u
                        va0, va1, va2, vb0 = v
                        min_ag_b = max(0, ub0 + vb0 - nb)
                        if q == 3:
                            min_ag_a = max(0, ua0 + va0 - t, ua1 + va1 - t, ua2 + va2 - t)
                        else:
                            min_ag_a = max(0, ua0 + va0 - t, ua1 + va1 - t)
                        return n - (min_ag_a + min_ag_b)

                    unit_fibs = [u for u in fibs_t if _max_dist_pair(u, u) < d]
                    for s_i, su in enumerate(unit_fibs):
                        clq = [su]
                        for ou in unit_fibs:
                            if ou != su and all(_max_dist_pair(ou, cu) < d for cu in clq):
                                clq.append(ou)
                        if len(clq) >= 2:
                            c_clq: dict[int, int] = {vid_2t: -1}
                            for ca0, ca1, ca2, cb0 in clq:
                                v3 = orb_to_vid[("3", canon_orb3(cb0, nb - cb0, ca0, ca1, ca2))]
                                mult = (
                                    math.comb(t, ca0)
                                    * math.comb(t - ca0, ca1)
                                    * ((q - 2) ** ca2)
                                    * math.comb(nb, cb0)
                                    * ((q - 1) ** (nb - cb0))
                                )
                                c_clq[v3] = c_clq.get(v3, 0) + mult
                            sig = (vid_2t, tuple(sorted(c_clq.items())))
                            if sig not in seen_cliques:
                                seen_cliques.add(sig)
                                add_cut(f"pair_clq_t{t}_{s_i}", c_clq, rhs=0)

            cov3 = {v3 for (v3, _) in best_f3}
            for vid_3, (vid_2t, l3_r, u3_r) in fallback_f3.items():
                if vid_3 not in cov3:
                    best_f3[(vid_3, vid_2t)] = (l3_r, u3_r)
            for (vid_3, vid_2t), (l3_r, u3_r) in sorted(best_f3.items()):
                add_cut(f"fiber3_{vid_3}_{vid_2t}", {vid_3: l3_r, vid_2t: -u3_r}, rhs=0)

        # 4. `Omega_4 -> Omega_3`: 3-anchor 5-block mixed-alphabet constant-composition fiber cuts!
        if orbits_4_set:
            # Only 4 coset representatives of S_3 \ S_4 are needed (choosing which of the 4 words is word 3)!
            coset4_perms = ((0, 1, 2, 3), (1, 2, 3, 0), (0, 2, 3, 1), (0, 1, 3, 2))
            pts_sub = PARTS_15[:num_parts]
            p_idx_sub = {p: i for i, p in enumerate(pts_sub)}
            coset4_maps = []
            for perm in coset4_perms:
                mp = [0] * num_parts
                for i, p in enumerate(pts_sub):
                    np_p = tuple(sorted(tuple(sorted(perm[x] for x in blk)) for blk in p))
                    mp[p_idx_sub[np_p]] = i
                coset4_maps.append(tuple(mp))

            best_f4: dict[tuple[int, int], tuple[int, int]] = {}
            fallback_f4: dict[int, tuple[int, int, int]] = {}
            for o4 in sorted(orbits_4_set):
                vid_4 = orb_to_vid[o4]
                vec = o4[1]
                for pvec in {tuple(vec[p] for p in mp) for mp in coset4_maps}:
                    p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13 = pvec[:14]
                    p14 = pvec[14] if num_parts == 15 else 0
                    m0 = p0 + p1
                    m1 = p2 + p3 + p4
                    m2 = p5 + p6 + p7
                    m3 = p8 + p9 + p10
                    m4 = p11 + p12 + p13 + p14
                    orb3 = ("3", canon_orb3(m0, m1, m2, m3, m4))
                    vid_3 = orb_to_vid.get(orb3)
                    if vid_3 is None:
                        continue
                    lhs_4 = (
                        math.comb(m0, p0) * ((q - 1) ** p1)
                        * math.comb(m1, p2) * math.comb(m1 - p2, p3) * ((q - 2) ** p4)
                        * math.comb(m2, p5) * math.comb(m2 - p5, p6) * ((q - 2) ** p7)
                        * math.comb(m3, p8) * math.comb(m3 - p8, p9) * ((q - 2) ** p10)
                        * math.comb(m4, p11) * math.comb(m4 - p11, p12) * math.comb(m4 - p11 - p12, p13)
                        * ((q - 3) ** p14 if p14 > 0 else 1)
                    )
                    if lhs_4 <= 1:
                        if vid_4 not in fallback_f4:
                            fallback_f4[vid_4] = (vid_3, 1, 1)
                        continue
                    blocks_5 = _canon_mixed_blocks(
                        (
                            (m0, (p0,), p1, q - 1),
                            (m1, (p2, p3), p4, q - 2),
                            (m2, (p5, p6), p7, q - 2),
                            (m3, (p8, p9), p10, q - 2),
                            (m4, (p11, p12, p13), p14, q - 3),
                        )
                    )
                    ub_4 = min(lhs_4, mixed_fiber_ub_int(blocks_5, d, depth=1, cap=min(lhs_4, 128)))
                    g4 = math.gcd(lhs_4, ub_4)
                    l4_r, u4_r = lhs_4 // g4, ub_4 // g4
                    if vid_4 not in fallback_f4 or u4_r * fallback_f4[vid_4][1] < fallback_f4[vid_4][2] * l4_r:
                        fallback_f4[vid_4] = (vid_3, l4_r, u4_r)
                    if ub_4 < lhs_4:
                        prev = best_f4.get((vid_4, vid_3))
                        if prev is None or u4_r * prev[0] < prev[1] * l4_r:
                            best_f4[(vid_4, vid_3)] = (l4_r, u4_r)

            cov4 = {v4 for (v4, _) in best_f4}
            for vid_4, (vid_3, l4_r, u4_r) in fallback_f4.items():
                if vid_4 not in cov4:
                    best_f4[(vid_4, vid_3)] = (l4_r, u4_r)
            for (vid_4, vid_3), (l4_r, u4_r) in sorted(best_f4.items()):
                add_cut(f"fiber4_{vid_4}_{vid_3}", {vid_4: l4_r, vid_3: -u4_r}, rhs=0)
    else:
        # Exact `2x2` PSD minor dominance (`Y(omega_k) <= Y(omega_{k-1}) <= Y(omega_1) <= q^n`) for baseline certification
        add_cut("box1_qn", {vid_1: 1}, rhs=q**n)
        for t in d_list:
            add_cut(f"box2_t{t}", {orb_to_vid[("2", t)]: 1, vid_1: -1}, rhs=0)
        for o3 in sorted(orbits_3_set):
            b0, (c01, c02, c12), a2 = o3[1]
            t12 = c02 + c12 + a2
            add_cut(f"box3_{orb_to_vid[o3]}", {orb_to_vid[o3]: 1, orb_to_vid[("2", t12)]: -1}, rhs=0)
        for o4 in sorted(orbits_4_set):
            vec = o4[1]
            p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13 = vec[:14]
            p14 = vec[14] if num_parts == 15 else 0
            orb3 = ("3", canon_orb3(p0 + p1, p2 + p3 + p4, p5 + p6 + p7, p8 + p9 + p10, p11 + p12 + p13 + p14))
            add_cut(f"box4_{orb_to_vid[o4]}", {orb_to_vid[o4]: 1, orb_to_vid[orb3]: -1}, rhs=0)

    # First-principles Boolean RLT triangle cuts (`chi_u (1 - chi_v)(1 - chi_w) >= 0`, Gijswijt thesis Eq. 2245)
    # on anchor-conditioned hierarchies (`GST`, `B3+`, `B4+`; redundant when full `M_{4,empty}` is active):
    if orbits_3_set and level != "LPS":
        for o3 in sorted(orbits_3_set):
            vid_3 = orb_to_vid[o3]
            b0, (c01, c02, c12), a2 = o3[1]
            d_01 = c02 + c12 + a2
            d_02 = c01 + c12 + a2
            d_12 = c01 + c02 + a2
            if not use_cuts:
                for tag_s, d_p in (("01", d_01), ("02", d_02), ("12", d_12)):
                    add_cut(f"dom3_{vid_3}_{tag_s}", {vid_3: 1, orb_to_vid[("2", d_p)]: -1}, rhs=0)
            seen_tri3: set[tuple[int, int]] = set()
            for da, db in ((d_01, d_02), (d_01, d_12), (d_02, d_12)):
                pair_k = (min(da, db), max(da, db))
                if pair_k in seen_tri3:
                    continue
                seen_tri3.add(pair_k)
                c_t3: dict[int, int] = {vid_1: -1, vid_3: -1}
                v_a = orb_to_vid[("2", da)]
                v_b = orb_to_vid[("2", db)]
                c_t3[v_a] = c_t3.get(v_a, 0) + 1
                c_t3[v_b] = c_t3.get(v_b, 0) + 1
                add_cut(f"tri3_{vid_3}_{pair_k[0]}_{pair_k[1]}", c_t3, rhs=0)

    # -----------------------------------------------------------------------
    # Build Pure-Integer PSD Blocks
    # -----------------------------------------------------------------------
    psd_blocks: list[PSDBlockSpec] = []
    orb_lookup_cache: dict[tuple[int, ...], int | None] = {}

    def _vid_from_part_exps(exps: tuple[int, ...]) -> int | None:
        if exps in orb_lookup_cache:
            return orb_lookup_cache[exps]
        orb = orbit_from_part_counts(exps, d, num_parts)
        vid = orb_to_vid.get(orb) if orb is not None else None
        orb_lookup_cache[exps] = vid
        return vid

    # Part 1: Inhomogeneous border block (`D = empty` `((n),(),(),())` if full `Omega_4`, else `2x2` Delsarte border)
    b1_forms: list[list[tuple[int, int]]] = [
        [(0, 1), (3, q - 1)],
        [(1, q - 1), (2, q - 1), (4, (q - 1) * (q - 2))],
        [(9, q - 1), (5, q - 1), (13, (q - 1) * (q - 2))],
        [
            (6, q - 1),
            (8, q - 1),
            (7, (q - 1) * (q - 2)),
            (11, (q - 1) * (q - 2)),
            (10, (q - 1) * (q - 2)),
            (12, (q - 1) * (q - 2)),
        ]
        + ([(14, (q - 1) * (q - 2) * (q - 3))] if num_parts == 15 else []),
    ]

    if full_omega4 and (use_b1_d0 or use_lps_d0):
        # Include all `n = (n, 0, 0, 0)` blocks (`0 <= k <= n // 2`), with `k = 0` bordered by `y(empty) = 1`!
        for k_b1 in range(n // 2 + 1):
            t_states = [t_v for t_v in range(k_b1, n - k_b1 + 1) if t_v in d_set_with_0]
            if not t_states:
                continue
            m_dim = len(t_states)
            raw_cells: list[list[dict[int, int]]] = [[{} for _ in range(m_dim)] for _ in range(m_dim)]
            for bi in range(m_dim):
                for bj in range(bi, m_dim):
                    x_poly = gijswijt_poly_m2(n, k_b1, t_states[bi], t_states[bj])
                    p_poly = _eval_xpoly_to_part_poly(x_poly, b1_forms, num_parts, n, d)
                    cell: dict[int, int] = {}
                    for exps, cv in p_poly.items():
                        vid = _vid_from_part_exps(exps)
                        if vid is not None:
                            cell[vid] = cell.get(vid, 0) + cv
                    raw_cells[bi][bj] = cell
                    if bi != bj:
                        raw_cells[bj][bi] = cell

            if k_b1 == 0:
                b_dim = 1 + m_dim
                d_sc = [1.0]
                for t_v in t_states:
                    wt_c = float(math.comb(n, t_v) * ((q - 1) ** t_v))
                    v_i = vid_1 if t_v == 0 else orb_to_vid[("2", t_v)]
                    d_sc.append(max(1.0, wt_c * math.sqrt(max(1.0, vars_spec[v_i].solver_scale))))
                blk = PSDBlockSpec.empty("D0_B1_k0_bordered", b_dim, d_scale=d_sc)
                blk.add_entry(0, 0, -1, 1)
                for bi, t_v in enumerate(t_states):
                    v_i = vid_1 if t_v == 0 else orb_to_vid[("2", t_v)]
                    blk.add_entry(0, 1 + bi, v_i, math.comb(n, t_v) * ((q - 1) ** t_v))
                for bi in range(m_dim):
                    for bj in range(bi, m_dim):
                        for vid, cv in raw_cells[bi][bj].items():
                            if cv != 0:
                                blk.add_entry(1 + bi, 1 + bj, vid, cv)
                psd_blocks.append(blk)
            else:
                blk = PSDBlockSpec.empty(f"D0_B1_k{k_b1}", m_dim)
                has_nz = False
                for bi in range(m_dim):
                    for bj in range(bi, m_dim):
                        for vid, cv in raw_cells[bi][bj].items():
                            if cv != 0:
                                blk.add_entry(bi, bj, vid, cv)
                                has_nz = True
                if has_nz:
                    psd_blocks.append(blk)
    else:
        # `2x2` Delsarte bordered block `[[1, Y_1], [Y_1, Y_1 + sum_t comb(n,t)(q-1)^t Y_{2,t}]] >= 0`
        blk_v0 = PSDBlockSpec.empty("Delsarte_V0", 2, d_scale=[1.0, math.sqrt(max(1.0, est_M))])
        blk_v0.add_entry(0, 0, -1, 1)
        blk_v0.add_entry(0, 1, vid_1, 1)
        blk_v0.add_entry(1, 1, vid_1, 1)
        for t in d_list:
            blk_v0.add_entry(1, 1, orb_to_vid[("2", t)], math.comb(n, t) * ((q - 1) ** t))
        psd_blocks.append(blk_v0)

    # Part 2: Remaining `D = empty` blocks of LPS (`n_2 + n_3 + n_4 >= 1`) when `use_lps_d0` is True
    if use_lps_d0:
        b2_forms: list[list[tuple[int, int]]] = [
            [(0, 1), (3, -1)],
            [(1, q), (2, -q)],
            [(2, q - 2), (1, q - 2), (4, -2 * (q - 2))],
            [(5, q), (9, -q)],
            [
                (6, 2 * q),
                (8, -2 * q),
                (7, q * (q - 2)),
                (11, -q * (q - 2)),
                (10, -q * (q - 2)),
                (12, q * (q - 2)),
            ],
            [(7, q * (q - 2)), (11, q * (q - 2)), (10, -q * (q - 2)), (12, -q * (q - 2))],
            [(9, q - 2), (5, q - 2), (13, -2 * (q - 2))],
            [(7, q * (q - 2)), (11, -q * (q - 2)), (10, q * (q - 2)), (12, -q * (q - 2))],
            [
                (6, 2 * (q - 2)),
                (8, 2 * (q - 2)),
                (7, (q - 2) * (q - 4)),
                (11, (q - 2) * (q - 4)),
                (10, (q - 2) * (q - 4)),
                (12, (q - 2) * (q - 4)),
            ]
            + ([(14, -4 * (q - 2) * (q - 3))] if num_parts == 15 else []),
        ]
        b3_forms: list[list[tuple[int, int]]] = [[(6, 1), (8, -1), (7, -1), (11, 1), (10, 1), (12, -1)]]
        b4_forms: list[list[tuple[int, int]]] = [
            [(6, 1), (8, 1), (7, -1), (11, -1), (10, -1), (12, -1), (14, 2)]
        ]

        max_n4 = 0 if q == 3 else n
        for n1 in range(n + 1):
            for n2 in range(n - n1 + 1):
                for n3 in range(n - n1 - n2 + 1):
                    n4 = n - n1 - n2 - n3
                    if n4 > max_n4 or (n2 + n3 + n4) == 0:
                        continue
                    p34_poly: PolyDict = {(0,) * num_parts: 1}
                    if n3 > 0:
                        p3 = _eval_xpoly_to_part_poly({(n3,): 1}, b3_forms, num_parts, n, d)
                        p34_poly = _mul_part_polys_pruned(p34_poly, p3, n - d)
                    if n4 > 0 and p34_poly:
                        p4 = _eval_xpoly_to_part_poly({(n4,): 1}, b4_forms, num_parts, n, d)
                        p34_poly = _mul_part_polys_pruned(p34_poly, p4, n - d)
                    if not p34_poly:
                        continue

                    lams_1 = enumerate_partitions(n1, 2)
                    lams_2 = enumerate_partitions(n2, 3)
                    for lam1 in lams_1:
                        ssyt1, _ = gijswijt_states_and_polys(2, lam1)
                        c0_1 = [sum(row[0] for row in tau) for tau in ssyt1] if lam1 else [0]
                        for lam2 in lams_2:
                            ssyt2, _ = gijswijt_states_and_polys(3, lam2)
                            c0_2 = [sum(row[0] for row in tau) for tau in ssyt2] if lam2 else [0]
                            c1_2 = [sum(row[1] for row in tau) for tau in ssyt2] if lam2 else [0]

                            valid_pairs: list[tuple[int, int]] = []
                            for i1 in range(len(ssyt1)):
                                for i2 in range(len(ssyt2)):
                                    if (c1_2[i2] + n3) & 1:
                                        continue
                                    t_dist = n - c0_1[i1] - c0_2[i2]
                                    if t_dist in d_set_with_0:
                                        valid_pairs.append((i1, i2))
                            if not valid_pairs:
                                continue

                            # Precompute evaluated part-polys for needed `(i1, j1)` and `(i2, j2)`
                            u1_idx = sorted({i1 for i1, _ in valid_pairs})
                            u2_idx = sorted({i2 for _, i2 in valid_pairs})
                            p1_cache: dict[tuple[int, int], PolyDict] = {}
                            for a1 in u1_idx:
                                for b1 in u1_idx:
                                    xp1 = gijswijt_cell_poly(2, lam1, a1, b1)
                                    p1_cache[(a1, b1)] = _eval_xpoly_to_part_poly(xp1, b1_forms, num_parts, n, d)
                            p2_cache: dict[tuple[int, int], PolyDict] = {}
                            for a2_i in u2_idx:
                                for b2_i in u2_idx:
                                    xp2 = gijswijt_cell_poly(3, lam2, a2_i, b2_i)
                                    p2_cache[(a2_i, b2_i)] = _eval_xpoly_to_part_poly(xp2, b2_forms, num_parts, n, d)

                            m_dim = len(valid_pairs)
                            blk = PSDBlockSpec.empty(
                                f"D0_n{n1}_{n2}_{n3}_{n4}_l1{'_'.join(map(str, lam1))}_l2{'_'.join(map(str, lam2))}",
                                m_dim,
                            )
                            has_nz = False
                            for bi in range(m_dim):
                                i1, i2 = valid_pairs[bi]
                                for bj in range(bi, m_dim):
                                    j1, j2 = valid_pairs[bj]
                                    p12 = _mul_part_polys_pruned(p1_cache[(i1, j1)], p2_cache[(i2, j2)], n - d)
                                    if not p12:
                                        continue
                                    ptot = _mul_part_polys_pruned(p12, p34_poly, n - d)
                                    cell: dict[int, int] = {}
                                    for exps, cv in ptot.items():
                                        vid = _vid_from_part_exps(exps)
                                        if vid is not None:
                                            cell[vid] = cell.get(vid, 0) + cv
                                    for vid, cv in cell.items():
                                        if cv != 0:
                                            blk.add_entry(bi, bj, vid, cv)
                                            has_nz = True
                            if has_nz:
                                psd_blocks.append(blk)

    # Part 3: Anchor-conditioned blocks!
    # 3a. Exact closed-form `|D| = 1` (`M'` and `M''` / `R(M'')` of Gijswijt-Schrijver-Tanaka 2006)
    #     with exact orthonormal basis scaling `sqrt(comb(n+a-2k, i-k) * (q-1)^i)` (`0.03s` even at `n = 16`!).
    if use_3word:
        # Valid `(i, j, t_ov, p_eq)` tuples in `X_1` (`M'`) and `E \ {0}` (`M''`):
        valid_ijtp_m1: list[tuple[int, int, int, int, int]] = []
        valid_ijtp_m2: list[tuple[int, int, int, int, int, int | None]] = []
        for i_w in range(0, n + 1):
            for j_w in range(i_w, n + 1):
                for t_ov in range(max(0, i_w + j_w - n), i_w + 1):
                    p_lo = t_ov if q == 2 else (0 if q >= 3 else t_ov)
                    for p_eq in range(p_lo, t_ov + 1):
                        if q == 2 and p_eq != t_ov:
                            continue
                        d_ij = i_w + j_w - t_ov - p_eq
                        if 0 < d_ij < d:
                            continue
                        v_amb = vid_1 if d_ij == 0 else orb_to_vid[("2", d_ij)]
                        # Determine `v_sub` in `{0, x, y}` (`i_w`, `j_w`, `d_ij` all in `d_set_with_0`):
                        v_sub: int | None = None
                        if (i_w in d_set_with_0) and (j_w in d_set_with_0):
                            if i_w == 0 and j_w == 0:
                                v_sub = vid_1
                            elif i_w == 0:
                                v_sub = orb_to_vid[("2", j_w)]
                            elif j_w == 0 or d_ij == 0:
                                v_sub = orb_to_vid[("2", i_w)]
                            else:
                                # `b0 = n - (i_w + j_w - t_ov)`, `c_0x = j_w - t_ov`, `c_0y = i_w - t_ov`, `c_xy = p_eq`, `a2 = t_ov - p_eq`
                                v_sub = orb_to_vid.get(
                                    ("3", canon_orb3(n - i_w - j_w + t_ov, j_w - t_ov, i_w - t_ov, p_eq, t_ov - p_eq))
                                )
                        if v_sub is not None:
                            valid_ijtp_m1.append((i_w, j_w, t_ov, p_eq, v_sub))
                        if i_w >= 1 and j_w >= 1:
                            valid_ijtp_m2.append((i_w, j_w, t_ov, p_eq, v_amb, v_sub))

        max_a_gst = 0 if q == 2 else n
        for a_g in range(max_a_gst + 1):
            if q == 2 and a_g > 0:
                continue
            for k_g in range(a_g, (n + a_g) // 2 + 1):
                # `M'` block (`D1_a{a_g}_k{k_g}`): rows `i_w in [k_g .. n + a_g - k_g] & d_set_with_0`
                rows_m1 = [i_w for i_w in range(k_g, n + a_g - k_g + 1) if i_w in d_set_with_0]
                if rows_m1:
                    r_pos1 = {i_w: idx for idx, i_w in enumerate(rows_m1)}
                    m_dim1 = len(rows_m1)
                    d_sc1 = [
                        math.sqrt(float(math.comb(n + a_g - 2 * k_g, i_w - k_g) * ((q - 1) ** i_w)) * max(1.0, est_M))
                        for i_w in rows_m1
                    ]
                    blk1 = PSDBlockSpec.empty(f"D1_a{a_g}_k{k_g}", m_dim1, d_scale=d_sc1)
                    has_nz1 = False
                    for i_w, j_w, t_ov, p_eq, v_sub in valid_ijtp_m1:
                        bi = r_pos1.get(i_w)
                        bj = r_pos1.get(j_w)
                        if bi is None or bj is None or t_ov < a_g:
                            continue
                        av = alpha_qary_terwilliger_int(q, n, i_w, j_w, t_ov, p_eq, a_g, k_g)
                        if av != 0:
                            blk1.add_entry(bi, bj, v_sub, av)
                            has_nz1 = True
                    if has_nz1:
                        psd_blocks.append(blk1)

                # `M''` / `R(M'')` complement block (`D1_comp_...`), omitted only when full `LPS` D0 is active and `level == "LPS"`
                if not use_lps_d0 or level in ("A4", "A4+"):
                    rows_m2 = [i_w for i_w in range(max(1, k_g), n + a_g - k_g + 1)]
                    if rows_m2:
                        r_pos2 = {i_w: idx for idx, i_w in enumerate(rows_m2)}
                        m_dim2 = len(rows_m2)
                        if a_g == 0 and k_g == 0:
                            b_dim2 = 1 + m_dim2
                            d_sc2 = [math.sqrt(max(1.0, float(q**n) - est_M))] + [
                                math.sqrt(float(math.comb(n, i_w) * ((q - 1) ** i_w)) * max(1.0, est_M))
                                for i_w in rows_m2
                            ]
                            blk2 = PSDBlockSpec.empty("D1_comp_bordered", b_dim2, d_scale=d_sc2)
                            blk2.add_entry(0, 0, -1, q**n)
                            blk2.add_entry(0, 0, vid_1, -1)
                            for bi, i_w in enumerate(rows_m2):
                                wt_i = math.comb(n, i_w) * ((q - 1) ** i_w)
                                blk2.add_entry(0, 1 + bi, vid_1, wt_i)
                                if i_w >= d:
                                    blk2.add_entry(0, 1 + bi, orb_to_vid[("2", i_w)], -wt_i)
                            for i_w, j_w, t_ov, p_eq, v_amb, v_sub in valid_ijtp_m2:
                                bi = r_pos2.get(i_w)
                                bj = r_pos2.get(j_w)
                                if bi is None or bj is None:
                                    continue
                                av = alpha_qary_terwilliger_int(q, n, i_w, j_w, t_ov, p_eq, 0, 0)
                                if av != 0:
                                    blk2.add_entry(1 + bi, 1 + bj, v_amb, av)
                                    if v_sub is not None:
                                        blk2.add_entry(1 + bi, 1 + bj, v_sub, -av)
                            psd_blocks.append(blk2)
                        else:
                            d_sc2 = [
                                math.sqrt(
                                    float(math.comb(n + a_g - 2 * k_g, i_w - k_g) * ((q - 1) ** i_w))
                                    * max(1.0, est_M)
                                )
                                for i_w in rows_m2
                            ]
                            blk2 = PSDBlockSpec.empty(f"D1_comp_a{a_g}_k{k_g}", m_dim2, d_scale=d_sc2)
                            has_nz2 = False
                            for i_w, j_w, t_ov, p_eq, v_amb, v_sub in valid_ijtp_m2:
                                bi = r_pos2.get(i_w)
                                bj = r_pos2.get(j_w)
                                if bi is None or bj is None or t_ov < a_g:
                                    continue
                                av = alpha_qary_terwilliger_int(q, n, i_w, j_w, t_ov, p_eq, a_g, k_g)
                                if av != 0:
                                    blk2.add_entry(bi, bj, v_amb, av)
                                    if v_sub is not None:
                                        blk2.add_entry(bi, bj, v_sub, -av)
                                    has_nz2 = True
                            if has_nz2:
                                psd_blocks.append(blk2)

    # 3b. `|D| = 2` (`t in active_t_d2`: `M_{4,{v_1,v_2}}` with exact `+-1` pair-swap involution splitting!)
    t_list_for_conditioned = active_t_d2 if use_4word_d2 else []

    block_b1_forms: list[list[tuple[int, int]]] = [
        [(0, 1)],
        [(1, q - 1)],
        [(2, q - 1)],
        [(3, q - 1), (4, (q - 1) * (q - 2))],
    ]
    block_b2_forms: list[list[tuple[int, int]]] = [[(3, 1), (4, -1)]]

    block_a1_forms: list[list[tuple[int, int]]] = [
        [(5, 1)],
        [(6, 1)],
        [(7, q - 2)],
        [(8, 1)],
        [(9, 1)],
        [(10, q - 2)],
        [(11, q - 2)],
        [(12, q - 2)],
        [(13, q - 2)] + ([(14, (q - 2) * (q - 3))] if num_parts == 15 else []),
    ]
    block_a2_forms: list[list[tuple[int, int]]] = [[(13, 1), (14, -1)]] if num_parts == 15 else []

    for t in t_list_for_conditioned:
        nb = n - t
        max_na2 = 0 if q == 3 else t
        for na2 in range(max_na2 + 1):
            na1 = t - na2
            pa2_poly: PolyDict = {(0,) * num_parts: 1}
            if na2 > 0:
                pa2_poly = _eval_xpoly_to_part_poly({(na2,): 1}, block_a2_forms, num_parts, n, d)
                if not pa2_poly:
                    continue

            lams_a1 = enumerate_partitions(na1, 3)
            for nb2 in range(nb + 1):
                nb1 = nb - nb2
                pb2_poly: PolyDict = {(0,) * num_parts: 1}
                if nb2 > 0:
                    pb2_poly = _eval_xpoly_to_part_poly({(nb2,): 1}, block_b2_forms, num_parts, n, d)
                p_fixed = _mul_part_polys_pruned(pa2_poly, pb2_poly, n - d)
                if not p_fixed:
                    continue

                for kb in range(nb1 // 2 + 1):
                    lam_b1 = (nb1 - kb, kb) if kb > 0 else ((nb1,) if nb1 > 0 else ())
                    ssyt_b, _ = gijswijt_states_and_polys(2, lam_b1)
                    cb0_list = [sum(row[0] for row in tau) for tau in ssyt_b] if lam_b1 else [0]

                    for lam_a1 in lams_a1:
                        ssyt_a, _ = gijswijt_states_and_polys(3, lam_a1)
                        ca0_list = [sum(row[0] for row in tau) for tau in ssyt_a] if lam_a1 else [0]
                        ca1_list = [sum(row[1] for row in tau) for tau in ssyt_a] if lam_a1 else [0]

                        # Filter `(ia, ib)` to `X_{1}` (`t == 0`) or `X_{2, t}` (`t >= d`):
                        valid_ab: list[tuple[int, int]] = []
                        for ia in range(len(ssyt_a)):
                            ca0, ca1 = ca0_list[ia], ca1_list[ia]
                            for ib in range(len(ssyt_b)):
                                cb0 = cb0_list[ib]
                                d_v1 = n - (ca0 + cb0)
                                if t == 0:
                                    if d_v1 in d_set_with_0:
                                        valid_ab.append((ia, ib))
                                else:
                                    d_v2 = n - (ca1 + cb0)
                                    if (d_v1 == 0 and d_v2 == t) or (d_v1 == t and d_v2 == 0) or (
                                        d_v1 >= d and d_v2 >= d
                                    ):
                                        valid_ab.append((ia, ib))
                        if not valid_ab:
                            continue

                        ua_used = sorted({ia for ia, _ in valid_ab})
                        ub_used = sorted({ib for _, ib in valid_ab})
                        pa_cache: dict[tuple[int, int], PolyDict] = {}
                        for ia1 in ua_used:
                            for ia2 in ua_used:
                                xpa = gijswijt_cell_poly(3, lam_a1, ia1, ia2)
                                pa_cache[(ia1, ia2)] = _eval_xpoly_to_part_poly(xpa, block_a1_forms, num_parts, n, d)

                        pb_cache: dict[tuple[int, int], PolyDict] = {}
                        for ib1 in ub_used:
                            for ib2 in ub_used:
                                xpb = gijswijt_cell_poly(2, lam_b1, ib1, ib2)
                                pb_cache[(ib1, ib2)] = _eval_xpoly_to_part_poly(xpb, block_b1_forms, num_parts, n, d)

                        m_dim = len(valid_ab)
                        raw_cells = [[{} for _ in range(m_dim)] for _ in range(m_dim)]
                        for bi in range(m_dim):
                            ia1, ib1 = valid_ab[bi]
                            for bj in range(bi, m_dim):
                                ia2, ib2 = valid_ab[bj]
                                pab = _mul_part_polys_pruned(pa_cache[(ia1, ia2)], pb_cache[(ib1, ib2)], n - d)
                                if not pab:
                                    continue
                                ptot = _mul_part_polys_pruned(pab, p_fixed, n - d)
                                cell: dict[int, int] = {}
                                for exps, cv in ptot.items():
                                    vid = _vid_from_part_exps(exps)
                                    if vid is not None:
                                        cell[vid] = cell.get(vid, 0) + cv
                                raw_cells[bi][bj] = cell
                                if bi != bj:
                                    raw_cells[bj][bi] = cell

                        base_tag = f"D{'1' if t == 0 else f'2_t{t}'}_na{na1}_{na2}_nb{nb1}_{nb2}_kb{kb}_la{'_'.join(map(str, lam_a1))}"
                        if t > 0 and m_dim >= 2:
                            # Apply exact `+-1` pair-swap involution (`v_1 <-> v_2`, i.e., `0 <-> 1` on `lam_a1`, identity on `lam_b1`)!
                            Q_a = m3_swap01_involution(lam_a1)
                            # Build tensor-restricted `Q_full` on `valid_ab`:
                            ab_pos = {pair: idx for idx, pair in enumerate(valid_ab)}
                            Q_ab: list[list[Fraction]] = [[Fraction(0, 1)] * m_dim for _ in range(m_dim)]
                            for r_idx, (ia_r, ib_r) in enumerate(valid_ab):
                                for ia_c, qv in enumerate(Q_a[ia_r]):
                                    if qv != 0:
                                        c_idx = ab_pos[(ia_c, ib_r)]
                                        Q_ab[r_idx][c_idx] = qv
                            Q_tuple = tuple(tuple(row) for row in Q_ab)
                            plus_vecs, minus_vecs = _int_eigenspace_bases_pm1(Q_tuple, list(range(m_dim)))
                            for s_lbl, bvecs in (("sym", plus_vecs), ("anti", minus_vecs)):
                                if not bvecs:
                                    continue
                                b_dim = len(bvecs)
                                blk = PSDBlockSpec.empty(f"{base_tag}_{s_lbl}", b_dim)
                                has_nz = False
                                for bi in range(b_dim):
                                    for bj in range(bi, b_dim):
                                        acc: dict[int, int] = {}
                                        for ri, wi in bvecs[bi]:
                                            for rj, wj in bvecs[bj]:
                                                wij = wi * wj
                                                for vid, cv in raw_cells[ri][rj].items():
                                                    acc[vid] = acc.get(vid, 0) + wij * cv
                                        for vid, cv in acc.items():
                                            if cv != 0:
                                                blk.add_entry(bi, bj, vid, cv)
                                                has_nz = True
                                if has_nz:
                                    psd_blocks.append(blk)
                        else:
                            blk = PSDBlockSpec.empty(base_tag, m_dim)
                            has_nz = False
                            for bi in range(m_dim):
                                for bj in range(bi, m_dim):
                                    for vid, cv in raw_cells[bi][bj].items():
                                        if cv != 0:
                                            blk.add_entry(bi, bj, vid, cv)
                                            has_nz = True
                            if has_nz:
                                psd_blocks.append(blk)

    # Part 3c: Boolean Complement `M_{4, v_1, not v_2}(Y) >= 0` (`v_1 in C, v_2 notin C` at `t in active_t_d2`)!
    if use_4word_d2 and not use_lps_d0:
        mask_023 = (False, True, True, False, False, True)
        for t in active_t_d2:
            nb = n - t
            max_na2 = 0 if q == 3 else t
            for na2 in range(max_na2 + 1):
                na1 = t - na2
                pa2_c: PolyDict = {(0,) * num_parts: 1}
                if na2 > 0:
                    pa2_c = _eval_xpoly_to_part_poly({(na2,): 1}, block_a2_forms, num_parts, n, d, mask_023)
                    if not pa2_c:
                        continue
                lams_a1 = enumerate_partitions(na1, 3)
                for nb2 in range(nb + 1):
                    nb1 = nb - nb2
                    pb2_c2: PolyDict = {(0,) * num_parts: 1}
                    if nb2 > 0:
                        pb2_c2 = _eval_xpoly_to_part_poly({(nb2,): 1}, block_b2_forms, num_parts, n, d, mask_023)
                    p_fix_c = _mul_part_polys_pruned(pa2_c, pb2_c2, n - d, mask_023)
                    if not p_fix_c:
                        continue
                    for kb in range(nb1 // 2 + 1):
                        lam_b1 = (nb1 - kb, kb) if kb > 0 else ((nb1,) if nb1 > 0 else ())
                        ssyt_b, _ = gijswijt_states_and_polys(2, lam_b1)
                        cb0_list = [sum(row[0] for row in tau) for tau in ssyt_b] if lam_b1 else [0]
                        for lam_a1 in lams_a1:
                            ssyt_a, _ = gijswijt_states_and_polys(3, lam_a1)
                            ca0_list = [sum(row[0] for row in tau) for tau in ssyt_a] if lam_a1 else [0]
                            ca1_list = [sum(row[1] for row in tau) for tau in ssyt_a] if lam_a1 else [0]

                            valid_ab_c: list[tuple[int, int]] = []
                            for ia in range(len(ssyt_a)):
                                ca0, ca1 = ca0_list[ia], ca1_list[ia]
                                for ib in range(len(ssyt_b)):
                                    cb0 = cb0_list[ib]
                                    if ca1 == t and cb0 == nb:
                                        continue  # alpha == v_2 gives 0 identically
                                    d_v1 = n - (ca0 + cb0)
                                    if d_v1 in d_set_with_0:
                                        valid_ab_c.append((ia, ib))
                            if not valid_ab_c:
                                continue

                            ua_c = sorted({ia for ia, _ in valid_ab_c})
                            ub_c = sorted({ib for _, ib in valid_ab_c})
                            pa_cc: dict[tuple[int, int], PolyDict] = {}
                            for ia1 in ua_c:
                                for ia2 in ua_c:
                                    xpa = gijswijt_cell_poly(3, lam_a1, ia1, ia2)
                                    pa_cc[(ia1, ia2)] = _eval_xpoly_to_part_poly(xpa, block_a1_forms, num_parts, n, d, mask_023)
                            pb_cc: dict[tuple[int, int], PolyDict] = {}
                            for ib1 in ub_c:
                                for ib2 in ub_c:
                                    xpb = gijswijt_cell_poly(2, lam_b1, ib1, ib2)
                                    pb_cc[(ib1, ib2)] = _eval_xpoly_to_part_poly(xpb, block_b1_forms, num_parts, n, d, mask_023)

                            m_dim = len(valid_ab_c)
                            blk = PSDBlockSpec.empty(
                                f"D2_comp_t{t}_na{na1}_{na2}_nb{nb1}_{nb2}_kb{kb}_la{'_'.join(map(str, lam_a1))}",
                                m_dim,
                            )
                            has_nz = False
                            for bi in range(m_dim):
                                ia1, ib1 = valid_ab_c[bi]
                                for bj in range(bi, m_dim):
                                    ia2, ib2 = valid_ab_c[bj]
                                    pab = _mul_part_polys_pruned(pa_cc[(ia1, ia2)], pb_cc[(ib1, ib2)], n - d, mask_023)
                                    if not pab:
                                        continue
                                    ptot = _mul_part_polys_pruned(pab, p_fix_c, n - d, mask_023)
                                    cell: dict[int, int] = {}
                                    for exps, cv in ptot.items():
                                        # First term: `+Y({v_1, alpha, beta})` (`{0, 2, 3}` projection)
                                        e14 = exps[14] if num_parts == 15 else 0
                                        s_023 = exps[0] + exps[5]
                                        s_02 = exps[1] + exps[6] + exps[7]
                                        s_03 = exps[2] + exps[8] + exps[11]
                                        s_23 = exps[3] + exps[9] + exps[13]
                                        s_sep = exps[4] + exps[10] + exps[12] + e14
                                        d02 = s_03 + s_23 + s_sep
                                        d03 = s_02 + s_23 + s_sep
                                        d23 = s_02 + s_03 + s_sep
                                        if (0 < d02 < d) or (0 < d03 < d) or (0 < d23 < d):
                                            continue
                                        if d02 == 0 and d03 == 0:
                                            v_p = vid_1
                                        elif d02 == 0:
                                            v_p = orb_to_vid[("2", d03)]
                                        elif d03 == 0 or d23 == 0:
                                            v_p = orb_to_vid[("2", d02)]
                                        else:
                                            v_p = orb_to_vid.get(("3", canon_orb3(s_023, s_02, s_03, s_23, s_sep)))
                                        if v_p is not None:
                                            cell[v_p] = cell.get(v_p, 0) + cv
                                        # Second term: `-Y({v_1, v_2, alpha, beta})`
                                        v_m = _vid_from_part_exps(exps)
                                        if v_m is not None:
                                            cell[v_m] = cell.get(v_m, 0) - cv
                                    for vid, cv in cell.items():
                                        if cv != 0:
                                            blk.add_entry(bi, bj, vid, cv)
                                            has_nz = True
                            if has_nz:
                                psd_blocks.append(blk)

    psd_blocks = _finalize_qary_blocks(psd_blocks, vars_spec)

    if conditioned_x1:
        if use_lps_d0:
            raise ValueError("conditioned_x1=True is for homogeneous anchor hierarchies (GST, B3+, B4, B4+).")
        # Rescale `X(omega) := Y(omega) / Y(("1",))` (`X(("1",)) = 1`), maximizing `1 + sum_{t=d}^n comb(n,t)(q-1)^t X(2,t)`!
        # Every homogeneous PSD block and linear cut in `Y` remains 100% exact integer in `X` (`vid_1 -> -1`).
        sc0 = max(1.0, vars_spec[vid_1].solver_scale)
        sqrt_sc0 = math.sqrt(sc0)
        vars_x1 = [
            VarSpec(
                name=vars_spec[i].name,
                nonnegative=True,
                upper_bound=Fraction(1, 1) if not use_cuts else None,
                solver_scale=min(1.0, max(1e-8, vars_spec[i].solver_scale / sc0)) + 1e-15,
            )
            for i in range(1, len(vars_spec))
        ]
        cuts_x1: list[LinearCutSpec] = []
        for c_old in cuts:
            if c_old.tag == "box1_qn":
                continue
            c0_val = c_old.coeffs.get(vid_1, 0)
            nc = {vid - 1: cv for vid, cv in c_old.coeffs.items() if vid > 0 and cv != 0}
            if nc:
                cuts_x1.append(LinearCutSpec(tag=c_old.tag, coeffs=nc, rhs=c_old.rhs - c0_val))
        blks_x1: list[PSDBlockSpec] = []
        for b_old in psd_blocks:
            if b_old.tag == "Delsarte_V0":
                continue
            if b_old.tag in ("D1_comp_bordered", "D0_B1_k0_bordered"):
                # Keep the `(dim-1) x (dim-1)` homogeneous interior submatrix (`M''(0,0)` or `M_{4,empty}^{B_1, k=0}`)!
                sd = b_old.dim - 1
                if sd <= 0:
                    continue
                dsc_sub = [b_old.d_scale[1 + r] / sqrt_sc0 for r in range(sd)] if b_old.d_scale else None
                nb = PSDBlockSpec.empty(b_old.tag + "_homog", sd, d_scale=dsc_sub)
                has_any_sub = False
                for cj in range(sd):
                    for ri in range(cj + 1):
                        oc = b_old.upper_tri[((cj + 1) * (cj + 2)) // 2 + (ri + 1)]
                        nc_b: dict[int, Fraction] = {}
                        for vid, qv in oc.items():
                            if vid == -1:
                                continue
                            k2 = -1 if vid == 0 else vid - 1
                            nc_b[k2] = nc_b.get(k2, Fraction(0, 1)) + qv
                        nc_b = {k2: v2 for k2, v2 in nc_b.items() if v2 != 0}
                        if nc_b:
                            nb.upper_tri[(cj * (cj + 1)) // 2 + ri] = nc_b
                            has_any_sub = True
                if has_any_sub:
                    blks_x1.append(nb)
                continue
            dsc_h = [s / sqrt_sc0 for s in b_old.d_scale] if b_old.d_scale else None
            nb = PSDBlockSpec.empty(b_old.tag, b_old.dim, d_scale=dsc_h)
            for idx_e, oc in enumerate(b_old.upper_tri):
                if oc:
                    nc_b = {}
                    for vid, qv in oc.items():
                        k2 = -1 if vid == 0 else vid - 1
                        nc_b[k2] = nc_b.get(k2, Fraction(0, 1)) + qv
                    nc_b = {k2: v2 for k2, v2 in nc_b.items() if v2 != 0}
                    if nc_b:
                        nb.upper_tri[idx_e] = nc_b
            blks_x1.append(nb)

        obj_x1 = {orb_to_vid[("2", t)] - 1: Fraction(math.comb(n, t) * ((q - 1) ** t), 1) for t in d_list}
        return ExactBlockSDP(
            name=f"qary_q{q}_{level}_{n}_{d}_X1",
            vars=vars_x1,
            objective=obj_x1,
            obj_offset=Fraction(1, 1),
            obj_scale=Fraction(1, 1),
            psd_blocks=blks_x1,
            linear_cuts=cuts_x1,
            metadata={
                "domain": "qary_codes",
                "q": q,
                "n": n,
                "d": d,
                "level": level,
                "conditioned_x1": True,
                "num_orbits_3": len(orbits_3_set),
                "num_orbits_4": len(orbits_4_set),
                "var_orbits": var_orbits[1:],
            },
        )

    return ExactBlockSDP(
        name=f"qary_q{q}_{level}_{n}_{d}",
        vars=vars_spec,
        objective={vid_1: Fraction(1, 1)},
        obj_offset=Fraction(0, 1),
        obj_scale=Fraction(1, 1),
        psd_blocks=psd_blocks,
        linear_cuts=cuts,
        metadata={
            "domain": "qary_codes",
            "q": q,
            "n": n,
            "d": d,
            "level": level,
            "num_orbits_3": len(orbits_3_set),
            "num_orbits_4": len(orbits_4_set),
            "var_orbits": var_orbits,
        },
    )
