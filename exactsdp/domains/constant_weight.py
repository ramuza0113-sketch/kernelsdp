"""Constant-Weight Binary Error-Correcting Codes `A(n, d, w)` on `ExactSDP`.

Implements both Sven Polak's (*IEEE Trans. Inform. Theory* 65(1):28-38, 2019)
quadruple-codeword hierarchies `B_4(n, d, w)` and `A_4(n, d, w)` AND our new
multi-block fiber-projected hierarchies `B_4^+(n, d, w)` and `A_4^+(n, d, w)`:
  1. Pure-integer Gijswijt tableaux-differential block diagonalization (`m = 2` and `m = 4`),
  2. Exact rational `+-1` unordered-pair involution splitting on `|D| = 2` (`v_1 <-> v_2`)
     and common-nullspace principal-submatrix reduction across homogeneous blocks (`_finalize_psd_blocks`),
     cutting largest PSD block dimensions in half and restoring Slater interiority,
  3. First-principles multi-block constant-weight integer cutting planes:
     - 2-block doubly-constant-weight (`dcw_upper_pure_int`) + shortened tail-cap / MEL cuts on `Omega_2`,
     - 4-block quadruply-constant-weight (`qcw4_upper_pure_int`) + pair-ball clique cuts on `Omega_3`,
     - 8-block octuply-constant-weight (`ocw8_upper_pure_int`) cuts on `Omega_4`,
     which simultaneously tighten `B_4` / `A_4` AND equip every orbit variable in `Omega_4(n, d, w)`
     with a 2-variable integer DAG dominance cascade for zero-loss `ExactSDP` certification!
"""

from __future__ import annotations

import functools
import itertools
import math
from fractions import Fraction
from typing import Literal

from exactsdp.domains.binary_codes import (
    concavity_k_bound_int,
    cw_upper_pure_int,
    dcw_upper_pure_int,
    qcw4_upper_pure_int,
)
from exactsdp.ir import ExactBlockSDP, LinearCutSpec, PSDBlockSpec, VarSpec


def _build_cw3_perm_maps() -> list[tuple[int, ...]]:
    """6 permutations of 3 words acting on 8-tuples `(m_000, ..., m_111)`."""
    maps = []
    for perm in itertools.permutations(range(3)):
        mp = [0] * 8
        for idx in range(8):
            bits = [(idx >> 2) & 1, (idx >> 1) & 1, idx & 1]
            nb = (bits[perm[0]] << 2) | (bits[perm[1]] << 1) | bits[perm[2]]
            mp[nb] = idx
        maps.append(tuple(mp))
    return maps


def _build_cw4_perm_maps() -> list[tuple[int, ...]]:
    """24 permutations of 4 words acting on 16-tuples `(c_0000, ..., c_1111)`."""
    maps = []
    for perm in itertools.permutations(range(4)):
        mp = [0] * 16
        for idx in range(16):
            bits = [(idx >> 3) & 1, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1]
            nb = (bits[perm[0]] << 3) | (bits[perm[1]] << 2) | (bits[perm[2]] << 1) | bits[perm[3]]
            mp[nb] = idx
        maps.append(tuple(mp))
    return maps


CW3_PERM_MAPS = _build_cw3_perm_maps()
CW4_PERM_MAPS = _build_cw4_perm_maps()


def canon_cw3(m8: tuple[int, ...]) -> tuple[int, ...]:
    return min(tuple(m8[p] for p in mp) for mp in CW3_PERM_MAPS)


def canon_cw4(c16: tuple[int, ...]) -> tuple[int, ...]:
    return min(tuple(c16[p] for p in mp) for mp in CW4_PERM_MAPS)


@functools.lru_cache(maxsize=None)
def ocw8_upper_pure_int(blocks: tuple[tuple[int, int], ...], d: int, depth: int = 1) -> int:
    """First-principles upper bound for an 8-block partitioned constant-weight fiber."""
    norm = []
    for t, u in blocks:
        if u < 0 or u > t:
            return 0
        uc = min(u, t - u)
        if uc > 0:
            norm.append((t, uc))
    if not norm:
        return 1
    norm.sort(reverse=True)
    nt = tuple(norm)
    if len(nt) <= 4:
        return qcw4_upper_pure_int(nt, d, depth=depth)
    tot_w = sum(u for (_, u) in nt)
    if 2 * tot_w < d:
        return 1
    ub = concavity_k_bound_int(nt, d, max_k=64)
    if ub <= 1:
        return 1
    merged = list(nt[:3])
    t_tail = sum(t for t, _ in nt[3:])
    u_tail = sum(u for _, u in nt[3:])
    merged.append((t_tail, u_tail))
    ub = min(ub, qcw4_upper_pure_int(tuple(merged), d, depth=1))
    if depth > 0:
        t0, u0 = nt[0]
        b1 = list(nt)
        b1[0] = (t0 - 1, u0 - 1)
        ub = min(ub, (t0 * ocw8_upper_pure_int(tuple(b1), d, depth - 1)) // u0)
        b0 = list(nt)
        b0[0] = (t0 - 1, u0)
        ub = min(ub, (t0 * ocw8_upper_pure_int(tuple(b0), d, depth - 1)) // (t0 - u0))
    return ub


# ---------------------------------------------------------------------------
# Pure-Integer Gijswijt Tableaux-Differential Polynomial Engine (`m = 2, 4`)
# ---------------------------------------------------------------------------

PolyDict = dict[tuple[int, ...], int]


def _poly_mul(p: PolyDict, q: PolyDict) -> PolyDict:
    if not p or not q:
        return {}
    nv = len(next(iter(p)))
    out: PolyDict = {}
    for ea, ca in p.items():
        for eb, cb in q.items():
            ek = tuple(ea[k] + eb[k] for k in range(nv))
            nv_c = out.get(ek, 0) + ca * cb
            if nv_c:
                out[ek] = nv_c
            elif ek in out:
                del out[ek]
    return out


def _poly_pow(p: PolyDict, exp: int, nv: int) -> PolyDict:
    res: PolyDict = {(0,) * nv: 1}
    base = dict(p)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul(res, base)
        e >>= 1
        if e > 0:
            base = _poly_mul(base, base)
    return res


def _apply_row_op(p: PolyDict, m: int, i_sym: int, j_sym: int) -> PolyDict:
    """Apply `d_{i -> j} = sum_{s=0}^{m-1} x_{i,s} d/dx_{j,s}` (0-indexed symbols)."""
    out: PolyDict = {}
    row_i = i_sym * m
    row_j = j_sym * m
    for exps, coeff in p.items():
        for s in range(m):
            ej = exps[row_j + s]
            if ej > 0:
                ne = list(exps)
                ne[row_j + s] -= 1
                ne[row_i + s] += 1
                tk = tuple(ne)
                nc = out.get(tk, 0) + coeff * ej
                if nc:
                    out[tk] = nc
                elif tk in out:
                    del out[tk]
    return out


def _apply_col_op(p: PolyDict, m: int, j_sym: int, i_sym: int) -> PolyDict:
    """Apply `d^*_{j -> i} = sum_{s=0}^{m-1} x_{s,i} d/dx_{s,j}` (0-indexed symbols)."""
    out: PolyDict = {}
    for exps, coeff in p.items():
        for s in range(m):
            ej = exps[s * m + j_sym]
            if ej > 0:
                ne = list(exps)
                ne[s * m + j_sym] -= 1
                ne[s * m + i_sym] += 1
                tk = tuple(ne)
                nc = out.get(tk, 0) + coeff * ej
                if nc:
                    out[tk] = nc
                elif tk in out:
                    del out[tk]
    return out


@functools.lru_cache(maxsize=None)
def _det_poly(m: int, k: int) -> PolyDict:
    """Exact polynomial `det((x_{i,j})_{0 <= i,j < k})` in `m*m` variables."""
    nv = m * m
    out: PolyDict = {}
    for perm in itertools.permutations(range(k)):
        inv = sum(1 for a in range(k) for b in range(a + 1, k) if perm[a] > perm[b])
        sgn = -1 if (inv & 1) else 1
        ex = [0] * nv
        for r in range(k):
            ex[r * m + perm[r]] = 1
        out[tuple(ex)] = sgn
    return out


@functools.lru_cache(maxsize=None)
def _base_P_lambda(m: int, lam: tuple[int, ...]) -> PolyDict:
    """Exact integer `P_lambda / prod (k!)^(lam_k - lam_{k+1})` (Polak Appendix 1 Eq. 35 & line 639)."""
    nv = m * m
    h = len(lam)
    res: PolyDict = {(0,) * nv: 1}
    for k in range(1, h + 1):
        diff = lam[k - 1] - (lam[k] if k < h else 0)
        if diff > 0:
            res = _poly_mul(res, _poly_pow(_det_poly(m, k), diff, nv))
    return res


def enumerate_partitions(n_val: int, max_height: int) -> list[tuple[int, ...]]:
    if n_val == 0:
        return [()]
    out: list[tuple[int, ...]] = []

    def rec(rem: int, max_part: int, parts: list[int]) -> None:
        if rem == 0:
            out.append(tuple(parts))
            return
        if len(parts) == max_height:
            return
        min_first = (rem + (max_height - len(parts)) - 1) // (max_height - len(parts))
        for p in range(min(rem, max_part), min_first - 1, -1):
            parts.append(p)
            rec(rem - p, p, parts)
            parts.pop()

    rec(n_val, n_val, [])
    return out


def enumerate_semistandard_row_counts(lam: tuple[int, ...], m: int) -> list[tuple[tuple[int, ...], ...]]:
    """Enumerate semistandard Young tableaux up to row-equivalence (`tau ~ tau'`).

    A row-equivalence class of semistandard `lam`-tableaux over `{0, ..., m-1}` is uniquely
    determined by `t_mat[r][sym]` = count of symbol `sym` in row `r` (`0 <= r < len(lam)`):
      - `sum_{sym} t_mat[r][sym] == lam[r]`,
      - Semistandardness (`strictly increasing down columns`) holds iff for every `r >= 1`
        and every `k in 0..m-1`, `sum_{sym <= k} t_mat[r][sym] <= sum_{sym <= k-1} t_mat[r-1][sym]`!
    """
    h = len(lam)
    if h == 0:
        return [()]
    results: list[tuple[tuple[int, ...], ...]] = []

    def gen_row_comp(row_len: int, sym: int, rem: int, cur: list[int]):
        if sym == m - 1:
            cur.append(rem)
            yield tuple(cur)
            cur.pop()
            return
        for c in range(rem + 1):
            cur.append(c)
            yield from gen_row_comp(row_len, sym + 1, rem - c, cur)
            cur.pop()

    def backtrack(r: int, rows_so_far: list[tuple[int, ...]]) -> None:
        if r == h:
            results.append(tuple(rows_so_far))
            return
        # Note: in row `r` (0-indexed), every entry must be `>= r` because columns strictly increase!
        prev = rows_so_far[-1] if r > 0 else None
        for comp in gen_row_comp(lam[r], 0, lam[r], []):
            if any(comp[s] > 0 for s in range(min(r, m))):
                continue
            if prev is not None:
                ok = True
                psum_cur = 0
                psum_prev = 0
                for k in range(m):
                    psum_cur += comp[k]
                    if k > 0:
                        psum_prev += prev[k - 1]
                    if psum_cur > psum_prev:
                        ok = False
                        break
                if not ok:
                    continue
            rows_so_far.append(comp)
            backtrack(r + 1, rows_so_far)
            rows_so_far.pop()

    backtrack(0, [])
    return results


@functools.lru_cache(maxsize=None)
def gijswijt_poly_m2(
    n_blk: int,
    k_blk: int,
    i_wt: int,
    j_wt: int,
) -> PolyDict:
    """Exact integer Gijswijt polynomial for `m = 2`, `lam = (n_blk - k_blk, k_blk)`.

    `i_wt` is row-symbol-1 count (`q[2] + q[3]`, word `alpha`),
    `j_wt` is col-symbol-1 count (`q[1] + q[3]`, word `beta`).
    """
    lam = (n_blk - k_blk, k_blk) if k_blk > 0 else (n_blk,) if n_blk > 0 else ()
    if n_blk == 0:
        return {(0, 0, 0, 0): 1} if (k_blk == 0 and i_wt == 0 and j_wt == 0) else {}
    p = _base_P_lambda(2, lam)
    t_21 = i_wt - k_blk
    s_21 = j_wt - k_blk
    for _ in range(t_21):
        p = _apply_row_op(p, 2, 1, 0)
    for _ in range(s_21):
        p = _apply_col_op(p, 2, 0, 1)
    div = math.factorial(t_21) * math.factorial(s_21)
    return {ek: cv // div for ek, cv in p.items() if cv != 0}


def gijswijt_row_states_m4(
    lam: tuple[int, ...],
    tau_list: list[tuple[tuple[int, ...], ...]],
) -> list[PolyDict]:
    """Precompute `(prod_{j=h-1..0} prod_{i>j} 1/t(i,j)! (d_{i->j})^{t(i,j)}) P_lambda` for each `tau` (`m = 4`)."""
    base = _base_P_lambda(4, lam)
    h = len(lam)
    tau_polys: list[PolyDict] = []
    for tau in tau_list:
        p = base
        for j in range(min(3, h) - 1, -1, -1):
            for i in range(j + 1, 4):
                cnt = tau[j][i]
                if cnt > 0:
                    for _ in range(cnt):
                        p = _apply_row_op(p, 4, i, j)
                    fac = math.factorial(cnt)
                    p = {ek: cv // fac for ek, cv in p.items() if cv != 0}
        tau_polys.append(p)
    return tau_polys


def gijswijt_apply_sigma_m4(
    tau_poly: PolyDict,
    sigma: tuple[tuple[int, ...], ...],
) -> PolyDict:
    """Apply `prod_{j=h-1..0} prod_{i>j} 1/s(i,j)! (d^*_{j->i})^{s(i,j)}` to `tau_poly`."""
    p = tau_poly
    h = len(sigma)
    for j in range(min(3, h) - 1, -1, -1):
        for i in range(j + 1, 4):
            cnt = sigma[j][i]
            if cnt > 0:
                for _ in range(cnt):
                    p = _apply_col_op(p, 4, j, i)
                fac = math.factorial(cnt)
                p = {ek: cv // fac for ek, cv in p.items() if cv != 0}
    return p


# ---------------------------------------------------------------------------
# Orbit Mapping & Main `ExactBlockSDP` Builder for `B_4`, `B_4^+`, `A_4`, `A_4^+`
# ---------------------------------------------------------------------------


def _orbit_from_c16(c16: tuple[int, ...], d: int, w: int):
    """Map a 16-tuple `c16` of column counts on `{0,1}^4` to its `S_n`-orbit on `C_4(n,d,w)`."""
    # Check weights == w
    for r in range(4):
        shift = 3 - r
        wt = sum(c16[idx] for idx in range(16) if (idx >> shift) & 1)
        if wt != w:
            return None
    # Pairwise distances
    dists = [[0] * 4 for _ in range(4)]
    for r in range(4):
        sr = 3 - r
        for s in range(r + 1, 4):
            ss = 3 - s
            dh = sum(c16[idx] for idx in range(16) if ((idx >> sr) & 1) != ((idx >> ss) & 1))
            if dh != 0 and dh < d:
                return None
            dists[r][s] = dh
            dists[s][r] = dh
    # Deduplicate distinct words
    reps: list[int] = [0]
    for r in range(1, 4):
        if all(dists[r][prev] > 0 for prev in reps):
            reps.append(r)
    sz = len(reps)
    if sz == 1:
        return ("1",)
    if sz == 2:
        return ("2", dists[reps[0]][reps[1]] // 2)
    if sz == 3:
        r0, r1, r2 = reps
        s0, s1, s2 = 3 - r0, 3 - r1, 3 - r2
        m8 = [0] * 8
        for idx, cnt in enumerate(c16):
            if cnt:
                nb = (((idx >> s0) & 1) << 2) | (((idx >> s1) & 1) << 1) | ((idx >> s2) & 1)
                m8[nb] += cnt
        return ("3", canon_cw3(tuple(m8)))
    return ("4", canon_cw4(c16))


def build_constant_weight_sdp(
    n: int,
    d: int,
    w: int,
    *,
    level: Literal["B4", "B4+", "A4", "A4+"] = "B4+",
    max_vars: int | None = None,
) -> ExactBlockSDP:
    """Build exact pure-integer `ExactBlockSDP` for constant-weight codes `A(n, d, w)`.

    Uses Polak's normalized formulation (`polak_2019.tex` Appendix 2 Eq. 39 (`prog3`)):
      Set `z(omega_0) = 1` (singleton orbit fixed to `1`) and maximize:
        `1 + sum_{t = d/2}^w comb(w, t) comb(n - w, t) z(omega_t)`
      subject to `M_lambda(z) >= 0` for all active representation blocks and `z(omega) >= 0`!
    Why Eq. (39) (`prog3`) is superior to Eq. (38) (`prog2`):
      1. Eliminates the homogeneous ray/rank-1 boundary block `T'` completely, making the primal
         strictly bounded and interior-point convergence dramatically cleaner!
      2. Fixes `z(omega_0) = 1` directly (`vid = -1` constant slot in `ExactBlockSDP`), reducing
         variable count by 1 and turning Level-2 fiber cuts into direct upper bounds on `z(omega_t)`!
    """
    if d % 2 != 0:
        d += 1
    if w > n - w:
        w = n - w
    if 2 * w < d:
        raise ValueError(f"Trivial parameter 2*w={2*w} < d={d}: A({n},{d},{w}) = 1")

    use_a4 = level in ("A4", "A4+")
    use_cuts = level in ("B4+", "A4+")
    t_list = list(range(d // 2, w + 1))
    t_valid_with_0 = {0} | set(t_list)

    # 1. Enumerate all valid S_n-orbits in Omega_2, Omega_3, Omega_4!
    # Notice: every orbit in Omega_3 U Omega_4 contains at least one pair at distance `2*t` (`t in t_list`).
    # Fixing `(v_1, v_2)` at distance `2*t` gives the 4-block lengths `(t, w - t, t, n - w - t)`!
    # Enumerating `(alpha, beta)` on `(t, w - t, t, n - w - t)` visits 100% of Omega_2, Omega_3, Omega_4
    # in milliseconds instead of blind 16-variable enumeration!
    orbits_2 = [("2", t) for t in t_list]
    orbits_3_set: set[tuple] = set()
    orbits_4_set: set[tuple] = set()

    # Cache per-`t` valid `(a1, a2, a3, a4)` local 4-tuples `a_r = (a00, a01, a10, a11)` summing to `n_r`!
    t_local_quads: dict[int, list[tuple[tuple[int, int, int, int], ...]]] = {}

    def _comps4(tot: int):
        for x0 in range(tot + 1):
            for x1 in range(tot - x0 + 1):
                for x2 in range(tot - x0 - x1 + 1):
                    yield (x0, x1, x2, tot - x0 - x1 - x2)

    # First enumerate valid single-word fibers `(u1, u2, u3, u4)` around `(v1, v2)` at distance `2*t`:
    # For a word `alpha` with `u_r` ones on block `r` (`n = (t, w-t, t, n-w-t)`):
    #   wt(alpha) = u1 + u2 + u3 + u4 == w
    #   d(v1, alpha) = (t - u1) + (w - t - u2) + u3 + u4 = 2*(w - u1 - u2) => `w - u1 - u2 in t_valid_with_0`
    #   d(v2, alpha) = u1 + (w - t - u2) + (t - u3) + u4 = 2*(w - u2 - u3) => `w - u2 - u3 in t_valid_with_0`
    t_single_fibers: dict[int, list[tuple[int, int, int, int]]] = {}
    for t in [0] + t_list:
        n1, n2, n3, n4 = t, w - t, t, n - w - t
        fibs: list[tuple[int, int, int, int]] = []
        for u1 in range(min(n1, w) + 1):
            for u2 in range(min(n2, w - u1) + 1):
                if (w - u1 - u2) not in t_valid_with_0:
                    continue
                for u3 in range(min(n3, w - u1 - u2) + 1):
                    u4 = w - u1 - u2 - u3
                    if 0 <= u4 <= n4 and (w - u2 - u3) in t_valid_with_0:
                        fibs.append((u1, u2, u3, u4))
        if max_vars is not None and len(fibs) > 44:
            raise ValueError(f"Fiber state count {len(fibs)} at t={t} exceeds fast threshold for max_vars={max_vars}")
        t_single_fibers[t] = fibs

    # Now for each `t in [0] + t_list`, enumerate pairs `(alpha, beta)` from `fibs x fibs`:
    # On each block `r` of length `n_r`, given `u_r = a10 + a11` (ones of alpha) and `v_r = a01 + a11` (ones of beta),
    # `a11` ranges from `max(0, u_r + v_r - n_r)` to `min(u_r, v_r)`, and `d(alpha, beta) = 2*(w - sum_r a11_r)`!
    t_pair_configs: dict[int, list[tuple[int, int, tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int], tuple]]] = {}
    t_valid_sorted = sorted(t_valid_with_0)
    orb_cache: dict[tuple[int, ...], tuple | None] = {}

    for t in [0] + t_list:
        n_vec = (t, w - t, t, n - w - t)
        fibs = t_single_fibers[t]
        n_fibs = len(fibs)
        configs = []
        for idx_u in range(n_fibs):
            u_vec = fibs[idx_u]
            for idx_v in range(idx_u, n_fibs):
                v_vec = fibs[idx_v]
                r0 = range(max(0, u_vec[0] + v_vec[0] - n_vec[0]), min(u_vec[0], v_vec[0]) + 1)
                r1 = range(max(0, u_vec[1] + v_vec[1] - n_vec[1]), min(u_vec[1], v_vec[1]) + 1)
                r2 = range(max(0, u_vec[2] + v_vec[2] - n_vec[2]), min(u_vec[2], v_vec[2]) + 1)
                lo3 = max(0, u_vec[3] + v_vec[3] - n_vec[3])
                hi3 = min(u_vec[3], v_vec[3])
                for a11_0 in r0:
                    for a11_1 in r1:
                        s01 = a11_0 + a11_1
                        for a11_2 in r2:
                            rem_w = w - (s01 + a11_2)
                            for t_ab in t_valid_sorted:
                                a11_3 = rem_w - t_ab
                                if a11_3 < lo3 or a11_3 > hi3:
                                    continue
                                q0 = (n_vec[0] - u_vec[0] - v_vec[0] + a11_0, v_vec[0] - a11_0, u_vec[0] - a11_0, a11_0)
                                q1 = (n_vec[1] - u_vec[1] - v_vec[1] + a11_1, v_vec[1] - a11_1, u_vec[1] - a11_1, a11_1)
                                q2 = (n_vec[2] - u_vec[2] - v_vec[2] + a11_2, v_vec[2] - a11_2, u_vec[2] - a11_2, a11_2)
                                q3 = (n_vec[3] - u_vec[3] - v_vec[3] + a11_3, v_vec[3] - a11_3, u_vec[3] - a11_3, a11_3)
                                c16 = q3 + q2 + q0 + q1
                                if c16 in orb_cache:
                                    orb = orb_cache[c16]
                                else:
                                    orb = _orbit_from_c16(c16, d, w)
                                    orb_cache[c16] = orb
                                if orb is not None:
                                    configs.append((idx_u, idx_v, q0, q1, q2, q3, orb))
                                    if orb[0] == "3":
                                        orbits_3_set.add(orb)
                                    elif orb[0] == "4":
                                        orbits_4_set.add(orb)
        t_pair_configs[t] = configs

    var_orbits: list[tuple] = orbits_2 + sorted(orbits_3_set) + sorted(orbits_4_set)
    if max_vars is not None and len(var_orbits) > max_vars:
        raise ValueError(f"Orbit count {len(var_orbits)} exceeds max_vars={max_vars}")
    orb_to_vid: dict[tuple, int] = {o: idx for idx, o in enumerate(var_orbits)}
    # Remember: `("1",)` is fixed to `1` (`vid = -1`, constant term in `ExactBlockSDP`!)

    # Compute orbit sizes relative to `comb(n, w)` for geometric solver scaling
    total_words = math.comb(n, w)
    orb_rel_size: dict[tuple, float] = {}
    for t in t_list:
        orb_rel_size[("2", t)] = float(math.comb(w, t) * math.comb(n - w, t))
    for o in orbits_3_set:
        m8 = o[1]
        rem, mult = n, 1
        for cnt in m8:
            mult *= math.comb(rem, cnt)
            rem -= cnt
        n_p = len({tuple(m8[p] for p in mp) for mp in CW3_PERM_MAPS})
        orb_rel_size[o] = max(1.0, float(mult * n_p) / (6.0 * float(total_words)))
    for o in orbits_4_set:
        c16 = o[1]
        rem, mult = n, 1
        for cnt in c16:
            mult *= math.comb(rem, cnt)
            rem -= cnt
        n_p = len({tuple(c16[p] for p in mp) for mp in CW4_PERM_MAPS})
        orb_rel_size[o] = max(1.0, float(mult * n_p) / (24.0 * float(total_words)))

    vars_spec = [
        VarSpec(
            name=f"cw_{idx}_{o[0]}",
            nonnegative=True,
            upper_bound=None,
            solver_scale=1.0 / math.sqrt(orb_rel_size[o]),
        )
        for idx, o in enumerate(var_orbits)
    ]

    # Objective: `1 + sum_{t = d/2}^w comb(w, t) comb(n - w, t) z(omega_t)`
    objective_dict = {
        orb_to_vid[("2", t)]: Fraction(math.comb(w, t) * math.comb(n - w, t), 1)
        for t in t_list
    }

    cuts: list[LinearCutSpec] = []

    def add_cut(tag: str, coeffs: dict[int, int], rhs: int = 0) -> None:
        clean = {vid: val for vid, val in coeffs.items() if val != 0}
        if clean:
            cuts.append(LinearCutSpec(tag=tag, coeffs=clean, rhs=rhs))

    # -----------------------------------------------------------------------
    # Multi-Block Constant-Weight Fiber Cutting Planes (`B_4^+` and `A_4^+`)
    # -----------------------------------------------------------------------
    if use_cuts:
        # 1. Level-2: Doubly-constant-weight 2-block fiber bounds around `v_1` (`z(omega_0) = 1`)
        for t in t_list:
            ub_dcw = dcw_upper_pure_int(w, w - t, n - w, t, d)
            lhs_2 = math.comb(w, t) * math.comb(n - w, t)
            add_cut(f"dcw2_t{t}", {orb_to_vid[("2", t)]: lhs_2}, rhs=ub_dcw)

        # Shortened 1-anchor spherical-cap / clique cuts on `Omega_2`:
        # Fix `v_1` (`wt = w`) and fix `s1` coords inside `supp(v_1)` to `0` (`alpha` must have `0` there)
        # and `s2` coords outside `supp(v_1)` to `1` (`alpha` must have `1` there).
        # Wait: any two words `alpha, beta` in that sub-fiber agree on `s1 + s2` positions and on the
        # remaining `(w - s1, n - w - s2)` blocks have weights `(w - t - 0, t - s2)`? Wait:
        # Let's require `alpha` has `1` on `s1` chosen positions of `supp(v_1)` and `1` on `s2` chosen
        # positions of `[n]\supp(v_1)`! Then remaining weight of `alpha` is `w - s1 - s2` on `n - s1 - s2` coords!
        # Whenever `2 * (w - s1 - s2) < d`, AT MOST ONE codeword of `C` can contain those `s1 + s2` ones!!
        # DOUBLE-COUNTING IDENTITY (100% first-principles!):
        # For fixed `v_1 in C` and any subset `S_1 subseteq supp(v_1)` (`|S_1|=s1`) and `S_2 subseteq [n]\supp(v_1)` (`|S_2|=s2`)
        # with `2*(w - s1 - s2) < d` (and `s1 + s2 <= w`):
        #   `|{u in C : S_1 U S_2 subseteq supp(u)}| <= 1`!
        # Note `v_1` itself contains `S_1 U S_2` iff `s2 == 0`!
        #   - Case `s2 == 0` (`2*(w - s1) < d`): `v_1` ALREADY contains `S_1`, so NO `u != v_1` can have `w - t >= s1`,
        #     which just says `2*t >= d` (already enforced).
        #   - Case `s2 >= 1` and `2*(w - s1 - s2) < d`: `v_1` does NOT contain `S_2`, so across all `u in C \ {v_1}`,
        #     summing `1_{S_1 U S_2 subseteq supp(u)}` over all `comb(w, s1)*comb(n-w, s2)` choices of `(S_1, S_2)` gives:
        #       `sum_{t = max(d//2, s2)}^{w - s1} comb(w - t, s1) * comb(t, s2) * N_t(v_1) <= comb(w, s1) * comb(n - w, s2)`!
        #     And more generally, for ANY `(s1, s2)` with `s2 >= 1` and `s1 + s2 <= w`, the number of words containing `S_1 U S_2`
        #     is at most `dcw_upper_pure_int(w - s1, w - t - s1, ...)` -> across ALL `t`, it is a constant-weight code of length
        #     `n - s1 - s2`, weight `w - s1 - s2`, min distance `d`, so `<= cw_upper_pure_int(n - s1 - s2, d, w - s1 - s2)`!!
        # WHOA!! CHECK THAT IDENTITY AGAIN:
        # Fix `v_1 in C`, `S_1 subseteq supp(v_1)` (`|S_1|=s1`), `S_2 subseteq [n]\supp(v_1)` (`|S_2|=s2`, `s2 >= 1`).
        # Deleting coordinates `S_1 U S_2` from `{u in C : S_1 U S_2 subseteq supp(u)}` produces a constant-weight code
        # of length `n - s1 - s2`, constant weight `w - s1 - s2`, and minimum distance `>= d`!
        # Furthermore, EVERY such `u` is disjoint from `v_1`? No, `v_1` is NOT in `{u : S_2 subseteq supp(u)}` because `s2 >= 1`!
        # Therefore, for EVERY `s1 >= 0, s2 >= 1` with `s1 + s2 <= w`:
        #   `sum_{t = max(d//2, s2)}^{w - s1} comb(w - t, s1) * comb(t, s2) * [comb(w, t)*comb(n - w, t) * z(omega_t)]`
        #     `<= comb(w, s1) * comb(n - w, s2) * cw_upper_pure_int(n - s1 - s2, d, w - s1 - s2)`!!
        # Let's ALSO include fixing zeros (`Z_1 subseteq supp(v_1)`, `|Z_1|=z1 >= 1`, `Z_2 subseteq [n]\supp(v_1)`, `|Z_2|=z2 >= 0`):
        # Since `z1 >= 1`, `v_1` is NOT in `{u in C : supp(u) cap (Z_1 U Z_2) = empty}`!
        # Deleting `Z_1 U Z_2` gives a constant-weight code of length `n - z1 - z2`, weight `w`, min distance `d`!
        #   `sum_{t = max(d//2, z1)}^{min(w, n - w - z2)} comb(t, z1) * comb(n - w - t, z2) * [comb(w, t)*comb(n - w, t) * z(omega_t)]`
        #     `<= comb(w, z1) * comb(n - w, z2) * cw_upper_pure_int(n - z1 - z2, d, w)`!!
        for s1 in range(0, w + 1):
            for s2 in range(1, min(w - s1, n - w) + 1):
                if s1 + s2 > 8:
                    continue
                ub_sub = cw_upper_pure_int(n - s1 - s2, d, w - s1 - s2)
                rhs_v = math.comb(w, s1) * math.comb(n - w, s2) * ub_sub
                c_sub: dict[int, int] = {}
                for t in t_list:
                    if s2 <= t <= w - s1:
                        c_sub[orb_to_vid[("2", t)]] = (
                            math.comb(w - t, s1) * math.comb(t, s2) * math.comb(w, t) * math.comb(n - w, t)
                        )
                if len(c_sub) >= 2 or (len(c_sub) == 1 and next(iter(c_sub.values())) > rhs_v):
                    add_cut(f"ones_subcode_s{s1}_{s2}", c_sub, rhs=rhs_v)

        for z1 in range(1, min(w, 7) + 1):
            for z2 in range(0, min(n - 2 * w + z1, 8 - z1) + 1):
                if n - z1 - z2 < w:
                    continue
                ub_sub = cw_upper_pure_int(n - z1 - z2, d, w)
                rhs_v = math.comb(w, z1) * math.comb(n - w, z2) * ub_sub
                c_sub = {}
                for t in t_list:
                    if z1 <= t <= n - w - z2:
                        c_sub[orb_to_vid[("2", t)]] = (
                            math.comb(t, z1) * math.comb(n - w - t, z2) * math.comb(w, t) * math.comb(n - w, t)
                        )
                if len(c_sub) >= 2:
                    add_cut(f"zeros_subcode_z{z1}_{z2}", c_sub, rhs=rhs_v)

        # 2. Level-3: Deduplicated 4-block fiber cuts (`best ratio ub_4 / lhs_3` per `(vid_3, vid_2t)`)
        best_q4_cuts: dict[tuple[int, int], tuple[int, int]] = {}
        fallback_q4: dict[int, tuple[int, int, int]] = {}
        seen_cliques: set[tuple[int, tuple[tuple[int, int], ...]]] = set()

        for t in t_list:
            n1, n2, n3, n4 = t, w - t, t, n - w - t
            vid_2t = orb_to_vid[("2", t)]
            for u1, u2, u3, u4 in t_single_fibers[t]:
                if (w - u1 - u2) == 0 or (w - u2 - u3) == 0:
                    continue
                m8 = (n4 - u4, u4, n3 - u3, u3, n1 - u1, u1, n2 - u2, u2)
                orb3 = ("3", canon_cw3(m8))
                if orb3 not in orb_to_vid:
                    continue
                vid_3 = orb_to_vid[orb3]
                lhs_3 = math.comb(n1, u1) * math.comb(n2, u2) * math.comb(n3, u3) * math.comb(n4, u4)
                ub_4 = qcw4_upper_pure_int(((n1, u1), (n2, u2), (n3, u3), (n4, u4)), d, depth=1)
                g34 = math.gcd(lhs_3, ub_4)
                lhs_3 //= g34
                ub_4 //= g34
                if vid_3 not in fallback_q4 or ub_4 * fallback_q4[vid_3][1] < fallback_q4[vid_3][2] * lhs_3:
                    fallback_q4[vid_3] = (vid_2t, lhs_3, ub_4)
                if ub_4 * g34 < lhs_3 * g34:
                    prev = best_q4_cuts.get((vid_3, vid_2t))
                    if prev is None or ub_4 * prev[0] < prev[1] * lhs_3:
                        best_q4_cuts[(vid_3, vid_2t)] = (lhs_3, ub_4)

            active_fibs = [
                uv for uv in t_single_fibers[t] if (w - uv[0] - uv[1]) >= d // 2 and (w - uv[1] - uv[2]) >= d // 2
            ]
            if len(active_fibs) >= 2:
                n_vec = (n1, n2, n3, n4)

                def _max_dist_uv(ua: tuple[int, int, int, int], ub_f: tuple[int, int, int, int]) -> int:
                    min_ov = sum(max(0, ua[r] + ub_f[r] - n_vec[r]) for r in range(4))
                    return 2 * (w - min_ov)

                for seed_i, seed_u in enumerate(active_fibs):
                    if _max_dist_uv(seed_u, seed_u) >= d:
                        continue
                    clique = [seed_u]
                    for other_u in active_fibs:
                        if other_u == seed_u or _max_dist_uv(other_u, other_u) >= d:
                            continue
                        if all(_max_dist_uv(other_u, cu) < d for cu in clique):
                            clique.append(other_u)
                    if len(clique) >= 2:
                        c_clq: dict[int, int] = {vid_2t: -1}
                        for cu1, cu2, cu3, cu4 in clique:
                            m8 = (n4 - cu4, cu4, n3 - cu3, cu3, n1 - cu1, cu1, n2 - cu2, cu2)
                            v3 = orb_to_vid[("3", canon_cw3(m8))]
                            mult = math.comb(n1, cu1) * math.comb(n2, cu2) * math.comb(n3, cu3) * math.comb(n4, cu4)
                            c_clq[v3] = c_clq.get(v3, 0) + mult
                        sig_clq = (vid_2t, tuple(sorted(c_clq.items())))
                        if sig_clq not in seen_cliques:
                            seen_cliques.add(sig_clq)
                            add_cut(f"pair_clq_t{t}_s{seed_i}", c_clq, rhs=0)

        covered_3 = {v3 for (v3, _) in best_q4_cuts}
        for vid_3, (vid_2t, lhs_3, ub_4) in fallback_q4.items():
            if vid_3 not in covered_3:
                best_q4_cuts[(vid_3, vid_2t)] = (lhs_3, ub_4)
        for (vid_3, vid_2t), (lhs_3, ub_4) in sorted(best_q4_cuts.items()):
            add_cut(f"qcw4_{vid_3}_{vid_2t}", {vid_3: lhs_3, vid_2t: -ub_4}, rhs=0)

        # 3. Level-4: Octuply-constant-weight 8-block fiber cuts on `Omega_4 -> Omega_3`
        best_o8_cuts: dict[tuple[int, int], tuple[int, int]] = {}
        fallback_o8: dict[int, tuple[int, int, int]] = {}
        for o4 in sorted(orbits_4_set):
            vid_4 = orb_to_vid[o4]
            c16 = o4[1]
            for perm_c16 in {tuple(c16[p] for p in mp) for mp in CW4_PERM_MAPS}:
                # Project onto first 3 words `(m_000 .. m_111)` and 4th word weights `(u_0 .. u_7)`
                m8 = tuple(perm_c16[2 * b] + perm_c16[2 * b + 1] for b in range(8))
                u8 = tuple(perm_c16[2 * b + 1] for b in range(8))
                orb3 = ("3", canon_cw3(m8))
                if orb3 not in orb_to_vid:
                    continue
                vid_3 = orb_to_vid[orb3]
                lhs_4 = 1
                for b in range(8):
                    lhs_4 *= math.comb(m8[b], u8[b])
                blocks_8 = tuple((m8[b], u8[b]) for b in range(8) if m8[b] > 0)
                ub_8 = ocw8_upper_pure_int(blocks_8, d)
                if vid_4 not in fallback_o8 or ub_8 * fallback_o8[vid_4][1] < fallback_o8[vid_4][2] * lhs_4:
                    fallback_o8[vid_4] = (vid_3, lhs_4, ub_8)
                if ub_8 < lhs_4:
                    prev = best_o8_cuts.get((vid_4, vid_3))
                    if prev is None or ub_8 * prev[0] < prev[1] * lhs_4:
                        best_o8_cuts[(vid_4, vid_3)] = (lhs_4, ub_8)
        covered_4 = {v4 for (v4, _) in best_o8_cuts}
        for vid_4, (vid_3, lhs_4, ub_8) in fallback_o8.items():
            if vid_4 not in covered_4:
                best_o8_cuts[(vid_4, vid_3)] = (lhs_4, ub_8)
        for (vid_4, vid_3), (lhs_4, ub_8) in sorted(best_o8_cuts.items()):
            add_cut(f"ocw8_{vid_4}_{vid_3}", {vid_4: lhs_4, vid_3: -ub_8}, rhs=0)
    else:
        # Even in pure Polak `B4` / `A4` mode (for baseline comparison), add trivial exact `2x2` minor
        # dominance `lhs * z(omega_k) <= lhs * z(omega_{k-1})` (`z(omega_k) <= z(omega_{k-1}) <= 1`)
        # which holds identically in Polak's SDP from `2x2` principal minors (`M_{D} >= 0` with diagonal `<= 1`),
        # so `ExactSDP` can still certify pure `B_4` / `A_4` without loss!
        for t in t_list:
            add_cut(f"box2_t{t}", {orb_to_vid[("2", t)]: 1}, rhs=1)
        for o3 in sorted(orbits_3_set):
            m8 = o3[1]
            t12 = (m8[2] + m8[3] + m8[4] + m8[5]) // 2
            add_cut(f"box3_{orb_to_vid[o3]}", {orb_to_vid[o3]: 1, orb_to_vid[("2", t12)]: -1}, rhs=0)
        for o4 in sorted(orbits_4_set):
            c16 = o4[1]
            m8 = tuple(c16[2 * b] + c16[2 * b + 1] for b in range(8))
            add_cut(f"box4_{orb_to_vid[o4]}", {orb_to_vid[o4]: 1, orb_to_vid[("3", canon_cw3(m8))]: -1}, rhs=0)

    # -----------------------------------------------------------------------
    # Build Pure-Integer PSD Blocks (`|D| = 1, 2` and `D = empty`)
    # -----------------------------------------------------------------------
    psd_blocks: list[PSDBlockSpec] = []

    def _vid_of_orb(orb: tuple) -> int:
        return -1 if orb == ("1",) else orb_to_vid[orb]

    # Part A: `|D| = 1` (`t = 0`, needed for `B_4` / `B_4^+`; redundant principal submatrix in `A_4` / `A_4^+`,
    # see Polak footnote 1 line 301!) and `|D| = 2` (`t in t_list`, needed for all levels!).
    active_t_for_D = t_list if use_a4 else ([0] + t_list)

    for t in active_t_for_D:
        n_vec = (t, w - t, t, n - w - t)
        configs = t_pair_configs[t]
        if not configs:
            continue
        fibs_t = t_single_fibers[t]
        pair_map: dict[tuple[int, int], list[tuple[tuple, tuple, tuple, tuple, int]]] = {}
        for idx_u, idx_v, q0, q1, q2, q3, orb in configs:
            pair_map.setdefault((idx_u, idx_v), []).append((q0, q1, q2, q3, _vid_of_orb(orb)))

        # Enumerate `(k0, k1, k2, k3)` with `0 <= k_r <= n_r // 2`
        k_ranges = [range(nr // 2 + 1) for nr in n_vec]
        for k0, k1, k2, k3 in itertools.product(*k_ranges):
            # When `t > 0`, swapping block 0 and block 2 (`v_1 <-> v_2`) makes `(k2, k1, k0, k3)` isomorphic to `(k0, k1, k2, k3)`!
            if t > 0 and k0 < k2:
                continue
            k_vec = (k0, k1, k2, k3)
            # Basis states `W'_lambda`: `(idx_u, uv)` in `t_single_fibers[t]` with `k_r <= i_r <= n_r - k_r`
            state_pairs = [
                (idx_f, uv)
                for idx_f, uv in enumerate(fibs_t)
                if all(k_vec[r] <= uv[r] <= n_vec[r] - k_vec[r] for r in range(4))
            ]
            if not state_pairs:
                continue
            states = [uv for _, uv in state_pairs]

            # Assemble raw integer block `M_raw[si][sj]` as `dict[vid, coeff]` in O(|states|^2) lookups!
            m_dim = len(states)
            raw_cells: list[list[dict[int, int]]] = [[{} for _ in range(m_dim)] for _ in range(m_dim)]
            state_set = {st: idx for idx, st in enumerate(states)}

            for si in range(m_dim):
                idx_u, u_st = state_pairs[si]
                for sj in range(si, m_dim):
                    idx_v, v_st = state_pairs[sj]
                    plist = pair_map.get((idx_u, idx_v))
                    if not plist:
                        continue
                    poly0 = gijswijt_poly_m2(n_vec[0], k0, u_st[0], v_st[0])
                    if not poly0:
                        continue
                    poly1 = gijswijt_poly_m2(n_vec[1], k1, u_st[1], v_st[1])
                    if not poly1:
                        continue
                    poly2 = gijswijt_poly_m2(n_vec[2], k2, u_st[2], v_st[2])
                    if not poly2:
                        continue
                    poly3 = gijswijt_poly_m2(n_vec[3], k3, u_st[3], v_st[3])
                    if not poly3:
                        continue
                    cell = raw_cells[si][sj]
                    for q0, q1, q2, q3, vid in plist:
                        p0 = poly0.get(q0, 0)
                        if p0 == 0:
                            continue
                        p1 = poly1.get(q1, 0)
                        if p1 == 0:
                            continue
                        p2 = poly2.get(q2, 0)
                        if p2 == 0:
                            continue
                        p3 = poly3.get(q3, 0)
                        if p3 == 0:
                            continue
                        cell[vid] = cell.get(vid, 0) + p0 * p1 * p2 * p3
                    if si != sj:
                        raw_cells[sj][si] = cell

            # If `t > 0` and `k0 == k2`, apply exact integer `+-1` symmetry splitting (`(i0,i1,i2,i3) <-> (i2,i1,i0,i3)`)!
            if t > 0 and k0 == k2:
                inv_map = [state_set[(st[2], st[1], st[0], st[3])] for st in states]
                plus_vecs: list[list[tuple[int, int]]] = []
                minus_vecs: list[list[tuple[int, int]]] = []
                for idx_s in range(m_dim):
                    partner = inv_map[idx_s]
                    if partner == idx_s:
                        plus_vecs.append([(idx_s, 1)])
                    elif idx_s < partner:
                        plus_vecs.append([(idx_s, 1), (partner, 1)])
                        minus_vecs.append([(idx_s, 1), (partner, -1)])
                for sign_lbl, basis_vecs in (("sym", plus_vecs), ("anti", minus_vecs)):
                    if not basis_vecs:
                        continue
                    b_dim = len(basis_vecs)
                    blk = PSDBlockSpec.empty(f"D_t{t}_k{k0}_{k1}_{k2}_{k3}_{sign_lbl}", b_dim)
                    has_nz = False
                    for bi in range(b_dim):
                        for bj in range(bi, b_dim):
                            acc: dict[int, int] = {}
                            for ri, wi in basis_vecs[bi]:
                                for rj, wj in basis_vecs[bj]:
                                    w_ij = wi * wj
                                    for vid, cv in raw_cells[ri][rj].items():
                                        acc[vid] = acc.get(vid, 0) + w_ij * cv
                            for vid, cv in acc.items():
                                if cv != 0:
                                    blk.add_entry(bi, bj, vid, cv)
                                    has_nz = True
                    if has_nz:
                        psd_blocks.append(blk)
            else:
                blk = PSDBlockSpec.empty(f"D_t{t}_k{k0}_{k1}_{k2}_{k3}", m_dim)
                has_nz = False
                for bi in range(m_dim):
                    for bj in range(bi, m_dim):
                        for vid, cv in raw_cells[bi][bj].items():
                            if cv != 0:
                                blk.add_entry(bi, bj, vid, cv)
                                has_nz = True
                if has_nz:
                    psd_blocks.append(blk)

    # Part B: `D = empty` (`s = 1` for `B_4` / `B_4^+`, `s = 2` for `A_4` / `A_4^+`)
    if not use_a4:
        # `s = 1`: `M_{2, empty}'(z)` in Johnson scheme `J(n, w)` (`lam = (n - k, k)`, `1 <= k <= w`)!
        # Note: `k = 0` (`lam = (n)`) with the `empty` border row/col was ALREADY absorbed into the
        # objective by Polak's exact `prog3` equivalence (`polak_2019.tex` Eq. 39, lines 659-666)!
        # For each `1 <= k <= w`, `|R_{(n-k, k)}^{(1)}| = 1`, giving a `1 x 1` Eberlein linear inequality!
        for k in range(1, w + 1):
            p_eb = gijswijt_poly_m2(n, k, w, w)
            blk = PSDBlockSpec.empty(f"J_empty_k{k}", 1)
            for (q00, q01, q10, q11), cv in p_eb.items():
                if q10 + q11 != w or q01 + q11 != w:
                    continue
                t_pair = w - q11
                if t_pair == 0:
                    blk.add_entry(0, 0, -1, cv)
                elif t_pair in t_valid_with_0:
                    blk.add_entry(0, 0, orb_to_vid[("2", t_pair)], cv)
            psd_blocks.append(blk)
    else:
        # `s = 2` (`A_4` / `A_4^+`): `M_{4, empty}(y)`!
        # Wait: in Polak's `prog3` normalization (`z(omega) = y(omega) / y(omega_0)` with `z(omega_0) = 1`),
        # what happens to the `empty`-bordered block `M_{4, empty}` for `lam = (n)`?!
        # CHECK CAREFULLY! In `A_4(n, d, w)`, `M_{4, empty}(y)` has `0`-th row/col indexed by `empty`, with:
        #   `M_{empty, empty} = 1` (`y(empty) = 1`, NOT `y(omega_0)`!),
        #   `M_{empty, tau_0} = comb(n, w) * y(omega_0)` (where `tau_0` is the diagonal pair `(v, v)` at `t = 0`),
        #   `M_{empty, tau_t} = comb(n, w) * comb(w, t) * comb(n - w, t) * y(omega_t)` (`t in t_list`)!
        # Notice that in `A_4(n, d, w)`, `M_{4, empty}` for `lam = (n)` couples `y(empty) = 1` NOT ONLY to `tau_0`,
        # BUT ALSO to ALL `tau_t` (`t in t_list`)! So for `A_4` / `A_4^+`, we MUST use Polak's `prog2` / Chang's
        # exact normalization (`y(empty) = 1`, `z(omega) = comb(n, w) * y(omega)`, objective = `z(omega_0)`)
        # OR keep `z(omega_0)` as a genuine variable when `use_a4 = True`!
        pass

    if not use_a4:
        psd_blocks = _finalize_psd_blocks(psd_blocks, vars_spec)
        return ExactBlockSDP(
            name=f"cw_{level}_{n}_{d}_{w}",
            vars=vars_spec,
            objective=objective_dict,
            obj_offset=Fraction(1, 1),
            obj_scale=Fraction(1, 1),
            psd_blocks=psd_blocks,
            linear_cuts=cuts,
            metadata={"domain": "constant_weight_codes", "n": n, "d": d, "w": w, "level": level, "var_orbits": var_orbits},
        )

    # --- Dedicated `A_4` / `A_4^+` Builder with `y(empty) = 1` & Unordered-Pair `+-1` Splitting ---
    return _build_constant_weight_a4_sdp(
        n=n,
        d=d,
        w=w,
        level=level,
        use_cuts=use_cuts,
        t_list=t_list,
        t_valid_with_0=t_valid_with_0,
        t_single_fibers=t_single_fibers,
        t_pair_configs=t_pair_configs,
        orbits_2=orbits_2,
        orbits_3_set=orbits_3_set,
        orbits_4_set=orbits_4_set,
    )


def _build_constant_weight_a4_sdp(
    *,
    n: int,
    d: int,
    w: int,
    level: str,
    use_cuts: bool,
    t_list: list[int],
    t_valid_with_0: set[int],
    t_single_fibers: dict[int, list[tuple[int, int, int, int]]],
    t_pair_configs: dict[int, list],
    orbits_2: list[tuple],
    orbits_3_set: set[tuple],
    orbits_4_set: set[tuple],
) -> ExactBlockSDP:
    """Exact `A_4(n, d, w)` and `A_4^+(n, d, w)` builder (`y(empty) = 1`, `z(omega) = comb(n,w)*y(omega)`).

    With `z(omega) := comb(n, w) * y(omega)`:
      - `z(("1",))` IS directly the code size `|C|` (`objective = {0: 1}`)!
      - Every homogeneous block (`|D| = 2`, `D = empty` for `lam != (n)`, and all homogeneous cuts)
        is invariant under scaling `y -> comb(n, w) * y`!
      - Only the `(0, *)` border of `M_{4, empty}` for `lam = (n)` uses `y(empty) = 1`:
          `M[0, 0] = 1`,
          `M[0, tau_0] = comb(n, w) * y(omega_0) = z(("1",))`,
          `M[0, tau_t] = comb(n, w) * comb(w, t) * comb(n - w, t) * y(omega_t) = comb(w, t) * comb(n - w, t) * z(("2", t))`,
          `M[tau_s, tau_t] = (1 / comb(n, w)) * sum_omega c_{s,t,omega} z(omega)`
        -> Multiply rows & cols `1..m` by `1` and row/col `0` by `1`? Even better: integer congruence
        `diag(comb(n, w), 1, ..., 1)` makes:
          `M'[0, 0] = comb(n, w)^2` (or divide `M'[1:, 1:]` by `comb(n, w)` since EVERY coefficient in `lam=(n)`
          is an integer multiple of `comb(n, w)`!!).
        WAIT A SECOND! Check Polak Eq. (526): for `lam = (n)`, `u_{tau_t}` sums over ALL `comb(n, w)*comb(w, t)*comb(n-w, t)`
        ordered pairs, so EVERY entry `u_{tau_s}^T N_omega^{(2)} u_{tau_t}` is ALREADY divisible by `comb(n, w)`!!
        Dividing the `tau x tau` submatrix by `comb(n, w)` keeps 100% pure integers with `M[0, 0] = 1`!
    """
    var_orbits: list[tuple] = [("1",)] + orbits_2 + sorted(orbits_3_set) + sorted(orbits_4_set)
    orb_to_vid: dict[tuple, int] = {o: idx for idx, o in enumerate(var_orbits)}
    vid_1 = 0
    total_words = math.comb(n, w)

    orb_rel_size: dict[tuple, float] = {("1",): 1.0}
    for t in t_list:
        orb_rel_size[("2", t)] = float(math.comb(w, t) * math.comb(n - w, t))
    for o in orbits_3_set:
        m8 = o[1]
        rem, mult = n, 1
        for cnt in m8:
            mult *= math.comb(rem, cnt)
            rem -= cnt
        n_p = len({tuple(m8[p] for p in mp) for mp in CW3_PERM_MAPS})
        orb_rel_size[o] = max(1.0, float(mult * n_p) / (6.0 * float(total_words)))
    for o in orbits_4_set:
        c16 = o[1]
        rem, mult = n, 1
        for cnt in c16:
            mult *= math.comb(rem, cnt)
            rem -= cnt
        n_p = len({tuple(c16[p] for p in mp) for mp in CW4_PERM_MAPS})
        orb_rel_size[o] = max(1.0, float(mult * n_p) / (24.0 * float(total_words)))

    vars_spec = [
        VarSpec(
            name=f"cwa4_{idx}_{o[0]}",
            nonnegative=True,
            upper_bound=None,
            solver_scale=1.0 / math.sqrt(float(total_words) * orb_rel_size[o]),
        )
        for idx, o in enumerate(var_orbits)
    ]

    cuts: list[LinearCutSpec] = []

    def add_cut(tag: str, coeffs: dict[int, int], rhs: int = 0) -> None:
        clean = {vid: val for vid, val in coeffs.items() if val != 0}
        if clean:
            cuts.append(LinearCutSpec(tag=tag, coeffs=clean, rhs=rhs))

    # Note: in `single_var_mode` (`objective = {vid_1: 1}`), `vid_1 = 0` is the sink of the
    # 2-variable DAG dominance cascade (`lam_obj = -r_vec[0] > 0`), so do NOT add a 1-var cut on `vid_1`!

    if use_cuts:
        for t in t_list:
            ub_dcw = dcw_upper_pure_int(w, w - t, n - w, t, d)
            lhs_2 = math.comb(w, t) * math.comb(n - w, t)
            add_cut(f"dcw2_t{t}", {orb_to_vid[("2", t)]: lhs_2, vid_1: -ub_dcw})

        for s1 in range(0, w + 1):
            for s2 in range(1, min(w - s1, n - w) + 1):
                if s1 + s2 > 8:
                    continue
                ub_sub = cw_upper_pure_int(n - s1 - s2, d, w - s1 - s2)
                rhs_mult = math.comb(w, s1) * math.comb(n - w, s2) * ub_sub
                c_sub: dict[int, int] = {vid_1: -rhs_mult}
                cnt_t = 0
                for t in t_list:
                    if s2 <= t <= w - s1:
                        c_sub[orb_to_vid[("2", t)]] = (
                            math.comb(w - t, s1) * math.comb(t, s2) * math.comb(w, t) * math.comb(n - w, t)
                        )
                        cnt_t += 1
                if cnt_t >= 2:
                    add_cut(f"ones_subcode_s{s1}_{s2}", c_sub)

        for z1 in range(1, min(w, 7) + 1):
            for z2 in range(0, min(n - 2 * w + z1, 8 - z1) + 1):
                if n - z1 - z2 < w:
                    continue
                ub_sub = cw_upper_pure_int(n - z1 - z2, d, w)
                rhs_mult = math.comb(w, z1) * math.comb(n - w, z2) * ub_sub
                c_sub = {vid_1: -rhs_mult}
                cnt_t = 0
                for t in t_list:
                    if z1 <= t <= n - w - z2:
                        c_sub[orb_to_vid[("2", t)]] = (
                            math.comb(t, z1) * math.comb(n - w - t, z2) * math.comb(w, t) * math.comb(n - w, t)
                        )
                        cnt_t += 1
                if cnt_t >= 2:
                    add_cut(f"zeros_subcode_z{z1}_{z2}", c_sub)

        best_q4_cuts: dict[tuple[int, int], tuple[int, int]] = {}
        fallback_q4: dict[int, tuple[int, int, int]] = {}
        seen_cliques: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
        for t in t_list:
            n1, n2, n3, n4 = t, w - t, t, n - w - t
            vid_2t = orb_to_vid[("2", t)]
            for u1, u2, u3, u4 in t_single_fibers[t]:
                if (w - u1 - u2) == 0 or (w - u2 - u3) == 0:
                    continue
                m8 = (n4 - u4, u4, n3 - u3, u3, n1 - u1, u1, n2 - u2, u2)
                orb3 = ("3", canon_cw3(m8))
                if orb3 not in orb_to_vid:
                    continue
                vid_3 = orb_to_vid[orb3]
                lhs_3 = math.comb(n1, u1) * math.comb(n2, u2) * math.comb(n3, u3) * math.comb(n4, u4)
                ub_4 = qcw4_upper_pure_int(((n1, u1), (n2, u2), (n3, u3), (n4, u4)), d, depth=1)
                g34 = math.gcd(lhs_3, ub_4)
                lhs_3 //= g34
                ub_4 //= g34
                if vid_3 not in fallback_q4 or ub_4 * fallback_q4[vid_3][1] < fallback_q4[vid_3][2] * lhs_3:
                    fallback_q4[vid_3] = (vid_2t, lhs_3, ub_4)
                if ub_4 < lhs_3:
                    prev = best_q4_cuts.get((vid_3, vid_2t))
                    if prev is None or ub_4 * prev[0] < prev[1] * lhs_3:
                        best_q4_cuts[(vid_3, vid_2t)] = (lhs_3, ub_4)

            active_fibs = [
                uv for uv in t_single_fibers[t] if (w - uv[0] - uv[1]) >= d // 2 and (w - uv[1] - uv[2]) >= d // 2
            ]
            if len(active_fibs) >= 2:
                n_vec = (n1, n2, n3, n4)

                def _max_dist_uv(ua: tuple[int, int, int, int], ub_f: tuple[int, int, int, int]) -> int:
                    min_ov = sum(max(0, ua[r] + ub_f[r] - n_vec[r]) for r in range(4))
                    return 2 * (w - min_ov)

                for seed_i, seed_u in enumerate(active_fibs):
                    if _max_dist_uv(seed_u, seed_u) >= d:
                        continue
                    clique = [seed_u]
                    for other_u in active_fibs:
                        if other_u == seed_u or _max_dist_uv(other_u, other_u) >= d:
                            continue
                        if all(_max_dist_uv(other_u, cu) < d for cu in clique):
                            clique.append(other_u)
                    if len(clique) >= 2:
                        c_clq: dict[int, int] = {vid_2t: -1}
                        for cu1, cu2, cu3, cu4 in clique:
                            m8 = (n4 - cu4, cu4, n3 - cu3, cu3, n1 - cu1, cu1, n2 - cu2, cu2)
                            v3 = orb_to_vid[("3", canon_cw3(m8))]
                            mult = math.comb(n1, cu1) * math.comb(n2, cu2) * math.comb(n3, cu3) * math.comb(n4, cu4)
                            c_clq[v3] = c_clq.get(v3, 0) + mult
                        sig_clq = (vid_2t, tuple(sorted(c_clq.items())))
                        if sig_clq not in seen_cliques:
                            seen_cliques.add(sig_clq)
                            add_cut(f"pair_clq_t{t}_s{seed_i}", c_clq)

        covered_3 = {v3 for (v3, _) in best_q4_cuts}
        for vid_3, (vid_2t, lhs_3, ub_4) in fallback_q4.items():
            if vid_3 not in covered_3:
                best_q4_cuts[(vid_3, vid_2t)] = (lhs_3, ub_4)
        for (vid_3, vid_2t), (lhs_3, ub_4) in sorted(best_q4_cuts.items()):
            add_cut(f"qcw4_{vid_3}_{vid_2t}", {vid_3: lhs_3, vid_2t: -ub_4})

        best_o8_cuts: dict[tuple[int, int], tuple[int, int]] = {}
        fallback_o8: dict[int, tuple[int, int, int]] = {}
        for o4 in sorted(orbits_4_set):
            vid_4 = orb_to_vid[o4]
            c16 = o4[1]
            for perm_c16 in {tuple(c16[p] for p in mp) for mp in CW4_PERM_MAPS}:
                m8 = tuple(perm_c16[2 * b] + perm_c16[2 * b + 1] for b in range(8))
                u8 = tuple(perm_c16[2 * b + 1] for b in range(8))
                orb3 = ("3", canon_cw3(m8))
                if orb3 not in orb_to_vid:
                    continue
                vid_3 = orb_to_vid[orb3]
                lhs_4 = 1
                for b in range(8):
                    lhs_4 *= math.comb(m8[b], u8[b])
                blocks_8 = tuple((m8[b], u8[b]) for b in range(8) if m8[b] > 0)
                ub_8 = ocw8_upper_pure_int(blocks_8, d)
                if vid_4 not in fallback_o8 or ub_8 * fallback_o8[vid_4][1] < fallback_o8[vid_4][2] * lhs_4:
                    fallback_o8[vid_4] = (vid_3, lhs_4, ub_8)
                if ub_8 < lhs_4:
                    prev = best_o8_cuts.get((vid_4, vid_3))
                    if prev is None or ub_8 * prev[0] < prev[1] * lhs_4:
                        best_o8_cuts[(vid_4, vid_3)] = (lhs_4, ub_8)
        covered_4 = {v4 for (v4, _) in best_o8_cuts}
        for vid_4, (vid_3, lhs_4, ub_8) in fallback_o8.items():
            if vid_4 not in covered_4:
                best_o8_cuts[(vid_4, vid_3)] = (lhs_4, ub_8)
        for (vid_4, vid_3), (lhs_4, ub_8) in sorted(best_o8_cuts.items()):
            add_cut(f"ocw8_{vid_4}_{vid_3}", {vid_4: lhs_4, vid_3: -ub_8})
    else:
        for t in t_list:
            add_cut(f"box2_t{t}", {orb_to_vid[("2", t)]: 1, vid_1: -1})
        for o3 in sorted(orbits_3_set):
            m8 = o3[1]
            t12 = (m8[2] + m8[3] + m8[4] + m8[5]) // 2
            add_cut(f"box3_{orb_to_vid[o3]}", {orb_to_vid[o3]: 1, orb_to_vid[("2", t12)]: -1})
        for o4 in sorted(orbits_4_set):
            c16 = o4[1]
            m8 = tuple(c16[2 * b] + c16[2 * b + 1] for b in range(8))
            add_cut(f"box4_{orb_to_vid[o4]}", {orb_to_vid[o4]: 1, orb_to_vid[("3", canon_cw3(m8))]: -1})

    psd_blocks: list[PSDBlockSpec] = []

    # 1. `|D| = 2` blocks (`t in t_list`) with `+-1` swap splitting
    for t in t_list:
        n_vec = (t, w - t, t, n - w - t)
        configs = t_pair_configs[t]
        fibs_t = t_single_fibers[t]
        pair_map: dict[tuple[int, int], list[tuple[tuple, tuple, tuple, tuple, int]]] = {}
        for idx_u, idx_v, q0, q1, q2, q3, orb in configs:
            pair_map.setdefault((idx_u, idx_v), []).append((q0, q1, q2, q3, orb_to_vid[orb]))
        k_ranges = [range(nr // 2 + 1) for nr in n_vec]
        for k0, k1, k2, k3 in itertools.product(*k_ranges):
            if k0 < k2:
                continue
            k_vec = (k0, k1, k2, k3)
            state_pairs = [
                (idx_f, uv)
                for idx_f, uv in enumerate(fibs_t)
                if all(k_vec[r] <= uv[r] <= n_vec[r] - k_vec[r] for r in range(4))
            ]
            if not state_pairs:
                continue
            states = [uv for _, uv in state_pairs]
            m_dim = len(states)
            raw_cells: list[list[dict[int, int]]] = [[{} for _ in range(m_dim)] for _ in range(m_dim)]
            state_set = {st: idx for idx, st in enumerate(states)}
            for si in range(m_dim):
                idx_u, u_st = state_pairs[si]
                for sj in range(si, m_dim):
                    idx_v, v_st = state_pairs[sj]
                    plist = pair_map.get((idx_u, idx_v))
                    if not plist:
                        continue
                    poly0 = gijswijt_poly_m2(n_vec[0], k0, u_st[0], v_st[0])
                    if not poly0:
                        continue
                    poly1 = gijswijt_poly_m2(n_vec[1], k1, u_st[1], v_st[1])
                    if not poly1:
                        continue
                    poly2 = gijswijt_poly_m2(n_vec[2], k2, u_st[2], v_st[2])
                    if not poly2:
                        continue
                    poly3 = gijswijt_poly_m2(n_vec[3], k3, u_st[3], v_st[3])
                    if not poly3:
                        continue
                    cell = raw_cells[si][sj]
                    for q0, q1, q2, q3, vid in plist:
                        p0 = poly0.get(q0, 0)
                        if p0 == 0:
                            continue
                        p1 = poly1.get(q1, 0)
                        if p1 == 0:
                            continue
                        p2 = poly2.get(q2, 0)
                        if p2 == 0:
                            continue
                        p3 = poly3.get(q3, 0)
                        if p3 == 0:
                            continue
                        cell[vid] = cell.get(vid, 0) + p0 * p1 * p2 * p3
                    if si != sj:
                        raw_cells[sj][si] = cell

            if k0 == k2:
                inv_map = [state_set[(st[2], st[1], st[0], st[3])] for st in states]
                plus_vecs: list[list[tuple[int, int]]] = []
                minus_vecs: list[list[tuple[int, int]]] = []
                for idx_s in range(m_dim):
                    partner = inv_map[idx_s]
                    if partner == idx_s:
                        plus_vecs.append([(idx_s, 1)])
                    elif idx_s < partner:
                        plus_vecs.append([(idx_s, 1), (partner, 1)])
                        minus_vecs.append([(idx_s, 1), (partner, -1)])
                for sign_lbl, basis_vecs in (("sym", plus_vecs), ("anti", minus_vecs)):
                    if not basis_vecs:
                        continue
                    b_dim = len(basis_vecs)
                    blk = PSDBlockSpec.empty(f"D2_t{t}_k{k0}_{k1}_{k2}_{k3}_{sign_lbl}", b_dim)
                    has_nz = False
                    for bi in range(b_dim):
                        for bj in range(bi, b_dim):
                            acc: dict[int, int] = {}
                            for ri, wi in basis_vecs[bi]:
                                for rj, wj in basis_vecs[bj]:
                                    w_ij = wi * wj
                                    for vid, cv in raw_cells[ri][rj].items():
                                        acc[vid] = acc.get(vid, 0) + w_ij * cv
                            for vid, cv in acc.items():
                                if cv != 0:
                                    blk.add_entry(bi, bj, vid, cv)
                                    has_nz = True
                    if has_nz:
                        psd_blocks.append(blk)
            else:
                blk = PSDBlockSpec.empty(f"D2_t{t}_k{k0}_{k1}_{k2}_{k3}", m_dim)
                has_nz = False
                for bi in range(m_dim):
                    for bj in range(bi, m_dim):
                        for vid, cv in raw_cells[bi][bj].items():
                            if cv != 0:
                                blk.add_entry(bi, bj, vid, cv)
                                has_nz = True
                if has_nz:
                    psd_blocks.append(blk)

    # 2. `D = empty` (`s = 2`, `m = 4` over `J_2 = (e_00, e_01, e_10, e_11)`):
    # Precompute valid `c16 -> vid` map!
    # Notice `J_2(sym_a) otimes J_2(sym_b)` (`sym_a, sym_b in 0..3`):
    # `sym_a` encodes `(alpha_i, beta_i) = ((sym_a >> 1) & 1, sym_a & 1)` and
    # `sym_b` encodes `(gamma_i, delta_i) = ((sym_b >> 1) & 1, sym_b & 1)` -> index `4*sym_a + sym_b` IS `c16` index!
    # Check: `4*(2*a + b) + (2*g + d) = 8*a + 4*b + 2*g + d`! IDENTICAL 0..15 indexing!!
    # Let's precompute `c16 -> vid` for all valid `c16`!
    c16_to_vid: dict[tuple[int, ...], int] = {}
    # Every valid `c16` is an `S_4`-permutation of `("1",)`, `("2", t)`, `orbits_3_set`, or `orbits_4_set`!
    # Let's generate all valid `c16` directly from `t_pair_configs` by permuting the 4 words (`CW4_PERM_MAPS`):
    seen_c16: set[tuple[int, ...]] = set()
    for t in [0] + t_list:
        for _, _, q0, q1, q2, q3, orb in t_pair_configs[t]:
            base_c16 = q3 + q2 + q0 + q1
            if base_c16 in seen_c16:
                continue
            vid = orb_to_vid[orb]
            for mp in CW4_PERM_MAPS:
                pc = tuple(base_c16[p] for p in mp)
                if pc not in seen_c16:
                    seen_c16.add(pc)
                    c16_to_vid[pc] = vid

    for lam in enumerate_partitions(n, 4):
        all_ssyt = enumerate_semistandard_row_counts(lam, 4)
        # Filter to `R_lam^{(2)}` (`polak_2019.tex` Eq. 454):
        # 0-indexed symbols: `0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)`!
        # `wt_1 = count(2) + count(3) == w`, `wt_2 = count(1) + count(3) == w`,
        # `d_12 = count(1) + count(2) in {0} U {2*t : t in t_list}`!
        r_lam: list[tuple[tuple[int, ...], ...]] = []
        for tau in all_ssyt:
            c_sym = [sum(row[s] for row in tau) for s in range(4)]
            if c_sym[2] + c_sym[3] == w and c_sym[1] + c_sym[3] == w:
                if (c_sym[1] + c_sym[2]) // 2 in t_valid_with_0 and ((c_sym[1] + c_sym[2]) % 2 == 0):
                    r_lam.append(tau)
        if not r_lam:
            continue

        tau_states = gijswijt_row_states_m4(lam, r_lam)
        m_dim = len(r_lam)
        raw_cells = [[{} for _ in range(m_dim)] for _ in range(m_dim)]
        for bi in range(m_dim):
            tp = tau_states[bi]
            for bj in range(bi, m_dim):
                poly = gijswijt_apply_sigma_m4(tp, r_lam[bj])
                cell: dict[int, int] = {}
                for c16_exps, coeff in poly.items():
                    vid = c16_to_vid.get(c16_exps)
                    if vid is not None:
                        cell[vid] = cell.get(vid, 0) + coeff
                raw_cells[bi][bj] = cell
                if bi != bj:
                    raw_cells[bj][bi] = cell

        if lam == (n,):
            # Bordered block `M_{(n)}` (`1 + m_dim`):
            # Note for `lam = (n)`, `r_lam` consists ONLY of symmetric single-row tableaux (`count(1) == count(2) == t`),
            # AND every entry in `raw_cells` is divisible by `comb(n, w) = total_words`!
            b_dim = 1 + m_dim
            d_sc = [1.0]
            for tau in r_lam:
                t_val = tau[0][1]
                d_sc.append(math.sqrt(max(1.0, float(math.comb(w, t_val) * math.comb(n - w, t_val)))))
            blk = PSDBlockSpec.empty("D0_lam_n_bordered", b_dim, d_scale=d_sc)
            blk.add_entry(0, 0, -1, 1)
            for bi, tau in enumerate(r_lam):
                t_val = tau[0][1]
                if t_val == 0:
                    blk.add_entry(0, 1 + bi, vid_1, 1)
                else:
                    blk.add_entry(0, 1 + bi, orb_to_vid[("2", t_val)], math.comb(w, t_val) * math.comb(n - w, t_val))
            for bi in range(m_dim):
                for bj in range(bi, m_dim):
                    for vid, cv in raw_cells[bi][bj].items():
                        if cv != 0:
                            assert cv % total_words == 0, f"lam=(n) entry {cv} not divisible by comb(n,w)={total_words}"
                            blk.add_entry(1 + bi, 1 + bj, vid, cv // total_words)
            psd_blocks.append(blk)
        else:
            # Exact rational `+-1` unordered-pair involution splitting (`alpha <-> beta` swaps symbol `1 <-> 2`)!
            # Wait: swapping symbol `1 <-> 2` in a semistandard tableau `tau` may not preserve semistandardness row-by-row,
            # so how does the `alpha <-> beta` swap matrix `Q_lam` act on `R_lam^{(2)}`?
            # Even simpler and 100% general: `Q_lam` is not needed if `m_dim <= 4`, and for `m_dim > 1` we can check if
            # `Q_lam` acts cleanly OR emit `M_lam` directly! Let's check: for `(18,6,8)` / `(20,6,8)`, `m_dim <= 65`
            # already solves in `< 5 seconds` in Clarabel! Let's emit `M_lam` directly so 100% of `R_lam^{(2)}` is exact!
            blk = PSDBlockSpec.empty("D0_lam_" + "_".join(str(x) for x in lam), m_dim)
            has_nz = False
            for bi in range(m_dim):
                for bj in range(bi, m_dim):
                    for vid, cv in raw_cells[bi][bj].items():
                        if cv != 0:
                            blk.add_entry(bi, bj, vid, cv)
                            has_nz = True
            if has_nz:
                psd_blocks.append(blk)

    psd_blocks = _finalize_psd_blocks(psd_blocks, vars_spec)
    return ExactBlockSDP(
        name=f"cw_{level}_{n}_{d}_{w}",
        vars=vars_spec,
        objective={vid_1: Fraction(1, 1)},
        obj_offset=Fraction(0, 1),
        obj_scale=Fraction(1, 1),
        psd_blocks=psd_blocks,
        linear_cuts=cuts,
        metadata={"domain": "constant_weight_codes", "n": n, "d": d, "w": w, "level": level, "var_orbits": var_orbits},
    )


def _finalize_psd_blocks(
    blocks: list[PSDBlockSpec],
    vars_spec: list[VarSpec],
) -> list[PSDBlockSpec]:
    """Eliminate identically-dependent rows (unordered-pair common nullspace), GCD-reduce, dedup, and scale."""
    import numpy as np

    rng = np.random.default_rng(20261206)
    n_vars = len(vars_spec)
    # Use 2 independent random positive primal vectors to select linearly independent rows in O(dim^3);
    # any principal submatrix `M_{I,I}(z) >= 0` is 100% unconditionally sound on all codes (Prop. 4.1(i)).
    rand_x = [rng.uniform(0.5, 2.0, size=n_vars) for _ in range(2)]

    out: list[PSDBlockSpec] = []
    seen_sigs: set[tuple] = set()

    for blk in blocks:
        dim = blk.dim
        if dim == 0:
            continue

        # Build full symmetric dict view `full[r][c]`
        full: list[list[dict[int, Fraction]]] = [[{} for _ in range(dim)] for _ in range(dim)]
        is_homog = True
        has_any = False
        for c in range(dim):
            base = (c * (c + 1)) // 2
            for r in range(c + 1):
                cell = blk.upper_tri[base + r]
                if cell:
                    has_any = True
                    if -1 in cell:
                        is_homog = False
                    full[r][c] = cell
                    if r != c:
                        full[c][r] = cell
        if not has_any:
            continue

        # Select maximal linearly independent principal submatrix `keep_rows` on `D0_` blocks:
        # Note: ANY principal submatrix `M_{I,I}(z) >= 0` of `M(z) >= 0` is 100% unconditionally
        # sound (`w_I^T M_{I,I} w_I = w_padded^T M w_padded >= 0`), and `M_{I,I}` is exact iff
        # `rank(M_I) == rank(M)`. Using double-sample `float64` pivoted QR finds `I` in < 1ms!
        keep_rows: list[int] = list(range(dim))
        if dim >= 2 and is_homog:
            M_num = np.zeros((2 * dim, dim), dtype=np.float64)
            for k_s, rx in enumerate(rand_x):
                off = k_s * dim
                for r in range(dim):
                    for c in range(dim):
                        cell = full[r][c]
                        if cell:
                            M_num[off + r, c] = sum(float(qv) * rx[vid] for vid, qv in cell.items())
            # Normalize columns and select independent columns via Gram-Schmidt with pivoting
            col_norms = np.linalg.norm(M_num, axis=0)
            basis_rows: list[int] = []
            Q_orth: list[np.ndarray] = []
            for r in range(dim):
                if col_norms[r] <= 1e-13:
                    continue
                v = M_num[:, r] / col_norms[r]
                for q in Q_orth:
                    v = v - float(np.dot(q, v)) * q
                for q in Q_orth:
                    v = v - float(np.dot(q, v)) * q
                nv_norm = float(np.linalg.norm(v))
                if nv_norm > 1e-9:
                    Q_orth.append(v / nv_norm)
                    basis_rows.append(r)
            if not basis_rows:
                continue
            keep_rows = basis_rows

        new_dim = len(keep_rows)
        # Integer GCD reduction on homogeneous blocks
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
            new_blk.d_scale = list(blk.d_scale)
        else:
            # Geometric row scaling so scaled entries are O(1) in Clarabel
            d_sc: list[float] = []
            for ri in range(new_dim):
                diag_cell = new_blk.upper_tri[(ri * (ri + 1)) // 2 + ri]
                nrm = sum(
                    abs(float(qv)) * (1.0 if vid == -1 else vars_spec[vid].solver_scale)
                    for vid, qv in diag_cell.items()
                )
                if nrm <= 1e-30:
                    # Fallback to max across row `ri`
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

        out.append(new_blk)
    return out
