"""Unrestricted Binary Error-Correcting Codes `A(n, d)` on `ExactSDP`.

Constructs the square-root-free integer-congruent even-weight quadruple-distance
Terwilliger SDP relaxation `A_4^{even,+}(n, d)` with 100% first-principles
fiber-projected integer cutting planes directly as an `ExactBlockSDP` instance.
"""

from __future__ import annotations

import functools
import itertools
import math
from fractions import Fraction

from exactsdp.ir import ExactBlockSDP, LinearCutSpec, PSDBlockSpec, VarSpec


def _build_perm_maps() -> list[tuple[int, ...]]:
    maps = []
    for perm in itertools.permutations(range(4)):
        mp = [0] * 8
        for idx in range(8):
            c = [0, (idx >> 2) & 1, (idx >> 1) & 1, idx & 1]
            cp_v = [c[perm[j]] for j in range(4)]
            b0 = cp_v[0]
            nidx = ((cp_v[1] ^ b0) << 2) | ((cp_v[2] ^ b0) << 1) | (cp_v[3] ^ b0)
            mp[nidx] = idx
        maps.append(tuple(mp))
    return maps


PERM_MAPS = _build_perm_maps()


def canon_orb4(mu: tuple[int, ...]) -> tuple[int, ...]:
    return min(tuple(mu[p] for p in mp) for mp in PERM_MAPS)


def krawtchouk_int(n: int, k: int, x: int) -> int:
    s = 0
    for j in range(k + 1):
        if j <= x and (k - j) <= (n - x):
            term = math.comb(x, j) * math.comb(n - x, k - j)
            s = s - term if (j & 1) else s + term
    return s


def gamma_int_exact(a00: int, a01: int, a10: int, a11: int, k: int) -> int:
    m = a00 + a01 + a10 + a11
    if m < 2 * k:
        return 0
    num = math.factorial(m - 2 * k)
    total = 0
    p_lo = max(0, k - a00, k - a11)
    p_hi = min(k, a01, a10)
    for p in range(p_lo, p_hi + 1):
        den = (
            math.factorial(a01 - p)
            * math.factorial(a10 - p)
            * math.factorial(a00 - k + p)
            * math.factorial(a11 - k + p)
        )
        term = math.comb(k, p) * (num // den)
        total = total - term if (p & 1) else total + term
    return total


def set_orbit_from_lam_int(lam: tuple[int, ...], d: int):
    l0, l1, l2, l3, l4, l5, l6, l7 = lam
    dyx = l4 + l5 + l6 + l7
    dzw = l2 + l3 + l6 + l7
    dxz = l1 + l2 + l4 + l7
    dxw = l1 + l3 + l4 + l6
    dyz = l1 + l2 + l5 + l6
    dyw = l1 + l3 + l5 + l7
    for dist in (dyx, dzw, dxz, dxw, dyz, dyw):
        if dist != 0 and (dist < d or (dist & 1)):
            return None
    pts = [0]
    if dyx > 0:
        pts.append(1)
    if dxz > 0 and (dyx == 0 or dyz > 0):
        pts.append(2)
    if dxw > 0 and (dyx == 0 or dyw > 0) and (2 not in pts or dzw > 0):
        pts.append(3)
    sz = len(pts)
    if sz == 1:
        return ("1",)
    if sz == 2:
        p, q = pts
        d_map = {(0, 1): dyx, (0, 2): dxz, (0, 3): dxw}
        return ("2", d_map[(p, q)])
    if sz == 3:
        d_mat = [
            [0, dyx, dxz, dxw],
            [dyx, 0, dyz, dyw],
            [dxz, dyz, 0, dzw],
            [dxw, dyw, dzw, 0],
        ]
        i0, i1, i2 = pts
        d01, d02, d12 = d_mat[i0][i1], d_mat[i0][i2], d_mat[i1][i2]
        a = (d01 + d02 - d12) // 2
        b = d01 - a
        c = d02 - a
        return ("3", tuple(sorted((a, b, c))))
    return ("4", canon_orb4((l0, l3, l2, l1, l4, l7, l6, l5)))


def max_pairwise_dist_sum_on_block_int(K: int, length_t: int, weight_u: int) -> int:
    if length_t <= 0 or weight_u <= 0 or weight_u >= length_t or K <= 1:
        return 0
    q, rho = divmod(K * weight_u, length_t)
    return (length_t - rho) * q * (K - q) + rho * (q + 1) * (K - q - 1)


def concavity_k_bound_int(blocks: tuple[tuple[int, int], ...], d: int, max_k: int = 256) -> int:
    active = [(t, min(u, t - u)) for (t, u) in blocks if t > 0 and 0 < u < t]
    if not active:
        return 1
    if 2 * sum(u for (_, u) in active) < d:
        return 1
    for K in range(2, max_k + 1):
        s_max = sum(max_pairwise_dist_sum_on_block_int(K, t, u) for (t, u) in active)
        if s_max < (K * (K - 1) // 2) * d:
            return K - 1
    return 10**9


@functools.lru_cache(maxsize=None)
def cw_upper_pure_int(m: int, d: int, w: int) -> int:
    if w < 0 or w > m:
        return 0
    if w == 0 or w == m:
        return 1
    if w > m - w:
        w = m - w
    if 2 * w < d:
        return 1
    if 2 * w == d:
        return m // w
    ub = concavity_k_bound_int(((m, w),), d, max_k=256)
    ub_j1 = (m * cw_upper_pure_int(m - 1, d, w - 1)) // w
    ub_j0 = (m * cw_upper_pure_int(m - 1, d, w)) // (m - w)
    return min(ub, ub_j1, ub_j0)


@functools.lru_cache(maxsize=None)
def dcw_upper_pure_int(m1: int, w1: int, m2: int, w2: int, d: int) -> int:
    if w1 < 0 or w1 > m1 or w2 < 0 or w2 > m2:
        return 0
    w1 = min(w1, m1 - w1)
    w2 = min(w2, m2 - w2)
    if m1 < m2 or (m1 == m2 and w1 < w2):
        m1, w1, m2, w2 = m2, w2, m1, w1
    if w1 == 0 and w2 == 0:
        return 1
    if w1 == 0:
        return cw_upper_pure_int(m2, d, w2)
    if w2 == 0:
        return cw_upper_pure_int(m1, d, w1)
    if 2 * (w1 + w2) < d:
        return 1
    ub = concavity_k_bound_int(((m1, w1), (m2, w2)), d, max_k=128)
    if ub <= 1:
        return ub
    if 2 * w1 < d:
        dr2 = d - 2 * w1 + ((d - 2 * w1) & 1)
        ub = min(ub, cw_upper_pure_int(m2, dr2, w2))
    if 2 * w2 < d:
        dr1 = d - 2 * w2 + ((d - 2 * w2) & 1)
        ub = min(ub, cw_upper_pure_int(m1, dr1, w1))
    return min(
        ub,
        (m1 * dcw_upper_pure_int(m1 - 1, w1 - 1, m2, w2, d)) // w1,
        (m1 * dcw_upper_pure_int(m1 - 1, w1, m2, w2, d)) // (m1 - w1),
        (m2 * dcw_upper_pure_int(m1, w1, m2 - 1, w2 - 1, d)) // w2,
        (m2 * dcw_upper_pure_int(m1, w1, m2 - 1, w2, d)) // (m2 - w2),
    )


@functools.lru_cache(maxsize=None)
def qcw4_upper_pure_int(blocks: tuple[tuple[int, int], ...], d: int, depth: int = 1) -> int:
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
    if len(nt) == 1:
        return cw_upper_pure_int(nt[0][0], d, nt[0][1])
    if len(nt) == 2:
        return dcw_upper_pure_int(nt[0][0], nt[0][1], nt[1][0], nt[1][1], d)
    tot_w = sum(u for (_, u) in nt)
    if 2 * tot_w < d:
        return 1
    ub = concavity_k_bound_int(nt, d, max_k=96)
    if ub <= 1:
        return 1
    for idx in range(len(nt)):
        od = 2 * (tot_w - nt[idx][1])
        if od < d:
            dr = d - od + ((d - od) & 1)
            ub = min(ub, cw_upper_pure_int(nt[idx][0], dr, nt[idx][1]))
    if len(nt) == 3:
        for i in range(3):
            if 2 * nt[i][1] < d:
                dr = d - 2 * nt[i][1] + ((d - 2 * nt[i][1]) & 1)
                rem = [nt[j] for j in range(3) if j != i]
                ub = min(ub, dcw_upper_pure_int(rem[0][0], rem[0][1], rem[1][0], rem[1][1], dr))
    elif len(nt) == 4:
        for i in range(4):
            for j in range(i + 1, 4):
                w_ij = 2 * (nt[i][1] + nt[j][1])
                if w_ij < d:
                    dr = d - w_ij + ((d - w_ij) & 1)
                    rem = [nt[k] for k in range(4) if k not in (i, j)]
                    ub = min(ub, dcw_upper_pure_int(rem[0][0], rem[0][1], rem[1][0], rem[1][1], dr))
    if depth > 0:
        for idx in range(len(nt)):
            ti, ui = nt[idx]
            b1 = list(nt)
            b1[idx] = (ti - 1, ui - 1)
            ub = min(ub, (ti * qcw4_upper_pure_int(tuple(b1), d, depth - 1)) // ui)
            b0 = list(nt)
            b0[idx] = (ti - 1, ui)
            ub = min(ub, (ti * qcw4_upper_pure_int(tuple(b0), d, depth - 1)) // (ti - ui))
    return ub


def build_binary_code_quadruple_sdp(n: int, d: int) -> ExactBlockSDP:
    """Build exact pure-integer `ExactBlockSDP` for `A_4^{even,+}(n, d)` (`d` even, `n >= d >= 4`)."""
    if d % 2 != 0:
        d += 1
        n += 1
    D_pos = set(range(d, n + 1, 2))
    D_set = {0} | D_pos
    d_list = sorted(D_pos)

    var_orbits: list[tuple] = [("1",)] + [("2", m_d) for m_d in d_list]
    triples = sorted(
        {
            (a, b, c)
            for a in range(n + 1)
            for b in range(a, n + 1 - a)
            for c in range(b, n + 1 - a - b)
            if (a + b) in D_pos and (a + c) in D_pos and (b + c) in D_pos
        }
    )
    var_orbits += [("3", tr) for tr in triples]

    quads_set = set()
    for m0 in range(n + 1):
        for m1 in range(n - m0 + 1):
            for m2 in range(n - m0 - m1 + 1):
                for m3 in range(n - m0 - m1 - m2 + 1):
                    for m4 in range(n - m0 - m1 - m2 - m3 + 1):
                        for m5 in range(n - m0 - m1 - m2 - m3 - m4 + 1):
                            for m6 in range(n - m0 - m1 - m2 - m3 - m4 - m5 + 1):
                                m7 = n - (m0 + m1 + m2 + m3 + m4 + m5 + m6)
                                if {
                                    m4 + m5 + m6 + m7,
                                    m2 + m3 + m6 + m7,
                                    m1 + m3 + m5 + m7,
                                    m2 + m3 + m4 + m5,
                                    m1 + m3 + m4 + m6,
                                    m1 + m2 + m5 + m6,
                                } <= D_pos:
                                    quads_set.add(canon_orb4((m0, m1, m2, m3, m4, m5, m6, m7)))
    quads = sorted(quads_set)
    var_orbits += [("4", q) for q in quads]
    orb_to_vid = {o: idx for idx, o in enumerate(var_orbits)}
    vid_1 = 0

    orb_size = {("1",): 1 << (n - 1)}
    for m_d in d_list:
        orb_size[("2", m_d)] = (1 << (n - 1)) * math.comb(n, m_d) // 2
    for tr in triples:
        a, b, c = tr
        n_perm = len(set(itertools.permutations(tr)))
        orb_size[("3", tr)] = (1 << (n - 1)) * math.comb(n, a) * math.comb(n - a, b) * math.comb(n - a - b, c) * n_perm // 6
    for q in quads:
        d_mus = len({tuple(q[p] for p in mp) for mp in PERM_MAPS})
        rem, mult = n, 1
        for cnt in q:
            mult *= math.comb(rem, cnt)
            rem -= cnt
        orb_size[("4", q)] = (1 << (n - 1)) * mult * d_mus // 24

    vars_spec = [
        VarSpec(
            name=f"orb_{idx}_{o[0]}",
            nonnegative=True,
            upper_bound=None,
            solver_scale=1.0 / math.sqrt(float(orb_size[o])),
        )
        for idx, o in enumerate(var_orbits)
    ]

    cuts: list[LinearCutSpec] = []

    def add_cut(tag: str, c_dict: dict[int, int]) -> None:
        clean = {vid: val for vid, val in c_dict.items() if val != 0}
        if clean:
            cuts.append(LinearCutSpec(tag=tag, coeffs=clean, rhs=0))

    # 1. Constant-weight fiber cuts
    for m_d in d_list:
        ub_cw = cw_upper_pure_int(n, d, m_d)
        add_cut(f"cw_{m_d}", {orb_to_vid[("2", m_d)]: math.comb(n, m_d), vid_1: -ub_cw})

    # 2. Lifted shortened tail-cap & MEL cuts (100% first-principles)
    for s in range(0, min(8, n - d + 1)):
        m_sub = n - s
        for w_cut in d_list:
            if w_cut <= m_sub and 2 * (m_sub - w_cut) < d:
                c_tc = {vid_1: -math.comb(n, s)}
                for w in d_list:
                    if w_cut <= w <= m_sub:
                        c_tc[orb_to_vid[("2", w)]] = math.comb(n - w, s) * math.comb(n, w)
                add_cut(f"lifted_tailcap_s{s}_w{w_cut}", c_tc)
        e_half = d // 2
        w_crit = m_sub - e_half
        if m_sub >= d and w_crit >= d:
            cap_e = m_sub // e_half
            c_mel = {vid_1: -(math.comb(n, s) * cap_e)}
            for w in d_list:
                if w == w_crit:
                    c_mel[orb_to_vid[("2", w)]] = math.comb(n - w, s) * math.comb(n, w)
                elif w_crit < w <= m_sub:
                    c_mel[orb_to_vid[("2", w)]] = cap_e * math.comb(n - w, s) * math.comb(n, w)
            add_cut(f"lifted_mel_s{s}", c_mel)

    # 3. Doubly-constant-weight pair-fiber cuts + corner balls
    seen_v3_dom = set()
    for m in d_list:
        r_m = n - m
        vid_2m = orb_to_vid[("2", m)]
        for i1 in range(m + 1):
            for i2 in range(r_m + 1):
                if (i1 + i2) in D_pos and (m - i1 + i2) in D_pos:
                    ub_t = dcw_upper_pure_int(m, i1, r_m, i2, d)
                    mc = math.comb(m, i1) * math.comb(r_m, i2)
                    v3_id = orb_to_vid[("3", tuple(sorted((m - i1, i2, i1))))]
                    if ub_t < mc or v3_id not in seen_v3_dom:
                        seen_v3_dom.add(v3_id)
                        add_cut(f"dcw_m{m}_{i1}_{i2}", {v3_id: mc, vid_2m: -ub_t})
        for flip_m in (False, True):
            cap_cells = [
                (i1, i2)
                for i1 in range(m + 1)
                for i2 in range(r_m + 1)
                if (i1 + i2) in D_pos
                and (m - i1 + i2) in D_pos
                and 2 * (((m - i1) if flip_m else i1) + (r_m - i2)) < d
            ]
            if len(cap_cells) >= 2:
                c_pb = {vid_2m: -1}
                for i1, i2 in cap_cells:
                    v3 = orb_to_vid[("3", tuple(sorted((m - i1, i2, i1))))]
                    c_pb[v3] = c_pb.get(v3, 0) + math.comb(m, i1) * math.comb(r_m, i2)
                add_cut(f"pair_ball_m{m}_f{int(flip_m)}", c_pb)

    # 4. Quadruple-fiber 4-partition cuts
    best_q_cuts: dict[tuple[int, int], tuple[int, int]] = {}
    fallback_q_cut: dict[int, tuple[int, int, int]] = {}
    for q in quads:
        vid_q = orb_to_vid[("4", q)]
        for mu in {tuple(q[p] for p in mp) for mp in PERM_MAPS}:
            m0, m1, m2, m3, m4, m5, m6, m7 = mu
            r_p, b_p, a_p, c_p = m0 + m1, m2 + m3, m4 + m5, m6 + m7
            lhs_m = math.comb(r_p, m1) * math.comb(b_p, m3) * math.comb(a_p, m5) * math.comb(c_p, m7)
            ub_q = qcw4_upper_pure_int(((a_p, m5), (b_p, m3), (c_p, m7), (r_p, m1)), d, depth=1)
            vid_tr = orb_to_vid[("3", tuple(sorted((a_p, b_p, c_p))))]
            if vid_q not in fallback_q_cut or ub_q * fallback_q_cut[vid_q][1] < fallback_q_cut[vid_q][2] * lhs_m:
                fallback_q_cut[vid_q] = (vid_tr, lhs_m, ub_q)
            if ub_q < lhs_m:
                prev = best_q_cuts.get((vid_q, vid_tr))
                if prev is None or ub_q * prev[0] < prev[1] * lhs_m:
                    best_q_cuts[(vid_q, vid_tr)] = (lhs_m, ub_q)
    covered_q = {vq for (vq, _) in best_q_cuts}
    for vid_q, (vid_tr, lhs_m, ub_q) in fallback_q_cut.items():
        if vid_q not in covered_q:
            best_q_cuts[(vid_q, vid_tr)] = (lhs_m, ub_q)
    for (vid_q, vid_tr), (lhs_m, ub_q) in sorted(best_q_cuts.items()):
        add_cut(f"qcw4_{vid_q}_{vid_tr}", {vid_q: lhs_m, vid_tr: -ub_q})

    # --- Build Pure-Integer PSD Blocks ---
    psd_blocks: list[PSDBlockSpec] = []

    v1_dim = 2 + len(d_list)
    sz_int = [1, 1 << (n - 1)] + [(1 << (n - 1)) * math.comb(n, m_d) // 2 for m_d in d_list]
    v1_blk = PSDBlockSpec.empty("V1", v1_dim, d_scale=[math.sqrt(float(s)) for s in sz_int])
    v1_blk.add_entry(0, 0, -1, 1)
    v1_blk.add_entry(0, 1, vid_1, sz_int[1])
    for j, m_d in enumerate(d_list):
        v1_blk.add_entry(0, 2 + j, orb_to_vid[("2", m_d)], sz_int[2 + j])
    v1_blk.add_entry(1, 1, vid_1, sz_int[1])
    for m_d in d_list:
        v1_blk.add_entry(1, 1, orb_to_vid[("2", m_d)], sz_int[1] * math.comb(n, m_d))
    for j, m_d in enumerate(d_list):
        v1_blk.add_entry(1, 2 + j, orb_to_vid[("2", m_d)], sz_int[1] * math.comb(n, m_d))
        half_o1 = sz_int[1] // 2
        for a in range(m_d + 1):
            b = m_d - a
            for c in range(n - m_d + 1):
                if (a + c) in D_pos and (b + c) in D_pos:
                    cnt_ord = math.comb(n, a) * math.comb(n - a, b) * math.comb(n - a - b, c)
                    v1_blk.add_entry(1, 2 + j, orb_to_vid[("3", tuple(sorted((a, b, c))))], half_o1 * cnt_ord)
    for j1, m1 in enumerate(d_list):
        half_oj1 = sz_int[2 + j1] // 2
        for j2 in range(j1, len(d_list)):
            m2 = d_list[j2]
            r_m = n - m1
            for p01 in range(min(m1, m2) + 1):
                for p10 in range(min(m1 - p01, m2 - p01) + 1):
                    rem_m2 = m2 - p01 - p10
                    if rem_m2 > r_m:
                        continue
                    for q01 in range(rem_m2 + 1):
                        q10 = rem_m2 - q01
                        mp_rem, mq_rem = m1 - p01 - p10, r_m - q01 - q10
                        c_pq = math.comb(m1, p01) * math.comb(m1 - p01, p10) * math.comb(r_m, q01) * math.comb(r_m - q01, q10)
                        for p11 in range(mp_rem + 1):
                            p00 = mp_rem - p11
                            c_p = c_pq * math.comb(mp_rem, p11)
                            for q11 in range(mq_rem + 1):
                                q00 = mq_rem - q11
                                w_v, w_w = p10 + p11 + q10 + q11, p01 + p11 + q01 + q11
                                duv, duw = p00 + p01 + q10 + q11, p00 + p10 + q01 + q11
                                if {w_v, w_w, duv, duw} <= D_set:
                                    orb = set_orbit_from_lam_int((q00, q11, q10, q01, p00, p11, p10, p01), d)
                                    if orb is not None:
                                        v1_blk.add_entry(2 + j1, 2 + j2, orb_to_vid[orb], half_oj1 * c_p * math.comb(mq_rem, q11))
    psd_blocks.append(v1_blk)

    gamma_icache: dict[tuple[int, int, int, int, int], int] = {}
    for m_g in range(n + 1):
        for k_g in range(m_g // 2 + 1):
            for a00 in range(m_g + 1):
                for a01 in range(m_g - a00 + 1):
                    for a10 in range(m_g - a00 - a01 + 1):
                        a11 = m_g - a00 - a01 - a10
                        ig, jg = a10 + a11, a01 + a11
                        if k_g <= ig <= m_g - k_g and k_g <= jg <= m_g - k_g:
                            gi = gamma_int_exact(a00, a01, a10, a11, k_g)
                            if gi != 0:
                                gamma_icache[(a00, a01, a10, a11, k_g)] = gi

    lambdas_int = []
    for l0 in range(n + 1):
        for l1 in range(n - l0 + 1):
            for l2 in range(n - l0 - l1 + 1):
                for l3 in range(n - l0 - l1 - l2 + 1):
                    for l4 in range(n - l0 - l1 - l2 - l3 + 1):
                        for l5 in range(n - l0 - l1 - l2 - l3 - l4 + 1):
                            for l6 in range(n - l0 - l1 - l2 - l3 - l4 - l5 + 1):
                                l7 = n - (l0 + l1 + l2 + l3 + l4 + l5 + l6)
                                dyx, dzw = l4 + l5 + l6 + l7, l2 + l3 + l6 + l7
                                dyw, dyz = l1 + l3 + l5 + l7, l1 + l2 + l5 + l6
                                dxw, dxz = l1 + l3 + l4 + l6, l1 + l2 + l4 + l7
                                if not ({dyx, dzw, dyw, dyz, dxw, dxz} <= D_set):
                                    continue
                                lam = (l0, l1, l2, l3, l4, l5, l6, l7)
                                orb = set_orbit_from_lam_int(lam, d)
                                if orb is not None:
                                    lambdas_int.append((lam, orb_to_vid[orb]))

    for m in range(n + 1):
        r_m = n - m
        ab_m0_int: dict[tuple[int, ...], dict[int, int]] = {}
        for lam, vid in lambdas_int:
            lp00, lp01, lp10, lp11 = lam[0] + lam[1], lam[2] + lam[3], lam[4] + lam[5], lam[6] + lam[7]
            c0, c1, c2, c3 = lam[1], lam[3], lam[5], lam[7]
            for a00 in range(min(m, lp00) + 1):
                b00 = lp00 - a00
                if b00 > r_m:
                    continue
                k0 = krawtchouk_int(lp00, c0, b00)
                if k0 == 0:
                    continue
                for a01 in range(min(m - a00, lp01) + 1):
                    b01 = lp01 - a01
                    if b00 + b01 > r_m:
                        continue
                    k1 = krawtchouk_int(lp01, c1, b01)
                    if k1 == 0:
                        continue
                    k01 = k0 * k1
                    for a10 in range(min(m - a00 - a01, lp10) + 1):
                        b10 = lp10 - a10
                        a11, b11 = m - a00 - a01 - a10, lp11 - (m - a00 - a01 - a10)
                        if a11 < 0 or b11 < 0 or b00 + b01 + b10 + b11 != r_m:
                            continue
                        ia, ja, ib, jb = a10 + a11, a01 + a11, b10 + b11, b01 + b11
                        if (ia & 1) or (ib & 1) or (ja & 1) or (jb & 1):
                            continue
                        if (ia + ib) not in D_set or (ja + jb) not in D_set:
                            continue
                        k2 = krawtchouk_int(lp10, c2, b10)
                        if k2 == 0:
                            continue
                        k3 = krawtchouk_int(lp11, c3, b11)
                        if k3 == 0:
                            continue
                        key_ab = (a00, a01, a10, a11, b00, b01, b10, b11, ia, ib, ja, jb)
                        dv = ab_m0_int.setdefault(key_ab, {})
                        dv[vid] = dv.get(vid, 0) + (k01 * k2 * k3)

        for k in range(m // 2 + 1):
            for l in range(r_m // 2 + 1):
                if (m, k, l) in ((n, 0, 0), (0, 0, 0)):
                    continue
                states = [
                    (i, ip)
                    for i in range(k + (k & 1), m - k + 1, 2)
                    for ip in range(l + (l & 1), r_m - l + 1, 2)
                    if (i + ip) in D_set
                ]
                if not states:
                    continue
                st_idx = {st: idx for idx, st in enumerate(states)}
                d_vec = [
                    math.sqrt(float(math.comb(m - 2 * k, i - k) * math.comb(r_m - 2 * l, ip - l)))
                    * (math.sqrt(2.0) if (i + ip) > 0 else 1.0)
                    for (i, ip) in states
                ]
                m0_blk = PSDBlockSpec.empty(f"M0_{m}_{k}_{l}", len(states), d_scale=d_vec)
                for key_ab, dv in ab_m0_int.items():
                    a00, a01, a10, a11, b00, b01, b10, b11, ia, ib, ja, jb = key_ab
                    rp, cp_i = st_idx.get((ia, ib)), st_idx.get((ja, jb))
                    if rp is None or cp_i is None or rp > cp_i:
                        continue
                    ga, gb = gamma_icache.get((a00, a01, a10, a11, k)), gamma_icache.get((b00, b01, b10, b11, l))
                    if ga is None or gb is None:
                        continue
                    gab = ga * gb
                    for vid, wv in dv.items():
                        m0_blk.add_entry(rp, cp_i, vid, wv * gab)
                psd_blocks.append(m0_blk)

    for m in d_list:
        r_m = n - m
        valid_ii = {
            (ia, ib)
            for ia in range(m + 1)
            for ib in range(r_m + 1)
            if ((ia + ib) % 2 == 0) and ((ia == m and ib == 0) or ((ia + ib) in D_pos and (m - ia + ib) in D_pos))
        }
        ab_terms = []
        for a00 in range(m + 1):
            for a01 in range(m - a00 + 1):
                for a10 in range(m - a00 - a01 + 1):
                    a11 = m - a00 - a01 - a10
                    ia, ja = a10 + a11, a01 + a11
                    for b00 in range(r_m + 1):
                        for b01 in range(r_m - b00 + 1):
                            for b10 in range(r_m - b00 - b01 + 1):
                                b11 = r_m - b00 - b01 - b10
                                ib, jb = b10 + b11, b01 + b11
                                if (ia, ib) not in valid_ii or (ja, jb) not in valid_ii:
                                    continue
                                orb = set_orbit_from_lam_int((b00, b11, b10, b01, a00, a11, a10, a01), d)
                                if orb is not None:
                                    ab_terms.append((a00, a01, a10, a11, b00, b01, b10, b11, ia, ja, ib, jb, orb_to_vid[orb]))
        for k in range(m // 2 + 1):
            for l in range(r_m // 2 + 1):
                raw_st = [(ia, ib) for (ia, ib) in sorted(valid_ii) if k <= ia <= m - k and l <= ib <= r_m - l]
                if not raw_st:
                    continue
                st_idx = {st: idx for idx, st in enumerate(raw_st)}
                B_int_full: dict[tuple[int, int], dict[int, int]] = {}
                for a00, a01, a10, a11, b00, b01, b10, b11, ia, ja, ib, jb, vid in ab_terms:
                    rp, cp_i = st_idx.get((ia, ib)), st_idx.get((ja, jb))
                    if rp is None or cp_i is None:
                        continue
                    ga, gb = gamma_icache.get((a00, a01, a10, a11, k)), gamma_icache.get((b00, b01, b10, b11, l))
                    if ga is None or gb is None:
                        continue
                    cell = B_int_full.setdefault((rp, cp_i), {})
                    cell[vid] = cell.get(vid, 0) + ga * gb

                plus_b, minus_b, plus_d, minus_d, vis = [], [], [], [], set()
                for idx_s, (ia, ib) in enumerate(raw_st):
                    if idx_s in vis:
                        continue
                    part = st_idx.get((m - ia, ib))
                    base_comb = float(math.comb(m - 2 * k, ia - k) * math.comb(r_m - 2 * l, ib - l))
                    if part is None or part == idx_s:
                        vis.add(idx_s)
                        plus_b.append([(idx_s, 1)])
                        plus_d.append(math.sqrt(base_comb))
                    else:
                        vis.add(idx_s)
                        vis.add(part)
                        plus_b.append([(idx_s, 1), (part, 1)])
                        plus_d.append(math.sqrt(2.0 * base_comb))
                        minus_b.append([(idx_s, 1), (part, -1)])
                        minus_d.append(math.sqrt(2.0 * base_comb))

                for s_tag, basis, d_list_b in (("p", plus_b, plus_d), ("m", minus_b, minus_d)):
                    b_dim = len(basis)
                    if b_dim == 0:
                        continue
                    ms_blk = PSDBlockSpec.empty(f"MS_{m}_{k}_{l}_{s_tag}", b_dim, d_scale=d_list_b)
                    for cb in range(b_dim):
                        for rb in range(cb + 1):
                            for io, wi in basis[rb]:
                                for jo, wj in basis[cb]:
                                    src = B_int_full.get((io, jo))
                                    if src:
                                        ww = wi * wj
                                        for vid, val in src.items():
                                            ms_blk.add_entry(rb, cb, vid, ww * val)
                    psd_blocks.append(ms_blk)

    return ExactBlockSDP(
        name=f"binary_code_A_{n}_{d}",
        vars=vars_spec,
        objective={vid_1: Fraction(1, 1)},
        psd_blocks=psd_blocks,
        linear_cuts=cuts,
        obj_scale=Fraction(1 << (n - 1), 1),
        obj_offset=Fraction(0, 1),
        metadata={"domain": "binary-code", "n": n, "d": d},
    )
