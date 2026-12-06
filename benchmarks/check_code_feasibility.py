"""Pinpoint exact PSD block or cut violated by a real (10,4,4) code."""

from __future__ import annotations

import itertools
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from exactsdp.domains.constant_weight import (
    CW3_PERM_MAPS,
    CW4_PERM_MAPS,
    _orbit_from_c16,
    build_constant_weight_sdp,
)


def main() -> None:
    n, d, w = 10, 4, 4
    # Known exact Witt/projective/Hadamard code for A(10,4,4)=30, or randomized greedy to >= 26:
    import random
    rng = random.Random(42)
    all_w = [tuple(1 if i in wb else 0 for i in range(n)) for wb in itertools.combinations(range(n), w)]
    best_code = []
    for _ in range(200):
        rng.shuffle(all_w)
        c = []
        for v in all_w:
            if all(sum(a != b for a, b in zip(v, u)) >= d for u in c):
                c.append(v)
        if len(c) > len(best_code):
            best_code = c
    code = best_code
    M = len(code)
    print(f"Found valid (10,4,4) code of size M = {M} (> 23.41!)")

    total_words = math.comb(n, w)
    orb_counts: Counter = Counter()
    orb_counts[("1",)] = M
    for i in range(M):
        for j in range(i + 1, M):
            dh = sum(a != b for a, b in zip(code[i], code[j]))
            orb_counts[("2", dh // 2)] += 1
            for k in range(j + 1, M):
                c16_3 = [0] * 16
                for pos in range(n):
                    b0, b1, b2 = code[i][pos], code[j][pos], code[k][pos]
                    c16_3[(b0 << 3) | (b1 << 2) | (b2 << 1) | b2] += 1
                orb_counts[_orbit_from_c16(tuple(c16_3), d, w)] += 1
                for l in range(k + 1, M):
                    c16_4 = [0] * 16
                    for pos in range(n):
                        b0, b1, b2, b3 = code[i][pos], code[j][pos], code[k][pos], code[l][pos]
                        c16_4[(b0 << 3) | (b1 << 2) | (b2 << 1) | b3] += 1
                    orb_counts[_orbit_from_c16(tuple(c16_4), d, w)] += 1

    def total_orbit_size(orb: tuple) -> int:
        if orb == ("1",):
            return total_words
        if orb[0] == "2":
            t = orb[1]
            return total_words * math.comb(w, t) * math.comb(n - w, t) // 2
        if orb[0] == "3":
            m8 = orb[1]
            rem, mult = n, 1
            for cnt in m8:
                mult *= math.comb(rem, cnt)
                rem -= cnt
            n_p = len({tuple(m8[p] for p in mp) for mp in CW3_PERM_MAPS})
            return mult * n_p // 6
        c16 = orb[1]
        rem, mult = n, 1
        for cnt in c16:
            mult *= math.comb(rem, cnt)
            rem -= cnt
        n_p = len({tuple(c16[p] for p in mp) for mp in CW4_PERM_MAPS})
        return mult * n_p // 24

    y_orb = {orb: orb_counts[orb] / total_orbit_size(orb) for orb in orb_counts}

    for lvl in ("B4", "B4+", "A4", "A4+"):
        p = build_constant_weight_sdp(n, d, w, level=lvl)
        vos = p.metadata["var_orbits"]
        if lvl in ("B4", "B4+"):
            # z(omega) = y(omega) / y(("1",))
            x_vec = [y_orb.get(o, 0.0) / y_orb[("1",)] for o in vos]
        else:
            # z(omega) = comb(n,w) * y(omega)
            x_vec = [total_words * y_orb.get(o, 0.0) for o in vos]

        obj_val = float(p.obj_offset) + float(p.obj_scale) * sum(float(cv) * x_vec[vid] for vid, cv in p.objective.items())
        bad_blks = []
        for blk in p.psd_blocks:
            mat = np.zeros((blk.dim, blk.dim), dtype=np.float64)
            for c in range(blk.dim):
                for r in range(c + 1):
                    entries = blk.upper_tri[(c * (c + 1)) // 2 + r]
                    val = 0.0
                    for vid, qv in entries.items():
                        val += float(qv) * (1.0 if vid == -1 else x_vec[vid])
                    mat[r, c] = val
                    mat[c, r] = val
            ev_min = float(np.linalg.eigvalsh(mat)[0])
            if ev_min < -1e-9:
                bad_blks.append((blk.tag, blk.dim, ev_min))
        bad_cuts = []
        for cut in p.linear_cuts:
            lhs = sum(float(qv) * x_vec[vid] for vid, qv in cut.coeffs.items())
            if lhs > float(cut.rhs) + 1e-9:
                bad_cuts.append((cut.tag, lhs, float(cut.rhs)))
        print(f"[{lvl:3s}] code_obj={obj_val:.4f}, bad_blks={len(bad_blks)}: {bad_blks[:5]}, bad_cuts={len(bad_cuts)}: {bad_cuts[:5]}")


if __name__ == "__main__":
    main()
