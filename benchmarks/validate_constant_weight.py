"""Validate `exactsdp.domains.constant_weight` against exact values + Polak (2019) + Chang (2026)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from exactsdp.cuda_solver import solve_gpu_schur
from exactsdp.domains.constant_weight import build_constant_weight_sdp
from exactsdp.rational_cert import certify_conic_dual_ldlt
from exactsdp.standalone_verifier import verify_certificate_dict
from exactsdp.throttle import configure_gentle_threads


def main() -> None:
    configure_gentle_threads(6)
    cases = [
        (10, 4, 4, "B4+", 30, "exact=30"),
        (10, 4, 4, "A4+", 30, "exact=30"),
        (12, 6, 5, "A4+", 12, "exact=12"),
        (17, 6, 7, "B4", 166, "Polak B4=213"),
        (17, 6, 7, "B4+", 166, "new B4+"),
        (18, 6, 7, "B4", 243, "Polak B4=323"),
        (18, 6, 7, "B4+", 243, "new B4+"),
        (21, 8, 9, "B4", 280, "Polak B4=294"),
        (21, 8, 9, "B4+", 280, "new B4+ vs Polak 294"),
    ]
    for n, d, w, lvl, exp_lb, note in cases:
        t0 = time.perf_counter()
        p = build_constant_weight_sdp(n, d, w, level=lvl)
        t1 = time.perf_counter()
        print(f"  [stage] {lvl}({n},{d},{w}) built in {t1-t0:.2f}s (vars={p.num_vars}, blks={len(p.psd_blocks)})", flush=True)
        sol = solve_gpu_schur(p, verbose=(n == 17 and lvl == "B4+"))
        t2 = time.perf_counter()
        print(f"  [stage] {lvl}({n},{d},{w}) solved in {t2-t1:.2f}s (status={sol.status}, dual={sol.dual_obj:.6f})", flush=True)
        cert = certify_conic_dual_ldlt(p, sol)
        t3 = time.perf_counter()
        print(f"  [stage] {lvl}({n},{d},{w}) certified in {t3-t2:.2f}s", flush=True)
        v = verify_certificate_dict(cert)
        t4 = time.perf_counter()
        assert v["verified"] and cert["proved_integer_floor"] >= exp_lb, f"FAIL {(n, d, w, lvl)}: {cert}"
        print(
            f"{lvl:3s}({n},{d},{w}) [vars={p.num_vars:4d}, blks={len(p.psd_blocks):3d}, cuts={len(p.linear_cuts):4d}] "
            f"-> num={sol.dual_obj:10.5f}, Q_cert={float(cert['exact_rational_bound_decimal']):10.5f} "
            f"(floor={cert['proved_integer_floor']}) [{note}] "
            f"(tot={t4-t0:.2f}s, ver={t4-t3:.2f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
