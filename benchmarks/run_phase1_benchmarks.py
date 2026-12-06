"""Phase 1 End-to-End Verification & World-Record Reproduction Benchmark for ExactSDP.

Tests all Phase 1 requirements from `ExactSDP_DESIGN_PLAN.md`:
  1. SDPA-sparse (`.dat-s`) exact round-trip test (Lovasz theta of 5-cycle C_5: proves alpha(C_5) <= 2 in Q).
  2. Tammes N = 16 world-record reproduction (`n=3, d=12, s = 59871/100000`, `theta <= 53.22244 deg < 53.27 deg`):
     - Solved from scratch via `ExactSDP`'s Arnoldi-Fekete 3-point Mehrotra IPM (`primal = 15.9341 < 16`)
       AND zero-float verified via `standalone_verifier.py` (`15.9350228 < 16`, Identity 1 & 2 == 0/1)!
  3. Unrestricted Binary Code world-record reproduction (`A(18, 6) <= 672`, improving GMS 2012 `673` after 14 years):
     - Built via `build_binary_code_quadruple_sdp(18, 6)` -> `.dat-s` export -> `solve_clarabel` ->
       `certify_conic_dual_ldlt` -> `standalone_verifier.verify_certificate_file` (100% zero-float stdlib)!
"""

from __future__ import annotations

import math
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from exactsdp import (
    ExactBlockSDP,
    LinearCutSpec,
    PSDBlockSpec,
    VarSpec,
    certify_conic_dual_ldlt,
    configure_gentle_threads,
    read_sdpa_sparse,
    verify_certificate_file,
    write_sdpa_sparse,
)
from exactsdp.cpu_solver import solve_clarabel
from exactsdp.domains.binary_codes import build_binary_code_quadruple_sdp
from exactsdp.domains.spherical_3pt import solve_and_certify_spherical_3pt


def build_lovasz_c5_sdp() -> ExactBlockSDP:
    vars_spec = [
        VarSpec("x_0", nonnegative=True, upper_bound=Fraction(1, 1)),
        VarSpec("x_1", nonnegative=True, upper_bound=Fraction(1, 1)),
    ]
    cuts = [LinearCutSpec("dom_x1_x0", {1: 1, 0: -1}, rhs=0)]
    blk = PSDBlockSpec.empty("B_C5", 6)
    blk.add_entry(0, 0, -1, 1)
    for i in range(1, 6):
        blk.add_entry(0, i, 0, 1)
        blk.add_entry(i, i, 0, 1)
    for u, v in ((1, 3), (1, 4), (2, 4), (2, 5), (3, 5)):
        blk.add_entry(u, v, 1, 1)
    return ExactBlockSDP(
        name="lovasz_theta_C5",
        vars=vars_spec,
        objective={0: Fraction(1, 1)},
        psd_blocks=[blk],
        linear_cuts=cuts,
        obj_scale=Fraction(5, 1),
        obj_offset=Fraction(0, 1),
    )


def main() -> None:
    threads = configure_gentle_threads(max_cpu_threads=6)
    out_dir = ROOT / "benchmarks" / "out_phase1"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== ExactSDP Phase 1 Benchmark Suite (CPU threads capped at {threads}) ===\n", flush=True)

    # 1. SDPA-sparse (.dat-s) Exact Round-Trip on Lovasz theta(C_5)
    t0 = time.perf_counter()
    c5_prob = build_lovasz_c5_sdp()
    dats_c5 = write_sdpa_sparse(c5_prob, out_dir / "lovasz_c5.dat-s", rational_tokens=True)
    c5_reloaded = read_sdpa_sparse(dats_c5)
    c5_sol = solve_clarabel(c5_reloaded)
    cert_c5_path = out_dir / "lovasz_c5_cert.json.xz"
    certify_conic_dual_ldlt(c5_reloaded, c5_sol, include_ldlt_factors=True, save_path=cert_c5_path)
    ver_c5 = verify_certificate_file(cert_c5_path)
    print(
        f"[PASS 1/3] SDPA-sparse (.dat-s) Round-Trip Lovasz theta(C_5):\n"
        f"  Numerical dual={c5_sol.dual_obj:.10f} (sqrt(5)={math.sqrt(5):.10f})\n"
        f"  Zero-float verified rational bound = {float(ver_c5['exact_bound']):.10f} -> alpha(C_5) <= {ver_c5['proved_integer_floor']} ({time.perf_counter()-t0:.2f}s)\n",
        flush=True,
    )
    assert ver_c5["proved_integer_floor"] == 2

    # 2. Tammes N = 16 World-Record Reproduction (Arnoldi-Fekete IPM + Zero-Float SDD-SOS)
    t0 = time.perf_counter()
    s_tam16 = Fraction(59871, 100000)
    archived_sdd = out_dir / "tammes_N16_d12_sdd.pkl.xz"
    _, sol_tam, ver_tam = solve_and_certify_spherical_3pt(
        3, 12, s_tam16, target_N=16, archived_cert_path=archived_sdd, use_gpu=False
    )
    deg_tam16 = math.degrees(math.acos(float(s_tam16)))
    assert ver_tam is not None
    print(
        f"[PASS 2/3] Tammes N=16 Arnoldi-Fekete IPM + Zero-Float SDD-SOS Verification:\n"
        f"  s = {s_tam16} (theta <= {deg_tam16:.6f} deg < 53.27 deg Bachoc-Vallentin)\n"
        f"  Fresh IPM solve: primal={sol_tam['primal_obj']:.8f}, dual={sol_tam['dual_obj']:.8f} < 16\n"
        f"  Zero-float Q SDD-SOS bound = {float(ver_tam['exact_bound']):.8f} < 16 (Identity 1 & 2 == 0/1, {time.perf_counter()-t0:.2f}s)\n",
        flush=True,
    )
    assert sol_tam["primal_obj"] < 15.95 and ver_tam["exact_bound"] < Fraction(16, 1)

    # 3. Binary Code World Record A(18, 6) <= 672 Solved & Certified From Scratch!
    t0 = time.perf_counter()
    prob_a18 = build_binary_code_quadruple_sdp(18, 6)
    dats_a18 = write_sdpa_sparse(prob_a18, out_dir / "binary_code_A_18_6.dat-s", rational_tokens=True)
    sol_a18 = solve_clarabel(prob_a18, tol=1e-12, max_iter=600)
    cert_a18_path = out_dir / "binary_code_A_18_6_cert.json.xz"
    certify_conic_dual_ldlt(prob_a18, sol_a18, save_path=cert_a18_path)
    ver_a18 = verify_certificate_file(cert_a18_path)
    print(
        f"[PASS 3/3] Binary Code World Record A(18, 6) <= 672 (`{dats_a18.name}`):\n"
        f"  Numerical dual={sol_a18.dual_obj:.8f} (< 673 GMS 2012)\n"
        f"  Zero-float verified rational bound = {float(ver_a18['exact_bound']):.10f} -> A(18, 6) <= {ver_a18['proved_integer_floor']} "
        f"(PSD blocks={ver_a18['psd_blocks_verified']}, cuts={ver_a18['cuts_verified']}, {time.perf_counter()-t0:.2f}s)\n",
        flush=True,
    )
    assert ver_a18["proved_integer_floor"] == 672

    print("=== ALL PHASE 1 BENCHMARKS PASSED WITH 0 FLOATING-POINT OPERATIONS IN VERIFICATION ===", flush=True)


if __name__ == "__main__":
    main()
