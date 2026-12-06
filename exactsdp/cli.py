"""Command-Line Interface for ExactSDP (`exactsdp solve / verify / emit-lean4`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from exactsdp.cpu_solver import solve_clarabel
from exactsdp.cuda_solver import solve_gpu_schur
from exactsdp.lean4_emit import emit_lean4_certificate
from exactsdp.rational_cert import certify_conic_dual_ldlt
from exactsdp.sdpa_io import read_sdpa_sparse
from exactsdp.standalone_verifier import verify_certificate_file
from exactsdp.throttle import configure_gentle_threads


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="exactsdp",
        description="GPU-Accelerated Multi-Precision SDP, Zero-Float Rational Certifier & Pure-Kernel Lean 4 Emitter",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_solve = sub.add_parser("solve", help="Solve an SDPA-sparse (.dat-s) problem, certify in Q, and optionally emit Lean 4")
    p_solve.add_argument("input", type=Path, help="Input .dat-s file")
    p_solve.add_argument("--cert", type=Path, default=None, help="Output exact rational certificate (.json or .json.xz)")
    p_solve.add_argument("--lean4", type=Path, default=None, help="Output pure-kernel Lean 4 theorem (.lean)")
    p_solve.add_argument("--verify-lean4", action="store_true", help="Compile emitted Lean 4 file with `lake env lean`")
    p_solve.add_argument("--minimize", action="store_true", help="Treat unannotated .dat-s objective as minimization")
    p_solve.add_argument("--backend", choices=["auto", "gpu", "clarabel"], default="auto", help="Solver backend")

    p_ver = sub.add_parser("verify", help="Verify an exact certificate (.json, .json.xz, .pkl) using zero floating point")
    p_ver.add_argument("cert_file", type=Path, help="Certificate file to verify")
    p_ver.add_argument("--target", type=int, default=None, help="Optional strict integer target for SDD-SOS certificates")

    p_lean = sub.add_parser("emit-lean4", help="Emit pure-kernel Lean 4 theorem from an exact certificate")
    p_lean.add_argument("cert_file", type=Path, help="Input .json / .json.xz certificate")
    p_lean.add_argument("out_lean", type=Path, help="Output .lean file")
    p_lean.add_argument("--verify", action="store_true", help="Verify emitted file with `lake env lean`")

    args = parser.parse_args(argv)
    configure_gentle_threads()

    if args.cmd == "solve":
        t0 = time.perf_counter()
        prob = read_sdpa_sparse(args.input, maximize_dual=not args.minimize)
        if args.backend == "clarabel":
            sol = solve_clarabel(prob)
        else:
            sol = solve_gpu_schur(prob, use_gpu=(args.backend in ("auto", "gpu")))
        cert_out = args.cert or args.input.with_suffix(".cert.json.xz")
        cert = certify_conic_dual_ldlt(prob, sol, include_ldlt_factors=True, save_path=cert_out)
        ver = verify_certificate_file(cert_out)
        print(
            f"[ExactSDP] Solved & Certified `{prob.name}` in {time.perf_counter()-t0:.2f}s:\n"
            f"  Numerical dual       : {sol.dual_obj:.10f}\n"
            f"  Exact rational bound : {ver['exact_bound']} (~ {float(ver['exact_bound']):.10f})\n"
            f"  Proved integer floor : <= {ver['proved_integer_floor']}\n"
            f"  Saved certificate    : {cert_out}",
            flush=True,
        )
        if args.lean4 is not None:
            lean_p = emit_lean4_certificate(cert, args.lean4, verify_with_lake=args.verify_lean4)
            print(f"  Emitted Lean 4 proof : {lean_p}", flush=True)
        return 0

    if args.cmd == "verify":
        t0 = time.perf_counter()
        ver = verify_certificate_file(args.cert_file, target_upper=args.target)
        print(
            f"[ExactSDP Zero-Float Verifier] PASS ({time.perf_counter()-t0:.2f}s): "
            f"schema={ver['schema']}, exact_bound={float(ver['exact_bound']):.10f}",
            flush=True,
        )
        return 0

    if args.cmd == "emit-lean4":
        lean_p = emit_lean4_certificate(args.cert_file, args.out_lean, verify_with_lake=args.verify)
        print(f"[ExactSDP Lean 4 Emitter] Emitted {lean_p}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
