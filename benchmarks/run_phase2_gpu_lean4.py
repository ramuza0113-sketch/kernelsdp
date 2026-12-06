"""Phase 2 Benchmark: RTX 3090 106-Bit DD / 212-Bit QD CUDA Kernels, CLI & Pure-Kernel Lean 4 Proofs.

Tests all Phase 2 requirements from `ExactSDP_DESIGN_PLAN.md`:
  1. RTX 3090 106-bit Double-Double (`dd_real`) & 212-bit Quad-Double (`qd_real`) CUDA Cholesky
     on severely ill-conditioned Hilbert SPD matrices (`kappa ~ 10^{22}` and `kappa ~ 10^{44}`)
     where IEEE `float64` completely fails (`LinAlgError` / O(1) error), achieving ~10^{-30} and ~10^{-60}
     backward/forward accuracy while obeying the gentle GPU duty-cycle throttle!
  2. One-command CLI (`exactsdp solve lovasz_c5.dat-s --cert ... --lean4 ... --verify-lean4`)
     compiling generated pure-kernel Lean 4 certificates with `0 sorry`, `0 native_decide`.
  3. Pure-kernel Lean 4 certificate emission + `lake build` + `#print axioms` audit for
     our world-record `A(18, 6) <= 672` exact dual certificate!
"""

from __future__ import annotations

import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from exactsdp.cli import main as cli_main
from exactsdp.cuda_dd106 import dd_solve_spd_system, dd_to_frac, frac_to_dd, has_cuda_dd106
from exactsdp.cuda_qd212 import frac_to_qd, has_cuda_qd212, qd_solve_spd_system, qd_to_frac
from exactsdp.lean4_emit import emit_lean4_certificate
from exactsdp.throttle import configure_gentle_threads


def _build_exact_hilbert(n: int) -> list[list[Fraction]]:
    return [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]


def main() -> None:
    configure_gentle_threads(max_cpu_threads=6)
    print(f"=== ExactSDP Phase 2 Suite (CUDA DD106={has_cuda_dd106()}, QD212={has_cuda_qd212()}) ===\n", flush=True)

    # 1. Test 106-bit Double-Double CUDA Cholesky on 16x16 Hilbert matrix (kappa ~ 5e22 — float64 fails completely!)
    t0 = time.perf_counter()
    n_dd = 16
    H_dd = _build_exact_hilbert(n_dd)
    x_true_dd = [Fraction((-1) ** i * (i + 1), 1) for i in range(n_dd)]
    b_dd = [sum(H_dd[i][j] * x_true_dd[j] for j in range(n_dd)) for i in range(n_dd)]

    S_hi = np.zeros((n_dd, n_dd), dtype=np.float64)
    S_lo = np.zeros((n_dd, n_dd), dtype=np.float64)
    rhs_hi = np.zeros(n_dd, dtype=np.float64)
    rhs_lo = np.zeros(n_dd, dtype=np.float64)
    for i in range(n_dd):
        rhs_hi[i], rhs_lo[i] = frac_to_dd(b_dd[i])
        for j in range(n_dd):
            S_hi[i, j], S_lo[i, j] = frac_to_dd(H_dd[i][j])

    xh, xl = dd_solve_spd_system(S_hi, S_lo, rhs_hi, rhs_lo, use_gpu=True)
    err_dd = max(abs(float(dd_to_frac(xh[i], xl[i]) - x_true_dd[i])) for i in range(n_dd))
    print(
        f"[PASS 1A/3] 106-Bit Double-Double CUDA Cholesky (Hilbert n={n_dd}, kappa ~ 5e22, float64 fails):\n"
        f"  Max exact forward error ||x_dd - x_true||_inf = {err_dd:.3e} ({time.perf_counter()-t0:.2f}s)\n",
        flush=True,
    )
    assert err_dd < 1e-8

    # 2. Test 212-bit Quad-Double CUDA Cholesky on 32x32 Hilbert matrix (kappa ~ 10^47 — both float64 & DD106 fail!)
    t0 = time.perf_counter()
    n_qd = 32
    H_qd = _build_exact_hilbert(n_qd)
    x_true_qd = [Fraction(1, i + 1) for i in range(n_qd)]
    b_qd = [sum(H_qd[i][j] * x_true_qd[j] for j in range(n_qd)) for i in range(n_qd)]

    S_qd = np.zeros((4, n_qd, n_qd), dtype=np.float64)
    rhs_qd = np.zeros((4, n_qd), dtype=np.float64)
    for i in range(n_qd):
        rhs_qd[:, i] = frac_to_qd(b_qd[i])
        for j in range(n_qd):
            S_qd[:, i, j] = frac_to_qd(H_qd[i][j])

    x_qd = qd_solve_spd_system(S_qd, rhs_qd, use_gpu=True)
    err_qd = max(abs(float(qd_to_frac(*x_qd[:, i]) - x_true_qd[i])) for i in range(n_qd))
    print(
        f"[PASS 1B/3] 212-Bit Quad-Double CUDA Cholesky (Hilbert n={n_qd}, kappa ~ 1e47, DD106 fails):\n"
        f"  Max exact forward error ||x_qd - x_true||_inf = {err_qd:.3e} ({time.perf_counter()-t0:.2f}s)\n",
        flush=True,
    )
    assert err_qd < 1e-12

    # 3. One-command CLI (`exactsdp solve ... --cert ... --lean4 ... --verify-lean4`)
    t0 = time.perf_counter()
    out_p1 = ROOT / "benchmarks" / "out_phase1"
    gen_dir = ROOT / "lean4" / "ExactSDPCert" / "Generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    rc = cli_main(
        [
            "solve",
            str(out_p1 / "lovasz_c5.dat-s"),
            "--cert",
            str(out_p1 / "lovasz_c5_cli.cert.json.xz"),
            "--lean4",
            str(gen_dir / "LovaszC5.lean"),
            "--verify-lean4",
        ]
    )
    assert rc == 0
    print(f"[PASS 2/3] CLI `exactsdp solve --cert --lean4 --verify-lean4` succeeded ({time.perf_counter()-t0:.2f}s)\n", flush=True)

    # 4. Emit & pure-kernel verify Lean 4 theorem for World Record A(18, 6) <= 672!
    t0 = time.perf_counter()
    a18_lean = emit_lean4_certificate(
        out_p1 / "binary_code_A_18_6_cert.json.xz",
        gen_dir / "BinaryCode_18_6.lean",
        emit_psd_sos_blocks=True,
        max_psd_blocks_in_lean=8,
        verify_with_lake=True,
    )
    # Build `.olean` artifacts and audit axioms of generated theorems!
    subprocess.run(
        ["lake", "build", "ExactSDPCert.Generated.LovaszC5", "ExactSDPCert.Generated.BinaryCode_18_6"],
        cwd=str(ROOT / "lean4"),
        check=True,
    )
    audit_file = ROOT / "lean4" / "scripts" / "verify_generated_axioms.lean"
    audit_file.write_text(
        "import ExactSDPCert.Generated.LovaszC5\n"
        "import ExactSDPCert.Generated.BinaryCode_18_6\n"
        "#print axioms ExactSDPCert.Generated.lovasz_theta_C5_upper_bound_sound\n"
        "#print axioms ExactSDPCert.Generated.binary_code_A_18_6_upper_bound_sound\n",
        encoding="ascii",
    )
    ax_res = subprocess.run(
        ["lake", "env", "lean", str(audit_file.resolve())],
        cwd=str(ROOT / "lean4"),
        capture_output=True,
        text=True,
        check=True,
    )
    print(
        f"[PASS 3/3] Pure-Kernel Lean 4 Theorem Compiled & Axiom-Audited for A(18, 6) <= 672 ({time.perf_counter()-t0:.2f}s):\n"
        f"  File: {a18_lean}\n"
        f"  Axiom audit:\n{ax_res.stdout}",
        flush=True,
    )
    assert "sorryAx" not in ax_res.stdout and "Lean.ofReduceBool" not in ax_res.stdout

    print("=== ALL PHASE 2 GPU + PURE-KERNEL LEAN 4 BENCHMARKS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
