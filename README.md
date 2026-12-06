# KernelSDP: GPU Multi-Precision SDP Kernels, Zero-Float Rational Certification, and Pure-Kernel Lean 4 Proof Engine

`KernelSDP` is an open-source numerical-to-formal optimization engine (`pip install -e .`, CLI `kernelsdp` / `exactsdp`) that bridges high-precision GPU semidefinite programming (SDP) kernels with 100% zero-floating-point rational certificates and pure-kernel `Lean 4` theorems (`zero sorry`, `zero native_decide`, zero external Lean dependencies).

---

## Pipeline Overview

1. **Stage 1 — Symmetry-Reduced Exact IR & Preconditioning (`exactsdp/ir.py`, `exactsdp/preconditioner.py`, `exactsdp/sdpa_io.py`)**
   - Exact arbitrary-precision `fractions.Fraction` intermediate representation (`exactsdp.problem.v1`), lossless SDPA-sparse (`.dat-s`) reader/writer, power-of-two variable/cut equilibration, and sample-clustered Chebyshev–Fekete QR basis orthogonalization ($\kappa \approx 10^{17} \to 1.00$).
2. **Stage 2 — Hybrid CPU / Multi-Precision CUDA Interior-Point Solvers (`exactsdp/cuda_solver.py`, `exactsdp/cuda_dd106.py`, `exactsdp/cuda_qd212.py`, `exactsdp/cpu_solver.py`)**
   - Block-eliminated GPU Schur-complement Nesterov–Todd Mehrotra predictor–corrector IPM (`solve_gpu_schur`), hardware `__fma_rn` 106-bit Double-Double (`dd_real`) and 212-bit Quad-Double (`qd_real`) CUDA linear algebra kernels with automatic CPU fallback, and Clarabel conic IPM integration (`solve_clarabel`).
   - Built-in workstation duty-cycle governor (`EXACTSDP_GPU_SLEEP_RATIO=0.45`, `configure_gentle_threads`) keeping desktop/interactive frame rates smooth.
3. **Stage 3 — Zero-Float Exact Rational Certifier & Stdlib Verifier (`exactsdp/rational_cert.py`, `exactsdp/standalone_verifier.py`)**
   - Fraction-free Bareiss symmetric-pivoted exact $LDL^\top$ factorization, dyadic core + scaled diagonally dominant sum-of-squares (`SDD-SOS`) rounding, and directed acyclic 2-variable dominance defect absorption (`exactsdp.conic_dual.v1` & `exactsdp.poly_sdd_sos.v1`).
   - `exactsdp/standalone_verifier.py` imports **only** the Python standard library (`fractions`, `math`, `json`, `lzma`) with **zero floating-point operations**.
4. **Stage 4 — Pure-Kernel `Lean 4` Theorem Emitter (`exactsdp/lean4_emit.py`, `exactsdp/lean4/`)**
   - Compiles any `exactsdp.conic_dual.v1` certificate into a standalone `Lean 4` (`v4.35.0`) proof built on `ExactSDPCert.Basic` (`intSOS_quadForm_nonneg`, `conicDualCert_sound`), verified solely by kernel definitional reduction (`rfl`) with standard axioms `[propext, Classical.choice, Quot.sound]`.

---

## Quick Start

```bash
# 1. Install in editable mode
pip install -e .

# 2. Solve an SDPA-sparse (.dat-s) instance, certify in Q, and emit + kernel-check Lean 4
kernelsdp solve benchmarks/out_phase1/lovasz_c5.dat-s \
  --cert lovasz_c5.cert.json.xz \
  --lean4 lean4/ExactSDPCert/Generated/LovaszC5.lean \
  --verify-lean4

# 3. Verify any certificate with 100% zero floating-point arithmetic (stdlib only)
kernelsdp verify lovasz_c5.cert.json.xz
```

---

## Reproducing All Benchmarks & World-Record Suites

- **Phase 1 (Core IR, `.dat-s` I/O, Tammes $N=16$, Binary Code $A(18,6) \le 672$)**:
  ```bash
  python benchmarks/run_phase1_benchmarks.py
  ```
- **Phase 2 (106-bit DD & 212-bit QD CUDA Kernels + Pure-Kernel `Lean 4` Axiom Audit)**:
  ```bash
  python benchmarks/run_phase2_gpu_lean4.py
  ```
- **Phase 3 (Constant-Weight Binary Codes $A(n, d, w)$ — Multi-Block Fiber Hierarchies $B_4^+$ & $A_4^+$)**:
  ```bash
  python benchmarks/sweep_andw_world_records.py
  ```

---

## License, Archival DOIs & Author

- **GitHub Repository**: https://github.com/ramuza0113-sketch/kernelsdp
- **Zenodo Software Archive (`v1.0.0`)**: https://doi.org/10.5281/zenodo.24895158
- **Zenodo Preprint**: https://doi.org/10.5281/zenodo.24895220
- **License**: MIT License
- **Author**: Katsutoshi Hashimoto (Independent Researcher, Kyoto, Japan; ORCID: `0009-0009-8292-5085`).
