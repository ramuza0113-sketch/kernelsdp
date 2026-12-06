"""ExactSDP: GPU-Accelerated Multi-Precision SDP, Zero-Float Rational Certification & Lean 4 Proof Emitter."""

from exactsdp.throttle import configure_gentle_threads, gpu_duty_cycle_sleep, HardwareThrottle
from exactsdp.ir import PSDBlockSpec, LinearCutSpec, LinearEqSpec, VarSpec, ExactBlockSDP
from exactsdp.sdpa_io import write_sdpa_sparse, read_sdpa_sparse
from exactsdp.cpu_solver import ConicSolveResult, solve_clarabel
from exactsdp.cuda_solver import solve_gpu_schur
from exactsdp.rational_cert import (
    exact_rational_ldlt_pivoted,
    decompose_sdd_sos,
    certify_conic_dual_ldlt,
)
from exactsdp.standalone_verifier import verify_certificate_dict, verify_certificate_file

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "configure_gentle_threads",
    "gpu_duty_cycle_sleep",
    "HardwareThrottle",
    "PSDBlockSpec",
    "LinearCutSpec",
    "LinearEqSpec",
    "VarSpec",
    "ExactBlockSDP",
    "ConicSolveResult",
    "solve_clarabel",
    "solve_gpu_schur",
    "write_sdpa_sparse",
    "read_sdpa_sparse",
    "exact_rational_ldlt_pivoted",
    "decompose_sdd_sos",
    "certify_conic_dual_ldlt",
    "verify_certificate_dict",
    "verify_certificate_file",
]
