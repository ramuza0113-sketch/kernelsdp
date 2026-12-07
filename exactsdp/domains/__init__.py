"""Domain-specific ExactBlockSDP & Exact SDD-SOS builders built on ExactSDP."""

from exactsdp.domains.binary_codes import build_binary_code_quadruple_sdp
from exactsdp.domains.constant_weight import build_constant_weight_sdp
from exactsdp.domains.qary_codes import build_qary_code_sdp
from exactsdp.domains.spherical_3pt import solve_and_certify_spherical_3pt

__all__ = [
    "build_binary_code_quadruple_sdp",
    "build_constant_weight_sdp",
    "build_qary_code_sdp",
    "solve_and_certify_spherical_3pt",
]
