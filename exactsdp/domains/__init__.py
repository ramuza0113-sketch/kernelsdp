"""Domain-specific ExactBlockSDP & Exact SDD-SOS builders built on ExactSDP."""

from exactsdp.domains.binary_codes import build_binary_code_quadruple_sdp
from exactsdp.domains.spherical_3pt import solve_and_certify_spherical_3pt

__all__ = [
    "build_binary_code_quadruple_sdp",
    "solve_and_certify_spherical_3pt",
]
