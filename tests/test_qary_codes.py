"""Unit tests for Nonbinary Error-Correcting Codes `A_q(n, d)` (`exactsdp/domains/qary_codes.py`)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exactsdp import certify_conic_dual_ldlt, solve_clarabel, verify_certificate_dict
from exactsdp.domains.qary_codes import build_qary_code_sdp, qary_fp_ub_int


def test_ternary_tetracode_exact_bound_and_certification() -> None:
    """`A_3(4, 3) = 9` must be tight across `B3+` and `B4+` (both `Y` and `X_1=1`) and certify cleanly in Q."""
    for lvl in ("B3+", "B4+"):
        for cx1 in (False, True):
            prob = build_qary_code_sdp(3, 4, 3, level=lvl, conditioned_x1=cx1)
            sol = solve_clarabel(prob, tol=1e-10)
            assert abs(sol.primal_obj - 9.0) < 1e-5
            cert = certify_conic_dual_ldlt(prob, sol)
            assert cert["proved_integer_floor"] == 9
            rep = verify_certificate_dict(cert)
            assert rep["verified"] is True


def test_quinary_reed_solomon_exact_bound() -> None:
    """`A_5(5, 4) = 25` must be tight and certify `<= 25`."""
    prob = build_qary_code_sdp(5, 5, 4, level="B3+")
    sol = solve_clarabel(prob, tol=1e-10)
    assert abs(sol.primal_obj - 25.0) < 1e-5
    cert = certify_conic_dual_ldlt(prob, sol)
    assert cert["proved_integer_floor"] == 25
    assert verify_certificate_dict(cert)["verified"] is True


def test_first_principles_qary_plotkin_bound() -> None:
    assert qary_fp_ub_int(5, 7, 6) == 15
    assert qary_fp_ub_int(3, 4, 3) == 9
    assert qary_fp_ub_int(4, 5, 4) == 16
