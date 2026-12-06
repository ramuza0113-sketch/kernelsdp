"""Exact Rational Block-SDP Intermediate Representation (`ExactBlockSDP`).

Represents a primal-dual block-diagonal semidefinite program with 100% exact
rational (`fractions.Fraction` / `int`) data matrices and linear constraints:

Primal maximization form (combinatorial / geometric relaxation):
    maximize    obj_offset + obj_scale * (sum_{v=0}^{m-1} c_v * x_v)
    subject to  B^{(k)}(x) := C_0^{(k)} + sum_{v=0}^{m-1} x_v * C_{v+1}^{(k)} >= 0   (PSD, k = 0..K-1)
                sum_{v=0}^{m-1} G_{j, v} * x_v <= rhs_j                               (j = 0..P-1)
                sum_{v=0}^{m-1} A_{i, v} * x_v == eq_rhs_i                            (i = 0..E-1)
                x_v >= 0   (for variables with `nonnegative=True`)
                x_v <= upper_bound_v  (if optional finite upper bound is known)

Dual certification identity (weak duality over Q, zero floating point):
For any PSD multipliers S_k >= 0 (verified via exact pivoted rational LDL^T or
dyadic SDD-SOS), nonnegative cut multipliers y_j >= 0, and free equality
multipliers mu_i in Q:
    0 <= sum_k <S_k, B^{(k)}(x)> + sum_j y_j * (rhs_j - (G x)_j) + sum_i mu_i * (eq_rhs_i - (A x)_i)
       = dual_const + sum_{v=0}^{m-1} r_v * x_v.

Whenever:
  - for a target maximization variable `v = target_var` (or general `c_v`):
    if `c = e_0` (`obj_scale * x_0`) and for all `v >= 1` with `x_v >= 0` we have `r_v <= 0`
    (and `r_v == 0` for free variables), with `alpha_eff := -r_0 > 0`, then for every
    feasible `x`:
        obj_offset + obj_scale * x_0 <= obj_offset + obj_scale * dual_const / alpha_eff !
  - more generally, for arbitrary objective `c` with `r_v + lam * c_v <= 0` (for `x_v >= 0`)
    and `r_v + lam * c_v == 0` (for free `x_v`) with `lam > 0`:
        obj_offset + obj_scale * (c^T x) <= obj_offset + obj_scale * dual_const / lam !
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

ScalarQ = int | Fraction


def to_exact_q(val: ScalarQ | str) -> Fraction:
    if type(val) is Fraction:
        return val
    if type(val) is int:
        return Fraction(val, 1)
    if isinstance(val, str):
        s = val.strip()
        if "/" in s:
            num_s, den_s = s.split("/", 1)
            return Fraction(int(num_s.strip()), int(den_s.strip()))
        return Fraction(s)
    raise TypeError(f"ExactBlockSDP forbids float data; got {type(val).__name__}: {val!r}")


@dataclass
class VarSpec:
    """Metadata for decision variable x_v."""

    name: str
    nonnegative: bool = True
    upper_bound: Fraction | None = None
    solver_scale: float = 1.0


@dataclass
class LinearCutSpec:
    """Exact rational linear inequality: sum_{vid} coeffs[vid] * x_{vid} <= rhs."""

    tag: str
    coeffs: dict[int, Fraction]
    rhs: Fraction = Fraction(0, 1)

    def __init__(self, tag: str, coeffs: dict[int, ScalarQ | str], rhs: ScalarQ | str = 0) -> None:
        self.tag = str(tag)
        self.coeffs = {int(k): to_exact_q(v) for k, v in coeffs.items() if to_exact_q(v) != 0}
        self.rhs = to_exact_q(rhs)


@dataclass
class LinearEqSpec:
    """Exact rational linear equality: sum_{vid} coeffs[vid] * x_{vid} == rhs."""

    tag: str
    coeffs: dict[int, Fraction]
    rhs: Fraction = Fraction(0, 1)

    def __init__(self, tag: str, coeffs: dict[int, ScalarQ | str], rhs: ScalarQ | str = 0) -> None:
        self.tag = str(tag)
        self.coeffs = {int(k): to_exact_q(v) for k, v in coeffs.items() if to_exact_q(v) != 0}
        self.rhs = to_exact_q(rhs)


@dataclass
class PSDBlockSpec:
    """Exact rational symmetric matrix pencil B(x) = C_0 + sum_{vid>=0} x_{vid} C_{vid+1} >= 0.

    Stored in column-major upper triangle of length `dim * (dim + 1) // 2`:
    index `col * (col + 1) // 2 + row` (`0 <= row <= col < dim`) holds a dict mapping:
      - `-1`  -> constant term `(C_0)_{row, col}` in Q,
      - `vid` -> coefficient `(C_{vid+1})_{row, col}` in Q (`0 <= vid < num_vars`).

    `d_scale` is an optional positive float diagonal vector (length `dim`) used ONLY by
    numerical solvers via symmetric congruence `B_solver[r, c] = B_exact[r, c] / (d_scale[r] * d_scale[c])`.
    Exact rational certification always operates on the unscaled rational `upper_tri`!
    """

    tag: str
    dim: int
    upper_tri: list[dict[int, Fraction]]
    d_scale: list[float] | None = None

    @staticmethod
    def tri_index(row: int, col: int) -> int:
        if row > col:
            row, col = col, row
        return (col * (col + 1)) // 2 + row

    @classmethod
    def empty(cls, tag: str, dim: int, d_scale: list[float] | None = None) -> "PSDBlockSpec":
        return cls(
            tag=tag,
            dim=dim,
            upper_tri=[{} for _ in range((dim * (dim + 1)) // 2)],
            d_scale=list(d_scale) if d_scale is not None else None,
        )

    def add_entry(self, row: int, col: int, vid: int, val: ScalarQ | str) -> None:
        q = to_exact_q(val)
        if q == 0:
            return
        if row > col:
            row, col = col, row
        cell = self.upper_tri[(col * (col + 1)) // 2 + row]
        nv = cell.get(vid, Fraction(0, 1)) + q
        if nv == 0:
            cell.pop(vid, None)
        else:
            cell[vid] = nv


@dataclass
class ExactBlockSDP:
    """Complete exact rational block-diagonal SDP specification."""

    name: str
    vars: list[VarSpec]
    objective: dict[int, Fraction]  # maximize obj_offset + obj_scale * sum_v objective[v] * x_v
    psd_blocks: list[PSDBlockSpec] = field(default_factory=list)
    linear_cuts: list[LinearCutSpec] = field(default_factory=list)
    linear_eqs: list[LinearEqSpec] = field(default_factory=list)
    obj_scale: Fraction = Fraction(1, 1)
    obj_offset: Fraction = Fraction(0, 1)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.objective = {int(k): to_exact_q(v) for k, v in self.objective.items() if to_exact_q(v) != 0}
        self.obj_scale = to_exact_q(self.obj_scale)
        self.obj_offset = to_exact_q(self.obj_offset)

    @property
    def num_vars(self) -> int:
        return len(self.vars)

    def to_problem_json(self) -> dict[str, Any]:
        """Serialize exact problem to a pure string-rational JSON dict (zero float loss)."""

        def q_pair(q: Fraction) -> list[str]:
            return [str(q.numerator), str(q.denominator)]

        return {
            "schema": "exactsdp.problem.v1",
            "name": self.name,
            "num_vars": self.num_vars,
            "obj_scale": q_pair(self.obj_scale),
            "obj_offset": q_pair(self.obj_offset),
            "objective": {str(k): q_pair(v) for k, v in sorted(self.objective.items())},
            "vars": [
                {
                    "name": vs.name,
                    "nonnegative": vs.nonnegative,
                    "upper_bound": q_pair(vs.upper_bound) if vs.upper_bound is not None else None,
                }
                for vs in self.vars
            ],
            "linear_cuts": [
                {
                    "tag": cut.tag,
                    "rhs": q_pair(cut.rhs),
                    "coeffs": {str(k): q_pair(v) for k, v in sorted(cut.coeffs.items())},
                }
                for cut in self.linear_cuts
            ],
            "linear_eqs": [
                {
                    "tag": eq.tag,
                    "rhs": q_pair(eq.rhs),
                    "coeffs": {str(k): q_pair(v) for k, v in sorted(eq.coeffs.items())},
                }
                for eq in self.linear_eqs
            ],
            "psd_blocks": [
                {
                    "tag": blk.tag,
                    "dim": blk.dim,
                    "cells": [
                        [idx, [[vid, str(val.numerator), str(val.denominator)] for vid, val in sorted(cell.items())]]
                        for idx, cell in enumerate(blk.upper_tri)
                        if cell
                    ],
                }
                for blk in self.psd_blocks
            ],
            "metadata": self.metadata,
        }

    @classmethod
    def from_problem_json(cls, data: dict[str, Any]) -> "ExactBlockSDP":
        assert data.get("schema") == "exactsdp.problem.v1"

        def p_q(pair: list[str]) -> Fraction:
            return Fraction(int(pair[0]), int(pair[1]))

        vars_list = [
            VarSpec(
                name=v["name"],
                nonnegative=bool(v["nonnegative"]),
                upper_bound=p_q(v["upper_bound"]) if v.get("upper_bound") is not None else None,
            )
            for v in data["vars"]
        ]
        cuts = [
            LinearCutSpec(
                tag=c["tag"],
                rhs=p_q(c["rhs"]),
                coeffs={int(k): p_q(val) for k, val in c["coeffs"].items()},
            )
            for c in data.get("linear_cuts", [])
        ]
        eqs = [
            LinearEqSpec(
                tag=e["tag"],
                rhs=p_q(e["rhs"]),
                coeffs={int(k): p_q(val) for k, val in e["coeffs"].items()},
            )
            for e in data.get("linear_eqs", [])
        ]
        blocks = []
        for b in data.get("psd_blocks", []):
            dim = int(b["dim"])
            tri: list[dict[int, Fraction]] = [{} for _ in range((dim * (dim + 1)) // 2)]
            for idx, items in b["cells"]:
                tri[int(idx)] = {int(vid): Fraction(int(ns), int(ds)) for vid, ns, ds in items}
            blocks.append(PSDBlockSpec(tag=b["tag"], dim=dim, upper_tri=tri))
        return cls(
            name=data["name"],
            vars=vars_list,
            objective={int(k): p_q(v) for k, v in data["objective"].items()},
            psd_blocks=blocks,
            linear_cuts=cuts,
            linear_eqs=eqs,
            obj_scale=p_q(data["obj_scale"]),
            obj_offset=p_q(data["obj_offset"]),
            metadata=dict(data.get("metadata", {})),
        )
