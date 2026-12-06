"""SDPA-sparse (`.dat-s`) & exact rational SDPA-sparse I/O for ExactBlockSDP.

Standard SDPA-sparse primal/dual convention (Fujisawa-Kojima-Nakata):
  - Line 1 (after `*` or `"` comments): `mDim` (number of primal constraints / dual variables y_1..y_{mDim})
  - Line 2: `nBlock` (number of blocks)
  - Line 3: `bLOCKsTRUCT` (`s_1 s_2 ... s_{nBlock}`; negative `-d` denotes a diagonal LP block of size `d`)
  - Line 4: `c_1 c_2 ... c_{mDim}` (dual objective vector: maximize `sum_{i=1}^{mDim} c_i y_i` in standard dual
            form `F_1 y_1 + ... + F_m y_m - F_0 >= 0`, OR minimize `sum c_i y_i` s.t. `sum F_i y_i - F_0 >= 0`).
  - Remaining lines: `matno blkno i j value` (`1 <= i <= j <= |s_{blkno}|`), where:
      `matno == 0` -> `F_0` entry,
      `matno >= 1` -> `F_{matno}` entry, with PSD condition `sum_{k=1}^m y_k F_k - F_0 >= 0`!

Wait: in `ExactBlockSDP`:
    B^{(b)}(x) = C_0^{(b)} + sum_{v=0}^{m-1} x_v C_{v+1}^{(b)} >= 0,   maximize obj_offset + obj_scale * (c^T x).
Setting `F_0^{(b)} := -C_0^{(b)}` and `F_{v+1}^{(b)} := C_{v+1}^{(b)}` matches SDPA's
`sum_{k=1}^m x_{k-1} F_k - F_0 = C_0 + sum_{v=0}^{m-1} x_v C_{v+1} >= 0` IDENTICALLY!
And diagonal blocks (`s_b < 0`) encode variable nonnegativity `x_v >= 0` and linear cuts `rhs_j - (G x)_j >= 0`!

To preserve 100% exact rational arithmetic (ZERO decimal rounding loss!), `write_sdpa_sparse`:
  - supports `rational_tokens=True` (writes exact `p/q` or integer literals, plus `#` / `*!EXACTSDP_META` header comments
    recording `obj_scale`, `obj_offset`, and variable names) AND `rational_tokens=False` (writes 17-digit IEEE-754 floats
    for external third-party solvers like CSDP / SDPA / SDPA-GMP),
  - `read_sdpa_sparse` parses ANY standard `.dat-s` file (converting integer, `p/q`, or decimal scientific-notation tokens
    into exact `fractions.Fraction` via `Fraction(token)` — never touching `float`!).
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import TextIO

from exactsdp.ir import ExactBlockSDP, LinearCutSpec, PSDBlockSpec, VarSpec


def _fmt_val(q: Fraction, rational_tokens: bool) -> str:
    if q.denominator == 1:
        return str(q.numerator)
    if rational_tokens:
        return f"{q.numerator}/{q.denominator}"
    return f"{float(q):.17g}"


def _parse_exact_token(tok: str) -> Fraction:
    s = tok.strip()
    if "/" in s:
        a, b = s.split("/", 1)
        return Fraction(int(a.strip()), int(b.strip()))
    # `Fraction("1.25e-3")` parses exact decimal scientific strings in Python stdlib with ZERO float intermediate!
    return Fraction(s)


def write_sdpa_sparse(
    prob: ExactBlockSDP,
    path: str | Path,
    *,
    rational_tokens: bool = True,
) -> Path:
    """Export `ExactBlockSDP` to SDPA-sparse `.dat-s` format."""
    if prob.linear_eqs:
        # Encode each equality `a^T x == b` as two opposite inequalities `a^T x <= b` and `-a^T x <= -b`
        eq_cuts = []
        for eq in prob.linear_eqs:
            eq_cuts.append(LinearCutSpec(f"{eq.tag}_le", eq.coeffs, eq.rhs))
            eq_cuts.append(LinearCutSpec(f"{eq.tag}_ge", {k: -v for k, v in eq.coeffs.items()}, -eq.rhs))
    else:
        eq_cuts = []

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nonneg_vars = [vid for vid, vs in enumerate(prob.vars) if vs.nonnegative]
    ub_vars = [(vid, vs.upper_bound) for vid, vs in enumerate(prob.vars) if vs.upper_bound is not None]
    all_cuts = list(prob.linear_cuts) + eq_cuts
    diag_len = len(nonneg_vars) + len(ub_vars) + len(all_cuts)

    block_dims: list[int] = [blk.dim for blk in prob.psd_blocks]
    diag_blk_no: int | None = None
    if diag_len > 0:
        block_dims.append(-diag_len)
        diag_blk_no = len(block_dims)

    meta = {
        "name": prob.name,
        "obj_scale": [str(prob.obj_scale.numerator), str(prob.obj_scale.denominator)],
        "obj_offset": [str(prob.obj_offset.numerator), str(prob.obj_offset.denominator)],
        "var_names": [vs.name for vs in prob.vars],
        "nonneg_vars": nonneg_vars,
        "num_ub_vars": len(ub_vars),
        "cut_tags": [c.tag for c in all_cuts],
        "block_tags": [b.tag for b in prob.psd_blocks],
    }

    with out_path.open("w", encoding="ascii") as fh:
        fh.write(f"* ExactSDP SDPA-sparse problem: {prob.name}\n")
        fh.write(f"*!EXACTSDP_META {json.dumps(meta, separators=(',', ':'))}\n")
        fh.write(f"{prob.num_vars}\n")
        fh.write(f"{len(block_dims)}\n")
        fh.write(" ".join(str(d) for d in block_dims) + "\n")
        # Objective line: maximize sum_{v=0}^{m-1} c_v x_v
        c_tokens = [_fmt_val(prob.objective.get(v, Fraction(0, 1)), rational_tokens) for v in range(prob.num_vars)]
        fh.write(" ".join(c_tokens) + "\n")

        # PSD blocks: F_0 = -C_0, F_{v+1} = C_{v+1}
        for b_idx, blk in enumerate(prob.psd_blocks, start=1):
            ie = 0
            for col in range(blk.dim):
                for row in range(col + 1):
                    cell = blk.upper_tri[ie]
                    ie += 1
                    if not cell:
                        continue
                    c0 = cell.get(-1, Fraction(0, 1))
                    if c0 != 0:
                        fh.write(f"0 {b_idx} {row + 1} {col + 1} {_fmt_val(-c0, rational_tokens)}\n")
                    for vid, coeff in sorted(cell.items()):
                        if vid >= 0 and coeff != 0:
                            fh.write(f"{vid + 1} {b_idx} {row + 1} {col + 1} {_fmt_val(coeff, rational_tokens)}\n")

        # Diagonal LP block (`sum_{v} x_v F_{v+1} - F_0 >= 0`):
        if diag_blk_no is not None:
            d_pos = 1
            # 1) x_{vid} >= 0  <=>  1 * x_{vid} - 0 >= 0
            for vid in nonneg_vars:
                fh.write(f"{vid + 1} {diag_blk_no} {d_pos} {d_pos} 1\n")
                d_pos += 1
            # 2) x_{vid} <= ub <=> -1 * x_{vid} - (-ub) >= 0
            for vid, ub in ub_vars:
                assert ub is not None
                if ub != 0:
                    fh.write(f"0 {diag_blk_no} {d_pos} {d_pos} {_fmt_val(-ub, rational_tokens)}\n")
                fh.write(f"{vid + 1} {diag_blk_no} {d_pos} {d_pos} -1\n")
                d_pos += 1
            # 3) sum G_{j,v} x_v <= rhs_j <=> sum (-G_{j,v}) x_v - (-rhs_j) >= 0
            for cut in all_cuts:
                if cut.rhs != 0:
                    fh.write(f"0 {diag_blk_no} {d_pos} {d_pos} {_fmt_val(-cut.rhs, rational_tokens)}\n")
                for vid, g_val in sorted(cut.coeffs.items()):
                    if g_val != 0:
                        fh.write(f"{vid + 1} {diag_blk_no} {d_pos} {d_pos} {_fmt_val(-g_val, rational_tokens)}\n")
                d_pos += 1

    return out_path


def read_sdpa_sparse(path: str | Path, *, maximize_dual: bool = True) -> ExactBlockSDP:
    """Parse any standard or ExactSDP-annotated `.dat-s` file into `ExactBlockSDP` over Q.

    Note on objective sign:
      - Standard SDPLIB `.dat-s` specifies `minimize c^T y s.t. sum y_k F_k - F_0 >= 0` (`maximize_dual=False`,
        unless written by ExactSDP with `*!EXACTSDP_META`, which explicitly maximizes `c^T x`).
      - If `*!EXACTSDP_META` is present, its exact metadata (`obj_scale`, `obj_offset`, variable names) is restored!
    """
    in_path = Path(path)
    meta: dict | None = None
    header_lines: list[str] = []
    entry_lines: list[str] = []

    with in_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("*!EXACTSDP_META "):
                meta = json.loads(line[len("*!EXACTSDP_META ") :])
                continue
            if line[0] in ("*", '"', "#"):
                continue
            if len(header_lines) < 4:
                header_lines.append(line)
            else:
                entry_lines.append(line)

    if len(header_lines) < 4:
        raise ValueError(f"Invalid SDPA-sparse file (fewer than 4 header lines): {in_path}")

    m_vars = int(header_lines[0].split()[0])
    n_blocks = int(header_lines[1].split()[0])
    raw_bstruct = header_lines[2].replace(",", " ").replace("{", " ").replace("}", " ").replace("(", " ").replace(")", " ").split()
    block_dims = [int(tok) for tok in raw_bstruct[:n_blocks]]
    raw_obj = header_lines[3].replace(",", " ").replace("{", " ").replace("}", " ").split()
    if len(raw_obj) < m_vars:
        raise ValueError(f"Expected {m_vars} objective coefficients, got {len(raw_obj)}")

    has_meta = meta is not None
    sign_obj = Fraction(1, 1) if (has_meta or maximize_dual) else Fraction(-1, 1)
    objective = {}
    for vid in range(m_vars):
        qv = sign_obj * _parse_exact_token(raw_obj[vid])
        if qv != 0:
            objective[vid] = qv

    psd_blocks: list[PSDBlockSpec] = []
    blk_map: dict[int, tuple[str, int]] = {}
    diag_slots: dict[tuple[int, int], dict[int, Fraction]] = {}

    b_tags = meta.get("block_tags", []) if meta else []
    psd_counter = 0
    for b_idx, b_dim in enumerate(block_dims, start=1):
        if b_dim > 0:
            tag = b_tags[psd_counter] if psd_counter < len(b_tags) else f"B{b_idx}"
            psd_blocks.append(PSDBlockSpec.empty(tag=tag, dim=b_dim))
            blk_map[b_idx] = ("psd", psd_counter)
            psd_counter += 1
        else:
            blk_map[b_idx] = ("diag", -b_dim)

    for line in entry_lines:
        parts = line.replace(",", " ").split()
        if len(parts) < 5:
            continue
        mat_no = int(parts[0])
        blk_no = int(parts[1])
        r_1 = int(parts[2]) - 1
        c_1 = int(parts[3]) - 1
        val_q = _parse_exact_token(parts[4])
        if val_q == 0:
            continue
        b_kind, b_ref = blk_map[blk_no]
        vid = -1 if mat_no == 0 else (mat_no - 1)
        # Recall: F_0 = -C_0, F_{v+1} = +C_{v+1}
        c_val = -val_q if mat_no == 0 else val_q
        if b_kind == "psd":
            psd_blocks[b_ref].add_entry(r_1, c_1, vid, c_val)
        else:
            if r_1 != c_1:
                raise ValueError(f"Off-diagonal entry ({r_1+1},{c_1+1}) in diagonal block {blk_no}")
            slot = diag_slots.setdefault((blk_no, r_1), {})
            slot[vid] = slot.get(vid, Fraction(0, 1)) + c_val

    var_names = meta.get("var_names", [f"x_{v}" for v in range(m_vars)]) if meta else [f"x_{v}" for v in range(m_vars)]
    vars_spec = [VarSpec(name=var_names[v], nonnegative=False, upper_bound=None) for v in range(m_vars)]
    linear_cuts: list[LinearCutSpec] = []

    cut_tags = meta.get("cut_tags", []) if meta else []
    cut_idx = 0
    for (_, d_row), slot in sorted(diag_slots.items()):
        # Slot encodes `c0 + sum_{v>=0} slot[v] * x_v >= 0`  <=>  `sum_{v>=0} (-slot[v]) * x_v <= c0`
        c0 = slot.get(-1, Fraction(0, 1))
        var_terms = {v: val for v, val in slot.items() if v >= 0 and val != 0}
        if len(var_terms) == 1:
            vid_only, coeff_only = next(iter(var_terms.items()))
            if c0 == 0 and coeff_only > 0:
                vars_spec[vid_only].nonnegative = True
                continue
            if coeff_only < 0:
                ub_cand = c0 / (-coeff_only)
                prev_ub = vars_spec[vid_only].upper_bound
                if prev_ub is None or ub_cand < prev_ub:
                    vars_spec[vid_only].upper_bound = ub_cand
                continue
        tag = cut_tags[cut_idx] if cut_idx < len(cut_tags) else f"diag_cut_{cut_idx}"
        cut_idx += 1
        linear_cuts.append(LinearCutSpec(tag=tag, coeffs={v: -val for v, val in var_terms.items()}, rhs=c0))

    obj_scale = Fraction(int(meta["obj_scale"][0]), int(meta["obj_scale"][1])) if meta else Fraction(1, 1)
    obj_offset = Fraction(int(meta["obj_offset"][0]), int(meta["obj_offset"][1])) if meta else Fraction(0, 1)
    name = meta["name"] if meta else in_path.stem

    return ExactBlockSDP(
        name=name,
        vars=vars_spec,
        objective=objective,
        psd_blocks=psd_blocks,
        linear_cuts=linear_cuts,
        obj_scale=obj_scale,
        obj_offset=obj_offset,
    )
