"""Phase 3 World-Record Sweep on Constant-Weight Binary Codes `A(n, d, w)` using `ExactSDP`.

Compares every candidate upper bound strictly against:
  1. Andries Brouwer's live `2026-12-05` table (`brouwer_live_bounds.json`, including `Po`, `Cha`, `S`, `KT`, `KKT`),
  2. Full fixed-point Johnson & complement closure across all `n <= 34`,
  3. Dynamic in-sweep Johnson closure so we distinguish PRIMITIVE world records from Johnson corollaries!

Every strict world-record improvement is:
  - Certified in 100% zero-floating-point rational arithmetic (`.cert.json.xz`),
  - Verified independently by `exactsdp.standalone_verifier` (pure Python stdlib `Fraction` + `int`),
  - Checked against known lower bounds (`proved_integer_floor >= lb`).
"""

from __future__ import annotations

import json
import lzma
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from exactsdp.cpu_solver import solve_clarabel
from exactsdp.cuda_solver import solve_gpu_schur
from exactsdp.domains.constant_weight import build_constant_weight_sdp
from exactsdp.lean4_emit import emit_lean4_certificate
from exactsdp.rational_cert import certify_conic_dual_ldlt
from exactsdp.standalone_verifier import verify_certificate_file
from exactsdp.throttle import configure_gentle_threads


def propagate_johnson_map(ub_map: dict[tuple[int, int, int], int], max_n: int = 34) -> dict[tuple[int, int, int], int]:
    """Close `ub_map` under complement `A(n,d,w)=A(n,d,n-w)` and both Johnson bounds."""
    cur = dict(ub_map)
    for d in (6, 8, 10, 12):
        for n in range(1, max_n + 1):
            cur[(n, d, 0)] = 1
            cur[(n, d, n)] = 1
            for w in range(1, n):
                w_eff = min(w, n - w)
                if 2 * w_eff < d:
                    cur[(n, d, w)] = 1
                elif 2 * w_eff == d:
                    cur[(n, d, w)] = min(cur.get((n, d, w), 10**12), n // w_eff)
    changed = True
    while changed:
        changed = False
        for d in (6, 8, 10, 12):
            for n in range(2, max_n + 1):
                for w in range(1, n):
                    cands = []
                    if (n, d, n - w) in cur:
                        cands.append(cur[(n, d, n - w)])
                    if (n - 1, d, w - 1) in cur:
                        cands.append((n * cur[(n - 1, d, w - 1)]) // w)
                    if (n - 1, d, w) in cur:
                        cands.append((n * cur[(n - 1, d, w)]) // (n - w))
                    if cands:
                        best = min(cands)
                        if (n, d, w) not in cur or best < cur[(n, d, w)]:
                            cur[(n, d, w)] = best
                            changed = True
    return cur


def main() -> None:
    configure_gentle_threads(6)
    live_path = ROOT / "research_andw" / "brouwer_live_bounds.json"
    live_data = json.loads(live_path.read_text(encoding="utf-8"))

    out_dir = ROOT / "benchmarks" / "out_phase3_andw"
    certs_dir = out_dir / "certs"
    certs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "verified_andw_records.jsonl"
    summary_path = out_dir / "verified_andw_summary.json"

    # Initial baseline map (Brouwer 2026-12-05 + Polak + Chang + Johnson closure)
    base_ub: dict[tuple[int, int, int], int] = {}
    lb_map: dict[tuple[int, int, int], int] = {}
    for rec in live_data.values():
        key = (int(rec["n"]), int(rec["d"]), int(rec["w"]))
        base_ub[key] = int(rec["ub_effective"])
        lb_map[key] = int(rec["lb"])
    base_ub = propagate_johnson_map(base_ub, max_n=34)
    dyn_ub = dict(base_ub)

    # Select candidate open cells (`lb < ub_effective`) where `B4+` is fast & high-impact:
    # Complexity proxy: number of active distance steps `w - d//2 + 1` and `n`!
    candidates: list[tuple[float, int, int, int]] = []
    for key, rec in live_data.items():
        n, d, w = int(rec["n"]), int(rec["d"]), int(rec["w"])
        lb = int(rec["lb"])
        ub = base_ub[(n, d, w)]
        if lb >= ub:
            continue
        steps = w - (d // 2) + 1
        if steps <= 0:
            continue
        # Keep gentle runtime per cell (`<= ~15s`):
        # steps == 1: trivial disjointness
        if steps == 1:
            continue
        # Estimate complexity score:
        if d == 12 and n <= 33 and steps <= 6:
            score = steps * 12 + n
        elif d == 10 and n <= 33 and steps <= 7:
            score = steps * 15 + n
        elif d == 8 and n <= 29 and steps <= 7:
            score = steps * 22 + n
        elif d == 6 and n <= 24 and steps <= 7:
            score = steps * 28 + n
        else:
            continue
        candidates.append((float(score), n, d, w))

    candidates.sort()
    print(f"=== Phase 3 Gentle Sweep: {len(candidates)} Open A(n,d,w) Cells vs Brouwer 2026-12-05 ===", flush=True)

    verified_records: list[dict] = []
    if jsonl_path.exists():
        jsonl_path.unlink()

    for idx_c, (_, n, d, w) in enumerate(candidates, 1):
        rec_live = live_data[f"{n},{d},{w}"]
        prev_brouwer_eff = base_ub[(n, d, w)]
        prev_dyn = dyn_ub[(n, d, w)]
        lb = lb_map.get((n, d, w), 0)
        if lb >= prev_dyn:
            continue

        t0 = time.perf_counter()
        try:
            prob = build_constant_weight_sdp(n, d, w, level="B4+", max_vars=1500)
            if prob.num_vars <= 220:
                sol = solve_gpu_schur(prob, verbose=False)
            else:
                sol = solve_clarabel(prob, tol=1e-7, max_iter=180, verbose=False)
                if sol.status in ("Solved", "AlmostSolved") and sol.dual_obj < prev_brouwer_eff + 0.15:
                    sol = solve_clarabel(prob, tol=1e-12, max_iter=600, verbose=False)
        except ValueError:
            continue
        except Exception as exc:
            print(f"[{idx_c:3d}/{len(candidates)}] SKIP A({n},{d},{w}): {exc}", flush=True)
            continue

        if sol.status not in ("Solved", "AlmostSolved"):
            continue

        est_floor = int(sol.dual_obj + 1e-5)
        dt_solve = time.perf_counter() - t0

        if est_floor < prev_brouwer_eff:
            # Certify in 100% zero-float rational arithmetic!
            try:
                cert = certify_conic_dual_ldlt(prob, sol)
                floor_proved = int(cert["proved_integer_floor"])
            except Exception as exc:
                print(f"[{idx_c:3d}/{len(candidates)}] CERT-WARN A({n},{d},{w}) num={sol.dual_obj:.4f}: {exc}", flush=True)
                continue

            assert floor_proved >= lb, (
                f"CRITICAL SOUNDNESS CHECK FAILED on A({n},{d},{w}): proved {floor_proved} < known lb {lb}!"
            )

            if floor_proved < prev_brouwer_eff:
                cert_file = certs_dir / f"cw_B4plus_{n}_{d}_{w}.cert.json.xz"
                cert_file.write_bytes(lzma.compress(json.dumps(cert).encode("utf-8")))
                ver = verify_certificate_file(cert_file)
                assert ver["verified"] and ver["proved_integer_floor"] == floor_proved

                is_primitive = floor_proved < prev_dyn
                if floor_proved < dyn_ub[(n, d, w)]:
                    dyn_ub[(n, d, w)] = floor_proved
                    dyn_ub = propagate_johnson_map(dyn_ub, max_n=34)

                # Also compute pure Polak B4 (without cuts) on primitive records to measure exact cut gain!
                b4_pure_floor = None
                b4_pure_float = None
                if is_primitive and prob.num_vars <= 2500:
                    try:
                        p_b4 = build_constant_weight_sdp(n, d, w, level="B4")
                        s_b4 = solve_gpu_schur(p_b4, verbose=False) if p_b4.num_vars <= 260 else solve_clarabel(p_b4, verbose=False)
                        if s_b4.status in ("Solved", "AlmostSolved"):
                            b4_pure_float = round(float(s_b4.dual_obj), 5)
                            b4_pure_floor = int(s_b4.dual_obj + 1e-6)
                    except Exception:
                        pass

                entry = {
                    "n": n,
                    "d": d,
                    "w": w,
                    "level": "B4+",
                    "lb_known": lb,
                    "prev_ub_brouwer_effective": prev_brouwer_eff,
                    "prev_ub_brouwer_raw": rec_live["ub_brouwer_raw"],
                    "prev_ub_src": rec_live["ub_effective_src"],
                    "new_ub": floor_proved,
                    "exact_value_closed": (floor_proved == lb),
                    "is_primitive_over_sweep": is_primitive,
                    "b4_uncut_floor": b4_pure_floor,
                    "b4_uncut_float": b4_pure_float,
                    "exact_bound_num": cert["exact_rational_bound"][0],
                    "exact_bound_den": cert["exact_rational_bound"][1],
                    "exact_bound_decimal": cert["exact_rational_bound_decimal"],
                    "num_vars": prob.num_vars,
                    "num_psd_blocks": len(prob.psd_blocks),
                    "num_cuts": len(prob.linear_cuts),
                    "cert_file": str(cert_file.relative_to(ROOT)).replace("\\", "/"),
                    "total_sec": round(time.perf_counter() - t0, 2),
                }
                verified_records.append(entry)
                with jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry) + "\n")

                prim_tag = "PRIMITIVE NEW RECORD" if is_primitive else "NEW RECORD (beats Brouwer)"
                exact_tag = " *** EXACT VALUE CLOSED! ***" if floor_proved == lb else ""
                b4_cmp = f" (pure B4={b4_pure_float})" if b4_pure_float is not None else ""
                print(
                    f"[{idx_c:3d}/{len(candidates)}] {prim_tag}: A({n:2d},{d:2d},{w:2d}) <= {floor_proved:5d} "
                    f"(was {prev_brouwer_eff:5d} [{rec_live['ub_effective_src']}], lb={lb:5d})"
                    f"{b4_cmp}{exact_tag} [{entry['total_sec']:.2f}s]",
                    flush=True,
                )
        else:
            print(
                f"[{idx_c:3d}/{len(candidates)}] ok A({n:2d},{d:2d},{w:2d}) [vars={prob.num_vars:4d}]: B4+={sol.dual_obj:.2f} vs prev={prev_brouwer_eff} ({dt_solve:.2f}s)",
                flush=True,
            )

        # Gentle breathing pause between cells so desktop/FF11 stays ultra-responsive!
        time.sleep(0.08)

    # Pass 2: Compact A4+ sweep on small/medium open cells (steps <= 4, n <= 21, max_vars <= 500)
    rec_by_key: dict[tuple[int, int, int], dict] = {(r["n"], r["d"], r["w"]): r for r in verified_records}
    a4_candidates: list[tuple[float, int, int, int]] = []
    for key_s, rec in live_data.items():
        n, d, w = int(rec["n"]), int(rec["d"]), int(rec["w"])
        lb = lb_map.get((n, d, w), 0)
        cur_best = rec_by_key[(n, d, w)]["new_ub"] if (n, d, w) in rec_by_key else base_ub[(n, d, w)]
        if lb >= cur_best:
            continue
        steps = w - (d // 2) + 1
        if 2 <= steps <= 4 and n <= 21:
            a4_candidates.append((float(steps * 20 + n), n, d, w))
    a4_candidates.sort()
    print(f"\n=== Pass 2 Gentle A4+ Sweep: {len(a4_candidates)} Compact Open Cells ===", flush=True)

    for idx_a, (_, n, d, w) in enumerate(a4_candidates, 1):
        rec_live = live_data[f"{n},{d},{w}"]
        prev_brouwer_eff = base_ub[(n, d, w)]
        cur_best = rec_by_key[(n, d, w)]["new_ub"] if (n, d, w) in rec_by_key else prev_brouwer_eff
        prev_dyn = dyn_ub[(n, d, w)]
        lb = lb_map.get((n, d, w), 0)
        if lb >= cur_best:
            continue
        t0 = time.perf_counter()
        try:
            prob = build_constant_weight_sdp(n, d, w, level="A4+", max_vars=650)
            if max((b.dim for b in prob.psd_blocks), default=0) > 65:
                continue
            sol = solve_clarabel(prob, tol=1e-8, max_iter=200, verbose=False)
            if sol.status in ("Solved", "AlmostSolved") and sol.dual_obj < cur_best + 0.15:
                sol = solve_clarabel(prob, tol=1e-12, max_iter=600, verbose=False)
        except ValueError:
            continue
        except Exception as exc:
            print(f"[A4+ {idx_a:2d}/{len(a4_candidates)}] SKIP A({n},{d},{w}): {exc}", flush=True)
            continue
        if sol.status not in ("Solved", "AlmostSolved"):
            continue
        est_floor = int(sol.dual_obj + 1e-5)
        dt_solve = time.perf_counter() - t0
        if est_floor < cur_best:
            try:
                cert = certify_conic_dual_ldlt(prob, sol)
                floor_proved = int(cert["proved_integer_floor"])
            except Exception as exc:
                print(f"[A4+ {idx_a:2d}/{len(a4_candidates)}] CERT-WARN A({n},{d},{w}) num={sol.dual_obj:.4f}: {exc}", flush=True)
                continue
            assert floor_proved >= lb, f"SOUNDNESS CHECK FAILED on A4+({n},{d},{w}): {floor_proved} < {lb}"
            if floor_proved < cur_best:
                cert_file = certs_dir / f"cw_A4plus_{n}_{d}_{w}.cert.json.xz"
                cert_file.write_bytes(lzma.compress(json.dumps(cert).encode("utf-8")))
                ver = verify_certificate_file(cert_file)
                assert ver["verified"] and ver["proved_integer_floor"] == floor_proved
                is_primitive = floor_proved < prev_dyn or ((n, d, w) in rec_by_key and rec_by_key[(n, d, w)]["is_primitive_over_sweep"])
                if floor_proved < dyn_ub[(n, d, w)]:
                    dyn_ub[(n, d, w)] = floor_proved
                    dyn_ub = propagate_johnson_map(dyn_ub, max_n=34)
                entry = {
                    "n": n,
                    "d": d,
                    "w": w,
                    "level": "A4+",
                    "lb_known": lb,
                    "prev_ub_brouwer_effective": prev_brouwer_eff,
                    "prev_ub_brouwer_raw": rec_live["ub_brouwer_raw"],
                    "prev_ub_src": rec_live["ub_effective_src"],
                    "new_ub": floor_proved,
                    "exact_value_closed": (floor_proved == lb),
                    "is_primitive_over_sweep": is_primitive,
                    "b4_uncut_floor": rec_by_key[(n, d, w)]["b4_uncut_floor"] if (n, d, w) in rec_by_key else None,
                    "b4_uncut_float": rec_by_key[(n, d, w)]["b4_uncut_float"] if (n, d, w) in rec_by_key else None,
                    "exact_bound_num": cert["exact_rational_bound"][0],
                    "exact_bound_den": cert["exact_rational_bound"][1],
                    "exact_bound_decimal": cert["exact_rational_bound_decimal"],
                    "num_vars": prob.num_vars,
                    "num_psd_blocks": len(prob.psd_blocks),
                    "num_cuts": len(prob.linear_cuts),
                    "cert_file": str(cert_file.relative_to(ROOT)).replace("\\", "/"),
                    "total_sec": round(time.perf_counter() - t0, 2),
                }
                rec_by_key[(n, d, w)] = entry
                print(
                    f"[A4+ {idx_a:2d}/{len(a4_candidates)}] A4+ NEW RECORD: A({n:2d},{d:2d},{w:2d}) <= {floor_proved:5d} "
                    f"(was {prev_brouwer_eff:5d} [{rec_live['ub_effective_src']}], lb={lb:5d}) [{entry['total_sec']:.2f}s]",
                    flush=True,
                )
        else:
            print(
                f"[A4+ {idx_a:2d}/{len(a4_candidates)}] ok A({n:2d},{d:2d},{w:2d}) [vars={prob.num_vars:3d}]: A4+={sol.dual_obj:.2f} vs cur={cur_best} ({dt_solve:.2f}s)",
                flush=True,
            )
        time.sleep(0.08)

    verified_records = sorted(rec_by_key.values(), key=lambda r: (r["d"], r["w"], r["n"]))
    jsonl_path.write_text("\n".join(json.dumps(r) for r in verified_records) + ("\n" if verified_records else ""), encoding="utf-8")

    # Emit & compile pure-kernel Lean 4 theorems for up to 5 compact primitive new world records!
    lean_gen_dir = ROOT / "lean4" / "ExactSDPCert" / "Generated"
    lean_gen_dir.mkdir(parents=True, exist_ok=True)
    for old_cw in lean_gen_dir.glob("ConstantWeight_*.lean"):
        old_cw.unlink()
    lean_verified_files: list[str] = []
    prim_sorted = sorted(
        [r for r in verified_records if r["is_primitive_over_sweep"]],
        key=lambda r: r["num_vars"],
    )
    for r in prim_sorted[:5]:
        n, d, w = r["n"], r["d"], r["w"]
        lean_out = lean_gen_dir / f"ConstantWeight_{n}_{d}_{w}.lean"
        cert_abs = ROOT / r["cert_file"]
        t_l = time.perf_counter()
        emit_lean4_certificate(
            cert_abs,
            lean_out,
            emit_psd_sos_blocks=True,
            max_psd_blocks_in_lean=6,
            verify_with_lake=True,
        )
        r["lean4_file"] = str(lean_out.relative_to(ROOT)).replace("\\", "/")
        lean_verified_files.append(r["lean4_file"])
        print(
            f"[LEAN 4 KERNEL VERIFIED] A({n},{d},{w}) <= {r['new_ub']} -> {r['lean4_file']} ({time.perf_counter()-t_l:.2f}s)",
            flush=True,
        )

    summary = {
        "total_candidates_checked": len(candidates),
        "total_new_records_vs_brouwer_2026_12_05": len(verified_records),
        "primitive_new_records": sum(1 for r in verified_records if r["is_primitive_over_sweep"]),
        "exact_values_closed": [r for r in verified_records if r["exact_value_closed"]],
        "fiber_cut_strict_gains_over_pure_B4": [
            r for r in verified_records if r["b4_uncut_floor"] is not None and r["new_ub"] < r["b4_uncut_floor"]
        ],
        "lean4_verified_files": lean_verified_files,
        "records": verified_records,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== SWEEP COMPLETE: {len(verified_records)} Verified New Upper Bounds "
        f"({summary['primitive_new_records']} Primitive, {len(lean_verified_files)} Lean 4 Kernel Theorems) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
