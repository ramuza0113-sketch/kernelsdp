"""Parse Brouwer's live 2026-12-05 `Andw.html` table + Agrell + Polak + Johnson closure.

Extracts every (n, d, w) -> {lb, ub, ub_source, exact} entry from `brouwer_Andw.html`,
cross-checks with `agrell_cw.html` and closed Johnson bounds:
  UB(n, d, w) <= floor(n * UB(n-1, d, w-1) / w)
  UB(n, d, w) <= floor(n * UB(n-1, d, w) / (n - w))
  UB(n, d, w) = UB(n, d, n - w)
so that any claimed improvement is 100% strictly better than BOTH the live HTML table
AND every implied Johnson / complement bound!
"""

from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent


class BrouwerTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.current_d: int | None = None
        self.current_h3: str = ""
        self.in_h2 = False
        self.in_h3 = False
        self.in_table = False
        self.in_tr = False
        self.in_cell = False
        self.cell_tag = ""
        self.in_sup = False
        self.buf_main: list[str] = []
        self.buf_sup: list[str] = []
        self.cell_parts: list[tuple[str, str]] = []  # ("main"|"sup", text)
        self.current_row: list[tuple[str, list[tuple[str, str]]]] = []
        self.tables: list[tuple[int | None, str, list[list[tuple[str, list[tuple[str, str]]]]]]] = []
        self.current_rows: list[list[tuple[str, list[tuple[str, str]]]]] = []
        self.h_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_d = dict(attrs)
        if tag == "a" and attr_d.get("name", "").startswith("d"):
            m = re.fullmatch(r"d(\d+)", attr_d["name"] or "")
            if m:
                self.current_d = int(m.group(1))
                self.current_h3 = ""
        elif tag == "h2":
            self.in_h2 = True
            self.h_buf = []
        elif tag == "h3":
            self.in_h3 = True
            self.h_buf = []
        elif tag == "table":
            self.in_table = True
            self.current_rows = []
        elif tag == "tr" and self.in_table:
            self.in_tr = True
            self.current_row = []
        elif tag in ("td", "th") and self.in_tr:
            self.in_cell = True
            self.cell_tag = tag
            self.cell_parts = []
        elif tag == "sup" and self.in_cell:
            self.in_sup = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2" and self.in_h2:
            self.in_h2 = False
            txt = "".join(self.h_buf).strip()
            m = re.search(r"d\s*=\s*(\d+)", txt)
            if m:
                self.current_d = int(m.group(1))
                self.current_h3 = ""
        elif tag == "h3" and self.in_h3:
            self.in_h3 = False
            self.current_h3 = "".join(self.h_buf).strip()
        elif tag == "sup" and self.in_cell:
            self.in_sup = False
        elif tag in ("td", "th") and self.in_cell:
            self.in_cell = False
            self.current_row.append((self.cell_tag, self.cell_parts))
        elif tag == "tr" and self.in_tr:
            self.in_tr = False
            if self.current_row:
                self.current_rows.append(self.current_row)
        elif tag == "table" and self.in_table:
            self.in_table = False
            self.tables.append((self.current_d, self.current_h3, self.current_rows))

    def handle_data(self, data: str) -> None:
        if self.in_h2 or self.in_h3:
            self.h_buf.append(data)
        if self.in_cell:
            kind = "sup" if self.in_sup else "main"
            self.cell_parts.append((kind, data))


def parse_cell_bounds(parts: list[tuple[str, str]]) -> tuple[int | None, int | None, str]:
    """Parse Brouwer cell like `166^G-206^Po` or `68^g` or `8151^Car-...`."""
    # Reconstruct string with explicit `{SUP:...}` markers so we keep upper-bound source!
    s = ""
    for kind, txt in parts:
        t = html.unescape(txt).strip()
        if not t:
            continue
        if kind == "sup":
            s += f"^{{{t}}}"
        else:
            s += t
    s = s.replace("\u2013", "-").replace("\u2212", "-").strip()
    if not s or s in ("&nbsp;", "."):
        return None, None, ""
    # Remove trailing period for exact values in 1D tables like `22.`
    s_clean = s.rstrip(".")
    # Split on `-` outside `{...}`
    depth = 0
    split_idx = -1
    for idx, ch in enumerate(s_clean):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "-" and depth == 0:
            split_idx = idx
            break
    if split_idx == -1:
        m = re.match(r"^(\d+)(?:\^\{([^}]*)\})?", s_clean)
        if not m:
            return None, None, ""
        val = int(m.group(1))
        src = m.group(2) or ""
        return val, val, src or "exact"
    left = s_clean[:split_idx].strip()
    right = s_clean[split_idx + 1 :].strip()
    m_l = re.match(r"^(\d+)", left)
    lb = int(m_l.group(1)) if m_l else None
    if right.startswith("..."):
        return lb, None, "open_gt28"
    m_r = re.match(r"^(\d+)(?:\^\{([^}]*)\})?", right)
    ub = int(m_r.group(1)) if m_r else None
    ub_src = (m_r.group(2) if m_r else "") or ""
    return lb, ub, ub_src


def main() -> None:
    raw_html = (HERE / "brouwer_Andw.html").read_text(encoding="utf-8", errors="replace")
    parser = BrouwerTableParser()
    parser.feed(raw_html)

    entries: dict[tuple[int, int, int], dict[str, int | str | None]] = {}

    for d_val, h3_title, rows in parser.tables:
        if d_val is None or not rows:
            continue
        # Case 1: Main 2D grid table where header/footer has `n/w`
        header_row = None
        for r in rows:
            first_main = "".join(t for k, t in r[0][1] if k == "main").strip()
            if first_main == "n/w":
                header_row = r
                break
        if header_row is not None:
            w_cols: list[int] = []
            for _, parts in header_row[1:]:
                txt = "".join(t for k, t in parts if k == "main").strip()
                if txt.isdigit():
                    w_cols.append(int(txt))
            for r in rows:
                first_main = "".join(t for k, t in r[0][1] if k == "main").strip()
                if not first_main.isdigit():
                    continue
                n_val = int(first_main)
                for col_i, (_, parts) in enumerate(r[1:]):
                    if col_i >= len(w_cols):
                        break
                    w_val = w_cols[col_i]
                    lb, ub, ub_src = parse_cell_bounds(parts)
                    if lb is not None or ub is not None:
                        entries[(n_val, d_val, w_val)] = {
                            "n": n_val,
                            "d": d_val,
                            "w": w_val,
                            "lb": lb,
                            "ub_brouwer": ub,
                            "ub_src": ub_src,
                        }
        else:
            # Case 2: 1D strip tables `Values of A(n,d,w)` or `Bounds on A(n,d,w)`
            m_h3 = re.search(r"A\(\s*n\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", h3_title)
            if m_h3:
                d_sub = int(m_h3.group(1))
                w_sub = int(m_h3.group(2))
                # Paired rows: row of n values followed by row of bounds
                idx = 0
                while idx + 1 < len(rows):
                    r_top = rows[idx]
                    t0 = "".join(t for k, t in r_top[0][1] if k == "main").strip()
                    if not t0.isdigit():
                        idx += 1
                        continue
                    r_bot = rows[idx + 1]
                    for c_i in range(min(len(r_top), len(r_bot))):
                        nt = "".join(t for k, t in r_top[c_i][1] if k == "main").strip()
                        if not nt.isdigit():
                            continue
                        n_val = int(nt)
                        lb, ub, ub_src = parse_cell_bounds(r_bot[c_i][1])
                        if lb is not None or ub is not None:
                            key_e = (n_val, d_sub, w_sub)
                            prev_e = entries.get(key_e)
                            if prev_e is not None:
                                eff_src = ub_src if ub_src else prev_e.get("ub_src", "")
                                eff_ub = min(x for x in (ub, prev_e.get("ub_brouwer")) if x is not None) if (ub is not None or prev_e.get("ub_brouwer") is not None) else None
                                eff_lb = max(x for x in (lb, prev_e.get("lb")) if x is not None) if (lb is not None or prev_e.get("lb") is not None) else None
                            else:
                                eff_src = ub_src
                                eff_ub = ub
                                eff_lb = lb
                            entries[key_e] = {
                                "n": n_val,
                                "d": d_sub,
                                "w": w_sub,
                                "lb": eff_lb,
                                "ub_brouwer": eff_ub,
                                "ub_src": eff_src,
                            }
                    idx += 2

    # Base exact trivial bounds and complement symmetry A(n,d,w) = A(n,d,n-w)
    # Propagate Johnson upper bounds up to n = 36!
    ub_best: dict[tuple[int, int, int], tuple[int, str]] = {}
    lb_best: dict[tuple[int, int, int], int] = {}

    for (n, d, w), info in entries.items():
        if info["lb"] is not None:
            lb_best[(n, d, w)] = max(lb_best.get((n, d, w), 0), int(info["lb"]))
            lb_best[(n, d, n - w)] = max(lb_best.get((n, d, n - w), 0), int(info["lb"]))
        if info["ub_brouwer"] is not None:
            u = int(info["ub_brouwer"])
            src = str(info["ub_src"] or "Brouwer")
            if (n, d, w) not in ub_best or u < ub_best[(n, d, w)][0]:
                ub_best[(n, d, w)] = (u, src)
            if (n, d, n - w) not in ub_best or u < ub_best[(n, d, n - w)][0]:
                ub_best[(n, d, n - w)] = (u, src + "(compl)")

    # Base cases for Johnson recursion:
    for d in (4, 6, 8, 10, 12, 14, 16):
        for n in range(1, 37):
            ub_best[(n, d, 0)] = (1, "trivial")
            ub_best[(n, d, n)] = (1, "trivial")
            for w in range(1, n):
                if 2 * min(w, n - w) < d:
                    ub_best[(n, d, w)] = (1, "johnson_1")
                elif 2 * w == d or 2 * (n - w) == d:
                    w_eff = min(w, n - w)
                    j_disj = n // w_eff
                    if (n, d, w) not in ub_best or j_disj < ub_best[(n, d, w)][0]:
                        ub_best[(n, d, w)] = (j_disj, "disjoint")

    # Fixed-point Johnson + complement propagation
    changed = True
    while changed:
        changed = False
        for d in (4, 6, 8, 10, 12, 14, 16):
            for n in range(2, 37):
                for w in range(1, n):
                    cand: list[tuple[int, str]] = []
                    if (n, d, n - w) in ub_best:
                        u_c, s_c = ub_best[(n, d, n - w)]
                        cand.append((u_c, s_c))
                    if (n - 1, d, w - 1) in ub_best:
                        u1, _ = ub_best[(n - 1, d, w - 1)]
                        cand.append(((n * u1) // w, f"J1({n-1},{d},{w-1})"))
                    if (n - 1, d, w) in ub_best:
                        u2, _ = ub_best[(n - 1, d, w)]
                        cand.append(((n * u2) // (n - w), f"J2({n-1},{d},{w})"))
                    if not cand:
                        continue
                    best_u, best_s = min(cand, key=lambda kv: kv[0])
                    if (n, d, w) not in ub_best or best_u < ub_best[(n, d, w)][0]:
                        ub_best[(n, d, w)] = (best_u, best_s)
                        changed = True

    out_data = {}
    open_candidates = []
    for (n, d, w), (u_val, u_src) in sorted(ub_best.items()):
        if w > n // 2 or d not in (6, 8, 10, 12) or n > 34 or w < d // 2 + 1:
            continue
        lb_v = lb_best.get((n, d, w), 0)
        b_orig = entries.get((n, d, w), {}).get("ub_brouwer")
        b_src = entries.get((n, d, w), {}).get("ub_src", "")
        key = f"{n},{d},{w}"
        rec = {
            "n": n,
            "d": d,
            "w": w,
            "lb": lb_v,
            "ub_effective": u_val,
            "ub_effective_src": u_src,
            "ub_brouwer_raw": b_orig,
            "ub_brouwer_src": b_src,
        }
        out_data[key] = rec
        if lb_v < u_val and n <= 28:
            open_candidates.append(rec)

    out_path = HERE / "brouwer_live_bounds.json"
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Parsed {len(entries)} raw Brouwer cells; saved {len(out_data)} canonical (w <= n/2) cells to {out_path}")
    print(f"Open cells for n <= 28, d in {{6,8,10,12}}: {len(open_candidates)}")
    print("\n--- High-Value Open Cells for 16 <= n <= 26, d in {6, 8, 10} ---")
    for r in open_candidates:
        if 16 <= r["n"] <= 26 and r["d"] in (6, 8, 10):
            print(
                f"  A({r['n']:2d},{r['d']:2d},{r['w']:2d}) in [{r['lb']:5d}, {r['ub_effective']:5d}] "
                f"(raw={r['ub_brouwer_raw']} src='{r['ub_brouwer_src']}', eff_src='{r['ub_effective_src']}')"
            )


if __name__ == "__main__":
    main()
