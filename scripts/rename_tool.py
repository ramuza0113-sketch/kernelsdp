"""One-command display/repository branding switcher for `ExactSDP`.

Allows switching the public tool display name & GitHub URL across `README.md`,
`pyproject.toml`, `ExactSDP_MPC_Paper_2026/main.tex`, and `Cover_Letter_MPC.tex`
(e.g., to `QCertSDP`, `KernelSDP`, `DyadicSDP`, or keeping `ExactSDP`) while
keeping the verified Python import namespace or updating metadata cleanly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT.parent / "ExactSDP_MPC_Paper_2026"


def main() -> None:
    ap = argparse.ArgumentParser(description="Switch public branding name of ExactSDP")
    ap.add_argument("new_name", help="New public display name, e.g. QCertSDP, KernelSDP, DyadicSDP, ExactSDP")
    ap.add_argument("--old-name", default="ExactSDP", help="Previous public display name")
    args = ap.parse_args()

    old_slug = args.old_name.lower()
    new_slug = args.new_name.lower()

    targets = [
        ROOT / "README.md",
        PAPER_DIR / "main.tex",
        PAPER_DIR / "Cover_Letter_MPC.tex",
    ]
    for p in targets:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        # Update GitHub repo URL and public display name without breaking Python/Lean module imports:
        txt = txt.replace(f"ramuza0113-sketch/{old_slug}", f"ramuza0113-sketch/{new_slug}")
        txt = txt.replace(f"\\texttt{{{args.old_name}}}", f"\\texttt{{{args.new_name}}}")
        txt = txt.replace(f"\\textbf{{{args.old_name}:", f"\\textbf{{{args.new_name}:")
        txt = txt.replace(f"``{args.old_name}:", f"``{args.new_name}:")
        txt = txt.replace(f"# {args.old_name}", f"# {args.new_name}")
        p.write_text(txt, encoding="ascii" if p.suffix == ".tex" else "utf-8")
        print(f"Updated branding in {p}")


if __name__ == "__main__":
    main()
