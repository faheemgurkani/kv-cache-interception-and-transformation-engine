"""H6 decode-speed analysis from the h6_speed preset (amendment (c)).

Usage:
  .venv/bin/python scripts/analyze_speedup.py results/h6_speed/<model>/ ... --output results/h6_speed/analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cross_dim.grid_io import load_payloads  # noqa: E402
from eval.system.speedup import H6_FROZEN, h6_verdict, speedup_table  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/h6_speedup"))
    args = parser.parse_args()
    table = speedup_table(load_payloads(args.inputs))
    verdict = h6_verdict(table)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps({"frozen_h6_rule": H6_FROZEN, "speedup": table, "h6": verdict}, indent=2, default=str)
    )
    s, l = H6_FROZEN["short_context"], H6_FROZEN["long_context"]
    lines = ["# H6: speedup over identity", "", f"| Architecture | Config | ×{s} | ×{l} | ratio |", "|---|---|---|---|---|"]
    for arch, labels in sorted(table.items()):
        for label, by_ctx in sorted(labels.items()):
            a, b = by_ctx.get(s), by_ctx.get(l)
            fmt = lambda v: f"{v:.3f}" if v else "—"  # noqa: E731
            lines.append(f"| {arch} | {label} | {fmt(a)} | {fmt(b)} | {fmt(b / a) if a and b else '—'} |")
    lines += ["", f"H6 rule (2048 vs 512): **{verdict['verdict']}**"]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
