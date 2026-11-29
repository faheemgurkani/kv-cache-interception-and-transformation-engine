"""H5 calibration break-even against TurboQuant at matched nominal budget (R10).

Needs jobs run with ``run_kernel_cost`` (the c2_grid preset does).

Usage:
  .venv/bin/python scripts/analyze_break_even.py results/c2_grid/<model>/ ... --output results/c2_grid/break_even
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cost.break_even import H5_FROZEN, build_break_even_rows, h5_verdict  # noqa: E402
from eval.cross_dim.grid_io import load_payloads  # noqa: E402


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/h5_break_even"))
    args = parser.parse_args()

    rows = build_break_even_rows(load_payloads(args.inputs))
    verdict = h5_verdict(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps({"frozen_h5_rule": H5_FROZEN, "rows": [r.to_dict() for r in rows], "h5": verdict}, indent=2)
    )
    lines = [
        "# H5: calibration break-even vs TurboQuant",
        "",
        "| Architecture | Ctx | Budget | Method | ΔNLL (method / TQ) | Offline ms (method / TQ) | ms/token (method / TQ) | N* tokens | Note |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.architecture} | {r.context_length} | {r.nominal_budget}x | {r.method_label} | "
            f"{_fmt(r.delta_nll_method, 3)} / {_fmt(r.delta_nll_anchor, 3)} | {_fmt(r.offline_ms_method, 0)} / {_fmt(r.offline_ms_anchor, 0)} | "
            f"{_fmt(r.per_token_ms_method)} / {_fmt(r.per_token_ms_anchor)} | {_fmt(r.break_even_tokens, 0)} | {r.reason} |"
        )
    lines += ["", f"Frozen H5 rule: **{verdict['verdict']}**"]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
