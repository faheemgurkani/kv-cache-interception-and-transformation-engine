"""C1 claimed-vs-realized savings table and the frozen H2 check (R9).

Usage:
  .venv/bin/python scripts/export_realized_savings.py results/c2_grid/<model>/ ... --output results/c2_grid/savings
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cost.realized_savings import H2_FROZEN, build_savings_rows, h2_verdicts  # noqa: E402
from eval.cross_dim.grid_io import load_payloads  # noqa: E402


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/c1_realized_savings"))
    args = parser.parse_args()

    rows = build_savings_rows(load_payloads(args.inputs))
    verdicts = h2_verdicts(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"frozen_h2_rule": H2_FROZEN, "rows": [r.to_dict() for r in rows], "h2": verdicts}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].to_dict()) if rows else ["architecture"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r.to_dict())

    lines = [
        "# C1: claimed vs realized savings",
        "",
        "| Architecture | Config | Ctx | Seeds | Nominal | KV-only | Total state | Total / nominal | vs native MLA | H2 R̂ (dev.) | ΔNLL | RULER |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        pred = f"{_fmt(r.h2_predicted_ratio)} ({_fmt(r.h2_prediction_deviation * 100 if r.h2_prediction_deviation is not None else None, 1)}%)" if r.h2_predicted_ratio else "—"
        lines.append(
            f"| {r.architecture} | {r.label} | {r.context_length} | {r.n_seeds} | {_fmt(r.nominal_ratio)} | {_fmt(r.kv_ratio)} | "
            f"{_fmt(r.total_state_ratio)} | {_fmt(r.realized_over_nominal)} | {_fmt(r.kv_ratio_vs_native_latent)} | {pred} | "
            f"{_fmt(r.delta_nll, 3)} | {_fmt(r.ruler_mean)} |"
        )
    lines += ["", "## H2 (frozen rule, hybrids, 4x nominal)", ""]
    for arch, v in verdicts.items():
        lines.append(f"- **{arch}**: {v['verdict']}")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
