#!/usr/bin/env python3
"""Document evaluation bundles (redesigned sweeps or historical Phase 5).

With no ``--bundle`` it regenerates the legacy Qwen3-1.7B page from the archived Phase-5 bundles
(results/archive/2026-07_legacy_phase5/). Those results are invalid per the Oct-2026 audit and are kept
for learning only; the generated page carries the same banner.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import setup_path  # noqa: F401
from reporting.documentation import export_bundle_documentation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LEGACY = PROJECT_ROOT / "results" / "archive" / "2026-07_legacy_phase5"
DOCS_OUT = PROJECT_ROOT / "docs" / "results" / "archive" / "qwen3_1.7b" / "RESULTS_COMPLETE.md"
INVALID_BANNER = '> ⚠️ **Historical — invalidated by the Oct-2026 audit (banner added 2026-11-24). Do not cite.** Invalid here: TurboQuant `full`-stage value metrics and PPL (B8), all QJL results incl. the August ProdQJL re-sweep (B3, B8), RocketKV `generate()`-based metrics (B6), SYSTEM baselines (S1), and any reasoning / instruction-following numbers (B7). Probably still valid: TurboQuant key metrics, the `wht_quant` ablation, byte accounting. The legacy PPL protocol (token-stepped, whole window) is not comparable with the post-audit protocol. These legacy runs are not re-measured; the clean grid replaces them (R3 → R13 in [Part 0](../../../RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24)). See [audit](../../../audits/GEMMA3_POST_OVERHAUL_AUDIT.md) §L1.'

BUNDLES = [
    ("Identity baseline", LEGACY / "phase5_modal_baseline"),
    ("TurboQuant", LEGACY / "phase5_modal_sweep_128_256_512"),
    ("QJL", LEGACY / "phase5_modal_qjl"),
    ("RocketKV", LEGACY / "phase5_modal_rocketkv"),
]


def _latest_csv(bundle_dir: Path) -> Path | None:
    candidates = sorted(bundle_dir.glob("phase5_modal_*.csv"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _fmt_num(value: str | float | None, precision: int = 4) -> str:
    if value is None or value == "":
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(num) >= 1_000_000:
        return f"{num:,.0f}"
    if abs(num) >= 1000:
        return f"{num:,.2f}"
    return f"{num:.{precision}f}"


def _job_jsons(bundle_dir: Path) -> list[Path]:
    jobs_dir = bundle_dir / "jobs"
    if not jobs_dir.is_dir():
        return []
    return sorted(j for j in jobs_dir.glob("*.json") if not j.name.endswith(".error.json"))


def _manifest(bundle_dir: Path) -> dict:
    manifest_path = bundle_dir / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text())
    return {}


def _log_inventory() -> list[str]:
    logs: list[str] = []
    for path in sorted(LEGACY.rglob("*.log")):
        rel = path.relative_to(PROJECT_ROOT)
        size_kb = path.stat().st_size / 1024
        logs.append(f"- `{rel}` ({size_kb:.1f} KB)")
    return logs


def _error_jobs() -> list[str]:
    lines: list[str] = []
    volume = LEGACY / "modal_volume"
    if not volume.is_dir():
        return lines
    for path in sorted(volume.rglob("*.error.json")):
        data = json.loads(path.read_text())
        rel = path.relative_to(PROJECT_ROOT)
        err = data.get("error", "unknown")[:120]
        lines.append(f"- `{rel}` — {err}")
    return lines


def _per_layer_section(job_path: Path) -> list[str]:
    data = json.loads(job_path.read_text())
    # Historical bundles use "section_a_fidelity"; runs since the FIDELITY/BEHAVIOR/SYSTEM
    # redesign use "fidelity". Support both so old result archives still regenerate docs.
    fidelity = data.get("fidelity") or data.get("section_a_fidelity") or {}
    att = fidelity.get("attention") or {}
    per_layer = att.get("per_layer") or []
    if not per_layer:
        return []

    lines = [
        "",
        f"#### Per-layer attention fidelity — `{job_path.name}`",
        "",
        "| layer | MSE | RMSE | cosine | max error |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in per_layer:
        lines.append(
            f"| {row['layer']} | {_fmt_num(row['mse'])} | {_fmt_num(row['rmse'])} | "
            f"{_fmt_num(row['cosine_similarity'], 6)} | {_fmt_num(row['max_error'])} |"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Sweep result directory to document")
    parser.add_argument("--output", type=Path, help="Markdown output path")
    parser.add_argument("--title", default="Complete evaluation results")
    parser.add_argument("--model-name", default="unknown")
    args = parser.parse_args()
    if args.bundle:
        dest = args.output or (args.bundle / "RESULTS_COMPLETE.md")
        path = export_bundle_documentation(
            args.bundle,
            dest,
            title=args.title,
            model_name=args.model_name,
        )
        print(f"Wrote {path} ({path.stat().st_size // 1024} KB)")
        return

    lines: list[str] = [
        "# Complete Evaluation Results",
        "",
        INVALID_BANNER,
        "",
        "Auto-generated from Phase 5 Modal bundles. Regenerate:",
        "",
        "```bash",
        "python scripts/export_results_documentation.py",
        "```",
        "",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "Model: **Qwen3-1.7B** · Dataset: **WikiText-2 test** · GPU: **Modal A10G** · Contexts: **128 / 256 / 512**.",
        "",
        "Summary tables: [PHASE5_EVAL_RESULTS.md](PHASE5_EVAL_RESULTS.md) · Reproduce: [REPRODUCIBILITY.md](../../../reproducibility/REPRODUCIBILITY.md) §7.",
        "",
    ]

    for title, bundle_dir in BUNDLES:
        lines.extend(["---", "", f"## {title}", ""])
        manifest = _manifest(bundle_dir)
        if manifest:
            lines.append("**Manifest**")
            lines.append("")
            lines.append(f"- sweep_id: `{manifest.get('sweep_id', '—')}`")
            if manifest.get("modal_app_id"):
                lines.append(f"- modal_app_id: `{manifest['modal_app_id']}`")
            if manifest.get("modal_app_url"):
                lines.append(f"- modal_app_url: {manifest['modal_app_url']}")
            lines.append(f"- jobs_ok: {manifest.get('jobs_ok', '—')} / {manifest.get('jobs_total', '—')}")
            lines.append(f"- completed_at_utc: {manifest.get('completed_at_utc', '—')}")
            files = manifest.get("files") or {}
            if files.get("merged_csv"):
                lines.append(f"- merged_csv: `{bundle_dir.relative_to(PROJECT_ROOT)}/{files['merged_csv']}`")
            lines.append("")

        csv_path = _latest_csv(bundle_dir)
        if csv_path:
            rows = _read_csv_rows(csv_path)
            if rows:
                headers = list(rows[0].keys())
                lines.append(f"### Full job table — `{csv_path.name}`")
                lines.append("")
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("|" + "|".join(["---"] * len(headers)) + "|")
                for row in rows:
                    cells = [_fmt_num(row.get(h, "")) if h not in {"label", "compressor", "stage", "finished_at"} else row.get(h, "") for h in headers]
                    lines.append("| " + " | ".join(cells) + " |")
                lines.append("")

        job_paths = _job_jsons(bundle_dir)
        if job_paths:
            lines.append("### Per-job JSON stems")
            lines.append("")
            for jp in job_paths:
                lines.append(f"- `{bundle_dir.relative_to(PROJECT_ROOT)}/jobs/{jp.name}`")
            lines.append("")
            lines.append("### Per-layer attention fidelity (Section A)")
            lines.append("")
            for jp in job_paths:
                lines.extend(_per_layer_section(jp))

    lines.extend(["---", "", "## Log inventory", ""])
    log_lines = _log_inventory()
    lines.extend(log_lines if log_lines else ["_(no `.log` files found under `results/`)_"])
    lines.append("")

    lines.extend(["## Failed / out-of-scope jobs (`.error.json` on Modal volume)", ""])
    err_lines = _error_jobs()
    lines.extend(err_lines if err_lines else ["_(none)_"])
    lines.append("")

    smoke_csvs = sorted(LEGACY.glob("phase5_modal_*smoke*.csv"))
    if smoke_csvs:
        lines.extend(["---", "", "## Smoke / debug runs (not Phase 5 official grid)", ""])
        for csv_path in smoke_csvs:
            rows = _read_csv_rows(csv_path)
            if not rows:
                continue
            headers = list(rows[0].keys())
            lines.append(f"### `{csv_path.name}`")
            lines.append("")
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("|" + "|".join(["---"] * len(headers)) + "|")
            for row in rows:
                cells = [
                    _fmt_num(row.get(h, "")) if h not in {"label", "compressor", "stage", "finished_at"} else row.get(h, "")
                    for h in headers
                ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    DOCS_OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {DOCS_OUT} ({DOCS_OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
