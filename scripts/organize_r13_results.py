#!/usr/bin/env python
"""File R13 sweep bundles into the local results tree and write a manifest + coverage table.

Source of truth: the merged bundles that ``modal run ... --sync --output <name>`` writes
(``<name>_<UTC stamp>.json``/``.csv``), not the flat Modal results volumes, where pilot and
grid jobs share file names. For every bundle whose name starts with a known R13 preset:

* the bundle (JSON + CSV) is copied to ``results/<preset>/_merged_bundles/``;
* each job payload is written to ``results/<preset>/<model>/<result_stem>.json``;
* launch logs (``--logs DIR``) are copied to ``results/<preset>/_logs/<wave>/``;
* ``MANIFEST.csv`` (one row per filed job, with provenance and a SHA-256 of the file) and
  ``COVERAGE.md`` (architecture run x config x seed) are regenerated from what is on disk.

Safety: only ``status == ok`` jobs from a clean tree (``git_state.dirty == False``) on the
required GPU are filed; a different file already at the target path is never overwritten
(reported as a conflict, exit code 1). Re-running is idempotent.

The bundles live in the launch worktree ``../kvbench-launch/results`` (a locked git worktree at
the grid commit; never delete it while R13 is open, see REPRODUCIBILITY.md §11).

Usage:
  python scripts/organize_r13_results.py --bundles ../kvbench-launch/results \
      [--logs <dir with sweep .log files> --wave w2b]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modal_app.job_spec import EvalJobSpec  # noqa: E402

PRESETS = ("c2_grid", "h2_memory", "h6_speed", "h4_fidelity")
REQUIRED_GPU = "NVIDIA A10"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n"


def _preset_of(name: str) -> str | None:
    return next((p for p in PRESETS if name.startswith(p + "_")), None)


def _model_dir(payload: dict) -> str:
    return Path(str(payload.get("model_path") or payload.get("model") or "unknown")).name


def _stem(payload: dict) -> str:
    return EvalJobSpec.from_dict(payload["job"]).result_stem


def _payload_equal(path: Path, payload: dict) -> bool:
    try:
        return json.loads(path.read_text()) == json.loads(_dump(payload))
    except (OSError, json.JSONDecodeError):
        return False


def file_bundles(bundle_dir: Path, results: Path) -> tuple[int, list[str], list[str]]:
    filed, skipped, conflicts = 0, [], []
    for bundle in sorted(bundle_dir.glob("*.json")):
        preset = _preset_of(bundle.name)
        if preset is None:
            continue
        dest_root = results / preset
        merged = dest_root / "_merged_bundles"
        merged.mkdir(parents=True, exist_ok=True)
        for src in (bundle, bundle.with_suffix(".csv")):
            if src.exists() and not (merged / src.name).exists():
                shutil.copy2(src, merged / src.name)
        for payload in json.loads(bundle.read_text()).get("results", []):
            git = payload.get("git_state") or {}
            device = (payload.get("hardware") or {}).get("device_name")
            stem = _stem(payload)
            if payload.get("status") != "ok" or git.get("dirty") is not False or device != REQUIRED_GPU:
                skipped.append(f"{bundle.name}:{stem} (status={payload.get('status')}, dirty={git.get('dirty')}, gpu={device})")
                continue
            target = dest_root / _model_dir(payload) / f"{stem}.json"
            if target.exists():
                if not _payload_equal(target, payload):
                    conflicts.append(f"{target.relative_to(results)} differs from {bundle.name}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_dump(payload))
            filed += 1
    return filed, skipped, conflicts


def copy_logs(log_dir: Path, wave: str, results: Path) -> int:
    n = 0
    for log in sorted(log_dir.glob("*.log")):
        preset = _preset_of(log.name) or "c2_grid"
        dest = results / preset / "_logs" / wave
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, dest / log.name)
        n += 1
    for extra in ("monitor.out",):
        if (log_dir / extra).exists():
            dest = results / "c2_grid" / "_logs" / wave
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log_dir / extra, dest / extra)
    return n


def _bundle_index(dest_root: Path) -> dict[tuple[str, str], str]:
    """(model dir, stem) -> bundle file name, from the archived bundles (latest wins)."""
    out: dict[tuple[str, str], str] = {}
    for bundle in sorted((dest_root / "_merged_bundles").glob("*.json")):
        for payload in json.loads(bundle.read_text()).get("results", []):
            out[(_model_dir(payload), _stem(payload))] = bundle.name
    return out


def write_manifest(results: Path, preset: str) -> tuple[int, Path]:
    dest_root = results / preset
    index = _bundle_index(dest_root)
    rows = []
    for path in sorted(dest_root.glob("*/*.json")):
        if path.parent.name.startswith("_"):
            continue
        p = json.loads(path.read_text())
        job = p.get("job") or {}
        started, finished = p.get("started_at"), p.get("finished_at")
        minutes = None
        if started and finished:
            minutes = round((datetime.fromisoformat(finished) - datetime.fromisoformat(started)).total_seconds() / 60, 2)
        rows.append(
            {
                "model_dir": path.parent.name,
                "model_name": p.get("model_name"),
                "model_revision": p.get("model_revision"),
                "mla_cache": job.get("mla_cache") or "",
                "label": p.get("label"),
                "compressor": p.get("compressor"),
                "context_length": p.get("context_length"),
                "seed": job.get("eval_seed"),
                "stem": path.stem,
                "git_sha": (p.get("git_state") or {}).get("sha"),
                "dirty": (p.get("git_state") or {}).get("dirty"),
                "device": (p.get("hardware") or {}).get("device_name"),
                "started_at": started,
                "job_minutes": minutes,
                "bundle": index.get((path.parent.name, path.stem), ""),
                "sha256": _sha256(path),
            }
        )
    out = dest_root / "MANIFEST.csv"
    if rows:
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return len(rows), out


def write_coverage(results: Path, preset: str) -> Path:
    manifest = results / preset / "MANIFEST.csv"
    out = results / preset / "COVERAGE.md"
    if not manifest.exists():
        return out
    cells: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    shas = set()
    for row in csv.DictReader(manifest.open()):
        arch = row["model_dir"] + ("_native" if row["mla_cache"] == "native" else "")
        key = f"{row['label']} @{row['context_length']}"
        if row["seed"] not in ("", "None"):
            cells[arch][key].add(int(row["seed"]))
        shas.add(row["git_sha"][:7])
    labels = sorted({k for v in cells.values() for k in v})
    lines = [
        f"# {preset} coverage (generated by `scripts/organize_r13_results.py`; do not edit)",
        "",
        f"Seeds filed per (architecture run, config). Commits: {', '.join(sorted(shas))}.",
        "",
        "| config | " + " | ".join(sorted(cells)) + " |",
        "|---|" + "---|" * len(cells),
    ]
    for label in labels:
        row = []
        for arch in sorted(cells):
            seeds = sorted(cells[arch].get(label, set()))
            row.append(",".join(map(str, seeds)) if seeds else "—")
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    lines += ["", "Totals: " + ", ".join(f"{a} {sum(len(s) for s in v.values())}" for a, v in sorted(cells.items()))]
    out.write_text("\n".join(lines) + "\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundles", type=Path, required=True, help="directory holding <output>_<stamp>.json bundles")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--logs", type=Path, help="directory of sweep launch logs to archive")
    ap.add_argument("--wave", help="wave name for the logs folder (e.g. w2b)")
    args = ap.parse_args()

    filed, skipped, conflicts = file_bundles(args.bundles, args.results)
    print(f"filed {filed} new job files")
    for s in skipped:
        print(f"SKIPPED (not clean/ok/A10): {s}")
    if args.logs:
        if not args.wave:
            ap.error("--wave is required with --logs")
        print(f"archived {copy_logs(args.logs, args.wave, args.results)} logs to _logs/{args.wave}")
    for preset in PRESETS:
        if (args.results / preset).exists():
            n, path = write_manifest(args.results, preset)
            write_coverage(args.results, preset)
            print(f"{preset}: {n} jobs in {path.relative_to(args.results.parent)}")
    for c in conflicts:
        print(f"CONFLICT: {c}")
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
