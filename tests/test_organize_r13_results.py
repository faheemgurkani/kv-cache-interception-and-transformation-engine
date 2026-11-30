"""scripts/organize_r13_results.py: files clean jobs, is idempotent, never overwrites."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("organize_r13_results", ROOT / "scripts" / "organize_r13_results.py")
org = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(org)

JOB = {"compressor": "identity", "context_length": 2048, "label": "identity_baseline", "eval_seed": 2}


def _payload(**over):
    p = {
        "status": "ok",
        "label": "identity_baseline",
        "compressor": "identity",
        "context_length": 2048,
        "model_path": "/models/olmo2_1b",
        "model_name": "allenai/OLMo-2-0425-1B",
        "git_state": {"sha": "f" * 40, "dirty": False},
        "hardware": {"device_name": "NVIDIA A10"},
        "started_at": "2026-11-30T17:00:00+00:00",
        "finished_at": "2026-11-30T17:06:00+00:00",
        "job": dict(JOB),
    }
    p.update(over)
    return p


def _bundle(tmp: Path, name: str, payloads) -> Path:
    d = tmp / "bundles"
    d.mkdir(exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({"timestamp": "x", "job_count": len(payloads), "results": payloads}))
    return d


def test_files_clean_jobs_and_writes_manifest(tmp_path):
    bundles = _bundle(tmp_path, "c2_grid_w2b_olmo2_20261130T180000Z", [_payload(), _payload(git_state={"sha": "a", "dirty": True}, job={**JOB, "eval_seed": 3})])
    results = tmp_path / "results"
    filed, skipped, conflicts = org.file_bundles(bundles, results)
    assert (filed, len(skipped), conflicts) == (1, 1, [])
    stem = org._stem(_payload())
    assert (results / "c2_grid" / "olmo2_1b" / f"{stem}.json").exists()
    assert (results / "c2_grid" / "_merged_bundles" / "c2_grid_w2b_olmo2_20261130T180000Z.json").exists()
    n, manifest = org.write_manifest(results, "c2_grid")
    assert n == 1 and "c2_grid_w2b_olmo2" in manifest.read_text()
    assert "| 2 |" in org.write_coverage(results, "c2_grid").read_text()


def test_idempotent_and_never_overwrites(tmp_path):
    bundles = _bundle(tmp_path, "c2_grid_w2b_olmo2_20261130T180000Z", [_payload()])
    results = tmp_path / "results"
    org.file_bundles(bundles, results)
    assert org.file_bundles(bundles, results) == (0, [], [])
    _bundle(tmp_path, "c2_grid_w2c_olmo2_20261201T180000Z", [_payload(finished_at="2026-11-30T17:09:00+00:00")])
    filed, _, conflicts = org.file_bundles(bundles, results)
    assert filed == 0 and len(conflicts) == 1


def test_ignores_non_r13_bundles(tmp_path):
    bundles = _bundle(tmp_path, "c2_pilot_seecs_x_20261127T000000Z", [_payload()])
    assert org.file_bundles(bundles, tmp_path / "results") == (0, [], [])
