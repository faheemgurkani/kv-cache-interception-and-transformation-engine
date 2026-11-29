"""Reproducibility pins for Modal runs (lessons from the first C2 pilot, 2026-11-29).

- `gpu: a10g` was served as both A10 and A10G, shifting fp16 baselines by up to 0.007 nats,
  so pilot configs request one exact GPU and the worker refuses any other device.
- `ensure_model` downloaded HF `main`; weights and the WikiText snapshot are now pinned to
  the revisions the pilot ran on, and a volume holding other weights is rejected.
"""

import json
from pathlib import Path

import pytest
import yaml

from modal_app.settings import check_device_matches_reference, check_model_source, gpu_spec

ROOT = Path(__file__).resolve().parent.parent
PILOT = {
    "qwen3_0.6b": ("configs/model_qwen3_0.6b.yaml", "configs/modal_qwen3_0.6b.yaml"),
    "gemma3_270m": ("configs/model_gemma3_270m.yaml", "configs/modal_gemma3.yaml"),
    "falcon_h1_0.5b": ("configs/model_falcon_h1_0.5b.yaml", "configs/modal_falcon_h1_0.5b.yaml"),
}


def _yaml(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text())


@pytest.mark.parametrize("model", sorted(PILOT))
def test_pilot_configs_pin_one_gpu_and_a_weight_revision(model):
    model_cfg, modal_cfg = (_yaml(p) for p in PILOT[model])
    assert len(str(model_cfg.get("revision") or "")) == 40, "pin the HF commit sha"
    assert gpu_spec(modal_cfg) == "l40s"  # one type, no fallbacks
    hw = modal_cfg["hardware"]
    assert hw["require_reference_gpu"] is True
    assert hw["reference_gpu"] == "NVIDIA L40S"


def test_wikitext_snapshot_is_pinned():
    assert len(str(_yaml("configs/eval.yaml")["wikitext"].get("revision") or "")) == 40


def test_device_guard_rejects_other_gpus():
    cfg = {"hardware": {"reference_gpu": "NVIDIA L40S", "require_reference_gpu": True}}
    check_device_matches_reference("NVIDIA L40S", cfg)
    for other in ("NVIDIA A10", "NVIDIA A10G", "NVIDIA L4"):
        with pytest.raises(RuntimeError, match="reference GPU"):
            check_device_matches_reference(other, cfg)
    check_device_matches_reference("NVIDIA A10", {"hardware": {"reference_gpu": "NVIDIA L40S"}})


def test_model_source_guard(tmp_path):
    src = tmp_path / ".kv_model_source.json"
    with pytest.raises(RuntimeError, match="cannot confirm"):
        check_model_source(src, "Qwen/Qwen3-0.6B", "a" * 40)  # pre-pinning volume
    src.write_text(json.dumps({"model_name": "Qwen/Qwen3-0.6B", "revision": "a" * 40}))
    check_model_source(src, "Qwen/Qwen3-0.6B", "a" * 40)
    with pytest.raises(RuntimeError, match="config wants"):
        check_model_source(src, "Qwen/Qwen3-0.6B", "b" * 40)
    check_model_source(tmp_path / "missing.json", "x", None)  # unpinned configs stay allowed
