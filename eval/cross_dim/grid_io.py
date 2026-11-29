"""Shared loading and keys for grid analyses (C1 savings, C2 rank transfer, H5 break-even)."""

from __future__ import annotations

import json
from pathlib import Path

# Architecture class per checkpoint (docs/architecture/MODEL_ARCHITECTURE_MATRIX.md).
ARCH_BY_MODEL = {
    "allenai/OLMo-2-0425-1B": "mha_olmo2",
    "Qwen/Qwen3-0.6B": "gqa_qwen3",
    "google/gemma-3-270m": "mqa_swa_gemma3",
    "tiiuae/Falcon-H1-0.5B-Base": "hybrid_mamba2_falcon_h1",
    "Qwen/Qwen3.5-0.8B-Base": "hybrid_gdn_qwen3_5",
    "FreedomIntelligence/TinyDeepSeek-0.5B-base": "mla_tinydeepseek",
}
BASELINE_LABEL = "identity_baseline"


def arch_key(payload: dict) -> str:
    """Architecture id of a job; MLA jobs carry the cache they compressed (expanded / native)."""
    name = payload.get("model_name") or "unknown"
    arch = ARCH_BY_MODEL.get(name, name)
    if arch.startswith("mla_"):
        mode = (payload.get("job") or {}).get("mla_cache") or "expanded"
        arch = f"{arch}_{mode}"
    return arch


def job_seed(payload: dict) -> int:
    return int((payload.get("job") or {}).get("eval_seed") or 0)


def job_context(payload: dict) -> int:
    return int((payload.get("job") or {}).get("context_length") or payload.get("context_length") or 0)


def load_payloads(paths: list[Path]) -> list[dict]:
    """Per-job JSONs (files or directories) or merged ``{"results": [...]}`` reports; ok jobs only."""
    from modal_app.merge import load_payloads_from_directory

    payloads: list[dict] = []
    for path in paths:
        if path.is_dir():
            payloads.extend(load_payloads_from_directory(path))
        else:
            data = json.loads(path.read_text())
            payloads.extend(data["results"] if isinstance(data, dict) and "results" in data else [data])
    return [p for p in payloads if p.get("status", "ok") == "ok"]
