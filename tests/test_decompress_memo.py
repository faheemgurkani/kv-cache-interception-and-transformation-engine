"""The engine's per-payload decompression cache must be bit-identical (2026-11-29).

Without it every decode step re-dequantized every stored token (TurboQuant on
Qwen3-0.6B at 2K: about 23 s per generated token). Stored payloads are never
recomputed, so caching each one's decompressed tensor changes nothing numerically.
"""

from pathlib import Path

import pytest
import torch

from compressors.registry import get_compressor
from eval.behavior.task_quality import evaluate_perplexity_result

MODELS = Path(__file__).resolve().parent.parent / "models"


def _layer(name: str):
    pytest.importorskip("transformers")
    path = MODELS / name
    if not (path / "config.json").exists():
        pytest.skip(f"{name} checkpoint not present")
    from framework.model import ModelLayer

    return ModelLayer(model_path=path, device=torch.device("cpu"), torch_dtype=torch.float32)


def _ids(layer, n: int) -> torch.Tensor:
    try:
        from data.loader import build_long_context_ids, load_wikitext2

        return build_long_context_ids(layer.tokenizer, load_wikitext2(), target_length=n, seed=0)[:, :n]
    except Exception as exc:  # dataset not cached / offline
        pytest.skip(f"WikiText-2 unavailable: {exc}")


def _nlls(layer, ids, memo: bool, monkeypatch, name: str = "turboquant") -> list[float]:
    comp = get_compressor(name, bitwidth=4, stage="full") if name == "turboquant" else get_compressor(name)
    monkeypatch.setattr(type(comp), "pure_decompress", memo, raising=False)
    if name == "qjl" and not memo:
        # Also disable the per-layer stacked-sketch reuse: score every step from scratch.
        real = comp.pipeline.estimate_attention_scores
        monkeypatch.setattr(
            comp.pipeline,
            "estimate_attention_scores",
            lambda *a, cache_key=None, **k: real(*a, cache_key=None, **k),
        )
    return evaluate_perplexity_result(layer, ids, comp, decode_tokens=12).token_nlls


# Gemma3 at 600 tokens crosses its 512-token sliding window, so evicted payloads are
# pruned from the cache while decoding.
@pytest.mark.parametrize("name,n", [("qwen3_0.6b", 160), ("gemma3_270m", 600)])
def test_turboquant_nlls_identical_with_and_without_decompress_cache(name, n, monkeypatch):
    layer = _layer(name)
    ids = _ids(layer, n)
    with_cache = _nlls(layer, ids, True, monkeypatch)
    without = _nlls(layer, ids, False, monkeypatch)
    assert with_cache == without


# QJL (2026-11-29): memoized key reconstruction plus per-layer reuse of stacked sketches.
@pytest.mark.parametrize("name,n", [("qwen3_0.6b", 160), ("gemma3_270m", 600)])
def test_qjl_nlls_identical_with_and_without_caches(name, n, monkeypatch):
    layer = _layer(name)
    ids = _ids(layer, n)
    with_cache = _nlls(layer, ids, True, monkeypatch, name="qjl")
    without = _nlls(layer, ids, False, monkeypatch, name="qjl")
    assert with_cache == without


def test_cache_is_opt_in_for_compressors_with_pure_decompression():
    for name, expected in (("turboquant", True), ("identity", True), ("palu", True), ("qjl", True), ("snapkv", False), ("rocketkv", False)):
        assert bool(getattr(get_compressor(name), "pure_decompress", False)) is expected, name
