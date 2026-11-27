"""Audit B10–B13 (found by the C2 pilot, 2026-11-27): eviction paths at 2K context.

B10  SnapKV / RocketKV wrote a whole-prompt selection into Gemma3 sliding-window layers.
B11  RocketKV relabelled stored keys with the previous step's global indices.
B12  RocketKV stage 1 scored tokens by key-key similarity and dropped attention sinks.
B13  The patched attention path omitted Falcon-H1's ``key_multiplier``.
"""

from pathlib import Path

import pytest
import torch

from compressors.registry import get_compressor
from eval.behavior.task_quality import evaluate_perplexity_baseline_result, evaluate_perplexity_result
from quantizers.rocketkv import TokenSelector

MODELS = Path(__file__).resolve().parent.parent / "models"

def _layer(name: str):
    pytest.importorskip("transformers")
    path = MODELS / name
    if not (path / "config.json").exists():
        pytest.skip(f"{name} checkpoint not present")
    from framework.model import ModelLayer

    return ModelLayer(model_path=path, device=torch.device("cpu"), torch_dtype=torch.float32)


def _ids(layer, n: int) -> torch.Tensor:
    """Natural text (WikiText-2): repeated text lets the model copy, so any eviction
    looks catastrophic against a near-1.0 baseline perplexity."""
    try:
        from data.loader import build_long_context_ids, load_wikitext2

        ids = build_long_context_ids(layer.tokenizer, load_wikitext2(), target_length=n, seed=0)[:, :n]
    except Exception as exc:  # dataset not cached / offline
        pytest.skip(f"WikiText-2 unavailable: {exc}")
    assert ids.shape[1] == n
    return ids


def test_stage1_query_scoring_keeps_attended_token():
    """B12: a prefix token the window queries attend to must survive stage 1 even when it
    is anti-aligned with the mean window key (what the old key-key score ranked by)."""
    torch.manual_seed(0)
    heads, dim, prefix, window = 2, 8, 40, 8
    e1, e2 = torch.zeros(dim), torch.zeros(dim)
    e1[0], e2[1] = 1.0, 1.0
    key = 0.01 * torch.randn(1, heads, prefix + window, dim)
    key[:, :, prefix:, :] = e1  # window keys
    key[:, :, 0, :] = 5 * e2 - 5 * e1  # "sink": attended, but opposite the mean window key
    key[:, :, 1:prefix, :] += 0.5 * e1  # distractors: aligned with the window key
    query = torch.zeros(1, heads, prefix + window, dim)
    query[:, :, prefix:, :] = 4 * e2
    value = torch.randn_like(key)
    selector = TokenSelector(window_size=window, kernel_size=1)
    budget = window + 4
    local_q, *_ = selector.select_with_budget(key, value, budget, query=query)
    local_k, *_ = selector.select_with_budget(key, value, budget)
    assert 0 in local_q.tolist()
    assert 0 not in local_k.tolist()  # documents the old failure mode of the fallback


def test_window_truncated_layer_only_flags_filled_sliding_windows():
    """B10: eviction is unsafe only where the sliding cache stores less than attention saw."""
    from framework.attention_patches import window_truncated_layer

    class _Layer:
        def __init__(self, sliding: bool, stored: int):
            self.is_sliding = sliding
            self.keys = torch.zeros(1, 1, stored, 4)

    class _Cache:
        def __init__(self, layers):
            self.layers = layers

    cache = _Cache([_Layer(True, 511), _Layer(True, 48), _Layer(False, 512)])
    assert window_truncated_layer(None, cache, 0, kv_len=1984)
    assert not window_truncated_layer(None, cache, 1, kv_len=48)
    assert not window_truncated_layer(None, cache, 2, kv_len=1984)


@pytest.mark.parametrize("name", ["snapkv", "rocketkv"])
def test_gemma3_eviction_past_sliding_window_stays_close_to_full_context(name):
    """B10 + B12: with the prompt past Gemma3's 512-token window, keeping 512 tokens must not
    collapse perplexity (it was 25x the baseline at 2K before the fix)."""
    layer = _layer("gemma3_270m")
    ids = _ids(layer, 1100)
    kwargs = {
        "snapkv": dict(max_capacity_prompt=512, window_size=32, kernel_size=5),
        "rocketkv": dict(token_budget=512, hsa_budget=512, window_size=32),
    }[name]
    base = evaluate_perplexity_baseline_result(layer, ids, decode_tokens=32).perplexity
    ppl = evaluate_perplexity_result(layer, ids, get_compressor(name, **kwargs), decode_tokens=32).perplexity
    assert ppl < base * 1.25, (base, ppl)


def test_qwen3_rocketkv_keeps_indices_aligned_and_quality():
    """B11 + B12 on a full-attention GQA model: stored layer-0 keys must sit at the global
    positions their payload records after several decode steps, and perplexity must stay
    near the uncompressed baseline."""
    layer = _layer("qwen3_0.6b")
    ids = _ids(layer, 160)
    prefill = 128
    with torch.no_grad():
        full = layer.model(ids, use_cache=True).past_key_values
    from framework.kv_cache import iter_layer_kv

    full_k0 = next(iter(iter_layer_kv(full)))[0]
    comp = get_compressor("rocketkv", token_budget=48, hsa_budget=48, window_size=8)
    engine = layer.make_kv_engine(comp)
    _, cache = engine.step(
        ids[:, :prefill],
        attention_mask=torch.ones(1, prefill, dtype=torch.long),
        compressed_cache=None,
        position_ids=torch.arange(prefill).unsqueeze(0),
    )
    for pos in range(prefill, prefill + 4):
        _, cache = engine.step(
            ids[:, pos : pos + 1],
            attention_mask=torch.ones(1, cache.seq_length + 1, dtype=torch.long),
            compressed_cache=cache,
            position_ids=torch.tensor([[pos]]),
        )
        payload = cache.layers[0].keys
        idx = payload.selected_indices
        assert int(idx.max()) == pos
        err = (payload.keys.float() - full_k0[:, :, idx, :].float()).abs().max().item()
        assert err < 1e-2, err

    base = evaluate_perplexity_baseline_result(layer, ids, decode_tokens=32).perplexity
    ppl = evaluate_perplexity_result(
        layer, ids, get_compressor("rocketkv", token_budget=96, hsa_budget=96, window_size=16), decode_tokens=32
    ).perplexity
    assert ppl < base * 1.25, (base, ppl)


@pytest.mark.parametrize("name", ["snapkv", "rocketkv"])
def test_falcon_h1_patched_attention_matches_vanilla_when_nothing_is_evicted(name):
    """B13: with a budget larger than the sequence, the patched attention path must
    reproduce the vanilla model (it was +0.15 nats off without ``key_multiplier``)."""
    layer = _layer("falcon_h1_0.5b")
    ids = _ids(layer, 96)
    kwargs = {
        "snapkv": dict(max_capacity_prompt=10_000, window_size=8, kernel_size=5),
        "rocketkv": dict(token_budget=10_000, hsa_budget=10_000, window_size=8),
    }[name]
    base = evaluate_perplexity_baseline_result(layer, ids, decode_tokens=16)
    got = evaluate_perplexity_result(layer, ids, get_compressor(name, **kwargs), decode_tokens=16)
    diffs = [abs(a - b) for a, b in zip(got.token_nlls, base.token_nlls)]
    assert max(diffs) < 1e-3, max(diffs)
