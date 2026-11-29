"""Audit B14 (2026-11-29): Palu's online path is Palu, not a per-step SVD of the cache.

Before the fix, KVCacheEngine re-ran a truncated SVD over every layer's whole cache on
each decode step (tokens recompressed every step, bind_model's weight factors unused,
0.04 tokens/s on Qwen3-0.6B at 2K). Now k_proj / v_proj run Palu's G-LRD factors and
each token's K/V is stored once.
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from compressors.registry import get_compressor
from eval.behavior.task_quality import (
    evaluate_perplexity_baseline_result,
    evaluate_perplexity_result,
    ppl_prefill_length,
)
from framework.palu_online import LOWRANK_MARKER, enable_palu_online, prepare_palu, remove_lowrank_projections

MODELS = Path(__file__).resolve().parent.parent / "models"
DECODE = 16
CALIB = dict(calibration_samples=32, calibration_seq_len=512)  # small CPU calibration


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

        ids = build_long_context_ids(layer.tokenizer, load_wikitext2(), target_length=n, seed=0)[:, :n]
    except Exception as exc:  # dataset not cached / offline
        pytest.skip(f"WikiText-2 unavailable: {exc}")
    return ids


@torch.no_grad()
def _full_forward_nlls(model, ids: torch.Tensor) -> list[float]:
    seq_len = ids.size(1)
    prefill = ppl_prefill_length(seq_len, DECODE)
    logits = model(ids).logits[0, prefill - 1 : seq_len - 1].float()
    return F.cross_entropy(logits, ids[0, prefill:seq_len], reduction="none").tolist()


@pytest.mark.parametrize("name", ["qwen3_0.6b", "gemma3_270m", "falcon_h1_0.5b"])
def test_palu_engine_equals_lowrank_model_and_leaves_baseline_vanilla(name):
    layer = _layer(name)
    ids = _ids(layer, 128)
    vanilla = evaluate_perplexity_baseline_result(layer, ids, decode_tokens=DECODE).token_nlls

    comp = get_compressor("palu", compression_rate=0.25, group_size=1, **CALIB)
    prepare_palu(layer, comp)
    enable_palu_online(layer.model, comp)
    lowrank_reference = _full_forward_nlls(layer.model, ids)
    remove_lowrank_projections(layer.model)

    got = evaluate_perplexity_result(layer, ids, comp, decode_tokens=DECODE).token_nlls
    # The engine (prefill + incremental decode through the cache) reproduces one full
    # forward of the low-rank model, the same bar identity meets against the baseline.
    assert max(abs(a - b) for a, b in zip(got, lowrank_reference)) < 1e-3
    # Palu is lossy: it must not collapse to the vanilla model.
    assert max(abs(a - b) for a, b in zip(got, vanilla)) > 1e-3
    # The uncompressed baseline after a Palu engine is exactly the vanilla model again.
    after = evaluate_perplexity_baseline_result(layer, ids, decode_tokens=DECODE).token_nlls
    assert after == vanilla
    attn0 = next(iter(layer.model.model.layers)).self_attn
    assert not getattr(attn0.k_proj, LOWRANK_MARKER, False)


def test_palu_engine_stores_each_token_once_at_latent_width():
    layer = _layer("qwen3_0.6b")
    ids = _ids(layer, 64)
    comp = get_compressor("palu", compression_rate=0.25, group_size=1, **CALIB)
    engine = layer.make_kv_engine(comp)
    prefill = 48
    _, cache = engine.step(
        ids[:, :prefill],
        attention_mask=torch.ones(1, prefill, dtype=torch.long),
        compressed_cache=None,
        position_ids=torch.arange(prefill).unsqueeze(0),
    )
    first = list(cache.layers[0].keys)
    for pos in range(prefill, prefill + 4):
        _, cache = engine.step(
            ids[:, pos : pos + 1],
            attention_mask=torch.ones(1, cache.seq_length + 1, dtype=torch.long),
            compressed_cache=cache,
            position_ids=torch.tensor([[pos]]),
        )
    stored = list(cache.layers[0].keys)
    assert len(stored) == prefill + 4
    assert all(a is b for a, b in zip(first, stored[:prefill]))  # never recompressed

    cfg = layer.model.config
    kv_heads, head_dim = cfg.num_key_value_heads, cfg.head_dim
    latent = int(kv_heads * head_dim * 0.25)  # 8 x 128 x 0.25 = 256 of 1024 dims
    tokens = prefill + 4
    expected = 2 * tokens * latent * stored[0].tensor.element_size()
    assert cache.layers[0].nbytes == expected


def test_calibrated_palu_is_far_less_lossy_than_data_free():
    """B14: whitening rescues Palu (Qwen3-0.6B, rate 0.25: about 13.3 nats data-free vs 2.5)."""
    layer = _layer("qwen3_0.6b")
    ids = _ids(layer, 128)
    vanilla = evaluate_perplexity_baseline_result(layer, ids, decode_tokens=DECODE).nll_sum
    dnll = {}
    for mode in ("wikitext2", "none"):
        comp = get_compressor("palu", compression_rate=0.25, group_size=1, calibration=mode, **CALIB)
        r = evaluate_perplexity_result(layer, ids, comp, decode_tokens=DECODE)
        dnll[mode] = (r.nll_sum - vanilla) / r.n_tokens
    assert dnll["wikitext2"] < 0.5 * dnll["none"], dnll
