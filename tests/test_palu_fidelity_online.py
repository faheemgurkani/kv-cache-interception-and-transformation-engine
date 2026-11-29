"""Palu FIDELITY uses the online factorized projections (2026-11-29), not a cache SVD."""

from pathlib import Path

import pytest
import torch

MODEL = Path(__file__).resolve().parent.parent / "models" / "qwen3_0.6b"
pytestmark = pytest.mark.skipif(not (MODEL / "config.json").exists(), reason="Qwen3-0.6B checkpoint not present")


def test_fidelity_reconstruction_equals_what_the_engine_stores():
    from compressors.registry import get_compressor
    from framework.kv_cache import iter_attention_kv
    from framework.model import ModelLayer
    from framework.palu_online import palu_fidelity_reconstruction, prepare_palu

    layer = ModelLayer(model_path=MODEL, device=torch.device("cpu"), torch_dtype=torch.float32)
    comp = get_compressor("palu", compression_rate=0.25, group_size=1, calibration_samples=4, calibration_seq_len=128)
    try:
        prepare_palu(layer, comp)
    except Exception as exc:
        pytest.skip(f"WikiText-2 unavailable: {exc}")
    ids = layer.tokenize("Low-rank keys and values are reconstructed from the latent on the fly.")
    ref = layer.model(ids, use_cache=True, output_hidden_states=True)
    recon = palu_fidelity_reconstruction(layer, comp, ref, ref.past_key_values)
    assert not getattr(layer.model, "_palu_online_enabled", False)  # projections restored

    engine = layer.make_kv_engine(comp)
    _logits, cache = engine.step(ids)
    stored = cache.layers[0]
    k0 = torch.cat([comp.decompress_kv(p, mode="key") for p in stored.keys], dim=2)
    # Layer 0 sees identical inputs in both passes, so FIDELITY's K_hat is exactly the engine's.
    torch.testing.assert_close(recon[0][0], k0, rtol=1e-4, atol=1e-4)
    ref_k0 = next(iter_attention_kv(ref.past_key_values))[1]
    assert (recon[0][0] - ref_k0).abs().max() > 1e-3  # and it is lossy: not the cached K


def test_memory_counts_the_online_latent_width_at_short_context():
    """Short contexts used to cap the post-hoc SVD rank at seq_len (OLMo2 ctx 128: 16x at 4x nominal)."""
    from compressors.registry import get_compressor
    from eval.fidelity.memory import evaluate_memory_from_cache
    from framework.model import ModelLayer

    layer = ModelLayer(model_path=MODEL, device=torch.device("cpu"), torch_dtype=torch.float32)
    comp = get_compressor("palu", compression_rate=0.25, group_size=1, calibration="none")
    comp.bind_model(layer.model)
    ids = layer.tokenize("A short context, far below the latent width of Qwen3-0.6B (8 x 32 = 256).")
    out = layer.model(ids, use_cache=True)
    mem = evaluate_memory_from_cache(layer, ids, comp, out.past_key_values)
    assert mem.compression_ratio == pytest.approx(4.0, rel=1e-3)
