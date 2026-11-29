"""E4 (2026-11-29): native MLA latent interception on TinyDeepSeek."""

from pathlib import Path

import pytest
import torch

from compressors.registry import get_compressor

MODEL = Path(__file__).resolve().parent.parent / "models" / "tinydeepseek_0.5b"
pytestmark = pytest.mark.skipif(not (MODEL / "config.json").exists(), reason="TinyDeepSeek checkpoint not present")


@pytest.fixture(scope="module")
def layers():
    from framework.model import ModelLayer

    native = ModelLayer(model_path=MODEL, device=torch.device("cpu"), torch_dtype=torch.float32, mla_cache="native")
    return native


@pytest.fixture(scope="module")
def ids(layers):
    try:
        from data.loader import build_long_context_ids, load_wikitext2

        return build_long_context_ids(layers.tokenizer, load_wikitext2(), target_length=160, seed=0)[:, :160]
    except Exception as exc:
        pytest.skip(f"WikiText-2 unavailable: {exc}")


def test_native_cache_holds_latent_and_rope_key(layers):
    from framework.mla_native import expanded_elements_per_token, native_latent_elements_per_token

    cfg = layers.config
    assert native_latent_elements_per_token(cfg) == 288 and expanded_elements_per_token(cfg) == 384
    engine = layers.make_kv_engine(get_compressor("identity"))
    _logits, cache = engine.step(layers.tokenize("Native latent cache check."))
    first = cache.layers[0]
    assert first.keys[0].shape[-1] == cfg.kv_lora_rank and first.values[0].shape[-1] == cfg.qk_rope_head_dim
    assert first.keys[0].shape[1] == first.values[0].shape[1] == 1


def test_identity_native_matches_uncompressed_forward(layers, ids):
    from eval.behavior.task_quality import evaluate_perplexity_baseline_result, evaluate_perplexity_result

    base = evaluate_perplexity_baseline_result(layers, ids, decode_tokens=8)
    ident = evaluate_perplexity_result(layers, ids, get_compressor("identity"), decode_tokens=8)
    assert max(abs(a - b) for a, b in zip(ident.token_nlls, base.token_nlls)) < 1e-3


def test_gate_c_passes_only_with_native_interception(layers):
    from framework.compatibility_probe import run_compatibility_probe

    assert run_compatibility_probe(layers).gate_passed("state_semantics")


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("turboquant", {"bitwidth": 4, "stage": "full"}),
        ("snapkv", {"max_capacity_prompt": 40, "window_size": 16, "kernel_size": 5}),
        ("rocketkv", {"token_budget": 40, "hsa_budget": 20, "window_size": 16}),
    ],
)
def test_native_methods_run(layers, ids, name, kwargs):
    from eval.behavior.task_quality import evaluate_perplexity_result

    result = evaluate_perplexity_result(layers, ids, get_compressor(name, **kwargs), decode_tokens=8)
    assert all(x == x and x < 50 for x in result.token_nlls)


@pytest.mark.parametrize("name", ["qjl", "palu"])
def test_undefined_methods_are_refused(layers, name):
    with pytest.raises(NotImplementedError):
        layers.make_kv_engine(get_compressor(name, calibration="none") if name == "palu" else get_compressor(name))


def test_memory_reports_both_caches(layers, ids):
    from eval.fidelity import evaluate_fidelity

    mem = evaluate_fidelity(layers, ids, get_compressor("identity")).memory
    assert mem.cache_representation == "native"
    assert mem.mla_expanded_kv_bytes * 288 == mem.mla_native_kv_bytes * 384
    assert mem.kv_ratio_vs_native_latent == pytest.approx(1.0, rel=1e-3)
