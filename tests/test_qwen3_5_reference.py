"""E3 (2026-11-29): Qwen3.5 Gated-DeltaNet hybrid through the engine.

Only the 6 full-attention layers hold K/V; the 18 GDN layers' conv + recurrent state must pass
through untouched, and identity through the engine must equal the uncompressed forward.
"""

from pathlib import Path

import pytest
import torch

from compressors.registry import get_compressor

MODEL = Path(__file__).resolve().parent.parent / "models" / "qwen3_5_0.8b"
pytestmark = pytest.mark.skipif(not (MODEL / "config.json").exists(), reason="Qwen3.5-0.8B checkpoint not present")


@pytest.fixture(scope="module")
def layer():
    from framework.model import ModelLayer

    return ModelLayer(model_path=MODEL, device=torch.device("cpu"), torch_dtype=torch.float32)


@pytest.fixture(scope="module")
def ids(layer):
    try:
        from data.loader import build_long_context_ids, load_wikitext2

        return build_long_context_ids(layer.tokenizer, load_wikitext2(), target_length=160, seed=0)[:, :160]
    except Exception as exc:
        pytest.skip(f"WikiText-2 unavailable: {exc}")


def test_only_full_attention_layers_are_patched_and_cached(layer):
    from framework.attention_patches import attention_layer_items
    from framework.kv_cache import iter_attention_kv
    from framework.model_capabilities import StateType, resolve_model_capabilities

    assert layer.config.model_type == "qwen3_5_text"
    assert resolve_model_capabilities(layer.config).state_type is StateType.HYBRID
    assert [i for i, _ in attention_layer_items(layer.model)] == [3, 7, 11, 15, 19, 23]
    out = layer.model(layer.tokenize("Hybrid state check."), use_cache=True)
    assert [i for i, _k, _v in iter_attention_kv(out.past_key_values)] == [3, 7, 11, 15, 19, 23]


def test_identity_engine_matches_uncompressed_forward(layer, ids):
    from eval.behavior.task_quality import evaluate_perplexity_baseline_result, evaluate_perplexity_result

    base = evaluate_perplexity_baseline_result(layer, ids, decode_tokens=8)
    ident = evaluate_perplexity_result(layer, ids, get_compressor("identity"), decode_tokens=8)
    assert max(abs(a - b) for a, b in zip(ident.token_nlls, base.token_nlls)) < 1e-3


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("turboquant", {"bitwidth": 4, "stage": "full"}),
        ("qjl", {}),
        ("snapkv", {"max_capacity_prompt": 40, "window_size": 16, "kernel_size": 5}),
        ("rocketkv", {"token_budget": 40, "hsa_budget": 20, "window_size": 16}),
    ],
)
def test_every_online_method_runs(layer, ids, name, kwargs):
    from eval.behavior.task_quality import evaluate_perplexity_result

    result = evaluate_perplexity_result(layer, ids, get_compressor(name, **kwargs), decode_tokens=8)
    assert all(x == x and x < 50 for x in result.token_nlls)


def test_recurrent_state_is_preserved_and_counted(layer, ids):
    from eval.fidelity import evaluate_fidelity

    f = evaluate_fidelity(layer, ids, get_compressor("turboquant", bitwidth=4, stage="full"))
    assert f.recurrent.applicable and f.recurrent.exact_preservation
    assert f.recurrent.layers_with_recurrent == 18
    assert f.memory.recurrent_state_bytes > f.memory.attention_kv_bytes  # GDN state dominates at 160 tokens
    assert f.memory.compression_ratio < f.memory.kv_compression_ratio
