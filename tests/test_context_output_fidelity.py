"""Context attention-output fidelity (H4 proxy, amendment (d) of the reframe doc §5.1)."""

import math

import torch

from compressors.registry import get_compressor
from eval.fidelity.attention import context_output_fidelity

B, HQ, HKV, T, D, TQ = 1, 4, 2, 64, 16, 16


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, HQ, TQ, D, generator=g)
    k = torch.randn(B, HKV, T, D, generator=g)
    v = torch.randn(B, HKV, T, D, generator=g)
    return q, k, v


def _run(comp, q, k, v, seq_len=T):
    return context_output_fidelity(
        comp, q, k, v, head_dim=D, num_q_heads=HQ, num_kv_heads=HKV, layer=0, seq_len=seq_len
    )


def test_identity_is_zero():
    assert _run(get_compressor("identity"), *_tensors()) == (0.0, 0.0)


def test_snapkv_without_eviction_is_zero_and_with_eviction_positive():
    q, k, v = _tensors()
    none = get_compressor("snapkv", max_capacity_prompt=2 * T, window_size=8, kernel_size=5)
    assert _run(none, q, k, v) == (0.0, 0.0)
    evict = get_compressor("snapkv", max_capacity_prompt=T // 4, window_size=8, kernel_size=5)
    rmse, kl = _run(evict, q, k, v)
    assert rmse > 0 and kl > 0 and math.isfinite(rmse) and math.isfinite(kl)


def test_eviction_leaves_truncated_sliding_layers_untouched():
    q, k, v = _tensors()
    evict = get_compressor("snapkv", max_capacity_prompt=T // 4, window_size=8, kernel_size=5)
    assert _run(evict, q, k, v, seq_len=4 * T) == (0.0, 0.0)  # cache shorter than the sequence


def test_rocketkv_full_budget_is_zero_and_small_budget_positive():
    q, k, v = _tensors()
    full = get_compressor("rocketkv", token_budget=2 * T, hsa_budget=2 * T, window_size=8)
    assert _run(full, q, k, v) == (0.0, 0.0)
    small = get_compressor("rocketkv", token_budget=T // 4, hsa_budget=T // 8, window_size=8)
    rmse, kl = _run(small, q, k, v)
    assert rmse > 0 and math.isfinite(rmse) and math.isfinite(kl)


def test_quantization_error_shrinks_with_bits():
    q, k, v = _tensors()
    r4, _ = _run(get_compressor("turboquant", stage="full", bitwidth=4), q, k, v)
    r8, _ = _run(get_compressor("turboquant", stage="full", bitwidth=8), q, k, v)
    assert 0 < r8 < r4
