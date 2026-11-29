"""Audit B15 (2026-11-29): RocketKV stage 2 (HSA) selects per step; the cache keeps stage 1."""

import torch

from compressors.rocketkv import RocketKVCompressor
from framework.rocketkv_online import apply_online_kv_sparsity


def _prefill_then_decode(hsa_budget: int):
    torch.manual_seed(0)
    comp = RocketKVCompressor(token_budget=32, hsa_budget=hsa_budget, window_size=8)
    q = torch.randn(1, 4, 64, 16)
    k = torch.randn(1, 2, 64, 16)
    v = torch.randn(1, 2, 64, 16)
    *_, sk, sv, _ = apply_online_kv_sparsity(comp, 0, q, k, v, return_stored=True)
    assert sk.shape[2] == 32  # stage 1 locked at the token budget
    k2 = torch.cat([sk, torch.randn(1, 2, 1, 16)], dim=2)
    v2 = torch.cat([sv, torch.randn(1, 2, 1, 16)], dim=2)
    return apply_online_kv_sparsity(comp, 0, q[:, :, -1:], k2, v2, return_stored=True)


def test_decode_stores_stage1_set_and_attends_hsa_subset():
    sparse_k, _sv, kept, stored_k, _stv, _local = _prefill_then_decode(hsa_budget=16)
    assert stored_k.shape[2] == 32  # not the 16-token HSA subset
    assert sparse_k.shape[2] == 16
    assert int(kept.max()) == 32  # the newest token (index 32 of 33) is always attended


def test_equal_budgets_attend_everything_stored():
    sparse_k, _sv, _kept, stored_k, _stv, _local = _prefill_then_decode(hsa_budget=32)
    assert torch.equal(sparse_k, stored_k)
