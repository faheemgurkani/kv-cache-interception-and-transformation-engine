"""Audit B16 (2026-11-29): SnapKV gathers K and V with their own head dims (MLA expanded: 64 vs 32)."""

import torch

from quantizers.snapkv import snap_kv


def test_snapkv_handles_distinct_key_and_value_head_dims():
    torch.manual_seed(0)
    q = torch.randn(1, 4, 128, 64)
    k = torch.randn(1, 4, 128, 64)
    v = torch.randn(1, 4, 128, 32)
    kk, vv = snap_kv(q, k, v, window_size=16, max_capacity_prompt=48, kernel_size=5)
    assert kk.shape == (1, 4, 48, 64) and vv.shape == (1, 4, 48, 32)
    assert torch.equal(vv[..., -16:, :], v[..., -16:, :])
