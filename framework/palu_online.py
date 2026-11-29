"""Palu online path: low-rank K/V projections installed for KVCacheEngine decode (audit B14).

Palu replaces each attention layer's ``k_proj`` / ``v_proj`` with grouped low-rank
factors (G-LRD, ``W ~= A @ B``), caches the latent ``h = x @ B^T`` per token, and
reconstructs ``K = h @ A^T`` (then the model's own k-norm and RoPE) on the fly.

Before B14 the engine instead re-ran a truncated SVD of every layer's *whole cache* on
each decode step: tokens were recompressed every step, the weight factors computed by
``bind_model`` were never used, and decode cost grew with cache width (Qwen3-0.6B at
2K: 0.04 tokens/s). Here the projections run the factorized weights, so every K/V the
engine stores is Palu's reconstruction, written once per token.

The override is an instance attribute on the projection modules and is removed by
``framework.attention_patches.ensure_vanilla_attention`` (uncompressed baselines).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from compressors.palu import PaluCompressor, _iter_self_attn_modules
from quantizers.palu import stacked_projection_factors

LOWRANK_MARKER = "_kvbench_palu_lowrank"


def _install(module: torch.nn.Module, a: torch.Tensor, b: torch.Tensor) -> None:
    weight = module.weight
    a = a.to(device=weight.device, dtype=weight.dtype)
    b = b.to(device=weight.device, dtype=weight.dtype)
    bias = getattr(module, "bias", None)

    def forward(x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, b), a, bias)  # latent h = x B^T, then h A^T

    module.forward = forward  # instance attribute shadows nn.Linear.forward
    setattr(module, LOWRANK_MARKER, True)


def remove_lowrank_projections(model) -> None:
    """Restore the dense ``k_proj`` / ``v_proj`` forwards (no-op when none installed)."""
    try:
        attns = list(_iter_self_attn_modules(model))
    except AttributeError:
        return
    for attn in attns:
        for name in ("k_proj", "v_proj"):
            module = getattr(attn, name, None)
            if module is not None and getattr(module, LOWRANK_MARKER, False):
                del module.forward
                delattr(module, LOWRANK_MARKER)


def enable_palu_online(model, compressor: PaluCompressor) -> None:
    """Bind G-LRD factors (once) and run K/V projections through them."""
    compressor.bind_model(model)
    remove_lowrank_projections(model)
    for layer_idx, attn in enumerate(_iter_self_attn_modules(model)):
        factors = compressor.layer_factors(layer_idx)
        if factors is None:
            raise RuntimeError(f"Palu has no factors for layer {layer_idx}")
        for name, mode in (("k_proj", "key"), ("v_proj", "value")):
            a, b = stacked_projection_factors(factors, mode)
            _install(getattr(attn, name), a, b)
    model._palu_online_enabled = True


def prepare_palu(model_layer, compressor: PaluCompressor) -> None:
    """Calibrate (once) and bind a Palu compressor for ``model_layer``.

    Calibration windows come from the WikiText-2 train split, so they never overlap the
    test-split contexts BEHAVIOR scores.
    """
    if getattr(compressor, "needs_calibration", False):
        from data.loader import build_calibration_ids

        ids = build_calibration_ids(
            model_layer.tokenizer,
            compressor.calibration_samples,
            compressor.calibration_seq_len,
            seed=compressor.calibration_seed,
        )
        compressor.calibrate(model_layer.model, ids)
    compressor.bind_model(model_layer.model)
