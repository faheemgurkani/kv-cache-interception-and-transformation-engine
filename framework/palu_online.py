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
        attns = [attn for _idx, attn in _iter_self_attn_modules(model)]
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
    for layer_idx, attn in _iter_self_attn_modules(model):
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
    from framework.mla_native import NATIVE_UNSUPPORTED, is_mla_model

    if is_mla_model(model_layer.model):
        raise NotImplementedError(f"palu is not defined on MLA: {NATIVE_UNSUPPORTED['palu']}")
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


@torch.no_grad()
def palu_fidelity_reconstruction(model_layer, compressor: PaluCompressor, outputs, past_key_values) -> dict:
    """Per-layer ``(K_hat, V_hat)`` exactly as the online Palu path would store them.

    FIDELITY used to score a post-hoc truncated SVD of the cached K/V, which is neither
    calibrated nor what the engine runs (reframe doc, implementation disclosure). Here each
    layer's attention input from the reference forward (``outputs.hidden_states``) goes
    through the factorized ``k_proj`` / ``v_proj``, then the model's own k-norm, key scaling
    and RoPE (``project_attention_states``), so the reconstruction differs from the cached
    K/V only by Palu's low-rank error, measured on identical inputs (2026-11-29).
    """
    from framework.attention_patches import decoder_layers
    from framework.kv_cache import iter_attention_kv
    from framework.model_adapter import load_attention_ops, pre_attention_hidden, project_attention_states
    from framework.rope import build_rope_context

    model = model_layer.model
    config = model_layer.config
    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise RuntimeError("Palu FIDELITY needs output_hidden_states=True on the reference forward")
    ops = load_attention_ops(config)
    seq_len = hidden_states[0].shape[1]
    position_ids = torch.arange(seq_len, device=hidden_states[0].device).unsqueeze(0)
    rope = build_rope_context(model, hidden_states[0], position_ids, config=config)
    stored = {idx: key.shape[2] for idx, key, _value in iter_attention_kv(past_key_values)}
    layers = decoder_layers(model)
    enable_palu_online(model, compressor)
    try:
        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for layer_idx, attn in _iter_self_attn_modules(model):
            normed = pre_attention_hidden(layers[layer_idx], hidden_states[layer_idx], ops)
            cos, sin = rope.get_rope(layer_idx)
            _query, key_hat, value_hat = project_attention_states(attn, normed, ops, cos, sin, config=config)
            if hasattr(attn, "_kvbench_output_gate"):
                attn._kvbench_output_gate = None
            keep = stored.get(layer_idx, key_hat.shape[2])  # sliding layers cache the last window only
            out[layer_idx] = (key_hat[:, :, -keep:, :], value_hat[:, :, -keep:, :])
        return out
    finally:
        remove_lowrank_projections(model)
        if hasattr(model, "_palu_online_enabled"):
            delattr(model, "_palu_online_enabled")
