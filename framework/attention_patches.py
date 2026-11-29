"""Restore vanilla attention after compressor-specific online patches.

Modal jobs each get a fresh model process. Local multi-job smokes reuse one
``ModelLayer``; without this, QJL/RocketKV/SnapKV ``attn.forward`` closures
leak into later compressors and invalidate every KPI after the first patched job.
"""

from __future__ import annotations

import torch

ONLINE_FLAGS: tuple[str, ...] = (
    "_qjl_online_enabled",
    "_rocketkv_online_enabled",
    "_snapkv_online_enabled",
    "_palu_online_enabled",
    "_mla_native_enabled",
)


def decoder_layers(model):
    """Yield decoder layers across nested HF causal-LM wrappers (Gemma3, etc.)."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        inner = getattr(inner, "language_model", inner)
        layers = getattr(inner, "layers", None)
    if layers is None:
        raise AttributeError("Could not locate decoder layers for attention patches")
    return layers


def attention_layer_items(model) -> list[tuple[int, object]]:
    """``(model_layer_idx, layer)`` for every decoder layer with softmax attention.

    Gated-DeltaNet hybrids (Qwen3.5) put ``linear_attn`` instead of ``self_attn`` on most
    layers; those have no K/V cache and are never patched (2026-11-29).
    """
    return [
        (layer_idx, layer)
        for layer_idx, layer in enumerate(decoder_layers(model))
        if getattr(layer, "self_attn", None) is not None
    ]


def align_attention_mask(
    attention_mask: torch.Tensor | None,
    *,
    q_len: int,
    k_len: int,
) -> torch.Tensor | None:
    """Slice a 4D attention mask to the current query/key lengths.

    Gemma3 (and other sliding-window families) may pass a prefill-sized 4D mask
    into decode. Adding that tensor to [B, H, 1, k] scores silently broadcasts
    or writes -inf on the wrong positions — QJL's ProdQJL path was hitting this
    on Gemma3-270M (PPL ~90× identity).
    """
    if attention_mask is None or attention_mask.dim() != 4:
        return attention_mask
    if attention_mask.shape[-2] == q_len and attention_mask.shape[-1] == k_len:
        return attention_mask
    return attention_mask[..., -q_len:, -k_len:]


def _clear_online_flags(model) -> None:
    for name in ONLINE_FLAGS:
        if hasattr(model, name):
            delattr(model, name)


def ensure_vanilla_attention(model) -> None:
    """Reinstall the first-seen ``self_attn.forward`` on every layer.

    The first call snapshots the unpatched methods. Later calls restore them
    and drop online-enable flags so the next ``enable_*_online`` re-binds the
    *current* compressor instead of a stale closure.
    """
    items = attention_layer_items(model)
    stored = getattr(model, "_kvbench_vanilla_attn_forwards", None)
    if stored is None:
        model._kvbench_vanilla_attn_forwards = {idx: layer.self_attn.forward for idx, layer in items}
    else:
        if sorted(stored) != [idx for idx, _ in items]:
            raise RuntimeError(
                f"Vanilla attention snapshot covers layers {sorted(stored)}, model has "
                f"{[idx for idx, _ in items]}"
            )
        for idx, layer in items:
            layer.self_attn.forward = stored[idx]
    from framework.palu_online import remove_lowrank_projections

    remove_lowrank_projections(model)
    _clear_online_flags(model)


def is_sliding_layer(model, past_key_values, layer_index: int) -> bool:
    """True when this layer keeps only a local window (Gemma3 ``sliding_attention``)."""
    layers = getattr(past_key_values, "layers", None)
    if layers is not None and layer_index < len(layers):
        flag = getattr(layers[layer_index], "is_sliding", None)
        if flag is not None:
            return bool(flag)
    layer_types = getattr(getattr(model, "config", None), "layer_types", None)
    if layer_types and layer_index < len(layer_types):
        return layer_types[layer_index] == "sliding_attention"
    return False


def window_truncated_layer(model, past_key_values, layer_index: int, kv_len: int) -> bool:
    """True when a sliding-window layer stores fewer tokens than attention just saw.

    Once the prompt exceeds the window, ``update()`` returns the full K/V for this step's
    attention but keeps only the most recent window in the cache, and the layer's mask
    assumes exactly that. Writing an eviction method's selection over the whole prompt
    back into it would hand distant tokens to a local-attention layer as if they were
    recent (audit B10). Eviction methods must leave such layers as they are. While the
    prompt still fits the window, the cache holds every token and eviction is safe.
    """
    if not is_sliding_layer(model, past_key_values, layer_index):
        return False
    layers = getattr(past_key_values, "layers", None)
    if layers is None or layer_index >= len(layers) or getattr(layers[layer_index], "keys", None) is None:
        return True
    return int(layers[layer_index].keys.shape[-2]) < int(kv_len)
