"""Utilities for reading and manipulating past_key_values."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from compressors.base import CompressedKV, KVCompressor


def iter_attention_kv(past_key_values):
    """Yield ``(model_layer_idx, key, value)`` for every cache layer that stores K/V.

    Hybrids such as Qwen3.5 interleave Gated-DeltaNet layers, whose cache entry holds only
    conv/recurrent state (no ``keys``), with full-attention layers. Those layers are skipped
    here and keep their state untouched; the index is the model layer index, so per-layer
    compressor state (Palu factors, QJL sketches, RocketKV selections) stays aligned with
    the model (2026-11-29). For every other model this is ``enumerate`` over all layers.
    """
    if hasattr(past_key_values, "layers"):
        for layer_idx, layer in enumerate(past_key_values.layers):
            keys = getattr(layer, "keys", None)
            if isinstance(keys, torch.Tensor):
                yield layer_idx, keys, layer.values
        return
    if hasattr(past_key_values, "key_cache"):
        for layer_idx, (key, value) in enumerate(
            zip(past_key_values.key_cache, past_key_values.value_cache, strict=True)
        ):
            yield layer_idx, key, value
        return
    for layer_idx, layer in enumerate(past_key_values):
        yield layer_idx, layer[0], layer[1]


def iter_layer_kv(past_key_values):
    """Yield ``(key, value)`` for every K/V-bearing layer (see :func:`iter_attention_kv`)."""
    for _layer_idx, key, value in iter_attention_kv(past_key_values):
        yield key, value


def compressed_layer_index(compressed, position: int) -> int:
    """Model layer index of a compressed layer (falls back to its list position)."""
    layer = getattr(compressed, "layer", None)
    return int(layer) if layer is not None else int(position)


def extract_layer_kv(past_key_values, layer_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(past_key_values, "layers"):
        layer = past_key_values.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(past_key_values, "key_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    key, value = past_key_values[layer_idx]
    return key, value


def get_cache_size_bytes(past_key_values) -> int:
    """Attention K/V bytes only — backward-compatible compatibility view.

    For full visible inference-state accounting (including hybrid recurrent/Mamba
    tensors), use ``framework.state_interface.visible_state_bytes``.
    """
    total = 0
    for key, value in iter_layer_kv(past_key_values):
        total += key.numel() * key.element_size()
        total += value.numel() * value.element_size()
    return total


def count_kv_elements(past_key_values) -> int:
    """Total scalar count across all K and V tensors."""
    total = 0
    for key, value in iter_layer_kv(past_key_values):
        total += key.numel() + value.numel()
    return total


def is_incremental_compressed(compressed: CompressedKV) -> bool:
    return isinstance(compressed.keys, list)


def incremental_seq_length(compressed_layers: list[CompressedKV]) -> int:
    if not compressed_layers:
        return 0
    first = compressed_layers[0]
    if is_incremental_compressed(first):
        return len(first.keys)  # type: ignore[arg-type]
    payload = first.keys
    if hasattr(payload, "original_seq_len"):
        if hasattr(payload, "keys") and isinstance(getattr(payload, "keys", None), torch.Tensor):
            return int(payload.keys.shape[2])
        if hasattr(payload, "h_key") and isinstance(getattr(payload, "h_key", None), torch.Tensor):
            return int(payload.h_key.shape[1])
    if hasattr(payload, "keys") and isinstance(getattr(payload, "keys", None), torch.Tensor):
        return int(payload.keys.shape[2])  # RocketKVLayerPayload / SnapKVLayerPayload
    return first.original_shape[2]


def payload_list_bytes(payloads: list[object], compressor: KVCompressor) -> int:
    return sum(compressor._payload_bytes(item) for item in payloads)


def _memo_decompress(item: object, mode: str, compressor: KVCompressor, memo: dict) -> torch.Tensor:
    """Decompress one stored payload once; later steps reuse the identical tensor.

    Keyed by object identity; the entry keeps the payload alive so the id cannot be reused.
    """
    key = (id(item), mode)
    hit = memo.get(key)
    if hit is not None and hit[0] is item:
        return hit[1]
    out = compressor.decompress_kv(item, mode=mode)
    memo[key] = (item, out)
    return out


def decompress_compressed_layer(
    compressed: CompressedKV,
    compressor: KVCompressor,
    memo: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompress one layer; supports batch (single payload) or incremental (payload lists).

    ``memo`` (engine-owned, only for compressors with ``pure_decompress``) caches each
    per-token payload's decompressed tensor. Stored payloads are never recomputed, so the
    result is bit-identical; without it every decode step re-dequantized the whole cache
    (TurboQuant on Qwen3-0.6B at 2K: about 23 s per generated token).
    """
    if is_incremental_compressed(compressed):
        decompress_incremental = getattr(compressor, "decompress_incremental_layer", None)
        if decompress_incremental is not None:
            return decompress_incremental(compressed)
        if memo is not None:
            key_parts = [_memo_decompress(item, "key", compressor, memo) for item in compressed.keys]  # type: ignore[union-attr]
            value_parts = [_memo_decompress(item, "value", compressor, memo) for item in compressed.values]  # type: ignore[union-attr]
        else:
            key_parts = [compressor.decompress_kv(item, mode="key") for item in compressed.keys]  # type: ignore[union-attr]
            value_parts = [compressor.decompress_kv(item, mode="value") for item in compressed.values]  # type: ignore[union-attr]
        return torch.cat(key_parts, dim=2), torch.cat(value_parts, dim=2)
    return compressor.decompress(compressed)


def apply_compressor(
    past_key_values,
    compressor: KVCompressor,
) -> list[CompressedKV]:
    compressed_layers: list[CompressedKV] = []
    for layer_idx, key, value in iter_attention_kv(past_key_values):
        compressed = compressor.compress(key, value, layer=layer_idx)
        compressed.layer = layer_idx
        compressed_layers.append(compressed)
    return compressed_layers


def compressed_layer_bytes(compressed: CompressedKV, compressor: KVCompressor) -> int:
    if is_incremental_compressed(compressed):
        key_bytes = payload_list_bytes(compressed.keys, compressor)  # type: ignore[arg-type]
        value_bytes = payload_list_bytes(compressed.values, compressor)  # type: ignore[arg-type]
        return key_bytes + value_bytes
    return compressed.nbytes


def compressed_size_bytes(compressed_layers: list[CompressedKV], compressor: KVCompressor | None = None) -> int:
    if compressor is None:
        return sum(item.nbytes for item in compressed_layers)
    return sum(compressed_layer_bytes(item, compressor) for item in compressed_layers)


def decompress_cache(
    compressed_layers: list[CompressedKV],
    compressor: KVCompressor,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [decompress_compressed_layer(item, compressor) for item in compressed_layers]


def compress_past_key_values(past_key_values, compressor: KVCompressor) -> list[CompressedKV]:
    return apply_compressor(past_key_values, compressor)


def compress_token_slice(
    key: torch.Tensor,
    value: torch.Tensor,
    token_idx: int,
    layer_idx: int,
    compressor: KVCompressor,
) -> tuple[object, object]:
    """Compress a single token position along the sequence dimension."""
    key_slice = key[:, :, token_idx : token_idx + 1, :]
    value_slice = value[:, :, token_idx : token_idx + 1, :]
    return (
        compressor.compress_kv(key_slice, layer=layer_idx, mode="key"),
        compressor.compress_kv(value_slice, layer=layer_idx, mode="value"),
    )


def build_incremental_layer(
    key: torch.Tensor,
    value: torch.Tensor,
    key_payloads: list[object],
    value_payloads: list[object],
    layer_idx: int,
    compressor: KVCompressor,
) -> CompressedKV:
    from compressors.base import CompressedKV

    nbytes = payload_list_bytes(key_payloads, compressor) + payload_list_bytes(value_payloads, compressor)
    return CompressedKV(
        keys=key_payloads,
        values=value_payloads,
        original_shape=tuple(key.shape),
        nbytes=nbytes,
        bitwidth=getattr(compressor, "bitwidth", None),
        layer=layer_idx,
    )


def trim_compressed_cache(
    compressed_cache,
    drop_tokens: int,
    compressor: KVCompressor,
):
    """Drop oldest token payloads and refresh byte counts."""
    from compressors.base import CompressedKV
    from framework.kv_engine import CompressedCache

    if drop_tokens <= 0:
        return compressed_cache

    trimmed_layers: list[CompressedKV] = []
    for layer in compressed_cache.layers:
        if not is_incremental_compressed(layer):
            raise ValueError("trim_compressed_cache requires incremental payload lists.")
        key_payloads = list(layer.keys)[drop_tokens:]  # type: ignore[index]
        value_payloads = list(layer.values)[drop_tokens:]  # type: ignore[index]
        if not key_payloads:
            raise ValueError("Cannot trim entire compressed cache.")
        nbytes = payload_list_bytes(key_payloads, compressor) + payload_list_bytes(value_payloads, compressor)
        trimmed_layers.append(
            CompressedKV(
                keys=key_payloads,
                values=value_payloads,
                original_shape=layer.original_shape,
                nbytes=nbytes,
                bitwidth=layer.bitwidth,
                layer=layer.layer,
            )
        )
    return CompressedCache(layers=trimmed_layers)


def merge_decompressed_kv_into_cache(
    template_cache,
    layer_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    layer_indices: list[int] | None = None,
) -> object:
    """Replace attention K/V in *template_cache*; preserve recurrent/Mamba state (§22).

    ``layer_indices`` gives each pair's model layer (attention-only layers of a GDN hybrid);
    by default pairs map onto layers in order.
    """
    indices = list(layer_indices) if layer_indices is not None else list(range(len(layer_pairs)))
    if hasattr(template_cache, "layers"):
        for layer_idx, (key, value) in zip(indices, layer_pairs, strict=True):
            layer = template_cache.layers[layer_idx]
            layer.keys = key
            layer.values = value
        return template_cache
    if hasattr(template_cache, "key_cache"):
        for layer_idx, (key, value) in zip(indices, layer_pairs, strict=True):
            template_cache.key_cache[layer_idx] = key
            template_cache.value_cache[layer_idx] = value
        return template_cache
    raise TypeError("template_cache must expose .layers or .key_cache/.value_cache for hybrid merge")


def append_decompressed_tokens(
    prefix_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    compressed_layers: list[CompressedKV],
    prefix_len: int,
    compressor: KVCompressor,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Decompress only newly appended token payloads and concat onto a prefix."""
    updated: list[tuple[torch.Tensor, torch.Tensor]] = []
    for (prev_key, prev_value), layer in zip(prefix_pairs, compressed_layers, strict=True):
        if not is_incremental_compressed(layer):
            return decompress_cache(compressed_layers, compressor)
        key_tail = list(layer.keys)[prefix_len:]  # type: ignore[union-attr]
        value_tail = list(layer.values)[prefix_len:]  # type: ignore[union-attr]
        if not key_tail:
            updated.append((prev_key, prev_value))
            continue
        new_key = torch.cat(
            [compressor.decompress_kv(item, mode="key") for item in key_tail],
            dim=2,
        )
        new_value = torch.cat(
            [compressor.decompress_kv(item, mode="value") for item in value_tail],
            dim=2,
        )
        updated.append(
            (
                torch.cat([prev_key, new_key.to(prev_key.device)], dim=2),
                torch.cat([prev_value, new_value.to(prev_value.device)], dim=2),
            )
        )
    return updated


def decompress_to_legacy_cache(
    compressed_layers: list[CompressedKV],
    compressor: KVCompressor,
    model_config,
    device: torch.device | None = None,
    template_cache=None,
    logical_seq_len: int | None = None,
    memo: dict | None = None,
):
    """Rebuild past_key_values from compressed layers for the next forward pass.

    ``logical_seq_len`` is the number of tokens the model has processed. Sliding-window
    layers (Gemma3) store only the last ``window - 1`` tokens but derive masks and
    ``get_seq_length()`` from a cumulative counter; rebuilding through ``update()`` alone
    would reset it to the stored length and corrupt masks once the window has filled.
    """
    from framework.state_interface import hybrid_layer_detected

    layer_pairs = []
    layer_indices = []
    for position, item in enumerate(compressed_layers):
        key, value = decompress_compressed_layer(item, compressor, memo=memo)
        if device is not None:
            key = key.to(device)
            value = value.to(device)
        layer_pairs.append((key, value))
        layer_indices.append(compressed_layer_index(item, position))

    if template_cache is not None and hybrid_layer_detected(template_cache):
        return merge_decompressed_kv_into_cache(template_cache, layer_pairs, layer_indices)

    try:
        from transformers.cache_utils import DynamicCache

        # Prefer config-aware construction so sliding-window models (Gemma3) get
        # DynamicSlidingWindowLayer. Avoid ddp_cache_data=... — that path can
        # torch.cat onto layer buffers and spike GPU memory.
        cache = DynamicCache(config=model_config)
        for layer_idx, (key_states, value_states) in zip(layer_indices, layer_pairs, strict=True):
            cache.update(key_states, value_states, layer_idx)
        if logical_seq_len is not None:
            for layer in getattr(cache, "layers", []):
                if getattr(layer, "is_sliding", False) and hasattr(layer, "cumulative_length"):
                    # Only once the window has filled does HF's mask sizing depend on how many
                    # tokens were seen. A sliding layer that is merely short because an
                    # eviction compressor dropped tokens must keep cumulative_length == its
                    # stored length, or the model-built mask outgrows the stored keys.
                    window = getattr(layer, "sliding_window", None)
                    stored = layer.keys.shape[-2] if getattr(layer, "keys", None) is not None else 0
                    if window is not None and stored >= window - 1:
                        layer.cumulative_length = int(logical_seq_len)
        return cache
    except (ImportError, TypeError, AttributeError, ValueError):
        return tuple(layer_pairs)
