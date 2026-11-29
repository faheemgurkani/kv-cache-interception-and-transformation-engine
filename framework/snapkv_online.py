"""SnapKV online inference: prefill-only compression inside the attention path."""

from __future__ import annotations

import torch

from compressors.snapkv import SnapKVCompressor
from framework.attention_patches import align_attention_mask, window_truncated_layer
from framework.model_adapter import (
    attention_call_kwargs,
    finish_attention_output,
    load_attention_ops,
    project_attention_states,
    resolve_attention_interface,
)
from quantizers.snapkv import snap_kv


def _align_attention_mask(
    attention_mask: torch.Tensor | None,
    *,
    q_len: int,
    k_len: int,
) -> torch.Tensor | None:
    """Slice a 4D attention mask to the current query/key lengths after eviction."""
    return align_attention_mask(attention_mask, q_len=q_len, k_len=k_len)


def _write_cache_kv(
    past_key_values,
    layer_index: int,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> None:
    if past_key_values is None:
        return
    if hasattr(past_key_values, "layers"):
        past_key_values.layers[layer_index].keys = key_states
        past_key_values.layers[layer_index].values = value_states
        return
    if hasattr(past_key_values, "key_cache"):
        past_key_values.key_cache[layer_index] = key_states
        past_key_values.value_cache[layer_index] = value_states


def enable_snapkv_online(model, compressor: SnapKVCompressor) -> None:
    """Patch eager attention to apply SnapKV once during prefill."""
    if getattr(model, "_snapkv_online_enabled", False):
        return

    ops = load_attention_ops(model.config)

    from framework.attention_patches import attention_layer_items

    for layer_idx, layer in attention_layer_items(model):
        attn = layer.self_attn

        def make_forward(layer_index: int, attn_module=attn, attn_ops=ops):
            def forward(
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None,
                past_key_values=None,
                **kwargs,
            ):
                input_shape = hidden_states.shape[:-1]
                cos, sin = position_embeddings
                query_states, key_states, value_states = project_attention_states(
                    attn_module,
                    hidden_states,
                    attn_ops,
                    cos,
                    sin,
                    config=model.config,
                )

                if past_key_values is not None:
                    key_states, value_states = past_key_values.update(
                        key_states,
                        value_states,
                        layer_index,
                    )

                q_len = query_states.shape[2]
                kv_len = key_states.shape[2]
                # Prefill-only compression, applied AFTER attention: prompt tokens attend
                # over the full, causal K/V (as in the SnapKV paper); eviction only decides
                # what stays in the cache for decode. Evicting before attention (the old
                # behaviour) made every prefill query see the kept set with a mis-sliced
                # mask, leaking future tokens into earlier logits (audit B2).
                should_evict = (
                    q_len == kv_len
                    and kv_len >= compressor.max_capacity_prompt
                    and not window_truncated_layer(model, past_key_values, layer_index, kv_len)
                )
                attention_mask = _align_attention_mask(
                    attention_mask, q_len=q_len, k_len=kv_len
                )

                attention_interface = resolve_attention_interface(
                    attn_module, model.config, attn_ops
                )
                call_kwargs = attention_call_kwargs(attn_module, attn_ops)
                attn_output, attn_weights = attention_interface(
                    attn_module,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    **call_kwargs,
                    **kwargs,
                )

                if should_evict:
                    kept_key, kept_value = snap_kv(
                        query_states,
                        key_states,
                        value_states,
                        window_size=compressor.window_size,
                        max_capacity_prompt=compressor.max_capacity_prompt,
                        kernel_size=compressor.kernel_size,
                    )
                    _write_cache_kv(past_key_values, layer_index, kept_key, kept_value)
                    compressor._prefill_done[layer_index] = True

                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = finish_attention_output(attn_module, attn_output, attn_ops)
                return attn_output, attn_weights

            return forward

        attn.forward = make_forward(layer_idx)  # type: ignore[method-assign]

    model._snapkv_online_enabled = True
