"""RocketKV online inference: stage-1 filtering + HSA in the attention path."""

from __future__ import annotations

import torch

from compressors.rocketkv import RocketKVCompressor
from framework.attention_patches import window_truncated_layer
from framework.model_adapter import (
    attention_call_kwargs,
    finish_attention_output,
    load_attention_ops,
    project_attention_states,
    resolve_attention_interface,
)


def apply_online_kv_sparsity(
    compressor: RocketKVCompressor,
    layer_idx: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    return_stored: bool = False,
):
    """Apply RocketKV stage-1 (permanent) then stage-2 (HSA) sparsity.

    Returns sparse K/V plus ``kept_indices`` into the pre-sparsity sequence axis. With
    ``return_stored`` it also returns the stage-1 K/V and their local indices: that is what
    the cache must keep. Stage 2 only chooses which stored tokens this step attends to.
    """
    if key.shape[2] == 0:
        empty = torch.empty(0, dtype=torch.long, device=key.device)
        return (key, value, empty, key, value, empty) if return_stored else (key, value, empty)

    global_indices = compressor.extend_global_indices(layer_idx, key.shape[2], key.device)
    stored_global, stored_key, stored_value, _, stage1_local = compressor.apply_stage1(
        key,
        value,
        layer=layer_idx,
        global_indices=global_indices,
        query=query,
    )
    key, value, mask_local = compressor.apply_stage2(
        query,
        stored_key,
        stored_value,
        stored_global,
        layer=layer_idx,
        stage1_local=stage1_local,
    )
    if mask_local.numel() != key.shape[2]:
        mask_local = mask_local[: key.shape[2]]
    if return_stored:
        return key, value, mask_local, stored_key, stored_value, stage1_local
    return key, value, mask_local


def align_attention_mask(
    attention_mask: torch.Tensor | None,
    kept_indices: torch.Tensor,
    key_seq_len: int,
    query_seq_len: int | None = None,
) -> torch.Tensor | None:
    """Slice the additive/causal mask to match sparse key/value length."""
    if attention_mask is None:
        return None

    q_len = query_seq_len or 1

    if attention_mask.dim() == 4:
        if attention_mask.shape[-1] == key_seq_len and attention_mask.shape[-2] == q_len:
            return attention_mask
        base = attention_mask[..., -q_len:, :]
        if (
            kept_indices.numel() > 0
            and kept_indices.numel() == key_seq_len
            and int(kept_indices.max().item()) < base.shape[-1]
        ):
            aligned = base.index_select(-1, kept_indices.to(base.device))
            if aligned.shape[-1] == key_seq_len:
                return aligned
        return attention_mask[..., -q_len:, -key_seq_len:]

    if attention_mask.shape[-1] == key_seq_len:
        if query_seq_len is None or attention_mask.shape[-2] == query_seq_len:
            return attention_mask
    if kept_indices.numel() == 0:
        aligned = attention_mask[..., :key_seq_len]
    else:
        idx = kept_indices.to(attention_mask.device)
        if idx.max().item() >= attention_mask.shape[-1]:
            idx = idx[idx < attention_mask.shape[-1]]
        if attention_mask.dim() == 2:
            aligned = attention_mask.index_select(1, idx)
        else:
            aligned = attention_mask[..., :key_seq_len]

    if query_seq_len is not None and aligned.dim() >= 2 and aligned.shape[-2] > query_seq_len:
        aligned = aligned[..., -query_seq_len:, :]
    if aligned.shape[-1] != key_seq_len:
        aligned = aligned[..., :key_seq_len]
    return aligned


def _write_sparse_cache(
    past_key_values,
    layer_index: int,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> None:
    """Physically evict tokens from the runtime DynamicCache."""
    if past_key_values is None:
        return
    if hasattr(past_key_values, "layers"):
        past_key_values.layers[layer_index].keys = key_states
        past_key_values.layers[layer_index].values = value_states
        return
    if hasattr(past_key_values, "key_cache"):
        past_key_values.key_cache[layer_index] = key_states
        past_key_values.value_cache[layer_index] = value_states


def enable_rocketkv_online(model, compressor: RocketKVCompressor) -> None:
    """Patch eager attention to apply RocketKV sparsity before softmax."""
    if getattr(model, "_rocketkv_online_enabled", False):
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
                if window_truncated_layer(model, past_key_values, layer_index, key_states.shape[2]):
                    # Filled local-window layer: its cache already is the recent window, so
                    # neither stage-1 eviction nor HSA applies (audit B10).
                    compressor.passthrough_layers.add(layer_index)
                elif q_len > 1:
                    compressor.passthrough_layers.discard(layer_index)
                    # Prefill / multi-token step: attend over the full, causal K/V and apply
                    # stage-1 eviction only to what is *stored* for later decode. Sparsifying
                    # before attention let early queries see future tokens through a
                    # mis-sliced mask (audit B2). Stage 2 (HSA) only acts on q_len == 1.
                    stored_key, stored_value, _ = apply_online_kv_sparsity(
                        compressor,
                        layer_index,
                        query_states,
                        key_states,
                        value_states,
                    )
                    _write_sparse_cache(past_key_values, layer_index, stored_key, stored_value)
                else:
                    compressor.passthrough_layers.discard(layer_index)
                    # Decode: the cache keeps stage 1's selection; stage 2 (HSA) only picks
                    # which of those tokens this step attends to. Writing the HSA subset back
                    # (before 2026-11-29) evicted down to ``hsa_budget`` permanently (audit
                    # B15); it was a no-op only while hsa_budget == token_budget (C2 pilot).
                    (
                        key_states,
                        value_states,
                        kept_indices,
                        stored_key,
                        stored_value,
                        _,
                    ) = apply_online_kv_sparsity(
                        compressor,
                        layer_index,
                        query_states,
                        key_states,
                        value_states,
                        return_stored=True,
                    )
                    _write_sparse_cache(
                        past_key_values,
                        layer_index,
                        stored_key,
                        stored_value,
                    )
                    attention_mask = align_attention_mask(
                        attention_mask,
                        kept_indices,
                        key_states.shape[2],
                        query_seq_len=q_len,
                    )
                    if attention_mask is not None and attention_mask.dim() == 4:
                        k_len = key_states.shape[2]
                        if attention_mask.shape[-2] != q_len or attention_mask.shape[-1] != k_len:
                            attention_mask = attention_mask[..., -q_len:, :k_len]
                        if attention_mask.shape[-1] < k_len:
                            key_states = key_states[..., : attention_mask.shape[-1], :]
                            value_states = value_states[..., : attention_mask.shape[-1], :]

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

                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = finish_attention_output(attn_module, attn_output, attn_ops)
                return attn_output, attn_weights

            return forward

        attn.forward = make_forward(layer_idx)  # type: ignore[method-assign]

    model._rocketkv_online_enabled = True
