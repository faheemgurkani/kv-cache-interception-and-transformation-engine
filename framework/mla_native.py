"""Native MLA latent interception for DeepSeek-V3-style attention (E4, 2026-11-29).

HF's eager ``DeepseekV3Attention`` caches the **expanded** per-head K/V that ``kv_b_proj``
reconstructs from the latent (TinyDeepSeek: 4 heads x (64 + 32) = 384 elements per token
per layer). A real MLA deployment caches only what the layer's input projection produced:

* ``c_kv`` = ``kv_a_layernorm(kv_a_proj_with_mqa(x)[:kv_lora_rank])``: the normalized latent
  (256 elements), shared by every head's keys *and* values;
* ``k_pe``: the decoupled RoPE key (32 elements, one head), already rotated.

With ``enable_mla_native`` the cache holds exactly those two tensors per layer, in the K and
V slots of the HF cache (``[B, 1, T, kv_lora_rank]`` and ``[B, 1, T, qk_rope_head_dim]``,
288 elements per token). Every step expands the stored latents through ``kv_b_proj`` for
attention, so a compressor bound to the engine compresses the native cache, not the expanded
one. With identity the computation equals HF's up to floating-point association.

Per-method mapping (disclosed in the methodology, reframe doc H3):

* identity / TurboQuant: the generic per-token path quantizes ``c_kv`` (key slot) and
  ``k_pe`` (value slot).
* SnapKV: votes from the observation window over the *expanded* keys, summed over heads,
  choose **one** token set per layer (the latent is shared by all heads), and the kept
  latent rows are written back. The expanded-cache SnapKV selects per head.
* RocketKV: stage 1 already keeps one index set per layer; it scores the expanded keys and
  keeps the matching latent rows. Stage 2 (HSA) picks the attended subset per step.
* QJL and Palu are **not defined** on the native cache: QJL keeps values exact while
  sketching keys, but the latent *is* the value source; Palu factorizes ``k_proj`` /
  ``v_proj``, which MLA does not have (its ``kv_b_proj`` is already the low-rank factor).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

MLA_NATIVE_FLAG = "_mla_native_enabled"
MLA_CACHE_EXPANDED = "expanded"
MLA_CACHE_NATIVE = "native"
MLA_CACHE_MODES = (MLA_CACHE_EXPANDED, MLA_CACHE_NATIVE)
NATIVE_UNSUPPORTED = {
    "qjl": "QJL keeps values exact while sketching keys, but MLA's latent is also the value source",
    "palu": "Palu factorizes k_proj/v_proj; MLA has none (kv_b_proj is already the low-rank factor)",
}


def is_mla_model(model) -> bool:
    config = getattr(model, "config", None)
    return getattr(config, "kv_lora_rank", None) is not None and getattr(config, "qk_rope_head_dim", None) is not None


def native_latent_elements_per_token(config) -> int:
    """Cached elements per token per layer for native MLA (``kv_lora_rank + qk_rope_head_dim``)."""
    return int(config.kv_lora_rank) + int(config.qk_rope_head_dim)


def expanded_elements_per_token(config) -> int:
    """Cached elements per token per layer for HF's expanded MLA K/V."""
    heads = int(getattr(config, "num_key_value_heads", config.num_attention_heads))
    qk_head_dim = int(config.qk_nope_head_dim) + int(config.qk_rope_head_dim)
    return heads * (qk_head_dim + int(config.v_head_dim))


def check_native_supported(compressor) -> None:
    name = getattr(compressor, "name", "")
    if name in NATIVE_UNSUPPORTED:
        raise NotImplementedError(f"{name} is not defined on the native MLA cache: {NATIVE_UNSUPPORTED[name]}")


def project_mla_latent(attn, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, config):
    """Return ``(query, c_kv, k_pe)``: query ``[B, H, T, qk_head]``, latent ``[B, 1, T, r]``,
    rotated RoPE key ``[B, 1, T, d_rope]``."""
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        apply_rotary_pos_emb,
        apply_rotary_pos_emb_interleave,
    )

    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, attn.qk_head_dim)
    if attn.q_lora_rank is None:
        q_states = attn.q_proj(hidden_states)
    else:
        q_states = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(hidden_states)))
    q_states = q_states.view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)

    compressed_kv = attn.kv_a_proj_with_mqa(hidden_states)
    c_kv, k_rot = torch.split(compressed_kv, [attn.kv_lora_rank, attn.qk_rope_head_dim], dim=-1)
    c_kv = attn.kv_a_layernorm(c_kv).unsqueeze(1)
    k_rot = k_rot.view(batch_size, 1, seq_length, attn.qk_rope_head_dim)
    if getattr(config, "rope_interleave", False):
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    else:
        q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
    return torch.cat((q_pass, q_rot), dim=-1), c_kv, k_rot


def expand_mla_latent(attn, c_kv: torch.Tensor, k_pe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand cached latents to per-head ``key [B, H, T, qk_head]`` and ``value [B, H, T, v]``."""
    batch_size, _one, seq_length, _rank = c_kv.shape
    kv = attn.kv_b_proj(c_kv[:, 0].to(attn.kv_b_proj.weight.dtype))
    kv = kv.view(batch_size, seq_length, -1, attn.qk_nope_head_dim + attn.v_head_dim).transpose(1, 2)
    k_pass, value = torch.split(kv, [attn.qk_nope_head_dim, attn.v_head_dim], dim=-1)
    k_rot = k_pe.to(k_pass.dtype).expand(*k_pass.shape[:-1], -1)
    return torch.cat((k_pass, k_rot), dim=-1), value


def shared_snapkv_indices(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    window_size: int,
    max_capacity_prompt: int,
    kernel_size: int,
) -> torch.Tensor | None:
    """SnapKV's vote (observation window, pooled), summed over heads: one index set per layer.

    Returns sorted local indices into the sequence axis, or ``None`` when nothing is evicted.
    """
    q_len, kv_len = query.shape[2], key.shape[2]
    if q_len != kv_len or kv_len < max_capacity_prompt:
        return None
    prefix_len = kv_len - window_size
    if prefix_len <= 0:
        return None
    prefix_budget = max_capacity_prompt - window_size
    window = torch.arange(kv_len - window_size, kv_len, device=key.device)
    if prefix_budget <= 0:
        return torch.arange(kv_len - max_capacity_prompt, kv_len, device=key.device)
    from quantizers.snapkv import _compute_attn_weights

    # Same vote as quantizers.snapkv.snap_kv (window queries over all keys, unmasked), then
    # summed over heads because the native latent is shared by every head.
    weights = _compute_attn_weights(query[..., -window_size:, :], key, attention_mask=None)
    vote = weights[..., :prefix_len].float().sum(dim=-2).sum(dim=1)  # [B, prefix]
    pooled = F.max_pool1d(vote.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=kernel_size // 2).squeeze(1)
    num_keep = min(prefix_budget, prefix_len)
    top = pooled[0].topk(num_keep, dim=-1).indices.sort().values
    return torch.cat([top, window])


def _write_cache(past_key_values, layer_index: int, keys: torch.Tensor, values: torch.Tensor) -> None:
    if past_key_values is None:
        return
    layer = past_key_values.layers[layer_index]
    layer.keys = keys
    layer.values = values


def enable_mla_native(model, compressor=None) -> None:
    """Patch every MLA attention layer so the cache holds native latents (see module doc)."""
    if getattr(model, MLA_NATIVE_FLAG, False):
        return
    if not is_mla_model(model):
        raise ValueError("Native MLA interception needs an MLA model (config.kv_lora_rank)")
    check_native_supported(compressor)
    from framework.attention_patches import align_attention_mask, attention_layer_items
    from framework.model_adapter import attention_call_kwargs, load_attention_ops, resolve_attention_interface
    from framework.rocketkv_online import align_attention_mask as align_sparse_mask
    from framework.rocketkv_online import apply_online_kv_sparsity

    ops = load_attention_ops(model.config)
    name = getattr(compressor, "name", "")

    for layer_idx, layer in attention_layer_items(model):
        attn = layer.self_attn

        def make_forward(layer_index: int, attn_module=attn):
            def forward(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                batch_size, seq_length = hidden_states.shape[:-1]
                cos, sin = position_embeddings
                query, c_kv, k_pe = project_mla_latent(attn_module, hidden_states, cos, sin, model.config)
                if past_key_values is not None:
                    c_kv, k_pe = past_key_values.update(c_kv, k_pe, layer_index)
                key, value = expand_mla_latent(attn_module, c_kv, k_pe)
                q_len, kv_len = query.shape[2], key.shape[2]
                mask = align_attention_mask(attention_mask, q_len=q_len, k_len=kv_len)

                keep: torch.Tensor | None = None
                if name == "snapkv":
                    keep = shared_snapkv_indices(
                        query,
                        key,
                        window_size=compressor.window_size,
                        max_capacity_prompt=compressor.max_capacity_prompt,
                        kernel_size=compressor.kernel_size,
                    )
                    if keep is not None:
                        compressor._prefill_done[layer_index] = True
                elif name == "rocketkv":
                    sparse_k, sparse_v, kept, _sk, _sv, stage1_local = apply_online_kv_sparsity(
                        compressor, layer_index, query, key, value, return_stored=True
                    )
                    keep = stage1_local if stage1_local.numel() != kv_len else None
                    if q_len == 1:
                        # Decode: attend over the HSA subset; the cache keeps stage 1's set.
                        key, value = sparse_k, sparse_v
                        mask = align_sparse_mask(attention_mask, kept, key.shape[2], query_seq_len=q_len)
                        if mask is not None and mask.dim() == 4 and mask.shape[-1] != key.shape[2]:
                            mask = mask[..., -q_len:, : key.shape[2]]

                interface = resolve_attention_interface(attn_module, model.config, ops)
                attn_output, attn_weights = interface(
                    attn_module, query, key, value, mask, **attention_call_kwargs(attn_module, ops), **kwargs
                )
                if keep is not None:
                    # Prefill attention ran on the full causal cache; only what is stored for
                    # later steps is reduced (audit B2 ordering), as latent rows.
                    keep = keep.to(c_kv.device)
                    _write_cache(past_key_values, layer_index, c_kv.index_select(2, keep), k_pe.index_select(2, keep))
                attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
                return attn_module.o_proj(attn_output), attn_weights

            return forward

        attn.forward = make_forward(layer_idx)  # type: ignore[method-assign]
    setattr(model, MLA_NATIVE_FLAG, True)


def model_mla_cache_mode(model) -> str:
    """The cache representation a model is configured to use (``model._kvbench_mla_cache``)."""
    return getattr(model, "_kvbench_mla_cache", MLA_CACHE_EXPANDED)


def set_mla_cache_mode(model, mode: str | None) -> None:
    mode = mode or MLA_CACHE_EXPANDED
    if mode not in MLA_CACHE_MODES:
        raise ValueError(f"mla_cache must be one of {MLA_CACHE_MODES}, got {mode!r}")
    if mode == MLA_CACHE_NATIVE and not is_mla_model(model):
        raise ValueError("mla_cache=native needs an MLA model")
    model._kvbench_mla_cache = mode
