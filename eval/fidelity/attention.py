"""FIDELITY / Attention: QK^T score preservation after KV compression."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from compressors.base import KVCompressor
from framework.kv_cache import iter_attention_kv
from framework.model import ModelLayer


@dataclass
class LayerAttentionMetrics:
    layer: int
    mse: float
    rmse: float
    cosine_similarity: float
    max_error: float
    output_rmse: float | None
    distribution_kl_divergence: float | None
    context_output_rmse: float | None = None
    context_kl_divergence: float | None = None


@dataclass
class AttentionMetrics:
    """Aggregate attention-score distortion after KV compression.

    `output_rmse` / `distribution_kl_divergence` are averaged only over layers where
    they could be computed (some compressors expose a distortion-only hook that
    doesn't return the raw quantized score tensor needed for those two metrics).
    """

    mse: float
    rmse: float
    cosine_similarity: float
    max_error: float
    output_rmse: float | None
    distribution_kl_divergence: float | None
    per_layer: list[LayerAttentionMetrics]
    # Trailing query/key window the scores were computed on (audit F1). Rows with different
    # windows are not comparable.
    score_tokens: int | None = None
    # Context attention output (H4 proxy, amendment (d) 2026-12-02): defined the same way for
    # every method; see ``context_output_fidelity``.
    context_output_rmse: float | None = None
    context_kl_divergence: float | None = None

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["per_layer"] = [asdict(item) for item in self.per_layer]
        return payload


def expand_kv_heads(key: torch.Tensor, num_q_heads: int, num_kv_heads: int) -> torch.Tensor:
    """Repeat KV heads to match query head count (GQA)."""
    if num_q_heads == num_kv_heads:
        return key
    repeats = num_q_heads // num_kv_heads
    return key.repeat_interleave(repeats, dim=1)


def attention_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Scaled dot-product scores: QK^T / sqrt(d). Shapes (B, H, Tq, Tk)."""
    return torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(head_dim)


def clamp_cosine(value: float) -> float:
    """bf16/fp16 cosine can land slightly outside [-1, 1]; KPI schema forbids that."""
    if math.isnan(value):
        return 0.0
    return max(-1.0, min(1.0, float(value)))


def _score_distortion(scores_fp: torch.Tensor, scores_quant: torch.Tensor) -> tuple[float, float, float, float]:
    diff = scores_fp.float() - scores_quant.float()
    mse = diff.pow(2).mean().item()
    rmse = math.sqrt(mse)
    cosine = F.cosine_similarity(scores_fp.float().flatten(), scores_quant.float().flatten(), dim=0).item()
    cosine = clamp_cosine(cosine)
    max_error = diff.abs().max().item()
    return mse, rmse, cosine, max_error


def _attention_output_and_divergence(
    scores_fp: torch.Tensor,
    scores_quant: torch.Tensor,
    value_hat: torch.Tensor,
) -> tuple[float, float]:
    """Attention-output RMSE and KL(softmax(fp) || softmax(quant)), the two
    downstream-facing views of score distortion: what actually reaches the next
    layer (weighted V), and how much the attention distribution itself shifted."""
    probs_fp = F.softmax(scores_fp.float(), dim=-1)
    probs_quant = F.softmax(scores_quant.float(), dim=-1)

    output_fp = torch.matmul(probs_fp, value_hat.float())
    output_quant = torch.matmul(probs_quant, value_hat.float())
    output_rmse = (output_fp - output_quant).pow(2).mean().sqrt().item()

    eps = 1e-8
    kl = (probs_fp * ((probs_fp + eps).log() - (probs_quant + eps).log())).sum(dim=-1).mean().item()
    return output_rmse, kl


def _compute_layer_queries(
    model_layer: ModelLayer,
    layer_idx: int,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Recompute RoPE-applied query states for one decoder layer."""
    from framework.model_adapter import (
        load_attention_ops,
        pre_attention_hidden,
        project_attention_states,
        resolve_key_head_dim,
    )

    layer = model_layer.model.model.layers[layer_idx]
    attn = layer.self_attn
    ops = load_attention_ops(model_layer.config)

    normed = pre_attention_hidden(layer, hidden_states, ops)
    cos, sin = position_embeddings
    query, _key, _value = project_attention_states(
        attn, normed, ops, cos, sin, config=model_layer.config
    )
    return query


def _slice_score_window(
    query: torch.Tensor,
    key: torch.Tensor,
    score_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the trailing token window for QK^T fidelity to avoid O(n^2) VRAM blowup."""
    seq_len = query.shape[-2]
    if score_tokens <= 0 or seq_len <= score_tokens:
        return query, key
    return query[..., -score_tokens:, :], key[..., -score_tokens:, :]


def _snapkv_keep_mask(query_win: torch.Tensor, key: torch.Tensor, compressor, shared: bool) -> torch.Tensor:
    """Tokens SnapKV stores after prefill, as a [B, H_kv or 1, T_k] mask.

    Same vote as the online path: ``quantizers.snapkv.snap_kv`` (per KV head, GQA queries
    mean-pooled) or, on the native MLA latent, ``framework.mla_native.shared_snapkv_indices``
    (summed over heads, one set per layer). Only the last ``window_size`` queries vote, so
    the trailing FIDELITY query window gives the same vote as the full prefill.
    """
    from quantizers.snapkv import _align_query_to_kv_heads, _compute_attn_weights

    bsz, num_kv, kv_len, _ = key.shape
    ws, cap, kernel = compressor.window_size, compressor.max_capacity_prompt, compressor.kernel_size
    heads = 1 if shared else num_kv
    keep = torch.ones(bsz, heads, kv_len, dtype=torch.bool, device=key.device)
    prefix_len = kv_len - ws
    if kv_len < cap or prefix_len <= 0:
        return keep
    prefix_budget = cap - ws
    keep.zero_()
    if prefix_budget <= 0:
        keep[..., -cap:] = True
        return keep
    if shared:
        weights = _compute_attn_weights(query_win[..., -ws:, :], key, attention_mask=None)
        vote = weights[..., :prefix_len].float().sum(dim=-2).sum(dim=1, keepdim=True)
    else:
        q = _align_query_to_kv_heads(query_win, key)
        weights = _compute_attn_weights(q[..., -ws:, :], key, attention_mask=None)
        vote = weights[..., :prefix_len].sum(dim=-2)
    b, h, n = vote.shape
    pooled = F.max_pool1d(vote.reshape(b * h, 1, n), kernel_size=kernel, stride=1, padding=kernel // 2).reshape(b, h, n)
    idx = pooled.topk(min(prefix_budget, prefix_len), dim=-1).indices
    keep.scatter_(-1, idx, True)
    keep[..., -ws:] = True
    return keep


def _rocketkv_keep_mask(query_win: torch.Tensor, key: torch.Tensor, value: torch.Tensor, compressor) -> torch.Tensor:
    """Tokens a RocketKV decode query at each window position attends to, as [B, 1, T_q, T_k].

    Stage 1 (stored set): the online selector, ``TokenSelector.select_with_budget`` scored by
    the window queries. Stage 2 (per step): the query's own token plus the top
    ``hsa_budget - 1`` stored tokens at or before it by ``HybridSparseAttention.approximate_scores``
    (exact q.k averaged over the GQA group and heads), as in ``apply_stage2``.
    """
    bsz, _, kv_len, _ = key.shape
    tq = query_win.shape[2]
    local, _k, _v, _g = compressor.token_selector.select_with_budget(
        key, value, compressor.token_budget, query=query_win
    )
    stage1 = torch.zeros(kv_len, dtype=torch.bool, device=key.device)
    stage1[local.to(key.device)] = True
    q_pos = torch.arange(kv_len - tq, kv_len, device=key.device)
    k_pos = torch.arange(kv_len, device=key.device)
    own = k_pos.unsqueeze(0) == q_pos.unsqueeze(1)  # [T_q, T_k]
    cand = stage1.unsqueeze(0) & (k_pos.unsqueeze(0) < q_pos.unsqueeze(1))  # earlier stored tokens
    budget = int(compressor.hsa_budget) - 1
    scores = compressor.hsa.approximate_scores(query_win, key)  # [B, T_q, T_k]
    masked = scores.masked_fill(~cand.unsqueeze(0), float("-inf"))
    k = min(budget, kv_len)
    top = masked.topk(k, dim=-1).indices
    sel = torch.zeros_like(masked, dtype=torch.bool).scatter_(-1, top, True) & cand.unsqueeze(0)
    return (sel | own.unsqueeze(0)).unsqueeze(1)


def context_output_fidelity(
    compressor,
    query_win: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    layer: int,
    seq_len: int,
    recon: tuple[torch.Tensor, torch.Tensor] | None = None,
    native_mla: bool = False,
) -> tuple[float, float]:
    """Attention-output RMSE and KL over the whole stored context, the same way for every method.

    Queries: the trailing FIDELITY window (positions ``T_k - T_q .. T_k - 1``). Keys/values:
    every stored token, causally masked. Reference: exact attention, softmax(q K^T) V. Compressed:
    the scores and values the method attends with, i.e. dequantized K/V (TurboQuant), QJL's score
    estimator with its stored values, Palu's / the native-latent reconstruction, and for eviction
    the exact scores with every token the method does not attend to masked out (SnapKV: its stored
    set; RocketKV: stage 1 then stage 2 per query). Sliding-window layers whose cache is already
    shorter than the sequence are left uncompressed by eviction (audit B10), so they score 0 there.
    Unlike ``output_rmse`` (scores only, both sides weighting V̂, trailing key window), this
    includes value error and dropped tokens.
    """
    name = getattr(compressor, "name", "")
    kv_len, tq = key.shape[2], query_win.shape[2]
    key_exp = expand_kv_heads(key, num_q_heads, num_kv_heads)
    value_exp = expand_kv_heads(value, num_q_heads, num_kv_heads).float()
    scores_fp = attention_scores(query_win, key_exp, head_dim).float()
    scores_q, value_hat, keep = scores_fp, value_exp, None
    sliding_truncated = kv_len < seq_len
    if name == "identity":
        pass
    elif name == "snapkv":
        if not sliding_truncated:
            mask = _snapkv_keep_mask(query_win, key, compressor, shared=native_mla)
            if mask.shape[1] > 1:
                mask = expand_kv_heads(mask.unsqueeze(-1), num_q_heads, num_kv_heads).squeeze(-1)
            keep = mask.unsqueeze(2)
    elif name == "rocketkv":
        if not sliding_truncated:
            keep = _rocketkv_keep_mask(query_win, key, value, compressor)
    elif name == "qjl":
        payload = compressor.compress_kv(key, layer=layer, mode="key")
        scores_q = compressor.estimate_attention_scores(query_win, payload, head_dim).float()
        v_hat = compressor.decompress_kv(compressor.compress_kv(value, layer=layer, mode="value"), mode="value")
        value_hat = expand_kv_heads(v_hat.to(query_win.device), num_q_heads, num_kv_heads).float()
    elif recon is not None:
        k_hat = expand_kv_heads(recon[0].to(query_win.device), num_q_heads, num_kv_heads)
        scores_q = attention_scores(query_win, k_hat, head_dim).float()
        value_hat = expand_kv_heads(recon[1].to(query_win.device), num_q_heads, num_kv_heads).float()
    else:
        k_hat = compressor.decompress_kv(compressor.compress_kv(key, layer=layer, mode="key"), mode="key")
        v_hat = compressor.decompress_kv(compressor.compress_kv(value, layer=layer, mode="value"), mode="value")
        scores_q = attention_scores(query_win, expand_kv_heads(k_hat.to(query_win.device), num_q_heads, num_kv_heads), head_dim).float()
        value_hat = expand_kv_heads(v_hat.to(query_win.device), num_q_heads, num_kv_heads).float()

    q_pos = torch.arange(kv_len - tq, kv_len, device=scores_fp.device)
    k_pos = torch.arange(kv_len, device=scores_fp.device).unsqueeze(0)
    causal = k_pos <= q_pos.unsqueeze(1)
    # A decode query always attends to its own (just written) token, so eviction never empties a row.
    own = k_pos == q_pos.unsqueeze(1)
    allowed_q = causal if keep is None else (causal & (keep.to(scores_fp.device) | own))
    probs_fp = F.softmax(scores_fp.masked_fill(~causal, float("-inf")), dim=-1)
    probs_q = F.softmax(scores_q.masked_fill(~allowed_q, float("-inf")), dim=-1)
    out_fp = torch.matmul(probs_fp, value_exp)
    out_q = torch.matmul(probs_q, value_hat)
    rmse = (out_fp - out_q).pow(2).mean().sqrt().item()
    eps = 1e-8
    kl = (probs_fp * ((probs_fp + eps).log() - (probs_q + eps).log())).sum(dim=-1).mean().item()
    return rmse, kl


@torch.no_grad()
def evaluate_attention_fidelity(
    model_layer: ModelLayer,
    input_ids: torch.Tensor,
    compressor: KVCompressor,
    outputs=None,
    score_tokens: int = 512,
    reconstructed: dict | None = None,
    native_mla: bool = False,
) -> AttentionMetrics:
    """
    Offline inner-product preservation: compare QK^T before and after K compression.

    Uses float queries from a reference forward pass and keys from past_key_values
    (the tensors the compressor actually stores).
    """
    model = model_layer.model
    device = model_layer.device
    input_ids = input_ids.to(device)

    if outputs is None:
        outputs = model(input_ids, use_cache=True, output_hidden_states=True, return_dict=True)

    hidden_states = outputs.hidden_states
    position_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
    from framework.model_adapter import resolve_key_head_dim
    from framework.rope import build_rope_context

    rope_context = build_rope_context(model, hidden_states[0], position_ids, config=model.config)

    config = model_layer.config
    score_head_dim = resolve_key_head_dim(config)
    num_q_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads

    per_layer: list[LayerAttentionMetrics] = []
    mse_sum = 0.0
    rmse_sum = 0.0
    cosine_sum = 0.0
    max_error = 0.0
    output_rmse_sum = 0.0
    kl_sum = 0.0
    output_layers = 0
    layers = 0
    ctx_rmse_sum = 0.0
    ctx_kl_sum = 0.0

    for layer_idx, key, value in iter_attention_kv(outputs.past_key_values):
        recon: tuple[torch.Tensor, torch.Tensor] | None = None
        if reconstructed is not None:
            recon = reconstructed[layer_idx]
        if native_mla:
            # Cache holds c_kv / k_pe (E4). Scores need per-head keys: expand both the stored
            # latents and their compressed round trip through kv_b_proj.
            from framework.mla_native import expand_mla_latent

            attn_mod = model.model.layers[layer_idx].self_attn
            stored_key, stored_value = key, value
            key, value = expand_mla_latent(attn_mod, stored_key, stored_value)
            if not hasattr(compressor, "attention_fidelity"):
                latent_hat = compressor.decompress_kv(compressor.compress_kv(stored_key, layer=layer_idx, mode="key"), mode="key")
                kpe_hat = compressor.decompress_kv(compressor.compress_kv(stored_value, layer=layer_idx, mode="value"), mode="value")
                recon = expand_mla_latent(attn_mod, latent_hat.to(key.device), kpe_hat.to(key.device))
        query = _compute_layer_queries(
            model_layer,
            layer_idx,
            hidden_states[layer_idx],
            rope_context.get_rope(layer_idx),
        )
        ctx_win = score_tokens if 0 < score_tokens < query.shape[-2] else query.shape[-2]
        ctx_rmse, ctx_kl = context_output_fidelity(
            compressor,
            query[..., -ctx_win:, :],
            key,
            value,
            head_dim=score_head_dim,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            layer=layer_idx,
            seq_len=int(input_ids.shape[1]),
            recon=recon,
            native_mla=native_mla,
        )
        ctx_rmse_sum += ctx_rmse
        ctx_kl_sum += ctx_kl
        key_exp = expand_kv_heads(key, num_q_heads, num_kv_heads)
        query, key_exp = _slice_score_window(query, key_exp, score_tokens)

        scores_fp = attention_scores(query, key_exp, score_head_dim)
        scores_quant = None
        layer_value_hat = None

        if recon is not None:
            # Calibrated Palu (online reconstruction) or native MLA (expanded round trip).
            key_hat_exp = expand_kv_heads(recon[0].to(device=query.device), num_q_heads, num_kv_heads)
            if score_tokens > 0 and key_hat_exp.shape[-2] > score_tokens:
                key_hat_exp = key_hat_exp[..., -score_tokens:, :]
            scores_quant = attention_scores(query, key_hat_exp, score_head_dim)
            mse, rmse, cosine, layer_max = _score_distortion(scores_fp, scores_quant)
            layer_value_hat = recon[1]
        elif hasattr(compressor, "attention_fidelity"):
            # Distortion-only hook: no raw quantized score tensor is returned, so
            # output_rmse / distribution_kl_divergence can't be computed for this layer.
            mse, rmse, cosine, layer_max = compressor.attention_fidelity(
                query,
                key,
                value,
                score_head_dim,
                num_q_heads,
                num_kv_heads,
                layer=layer_idx,
            )
        elif getattr(compressor, "name", None) == "palu":
            # Palu's per-tensor compress_kv is a pass-through, so the generic branch would
            # measure an identity transform (audit B5); evaluate_fidelity always passes the
            # online reconstruction for Palu (2026-11-29).
            raise RuntimeError("Palu attention fidelity needs the online reconstruction (reconstructed=...)")
        elif hasattr(compressor, "estimate_attention_scores"):
            key_payload = compressor.compress_kv(key, layer=layer_idx, mode="key")
            scores_quant = compressor.estimate_attention_scores(query, key_payload, score_head_dim)
            mse, rmse, cosine, layer_max = _score_distortion(scores_fp, scores_quant)
        else:
            key_payload = compressor.compress_kv(key, layer=layer_idx, mode="key")
            key_hat = compressor.decompress_kv(key_payload, mode="key").to(device=query.device)
            key_hat_exp = expand_kv_heads(key_hat, num_q_heads, num_kv_heads)
            if score_tokens > 0 and key_hat_exp.shape[-2] > score_tokens:
                key_hat_exp = key_hat_exp[..., -score_tokens:, :]
            scores_quant = attention_scores(query, key_hat_exp, score_head_dim)
            mse, rmse, cosine, layer_max = _score_distortion(scores_fp, scores_quant)

        output_rmse: float | None = None
        kl: float | None = None
        if scores_quant is not None:
            if layer_value_hat is not None:
                value_payload = None
                value_hat = layer_value_hat.to(device=query.device)
            else:
                value_payload = compressor.compress_kv(value, layer=layer_idx, mode="value")
                value_hat = compressor.decompress_kv(value_payload, mode="value").to(device=query.device)
            value_hat_exp = expand_kv_heads(value_hat, num_q_heads, num_kv_heads)
            if score_tokens > 0 and value_hat_exp.shape[-2] > score_tokens:
                value_hat_exp = value_hat_exp[..., -score_tokens:, :]
            if value_hat_exp.shape[-2] == scores_quant.shape[-1]:
                output_rmse, kl = _attention_output_and_divergence(scores_fp, scores_quant, value_hat_exp)
                output_rmse_sum += output_rmse
                kl_sum += kl
                output_layers += 1
            del value_payload, value_hat, value_hat_exp

        cosine = clamp_cosine(float(cosine))
        per_layer.append(
            LayerAttentionMetrics(
                layer=layer_idx,
                mse=mse,
                rmse=rmse,
                cosine_similarity=cosine,
                max_error=layer_max,
                output_rmse=output_rmse,
                distribution_kl_divergence=kl,
                context_output_rmse=ctx_rmse,
                context_kl_divergence=ctx_kl,
            )
        )
        mse_sum += mse
        rmse_sum += rmse
        cosine_sum += cosine
        max_error = max(max_error, layer_max)
        layers += 1

        del query, key_exp, scores_fp
        if "key_payload" in locals():
            del key_payload
        if scores_quant is not None:
            del scores_quant
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if layers == 0:
        raise RuntimeError("No KV layers available for attention fidelity evaluation.")

    return AttentionMetrics(
        mse=mse_sum / layers,
        rmse=rmse_sum / layers,
        cosine_similarity=clamp_cosine(cosine_sum / layers),
        max_error=max_error,
        output_rmse=(output_rmse_sum / output_layers) if output_layers else None,
        distribution_kl_divergence=(kl_sum / output_layers) if output_layers else None,
        per_layer=per_layer,
        score_tokens=min(int(score_tokens), int(input_ids.shape[1])) if score_tokens > 0 else int(input_ids.shape[1]),
        context_output_rmse=ctx_rmse_sum / layers,
        context_kl_divergence=ctx_kl_sum / layers,
    )
