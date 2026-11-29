"""Standalone QJL pipeline: random Gaussian projection + sign quantization on keys."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from framework.storage_accounting import (
    bits_to_bytes,
    float32_storage_bits,
    sign_storage_bits,
)
from quantizers.qjl import projection_matrix, qjl_decode, qjl_encode

QJL_METADATA_BYTES = 24


@dataclass
class QJLTensorPayload:
    """Compressed QJL payload for a single key vector (sign bits + norm)."""

    sign_bits: torch.Tensor
    vector_norm: torch.Tensor
    proj_dim: int
    head_dim: int
    original_shape: tuple[int, ...]
    original_dtype: torch.dtype
    original_device: str = "cpu"
    passthrough: torch.Tensor | None = None

    def storage_bits(self) -> int:
        if self.passthrough is not None:
            return self.passthrough.numel() * 16
        bits = QJL_METADATA_BYTES * 8
        bits += sign_storage_bits(self.sign_bits.numel())
        bits += float32_storage_bits(self.vector_norm.numel())
        return bits

    def storage_bytes(self) -> int:
        return bits_to_bytes(self.storage_bits())

    @property
    def nbytes(self) -> int:
        return self.storage_bytes()


class QJLPipeline:
    """QJL key compression: sign(S @ k) + ||k||; values stored uncompressed."""

    def __init__(self, seed: int = 42, proj_dim: int | None = None) -> None:
        self.seed = seed
        self.proj_dim = proj_dim
        self._projections: dict[tuple[int, str], torch.Tensor] = {}
        self.reset_sketch_cache()

    def _get_projection(self, head_dim: int, device: torch.device) -> torch.Tensor:
        cache_key = (head_dim, str(device))
        if cache_key not in self._projections:
            m = self.proj_dim or head_dim
            self._projections[cache_key] = projection_matrix(
                head_dim,
                proj_dim=m,
                seed=self.seed,
                device=device,
            )
        return self._projections[cache_key]

    def compress_tensor(self, x: torch.Tensor, mode: str = "key") -> QJLTensorPayload:
        original_shape = tuple(x.shape)
        original_dtype = x.dtype
        head_dim = x.shape[-1]

        if mode != "key":
            return QJLTensorPayload(
                sign_bits=torch.empty(0, dtype=torch.int8),
                vector_norm=torch.empty(0),
                proj_dim=0,
                head_dim=head_dim,
                original_shape=original_shape,
                original_dtype=original_dtype,
                original_device=str(x.device),
                passthrough=x.detach().clone(),
            )

        x_float = x.float()
        vector_norm = x_float.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        proj = self._get_projection(head_dim, device=x.device)
        sign_bits = qjl_encode(x_float, proj)

        return QJLTensorPayload(
            sign_bits=sign_bits.detach().cpu(),
            vector_norm=vector_norm.detach().cpu(),
            proj_dim=proj.shape[0],
            head_dim=head_dim,
            original_shape=original_shape,
            original_dtype=original_dtype,
            original_device=str(x.device),
        )

    def decompress_tensor(self, payload: QJLTensorPayload) -> torch.Tensor:
        if payload.passthrough is not None:
            return payload.passthrough

        target = torch.device(payload.original_device)
        proj = self._get_projection(payload.head_dim, target)[: payload.proj_dim]
        k_hat = qjl_decode(
            payload.sign_bits.to(target),
            proj,
            payload.vector_norm.to(target),
        )
        return k_hat.to(payload.original_dtype).reshape(payload.original_shape)

    def _estimate_from_signs(
        self,
        query: torch.Tensor,
        sign_bits: torch.Tensor,
        vector_norm: torch.Tensor,
        proj: torch.Tensor,
        num_kv_heads: int,
    ) -> torch.Tensor:
        """Literature QJL ProdQJL estimator with per-query-head GQA mapping.

        Only keys are sign-quantized. The query projection ``Sq = S @ q`` stays
        in floating point (Zandieh et al., Def. 3.1 / Eq. 4). Signing both sides
        would estimate angle rather than an unbiased inner product.
        """
        q = query.float()
        num_q = q.shape[1]
        group = 1 if num_kv_heads <= 0 or num_q == num_kv_heads else max(num_q // num_kv_heads, 1)
        m = proj.shape[0]
        scale = math.sqrt(math.pi / 2.0) / m

        # Float JL projection of every query head — do NOT sign-quantize Sq.
        sq = torch.einsum("md,bhtd->bhtm", proj, q)
        if num_q != num_kv_heads:
            signs = sign_bits.repeat_interleave(group, dim=1)
            norms = vector_norm.repeat_interleave(group, dim=1)
        else:
            signs = sign_bits
            norms = vector_norm
        dots = torch.einsum("bhtm,bhkm->bhtk", sq, signs)
        return scale * dots * norms.unsqueeze(2)

    def estimate_inner_products(
        self,
        query: torch.Tensor,
        payload: QJLTensorPayload,
    ) -> torch.Tensor:
        """
        Asymmetric QJL estimator for q · k without reconstructing k.

        ProdQJL(q, k) = sqrt(pi/2) / m * ||k||_2 * <S q, sign(S k)>

        ``S q`` is kept as a float vector; only ``sign(S k)`` is binary.

        Returns scores of shape [B, H_q, Tq, Tk].
        """
        if payload.passthrough is not None:
            k = payload.passthrough.float()
            q = query.float()
            if q.shape[1] != k.shape[1]:
                group = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(group, dim=1)
            return torch.einsum("bhqd,bhkd->bhqk", q, k)

        device = query.device
        proj = self._get_projection(payload.head_dim, device)[: payload.proj_dim]
        kt = payload.sign_bits.to(device).to(proj.dtype)
        norms = payload.vector_norm.to(device).squeeze(-1)
        return self._estimate_from_signs(query, kt, norms, proj, payload.original_shape[1])

    def reset_sketch_cache(self) -> None:
        self._sketch_cache: dict[object, tuple[list, dict, torch.Tensor, torch.Tensor]] = {}

    def _stacked_sketches(
        self,
        payloads: list[QJLTensorPayload],
        device: torch.device,
        dtype: torch.dtype,
        cache_key: object | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Concatenate the payloads' sign bits and norms on ``device``.

        With ``cache_key`` (the decode layer), the stacked tensors of the previous call are
        reused for every payload object they already hold, so each step moves only the new
        tokens to the device instead of re-copying the whole cache from host memory
        (2026-11-29). Matching is by object identity, so a payload evicted from the front of
        a sliding window or replaced by the engine's own copy is simply restacked; values are
        unchanged either way.
        """

        def stack(items: list[QJLTensorPayload]) -> tuple[torch.Tensor, torch.Tensor]:
            signs = torch.cat([item.sign_bits.to(device).to(dtype) for item in items], dim=2)
            norms = torch.cat([item.vector_norm.to(device) for item in items], dim=2)
            return signs, norms

        if cache_key is None:
            return stack(payloads)
        cache = getattr(self, "_sketch_cache", None)
        if cache is None:
            self.reset_sketch_cache()
            cache = self._sketch_cache
        hit = cache.get(cache_key)
        reused = 0
        start = 0
        if hit is not None:
            items, index_of, signs_c, norms_c = hit
            start = index_of.get(id(payloads[0]), -1)
            if start >= 0 and items[start] is payloads[0] and signs_c.device == device and signs_c.dtype == dtype:
                limit = min(len(items) - start, len(payloads))
                while reused < limit and items[start + reused] is payloads[reused]:
                    reused += 1
        if reused:
            signs_parts = [signs_c[:, :, start : start + reused]]
            norms_parts = [norms_c[:, :, start : start + reused]]
            if reused < len(payloads):
                tail_s, tail_n = stack(payloads[reused:])
                signs_parts.append(tail_s)
                norms_parts.append(tail_n)
            signs = torch.cat(signs_parts, dim=2) if len(signs_parts) > 1 else signs_parts[0]
            norms = torch.cat(norms_parts, dim=2) if len(norms_parts) > 1 else norms_parts[0]
        else:
            signs, norms = stack(payloads)
        items = list(payloads)
        cache[cache_key] = (items, {id(item): i for i, item in enumerate(items)}, signs, norms)
        return signs, norms

    def estimate_attention_scores(
        self,
        query: torch.Tensor,
        payloads: list[QJLTensorPayload] | QJLTensorPayload,
        head_dim: int,
        num_q_heads: int | None = None,
        cache_key: object | None = None,
    ) -> torch.Tensor:
        """Estimate QK^T / sqrt(d) from compressed key payloads."""
        if isinstance(payloads, list):
            if not payloads:
                device = query.device
                return torch.empty(
                    query.shape[0],
                    query.shape[1],
                    query.shape[2],
                    0,
                    device=device,
                    dtype=query.dtype,
                )
            device = query.device
            first = payloads[0]
            proj = self._get_projection(first.head_dim, device)[: first.proj_dim]
            sign_bits, norms = self._stacked_sketches(payloads, device, proj.dtype, cache_key)
            norms = norms.squeeze(-1)
            scores = self._estimate_from_signs(
                query,
                sign_bits,
                norms,
                proj,
                first.original_shape[1],
            )
        else:
            scores = self.estimate_inner_products(query, payloads)
            if scores.dim() == query.dim() - 1:
                scores = scores.unsqueeze(-2)

        return scores / math.sqrt(head_dim)

    def split_seq_payload(self, payload: QJLTensorPayload) -> list[QJLTensorPayload]:
        """Split a batched-seq payload into one payload per token (dim=2)."""
        if payload.passthrough is not None:
            tokens = payload.passthrough.split(1, dim=2)
            return [
                QJLTensorPayload(
                    sign_bits=payload.sign_bits,
                    vector_norm=payload.vector_norm,
                    proj_dim=payload.proj_dim,
                    head_dim=payload.head_dim,
                    original_shape=tuple(tok.shape),
                    original_dtype=payload.original_dtype,
                    original_device=payload.original_device,
                    passthrough=tok,
                )
                for tok in tokens
            ]
        seq = payload.sign_bits.shape[2]
        bits = payload.sign_bits.split(1, dim=2)
        norms = payload.vector_norm.split(1, dim=2)
        out: list[QJLTensorPayload] = []
        for t in range(seq):
            shape = list(payload.original_shape)
            shape[2] = 1
            out.append(
                QJLTensorPayload(
                    sign_bits=bits[t],
                    vector_norm=norms[t],
                    proj_dim=payload.proj_dim,
                    head_dim=payload.head_dim,
                    original_shape=tuple(shape),
                    original_dtype=payload.original_dtype,
                    original_device=payload.original_device,
                )
            )
        return out

    def reconstruction_error(self, x: torch.Tensor, mode: str = "key") -> float:
        restored = self.decompress_tensor(self.compress_tensor(x, mode=mode))
        return (x.float() - restored.float()).pow(2).mean().sqrt().item()
