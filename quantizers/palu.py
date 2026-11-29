"""Palu: G-LRD low-rank latent KV cache (Category C + E under RoPE)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from framework.storage_accounting import bits_to_bytes

PALU_METADATA_BYTES = 32


@dataclass
class PaluGroupFactors:
    """Low-rank factors for one head group."""

    a_key: torch.Tensor
    b_key: torch.Tensor
    a_value: torch.Tensor
    b_value: torch.Tensor
    rank: int
    group_size: int


@dataclass
class PaluLatentPayload:
    """Low-rank latent H^k and H^v for one layer."""

    h_key: torch.Tensor
    h_value: torch.Tensor
    original_seq_len: int
    rank: int
    group_size: int
    b_key: torch.Tensor | None = None
    b_value: torch.Tensor | None = None

    def latent_storage_bits(self) -> int:
        """Cache-resident latent activations only (H^k / H^v), at the tensor dtype."""
        bits = PALU_METADATA_BYTES * 8
        bits += self.h_key.numel() * self.h_key.element_size() * 8
        bits += self.h_value.numel() * self.h_value.element_size() * 8
        return bits

    def factor_storage_bits(self) -> int:
        """Offline reconstruction factors (B). Not part of the per-token cache."""
        bits = 0
        if self.b_key is not None:
            bits += self.b_key.numel() * self.b_key.element_size() * 8
        if self.b_value is not None:
            bits += self.b_value.numel() * self.b_value.element_size() * 8
        return bits

    def storage_bits(self) -> int:
        return self.latent_storage_bits()

    def storage_bytes(self) -> int:
        return bits_to_bytes(self.storage_bits())

    @property
    def nbytes(self) -> int:
        return self.storage_bytes()


@dataclass
class PaluLayerFactors:
    """Per-layer grouped low-rank projection factors."""

    groups: list[PaluGroupFactors] = field(default_factory=list)
    num_kv_heads: int = 0
    head_dim: int = 0


def truncated_svd_factors(
    weight: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """W ≈ A @ B with A ∈ R^{out×r}, B ∈ R^{r×in} (truncated SVD)."""
    w = weight.float()
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    rank = max(1, min(rank, s.numel()))
    s_r = s[:rank]
    u_r = u[:, :rank]
    vh_r = vh[:rank, :]
    sqrt_s = torch.sqrt(s_r)
    a = u_r * sqrt_s.unsqueeze(0)
    b = sqrt_s.unsqueeze(1) * vh_r
    return a, b


def whitening_from_covariance(cov: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """Lower-triangular ``S`` with ``S S^T = X^T X / n`` (damped until positive definite)."""
    c = cov.double() / max(int(n_tokens), 1)
    scale = float(c.diagonal().mean().clamp_min(1e-12))
    eye = torch.eye(c.shape[0], dtype=c.dtype)
    for damp in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        s, info = torch.linalg.cholesky_ex(c + damp * scale * eye)
        if int(info) == 0:
            return s
    raise RuntimeError("Calibration covariance is not positive definite even with 1e-2 damping")


def whitened_svd_factors(
    weight: torch.Tensor, whitening: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Truncation-aware (whitened) SVD: ``W ~= A @ B`` minimising ``||(W - AB) X^T||_F``.

    SVD of ``W S`` (``S S^T = X^T X``) ranks directions by their energy on the calibration
    inputs, not in raw weight space; ``B = sqrt(S_r) V_r^T S^{-1}``. This is the whitening
    Palu adopts from SVD-LLM; plain weight SVD (:func:`truncated_svd_factors`) ignores the
    input distribution and is far lossier (audit B14).
    """
    w = weight.double()
    s_mat = whitening.double()
    u, sig, vh = torch.linalg.svd(w @ s_mat, full_matrices=False)
    rank = max(1, min(rank, sig.numel()))
    sqrt_s = torch.sqrt(sig[:rank])
    a = u[:, :rank] * sqrt_s.unsqueeze(0)
    y = sqrt_s.unsqueeze(1) * vh[:rank, :]  # B S = Y  ->  S^T B^T = Y^T
    b = torch.linalg.solve_triangular(s_mat.T, y.T, upper=True).T
    return a.float(), b.float()


def decompose_projection_g_lrd(
    weight: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    group_size: int,
    compression_rate: float,
    whitening: torch.Tensor | None = None,
) -> PaluLayerFactors:
    """Group-head (G-LRD) truncated SVD on a K or V projection weight matrix.

    With ``whitening`` (from calibration inputs), each group is factorized by
    :func:`whitened_svd_factors`; without it, by plain weight SVD (data-free).
    """
    out_features, in_features = weight.shape
    expected = num_heads * head_dim
    if out_features != expected:
        raise ValueError(f"Expected out_features={expected}, got {out_features}")

    rank_per_group = max(1, int(head_dim * compression_rate))
    groups: list[PaluGroupFactors] = []
    for group_start in range(0, num_heads, group_size):
        group_heads = min(group_size, num_heads - group_start)
        row_start = group_start * head_dim
        row_end = row_start + group_heads * head_dim
        w_group = weight[row_start:row_end, :]
        group_rank = max(1, int(group_heads * head_dim * compression_rate))
        if whitening is None:
            a, b = truncated_svd_factors(w_group, group_rank)
        else:
            a, b = whitened_svd_factors(w_group, whitening, group_rank)
        groups.append(
            PaluGroupFactors(
                a_key=a,
                b_key=b,
                a_value=torch.empty(0),
                b_value=torch.empty(0),
                rank=group_rank,
                group_size=group_heads,
            )
        )
    return PaluLayerFactors(groups=groups, num_kv_heads=num_heads, head_dim=head_dim)


def build_layer_factors_from_projections(
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
    group_size: int,
    compression_rate: float,
    whitening: torch.Tensor | None = None,
) -> PaluLayerFactors:
    """Build G-LRD factors for both K and V projection weights (shared input whitening)."""
    k_factors = decompose_projection_g_lrd(
        k_weight,
        num_heads=num_kv_heads,
        head_dim=head_dim,
        group_size=group_size,
        compression_rate=compression_rate,
        whitening=whitening,
    )
    v_factors = decompose_projection_g_lrd(
        v_weight,
        num_heads=num_kv_heads,
        head_dim=head_dim,
        group_size=group_size,
        compression_rate=compression_rate,
        whitening=whitening,
    )
    merged: list[PaluGroupFactors] = []
    for kg, vg in zip(k_factors.groups, v_factors.groups, strict=True):
        merged.append(
            PaluGroupFactors(
                a_key=kg.a_key,
                b_key=kg.b_key,
                a_value=vg.a_key,
                b_value=vg.b_key,
                rank=max(kg.rank, vg.rank),
                group_size=kg.group_size,
            )
        )
    return PaluLayerFactors(groups=merged, num_kv_heads=num_kv_heads, head_dim=head_dim)


def project_hidden_to_latent(hidden: torch.Tensor, factors: PaluLayerFactors) -> tuple[torch.Tensor, torch.Tensor]:
    """h = x @ B^T for each group → latent tensors (B, H, T, r)."""
    batch, seq_len, _hidden_dim = hidden.shape
    h_key_parts: list[torch.Tensor] = []
    h_value_parts: list[torch.Tensor] = []
    head_offset = 0
    for group in factors.groups:
        hk = torch.matmul(hidden, group.b_key.t())
        hv = torch.matmul(hidden, group.b_value.t())
        gh = group.group_size
        hk = hk.view(batch, seq_len, gh, -1).transpose(1, 2)
        hv = hv.view(batch, seq_len, gh, -1).transpose(1, 2)
        h_key_parts.append(hk)
        h_value_parts.append(hv)
        head_offset += gh
    return torch.cat(h_key_parts, dim=1), torch.cat(h_value_parts, dim=1)


def reconstruct_kv_from_latent(
    h_key: torch.Tensor,
    h_value: torch.Tensor,
    factors: PaluLayerFactors,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K = h @ A^T, V = h @ A_v^T (pre-RoPE layout)."""
    batch, num_heads, seq_len, _rank = h_key.shape
    key_parts: list[torch.Tensor] = []
    value_parts: list[torch.Tensor] = []
    head_offset = 0
    for group in factors.groups:
        gh = group.group_size
        hk = h_key[:, head_offset : head_offset + gh, :, :]
        hv = h_value[:, head_offset : head_offset + gh, :, :]
        hk_flat = hk.transpose(1, 2).reshape(batch, seq_len, -1)
        hv_flat = hv.transpose(1, 2).reshape(batch, seq_len, -1)
        key_parts.append(torch.matmul(hk_flat, group.a_key.t()))
        value_parts.append(torch.matmul(hv_flat, group.a_value.t()))
        head_offset += gh
    out_dim = num_heads * factors.head_dim
    key = torch.cat(key_parts, dim=-1).view(batch, seq_len, num_heads, factors.head_dim).transpose(1, 2)
    value = torch.cat(value_parts, dim=-1).view(batch, seq_len, num_heads, factors.head_dim).transpose(1, 2)
    if key.shape[1] != num_heads:
        key = key[:, :num_heads]
        value = value[:, :num_heads]
    return key, value


def compress_kv_lowrank(
    key: torch.Tensor,
    value: torch.Tensor,
    rank: int,
) -> PaluLatentPayload:
    """Post-hoc truncated SVD on cached K/V (offline FIDELITY path)."""
    batch, num_heads, seq_len, head_dim = key.shape
    flat_k = key.transpose(1, 2).reshape(batch, seq_len, num_heads * head_dim).float()
    flat_v = value.transpose(1, 2).reshape(batch, seq_len, num_heads * head_dim).float()
    u_k, s_k, vh_k = torch.linalg.svd(flat_k, full_matrices=False)
    u_v, s_v, vh_v = torch.linalg.svd(flat_v, full_matrices=False)
    r = max(1, min(rank, s_k.shape[-1], seq_len, flat_k.shape[-1]))
    sqrt_sk = torch.sqrt(s_k[:, :r])
    sqrt_sv = torch.sqrt(s_v[:, :r])
    h_key = (u_k[:, :, :r] * sqrt_sk.unsqueeze(1)).to(key.dtype)
    h_value = (u_v[:, :, :r] * sqrt_sv.unsqueeze(1)).to(value.dtype)
    b_key = (sqrt_sk.unsqueeze(2) * vh_k[:, :r, :]).to(key.dtype)
    b_value = (sqrt_sv.unsqueeze(2) * vh_v[:, :r, :]).to(value.dtype)
    return PaluLatentPayload(
        h_key=h_key.detach().cpu(),
        h_value=h_value.detach().cpu(),
        original_seq_len=seq_len,
        rank=r,
        group_size=num_heads,
        b_key=b_key.detach().cpu(),
        b_value=b_value.detach().cpu(),
    )


def decompress_kv_lowrank(payload: PaluLatentPayload) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct approximate K/V from latent payload."""
    h_key = payload.h_key
    h_value = payload.h_value
    if payload.b_key is None or payload.b_value is None:
        raise ValueError("PaluLatentPayload missing reconstruction factors.")
    flat_k = torch.matmul(h_key, payload.b_key)
    flat_v = torch.matmul(h_value, payload.b_value)
    batch = flat_k.shape[0]
    seq_len = flat_k.shape[1]
    out_dim = payload.b_key.shape[2]
    num_heads = payload.group_size
    head_dim = out_dim // max(num_heads, 1)
    key = flat_k.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
    value = flat_v.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
    return key, value


def stacked_projection_factors(
    factors: PaluLayerFactors, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Whole-layer G-LRD factors for one projection: ``W ~= A_blockdiag @ B_stacked``.

    ``B_stacked`` (R x in) maps a hidden state to the concatenated group latents and
    ``A_blockdiag`` (out x R) maps each group's latent back to that group's heads, so
    ``x @ B^T @ A^T`` is the low-rank K (or V) projection Palu computes online.
    """
    if mode not in ("key", "value"):
        raise ValueError(f"mode must be 'key' or 'value', got {mode!r}")
    bs = [g.b_key if mode == "key" else g.b_value for g in factors.groups]
    as_ = [g.a_key if mode == "key" else g.a_value for g in factors.groups]
    b_stacked = torch.cat(bs, dim=0)
    a_blockdiag = torch.block_diag(*as_)
    return a_blockdiag, b_stacked


@dataclass
class PaluTokenSlice:
    """Online cache entry for one or more tokens of one layer (K or V).

    The tensor is the projection's low-rank output, which the latent of width
    ``latent_dim`` determines exactly (K additionally passes the model's own k-norm and
    RoPE, both deterministic given the position). Storage is therefore counted at the
    latent width, as Palu stores it; the tensor is kept so decode needs no per-family
    reimplementation of norm and RoPE.
    """

    tensor: torch.Tensor
    latent_dim: int

    def storage_bytes(self) -> int:
        batch, _heads, seq_len, _dim = self.tensor.shape
        return int(batch * seq_len * self.latent_dim * self.tensor.element_size())

    @property
    def nbytes(self) -> int:
        return self.storage_bytes()
