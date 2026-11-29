"""FIDELITY: how well the compressed KV cache preserves the original tensors and attention.

Sub-metrics:
- representation — tensor-level reconstruction RMSE (compressors/representation.py)
- attention      — QK^T attention-score preservation
- memory         — KV-cache storage accounting (bytes, compression ratio, effective bitwidth)
- recurrent      — hybrid Mamba state preservation R'_t = R_t (§25; hybrid models only)
"""

from __future__ import annotations

from dataclasses import asdict

import torch

from compressors.base import KVCompressor
from eval.fidelity.attention import AttentionMetrics, evaluate_attention_fidelity
from eval.fidelity.memory import MemoryMetrics, evaluate_memory_from_cache
from eval.fidelity.recurrent import RecurrentMetrics, evaluate_recurrent_fidelity
from eval.fidelity.representation import RepresentationMetrics, evaluate_representation
from framework.config import load_eval_config
from framework.model import ModelLayer

__all__ = [
    "ATTENTION_FIDELITY_MAX_TOKENS",
    "AttentionMetrics",
    "FidelityMetrics",
    "MemoryMetrics",
    "RecurrentMetrics",
    "RepresentationMetrics",
    "attention_fidelity_window",
    "evaluate_attention_fidelity",
    "evaluate_fidelity",
    "evaluate_memory_from_cache",
    "evaluate_recurrent_fidelity",
    "evaluate_representation",
]


class FidelityMetrics:
    """Aggregate FIDELITY result: representation + attention + memory."""

    def __init__(
        self,
        representation: RepresentationMetrics,
        attention: AttentionMetrics,
        memory: MemoryMetrics,
        recurrent: RecurrentMetrics,
    ) -> None:
        self.representation = representation
        self.attention = attention
        self.memory = memory
        self.recurrent = recurrent

    def to_dict(self) -> dict:
        return {
            "representation": self.representation.to_dict(),
            "attention": self.attention.to_dict(),
            "memory": asdict(self.memory),
            "recurrent": self.recurrent.to_dict(),
        }


# Upper bound on the QK^T scoring window: scoring is O(window^2) per layer and OOMs at long context.
ATTENTION_FIDELITY_MAX_TOKENS = 128


def attention_fidelity_window(eval_config: dict, seq_len: int) -> int:
    """Window actually used for attention fidelity; also what ``controlled_conditions`` records."""
    return min(int(eval_config.get("attention_fidelity_tokens", 512)), int(seq_len), ATTENTION_FIDELITY_MAX_TOKENS)


@torch.no_grad()
def evaluate_fidelity(
    model_layer: ModelLayer,
    input_ids: torch.Tensor,
    compressor: KVCompressor,
) -> FidelityMetrics:
    """Run the FIDELITY dimension with a single forward pass to limit GPU memory."""
    eval_config = load_eval_config()
    native_mla = getattr(model_layer, "mla_cache", None) == "native"
    if native_mla:
        # Native MLA (E4): the reference forward caches c_kv / k_pe, so FIDELITY compresses
        # the same tensors the engine stores. Restored to HF attention right after.
        from framework.attention_patches import ensure_vanilla_attention
        from framework.mla_native import check_native_supported, enable_mla_native

        check_native_supported(compressor)
        ensure_vanilla_attention(model_layer.model)
        enable_mla_native(model_layer.model, None)
    try:
        outputs = model_layer.model(
            input_ids.to(model_layer.device),
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
    finally:
        if native_mla:
            ensure_vanilla_attention(model_layer.model)
    past_key_values = outputs.past_key_values
    if past_key_values is None:
        raise RuntimeError("Model did not return past_key_values.")

    reconstructed = None
    if getattr(compressor, "name", None) == "palu":
        # Calibrated Palu as the engine runs it, not a post-hoc SVD of the cache (R13 / H4).
        from framework.palu_online import palu_fidelity_reconstruction

        reconstructed = palu_fidelity_reconstruction(model_layer, compressor, outputs, past_key_values)

    score_tokens = attention_fidelity_window(eval_config, int(input_ids.size(1)))
    representation = evaluate_representation(past_key_values, compressor, reconstructed=reconstructed)
    attention = evaluate_attention_fidelity(
        model_layer,
        input_ids,
        compressor,
        outputs=outputs,
        score_tokens=score_tokens,
        reconstructed=reconstructed,
        native_mla=native_mla,
    )
    memory = evaluate_memory_from_cache(
        model_layer,
        input_ids,
        compressor,
        past_key_values=past_key_values,
    )
    recurrent = evaluate_recurrent_fidelity(
        past_key_values,
        compressor,
        model_layer.config,
        device=model_layer.device,
    )
    # Drop the large hidden-state tower before BEHAVIOR/SYSTEM begin.
    if hasattr(outputs, "hidden_states"):
        try:
            outputs.hidden_states = None
        except Exception:  # noqa: BLE001
            pass
    del outputs, past_key_values, reconstructed
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(compressor, "reset_state"):
        compressor.reset_state()
    return FidelityMetrics(
        representation=representation,
        attention=attention,
        memory=memory,
        recurrent=recurrent,
    )
