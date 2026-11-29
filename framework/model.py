"""Model layer: load a causal LM with eager attention for KV interception."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from framework.config import PROJECT_ROOT, load_model_config
from framework.device import get_device, get_eval_device
from framework.model_adapter import resolve_model_type


def _resolve_load_dtype(
    model_path: Path,
    device: torch.device,
    torch_dtype: torch.dtype | str,
) -> torch.dtype:
    """Pick a numerically stable load dtype; honour checkpoint dtype over float16 default."""
    if torch_dtype != torch.float16:
        if isinstance(torch_dtype, str):
            return getattr(torch, torch_dtype)
        return torch_dtype

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path)
    cfg_dtype = getattr(config, "torch_dtype", None)
    if cfg_dtype is None:
        # Multimodal wrappers (Qwen3.5) keep the checkpoint dtype on the text config only.
        text_config = getattr(config, "text_config", None)
        cfg_dtype = getattr(text_config, "dtype", None) or getattr(text_config, "torch_dtype", None)
    if cfg_dtype is None:
        return torch.float16
    if isinstance(cfg_dtype, str):
        cfg_dtype = getattr(torch, cfg_dtype, torch.float16)
    if cfg_dtype == torch.bfloat16 and device.type == "cpu":
        return torch.float32
    if cfg_dtype == torch.float32 and device.type != "cpu":
        # OLMo2-1B ships fp32 weights; every other grid model runs in its bf16 checkpoint
        # dtype on the GPU, so one precision is shared across architectures (2026-11-29).
        return torch.bfloat16
    if resolve_model_type(config) == "gemma3_text" and cfg_dtype == torch.float16:
        return torch.bfloat16
    return cfg_dtype


class ModelLayer:
    """Wrapper around a causal LM with consistent KV-cache access."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        device: torch.device | None = None,
        torch_dtype: torch.dtype | str = torch.float16,
        attn_implementation: str = "eager",
        mla_cache: str | None = None,
    ) -> None:
        config = load_model_config()
        self.model_path = Path(model_path or PROJECT_ROOT / config["local_path"])
        self.device = device or get_eval_device()
        self.attn_implementation = attn_implementation
        self.torch_dtype = _resolve_load_dtype(self.model_path, self.device, torch_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=self.torch_dtype,
            attn_implementation=attn_implementation,
        ).to(self.device)
        self.model.config.use_cache = True
        self.model.eval()
        # MLA cache representation (E4): "expanded" (HF default) or "native" latent.
        import os

        from framework.mla_native import set_mla_cache_mode

        self.mla_cache = mla_cache or os.environ.get("KV_MLA_CACHE") or None
        if self.mla_cache:
            set_mla_cache_mode(self.model, self.mla_cache)

    @property
    def config(self):
        return self.model.config

    def tokenize(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

    @torch.no_grad()
    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = True,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        return self.model(
            input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            attention_mask=attention_mask,
            **kwargs,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        past_key_values=None,
    ) -> torch.Tensor:
        return self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            past_key_values=past_key_values,
            use_cache=True,
            do_sample=False,
        )

    def make_kv_engine(self, compressor):
        from framework.kv_engine import KVCacheEngine

        if self.mla_cache == "native":
            from framework.mla_native import check_native_supported

            check_native_supported(compressor)
        if getattr(compressor, "name", "") == "palu":
            from framework.palu_online import prepare_palu

            prepare_palu(self, compressor)  # calibrate (once) + bind before the engine
        return KVCacheEngine(self.model, compressor)
