"""Paper-independent evaluation orchestrator.

Phase 6–7: every run executes under a controlled interception contract — same
model, tokenizer, input construction, decode loop, hardware, and metric
definitions; only the KV compressor plug-in (and its compression budget) varies.
See ``eval/controlled_conditions.py``.

Every run produces three independent branches instead of the old offline/online
split:

    KVBench
       |
       +-- FIDELITY  -- did the transformation preserve the KV representation
       |                and attention behavior? (eval/fidelity)
       +-- BEHAVIOR  -- does the model still behave correctly after KV
       |                transformation? (eval/behavior)
       +-- SYSTEM    -- does the compression actually make inference better?
                        (eval/system)

FIDELITY runs by default (single offline forward pass). Pass ``run_fidelity=False`` or
``scripts/run_eval.py --skip-fidelity`` to collect BEHAVIOR/SYSTEM on models whose
attention adapter is not yet registered. BEHAVIOR defaults to perplexity + retrieval +
instruction following; reasoning and extra SYSTEM metrics remain opt-in since each adds
its own generate() pass through KVCacheEngine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from compressors.base import KVCompressor
from compressors.registry import get_compressor
from compressors.taxonomy import get_method_taxonomy
from data.loader import build_long_context_ids, load_wikitext2
from eval.behavior import BehaviorMetrics, evaluate_behavior
from eval.controlled_conditions import ControlledInterceptionContract, build_controlled_conditions
from eval.reproducibility.manifest import collect_git_sha, collect_git_state
from eval.cost import CostMetrics, evaluate_cost
from eval.hardware import HardwareProfile, collect_hardware_profile, hardware_metrics_enabled
from eval.fidelity import FidelityMetrics, attention_fidelity_window, evaluate_fidelity
from eval.system import SystemMetrics, evaluate_system
from framework.config import load_eval_config, load_model_config
from framework.model import ModelLayer
from framework.compatibility_probe import CompatibilityProbe, run_compatibility_probe
from framework.model_capabilities import (
    ModelCapabilities,
    get_model_eval_metadata,
    load_compatibility_manifest,
    resolve_model_capabilities,
)


@dataclass
class EvaluationResult:
    compressor: str
    bitwidth: int | None
    context_length: int
    fidelity: FidelityMetrics | None
    behavior: BehaviorMetrics | None
    system: SystemMetrics | None
    cost: CostMetrics | None = None
    stage: str | None = None
    model_capabilities: ModelCapabilities | None = field(default=None, repr=False)
    model_metadata: dict[str, object] | None = field(default=None, repr=False)
    compatibility_probe: CompatibilityProbe | None = field(default=None, repr=False)
    controlled_conditions: ControlledInterceptionContract | None = field(default=None, repr=False)
    hardware: HardwareProfile | None = field(default=None, repr=False)
    git_sha: str | None = field(default=None, repr=False)
    git_state: dict | None = field(default=None, repr=False)

    # --- back-compat accessors (previous Section A/B field names) ---
    @property
    def perplexity(self) -> float | None:
        return self.behavior.perplexity if self.behavior else None

    @property
    def memory(self):
        return self.fidelity.memory if self.fidelity else None

    @property
    def throughput(self):
        return self.system.throughput if self.system else None

    @property
    def taxonomy(self) -> dict | None:
        meta = get_method_taxonomy(self.compressor)
        return None if meta is None else meta.to_dict()

    def to_dict(self) -> dict:
        return {
            "compressor": self.compressor,
            "bitwidth": self.bitwidth,
            "stage": self.stage,
            "context_length": self.context_length,
            "model": self.model_metadata,
            "compatibility_gates": (
                None if self.compatibility_probe is None else self.compatibility_probe.gates_to_dict()
            ),
            "compatibility_manifest": (
                None if self.compatibility_probe is None else self.compatibility_probe.manifest
            ),
            "fidelity": None if self.fidelity is None else self.fidelity.to_dict(),
            "behavior": None if self.behavior is None else self.behavior.to_dict(),
            "system": None if self.system is None else self.system.to_dict(),
            "cost": None if self.cost is None else self.cost.to_dict(),
            "taxonomy": (
                None
                if get_method_taxonomy(self.compressor) is None
                else get_method_taxonomy(self.compressor).to_dict()  # type: ignore[union-attr]
            ),
            "controlled_conditions": (
                None if self.controlled_conditions is None else self.controlled_conditions.to_dict()
            ),
            "hardware": None if self.hardware is None else self.hardware.to_dict(),
            "git_sha": self.git_sha,
            "git_state": self.git_state,
        }


def _compressor_stage(compressor: KVCompressor) -> str | None:
    stage = getattr(compressor, "stage", None)
    if stage is None:
        return None
    return stage.value if hasattr(stage, "value") else str(stage)


class EvaluationRunner:
    """Runs the FIDELITY / BEHAVIOR / SYSTEM evaluation branches."""

    def __init__(
        self,
        model_layer: ModelLayer | None = None,
        compressor: KVCompressor | None = None,
        eval_config: dict | None = None,
        model_config: dict | None = None,
    ) -> None:
        self.model_config = model_config or load_model_config()
        self.eval_config = eval_config or load_eval_config()
        self.model_layer = model_layer or ModelLayer()
        self.compressor = compressor or get_compressor("identity")
        self.dataset = load_wikitext2()

    def build_context(self, context_length: int, seed: int = 0) -> torch.LongTensor:
        return build_long_context_ids(
            self.model_layer.tokenizer,
            self.dataset,
            target_length=context_length,
            seed=seed,
        ).to(self.model_layer.device)

    def run(
        self,
        context_length: int,
        run_fidelity: bool = True,
        # BEHAVIOR
        run_behavior: bool = True,
        run_perplexity: bool = True,
        run_retrieval: bool = True,
        run_reasoning: bool = False,
        run_instruction_following: bool = True,
        run_ruler: bool = False,
        # SYSTEM
        run_system: bool = True,
        run_throughput: bool = True,
        run_peak_memory: bool = False,
        run_memory_bandwidth: bool = False,
        run_kernel_cost: bool = False,
        run_gpu_utilization: bool = False,
        run_cost: bool = True,
        collect_hardware_metrics: bool | None = None,
        include_baselines: bool = False,
        perplexity_stride: int | None = None,
        generated_tokens: int | None = None,
        eval_seed: int = 0,
    ) -> EvaluationResult:
        from framework.attention_patches import ensure_vanilla_attention

        try:
            ensure_vanilla_attention(self.model_layer.model)
        except AttributeError:
            pass

        input_ids = self.build_context(context_length, seed=eval_seed)
        stride = perplexity_stride or self.eval_config.get("perplexity_stride", 512)
        num_new_tokens = generated_tokens or self.eval_config.get("generated_tokens", 64)
        attn_window = attention_fidelity_window(self.eval_config, context_length)

        hw_metrics = hardware_metrics_enabled() if collect_hardware_metrics is None else collect_hardware_metrics
        # Do NOT force run_peak_memory / run_gpu_utilization on here. Callers (Modal
        # worker) intentionally disable those generate() passes at long context to
        # fit A10G after FIDELITY+BEHAVIOR; overriding True caused 20GB+ residency
        # and OOM in SYSTEM throughput for identity/TQ/QJL at ctx=512.

        if getattr(self.compressor, "name", "") == "palu":
            from framework.palu_online import prepare_palu

            prepare_palu(self.model_layer, self.compressor)  # calibrate (once) + bind
        elif hasattr(self.compressor, "bind_model"):
            self.compressor.bind_model(self.model_layer.model)

        hardware = collect_hardware_profile(self.model_layer.device)
        git_sha = collect_git_sha()
        git_state = collect_git_state()

        probe = run_compatibility_probe(
            self.model_layer,
            manifest=load_compatibility_manifest(
                self.model_layer.config,
                yaml_config=self.model_config,
            ),
        )

        if run_fidelity and not probe.gate_passed("attention"):
            raise RuntimeError(
                "FIDELITY/attention requires Gate B (attention adapter). "
                "Pass run_fidelity=False or use --skip-fidelity."
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not run_fidelity:
            fidelity = None
        else:
            fidelity = evaluate_fidelity(self.model_layer, input_ids, self.compressor)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        behavior: BehaviorMetrics | None = None
        if run_behavior:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Baselines must run before KVCacheEngine construction (RocketKV patches attention).
            behavior = evaluate_behavior(
                self.model_layer,
                input_ids,
                self.compressor,
                run_task_quality=run_perplexity,
                run_retrieval=run_retrieval,
                run_reasoning=run_reasoning,
                run_instruction_following=run_instruction_following,
                run_ruler=run_ruler,
                include_baseline=include_baselines,
                perplexity_stride=stride,
                context_length=context_length,
                seed=eval_seed,
            )

        system: SystemMetrics | None = None
        if run_system:
            import gc

            # Behavior/fidelity can leave the allocator nearly full on 24GB cards;
            # reload weights so SYSTEM starts from a clean VRAM slate at long ctx.
            if context_length >= 256 and torch.cuda.is_available():
                path = self.model_layer.model_path
                device = self.model_layer.device
                dtype = self.model_layer.torch_dtype
                mla_cache = getattr(self.model_layer, "mla_cache", None)
                try:
                    self.model_layer.model.to("cpu")
                except Exception:  # noqa: BLE001
                    pass
                del self.model_layer
                gc.collect()
                torch.cuda.empty_cache()
                self.model_layer = ModelLayer(model_path=path, device=device, torch_dtype=dtype, mla_cache=mla_cache)
                if hasattr(self.compressor, "reset_state"):
                    self.compressor.reset_state()
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
            compressed_bytes = fidelity.memory.compressed_bytes if fidelity else None
            uncompressed_bytes = fidelity.memory.uncompressed_bytes if fidelity else None
            system = evaluate_system(
                self.model_layer,
                input_ids,
                self.compressor,
                run_throughput=run_throughput,
                run_peak_memory=run_peak_memory,
                run_memory_bandwidth=run_memory_bandwidth,
                run_kernel_cost=run_kernel_cost,
                run_gpu_utilization=run_gpu_utilization,
                include_baseline=include_baselines,
                num_new_tokens=num_new_tokens,
                actual_kv_memory_bytes=compressed_bytes,
                uncompressed_kv_memory_bytes=uncompressed_bytes,
            )

        cost: CostMetrics | None = None
        if run_cost:
            cost = evaluate_cost(
                self.compressor,
                context_length=context_length,
                fidelity=fidelity,
                system=system,
            )

        eval_cfg = {**self.eval_config, "attention_fidelity_tokens": attn_window}
        controlled = build_controlled_conditions(
            model_metadata=probe.metadata,
            eval_config=eval_cfg,
            context_length=context_length,
            compressor=self.compressor,
            tokenizer=self.model_layer.tokenizer,
            model_path=self.model_layer.model_path,
            device=self.model_layer.device,
            model_precision=self.model_layer.torch_dtype,
            perplexity_stride=stride,
            generation_length=num_new_tokens,
            git_sha=git_sha,
            eval_seed=eval_seed,
            run_fidelity=run_fidelity,
            run_behavior=run_behavior,
            run_perplexity=run_perplexity,
            run_retrieval=run_retrieval,
            run_reasoning=run_reasoning,
            run_instruction_following=run_instruction_following,
            run_system=run_system,
            run_throughput=run_throughput,
            run_peak_memory=run_peak_memory,
            run_memory_bandwidth=run_memory_bandwidth,
            run_kernel_cost=run_kernel_cost,
            run_gpu_utilization=run_gpu_utilization,
            run_cost=run_cost,
        )

        return EvaluationResult(
            compressor=self.compressor.name,
            bitwidth=getattr(self.compressor, "bitwidth", None),
            context_length=context_length,
            fidelity=fidelity,
            behavior=behavior,
            system=system,
            cost=cost,
            stage=_compressor_stage(self.compressor),
            model_capabilities=probe.capabilities,
            model_metadata=probe.metadata,
            compatibility_probe=probe,
            controlled_conditions=controlled,
            hardware=hardware,
            git_sha=git_sha,
            git_state=git_state,
        )

    def run_all_context_lengths(
        self,
        context_lengths: list[int] | None = None,
        **kwargs,
    ) -> list[EvaluationResult]:
        lengths = context_lengths or self.model_config.get("context_lengths", [128, 256, 512])
        return [self.run(length, **kwargs) for length in lengths]
