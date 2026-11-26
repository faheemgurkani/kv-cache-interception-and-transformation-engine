"""Evaluation job specifications for Modal parallel sweeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from modal_app.settings import project_root

SWEEPS_CONFIG_PATH = project_root() / "configs" / "modal_sweeps.yaml"
PRESET_ORDER = ("baseline", "turboquant", "qjl", "rocketkv")
JOB_OPTION_KEYS = (
    "run_reasoning",
    "run_kernel_cost",
    "run_memory_bandwidth",
    "generated_tokens",
    "run_retrieval",
    "run_instruction_following",
)


@dataclass
class EvalJobSpec:
    compressor: str
    context_length: int
    bitwidth: int | None = None
    stage: str | None = None
    label: str = ""
    skip_perplexity: bool = False
    skip_throughput: bool = False
    compressor_kwargs: dict[str, Any] = field(default_factory=dict)
    run_reasoning: bool = False
    run_kernel_cost: bool = False
    run_memory_bandwidth: bool = False
    generated_tokens: int | None = None
    run_retrieval: bool = True
    run_instruction_following: bool = True
    # Evaluation seed (context start document, synthetic-task RNG, compressor RNG via
    # compressors.registry.seeded_compressor_kwargs). None = legacy single-seed job (0).
    eval_seed: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> EvalJobSpec:
        payload = dict(data)
        payload.setdefault("compressor_kwargs", {})
        return cls(**payload)

    def get_compressor_kwargs(self) -> dict[str, Any]:
        kwargs = dict(self.compressor_kwargs)
        if self.bitwidth is not None:
            kwargs["bitwidth"] = self.bitwidth
        if self.stage is not None:
            kwargs["stage"] = self.stage
        return kwargs

    @property
    def result_stem(self) -> str:
        stem = self._config_stem()
        return stem if self.eval_seed is None else f"{stem}_s{int(self.eval_seed)}"

    def _config_stem(self) -> str:
        if "token_budget" in self.compressor_kwargs:
            token_budget = int(self.compressor_kwargs["token_budget"])
            hsa_budget = int(self.compressor_kwargs.get("hsa_budget", token_budget))
            window_size = int(self.compressor_kwargs.get("window_size", 32))
            return (
                f"{self.label}_ctx{self.context_length}_b{token_budget}"
                f"_hsa{hsa_budget}_ws{window_size}"
            )
        if "keep_ratio" in self.compressor_kwargs:
            keep_ratio = float(self.compressor_kwargs["keep_ratio"])
            window_size = int(self.compressor_kwargs.get("window_size", 32))
            dynamic_top_k = int(self.compressor_kwargs.get("dynamic_top_k", 64))
            r = int(round(keep_ratio * 100))
            return (
                f"{self.label}_ctx{self.context_length}_r{r}"
                f"_ws{window_size}_k{dynamic_top_k}"
            )
        if "max_capacity_prompt" in self.compressor_kwargs:
            cap = int(self.compressor_kwargs["max_capacity_prompt"])
            window_size = int(self.compressor_kwargs.get("window_size", 16))
            return f"{self.label}_ctx{self.context_length}_cap{cap}_ws{window_size}"
        if "compression_rate" in self.compressor_kwargs:
            rate = float(self.compressor_kwargs["compression_rate"])
            group_size = int(self.compressor_kwargs.get("group_size", 4))
            r = int(round(rate * 100))
            return f"{self.label}_ctx{self.context_length}_cr{r}_g{group_size}"

        bit = self.bitwidth if self.bitwidth is not None else "na"
        stage = self.stage or "na"
        return f"{self.label}_ctx{self.context_length}_b{bit}_{stage}"


def load_sweeps_config(path: Path | str | None = None) -> dict:
    config_path = Path(path) if path else SWEEPS_CONFIG_PATH
    with config_path.open() as handle:
        return yaml.safe_load(handle)


def _parse_preset_entries(entries: list[dict]) -> list[tuple[str, dict]]:
    parsed: list[tuple[str, dict]] = []
    for entry in entries:
        item = dict(entry)
        label = item.pop("label")
        parsed.append((label, item))
    return parsed


def get_sweep_configs(preset: str = "turboquant") -> list[tuple[str, dict]]:
    presets = load_sweeps_config().get("presets", {})
    if preset not in presets and preset != "all":
        available = ", ".join(sorted(set(presets) | {"all"}))
        raise ValueError(f"Unknown sweep preset '{preset}'. Available: {available}")

    if preset == "all":
        combined: list[tuple[str, dict]] = []
        seen_labels: set[str] = set()
        for preset_name in PRESET_ORDER:
            if preset_name == "baseline":
                continue
            for label, cfg in _parse_preset_entries(presets.get(preset_name, [])):
                if label in seen_labels:
                    continue
                seen_labels.add(label)
                combined.append((label, cfg))
        return combined

    return _parse_preset_entries(presets[preset])


def get_preset_options(preset: str = "turboquant") -> dict[str, Any]:
    """Per-preset eval flags (reasoning, kernel-cost, generated_tokens, …)."""
    raw = load_sweeps_config().get("preset_options") or {}
    options = dict(raw.get(preset) or {})
    return options


def turboquant_sweep_configs() -> list[tuple[str, dict]]:
    """Backward-compatible alias for the original TurboQuant sweep grid."""
    return get_sweep_configs("turboquant")


def default_context_lengths() -> list[int]:
    from framework.config import load_model_config

    return list(load_model_config().get("context_lengths", [128, 256, 512]))


def build_sweep_jobs(
    context_lengths: list[int] | None = None,
    labels: list[str] | None = None,
    preset: str = "turboquant",
    skip_perplexity: bool = False,
    skip_throughput: bool = False,
    seeds: list[int] | None = None,
) -> list[EvalJobSpec]:
    lengths = context_lengths or default_context_lengths()
    sweep_configs = get_sweep_configs(preset)
    options = get_preset_options(preset)
    seed_values: list[int | None] = list(seeds) if seeds else [None]
    jobs: list[EvalJobSpec] = []
    for ctx, seed in [(c, s) for s in seed_values for c in lengths]:
        for label, cfg in sweep_configs:
            if labels and label not in labels:
                continue
            params = dict(cfg)
            name = params.pop("name")
            bitwidth = params.pop("bitwidth", None)
            stage = params.pop("stage", None)
            job_opts = {key: params.pop(key) for key in list(params) if key in JOB_OPTION_KEYS}
            job_opts = {**options, **job_opts}
            jobs.append(
                EvalJobSpec(
                    compressor=name,
                    context_length=ctx,
                    bitwidth=bitwidth,
                    stage=stage,
                    label=label,
                    skip_perplexity=skip_perplexity,
                    skip_throughput=skip_throughput,
                    compressor_kwargs=params,
                    run_reasoning=bool(job_opts.get("run_reasoning", False)),
                    run_kernel_cost=bool(job_opts.get("run_kernel_cost", False)),
                    run_memory_bandwidth=bool(job_opts.get("run_memory_bandwidth", False)),
                    generated_tokens=job_opts.get("generated_tokens"),
                    run_retrieval=bool(job_opts.get("run_retrieval", True)),
                    run_instruction_following=bool(job_opts.get("run_instruction_following", True)),
                    eval_seed=seed,
                )
            )
    return jobs


def filter_existing_jobs(
    jobs: list[EvalJobSpec],
    completed_stems: set[str],
) -> list[EvalJobSpec]:
    return [job for job in jobs if job.result_stem not in completed_stems]


def resolve_kpi_plan(spec: EvalJobSpec, modal_cfg: dict, collect_hw: bool) -> dict[str, Any]:
    """Decide which opt-in KPI passes actually run for one job and record why.

    Gating (``kpi_gating.skip_extra_passes_ctx_ge`` in the modal config) is an OOM
    workaround and is OFF by default, so every method gets the same KPI set. The returned
    dict is stored verbatim as ``payload["kpi_effective"]`` (audit S4).
    """
    hw_cfg = modal_cfg.get("hardware") or {}
    ctx = int(spec.context_length)
    gate = (modal_cfg.get("kpi_gating") or {}).get("skip_extra_passes_ctx_ge")
    gated = gate is not None and ctx >= int(gate)
    want_peak = bool(hw_cfg.get("collect_peak_memory", collect_hw))
    want_gpu = bool(hw_cfg.get("collect_gpu_utilization", collect_hw))
    plan = {
        "gating_skip_extra_passes_ctx_ge": gate,
        "gated": gated,
        "run_reasoning": bool(spec.run_reasoning) and not gated,
        "run_peak_memory": want_peak and not gated,
        "run_gpu_utilization": want_gpu and not gated,
        "include_baselines": not gated,
    }
    plan["skipped"] = [
        name
        for name, requested, effective in (
            ("reasoning", bool(spec.run_reasoning), plan["run_reasoning"]),
            ("peak_memory", want_peak, plan["run_peak_memory"]),
            ("gpu_utilization", want_gpu, plan["run_gpu_utilization"]),
            ("baselines", True, plan["include_baselines"]),
        )
        if requested and not effective
    ]
    return plan
