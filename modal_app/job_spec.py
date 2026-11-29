"""Evaluation job specifications for Modal parallel sweeps."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from modal_app.settings import project_root

SWEEPS_CONFIG_PATH = project_root() / "configs" / "modal_sweeps.yaml"
PRESET_ORDER = ("baseline", "turboquant", "qjl", "rocketkv")
NATIVE_MLA_UNSUPPORTED = ("qjl", "palu")
MLA_UNSUPPORTED = ("palu",)  # on either MLA cache
# Preset keys that are not eval flags: default grid axes used when the CLI passes none.
PRESET_AXIS_KEYS = ("context_lengths", "seeds")
JOB_OPTION_KEYS = (
    "run_reasoning",
    "run_kernel_cost",
    "run_memory_bandwidth",
    "generated_tokens",
    "run_retrieval",
    "run_instruction_following",
    "run_ruler",
    "run_fidelity",
    "run_behavior",
    "run_system",
    "throughput_repeats",
    "stem_tag",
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
    run_ruler: bool = False
    # Branch toggles and SYSTEM repeats for the cheap H2 (memory-only) and H6 (speed-only)
    # presets (amendment (c), 2026-11-29). ``stem_tag`` keeps their files apart from grid
    # jobs of the same configuration on the same results volume.
    run_fidelity: bool = True
    run_behavior: bool = True
    run_system: bool = True
    throughput_repeats: int | None = None
    stem_tag: str | None = None
    # Evaluation seed (context start document, synthetic-task RNG, compressor RNG via
    # compressors.registry.seeded_compressor_kwargs). None = legacy single-seed job (0).
    eval_seed: int | None = None
    # MLA models only (E4): "native" runs the engine on the native latent cache.
    mla_cache: str | None = None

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
        if self.mla_cache == "native":
            stem = f"{stem}_mlanative"
        if self.stem_tag:
            stem = f"{stem}_{self.stem_tag}"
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
    return {key: value for key, value in options.items() if key not in PRESET_AXIS_KEYS}


def get_preset_axes(preset: str) -> dict[str, list[int]]:
    """Default ``context_lengths`` / ``seeds`` a preset declares (R11 grid, 2026-11-29)."""
    raw = (load_sweeps_config().get("preset_options") or {}).get(preset) or {}
    return {key: [int(v) for v in raw[key]] for key in PRESET_AXIS_KEYS if raw.get(key)}


def resolve_per_context(params: dict[str, Any], context_length: int) -> dict[str, Any]:
    """Turn ``per_context: {param: fraction}`` into integer token budgets for one context.

    Matched nominal budgets (frozen design §5.1) keep L/2, L/4, L/8 tokens for eviction
    methods, so the absolute budget depends on the job's context length L.
    """
    out = dict(params)
    fractions = out.pop("per_context", None) or {}
    for key, fraction in fractions.items():
        out[key] = max(1, int(round(float(fraction) * int(context_length))))
    return out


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
    mla_cache: str | None = None,
    model_family: str | None = None,
) -> list[EvalJobSpec]:
    """Expand a preset into jobs. ``model_family="mla"`` skips Palu (no k_proj/v_proj to
    factorize); ``mla_cache="native"`` also skips QJL (framework/mla_native.py)."""
    lengths = context_lengths or default_context_lengths()
    sweep_configs = get_sweep_configs(preset)
    options = get_preset_options(preset)
    seed_values: list[int | None] = list(seeds) if seeds else [None]
    jobs: list[EvalJobSpec] = []
    for ctx, seed in [(c, s) for s in seed_values for c in lengths]:
        for label, cfg in sweep_configs:
            if labels and label not in labels:
                continue
            if mla_cache == "native" and cfg.get("name") in NATIVE_MLA_UNSUPPORTED:
                continue  # not defined on the native latent (framework/mla_native.py)
            if model_family == "mla" and cfg.get("name") in MLA_UNSUPPORTED:
                continue
            params = resolve_per_context(dict(cfg), ctx)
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
                    run_ruler=bool(job_opts.get("run_ruler", False)),
                    run_fidelity=bool(job_opts.get("run_fidelity", True)),
                    run_behavior=bool(job_opts.get("run_behavior", True)),
                    run_system=bool(job_opts.get("run_system", True)),
                    throughput_repeats=job_opts.get("throughput_repeats"),
                    stem_tag=job_opts.get("stem_tag"),
                    eval_seed=seed,
                    mla_cache=mla_cache,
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
