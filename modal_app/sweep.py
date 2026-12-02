"""
Launch parallel evaluation sweeps on Modal NVIDIA GPUs.

Usage:
  # One-time model download to Modal Volume (~3.2 GB)
  modal run modal_app/worker.py::ensure_model

  # Legacy Phase-5 presets (Qwen3-1.7B, ctx 128-512; results invalid per the Oct-2026 audit):
  # TurboQuant sweep (12 jobs: 4 configs × 3 context lengths)
  modal run --detach modal_app/sweep.py::main --preset turboquant

  # QJL sweep (3 jobs: 1 config × 3 context lengths)
  modal run --detach modal_app/sweep.py::main --preset qjl --output phase5_modal_qjl

  # RocketKV sweep (9 jobs: 3 configs × 3 context lengths)
  modal run --detach modal_app/sweep.py::main --preset rocketkv --output phase5_modal_rocketkv

  # Seeded sweep (C2 pilot): one job per config × ctx × seed
  modal run modal_app/sweep.py::main --preset c2_pilot --context-lengths 2048 --seeds 0,1,2 --sync

  # Clean grid (R13): budgets 2x/4x per method, seeds 0-7 and ctx 2048 from the preset; pass the
  # model via KV_MODEL_CONFIG / KV_MODAL_CONFIG (full runbook: docs/reproducibility/REPRODUCIBILITY.md §11)
  modal run --detach modal_app/sweep.py::main --preset c2_grid --output c2_grid

  # Subset sweep
  modal run --detach modal_app/sweep.py --preset rocketkv --context-lengths 128,512 --labels rocketkv_r50

  # Sync run — waits and writes merged JSON/CSV locally
  modal run modal_app/sweep.py::main --preset qjl --sync

  # Merge payloads already downloaded from the results volume
  modal run modal_app/sweep.py::merge_local --input-dir results/modal_volume
"""

from __future__ import annotations

from pathlib import Path

from modal_app.job_spec import (
    build_sweep_jobs,
    default_context_lengths,
    filter_existing_jobs,
    get_preset_axes,
    get_sweep_configs,
)
from modal_app.merge import load_payloads_from_directory, write_merged_reports
from modal_app.worker import app, eval_worker, eval_worker_batch, list_completed_jobs


def _model_family() -> str | None:
    from framework.config import load_model_config

    return (((load_model_config().get("compatibility") or {}).get("architecture")) or {}).get("family")


@app.local_entrypoint()
def main(
    context_lengths: str = "",
    labels: str = "",
    preset: str = "turboquant",
    sync: bool = False,
    resume: bool = True,
    no_resume: bool = False,
    skip_perplexity: bool = False,
    skip_throughput: bool = False,
    output: str = "phase5_modal_sweep",
    seeds: str = "",
    mla_cache: str = "",
    batch_by_seed: bool = False,
):
    axes = get_preset_axes(preset)
    lengths = (
        [int(item.strip()) for item in context_lengths.split(",") if item.strip()]
        if context_lengths.strip()
        else axes.get("context_lengths") or default_context_lengths()
    )
    seed_list = [int(item.strip()) for item in seeds.split(",") if item.strip()] or axes.get("seeds") or None
    label_filter = [item.strip() for item in labels.split(",") if item.strip()] or None
    sweep_configs = get_sweep_configs(preset)

    jobs = build_sweep_jobs(
        context_lengths=lengths,
        labels=label_filter,
        preset=preset,
        skip_perplexity=skip_perplexity,
        skip_throughput=skip_throughput,
        seeds=seed_list,
        mla_cache=mla_cache or None,
        model_family=_model_family(),
    )

    if resume and not no_resume:
        completed = set(list_completed_jobs.remote())
        jobs = filter_existing_jobs(jobs, completed)
        if not jobs:
            print("All jobs already complete on Modal results volume.")
            return

    job_dicts = [job.to_dict() for job in jobs]
    n_seeds = len(seed_list) if seed_list else 1
    print(
        f"Preset '{preset}': {len(sweep_configs)} configs × {len(lengths)} context lengths "
        f"× {n_seeds} seeds = {len(sweep_configs) * len(lengths) * n_seeds} total grid jobs."
    )
    print(f"Submitting {len(job_dicts)} eval jobs to Modal ({'sync' if sync else 'spawn'} mode).")

    if sync:
        if batch_by_seed:
            # One container per seed: all of that seed's configurations run in sequence.
            groups: dict[int, list[dict]] = {}
            for job in job_dicts:
                groups.setdefault(int(job.get("eval_seed") or 0), []).append(job)
            print(f"Batching by seed: {len(groups)} containers.")
            results = [item for batch in eval_worker_batch.map(list(groups.values())) for item in batch]
        else:
            results = list(eval_worker.map(job_dicts))
        ok = [item for item in results if item.get("status") == "ok"]
        errors = [item for item in results if item.get("status") == "error"]
        json_path, csv_path = write_merged_reports(ok, Path("results"), output)
        print(f"Merged {len(ok)} ok / {len(errors)} error jobs.")
        print(f"JSON: {json_path}")
        print(f"CSV:  {csv_path}")
        if errors:
            for item in errors:
                print(f"  ERROR {item.get('label')} ctx={item['job']['context_length']}: {item.get('error')}")
        return

    eval_worker.spawn_map(job_dicts)
    print(f"Spawned {len(job_dicts)} jobs on Modal GPUs.")
    from modal_app.settings import volume_names

    _, results_vol = volume_names()
    print(f"Results persist to volume: {results_vol}")
    print("Fetch locally: bash scripts/modal_fetch_results.sh")
    print("Or re-run with --sync after jobs finish to merge locally.")


@app.local_entrypoint()
def merge_local(
    input_dir: str = "results/modal_volume",
    output: str = "phase5_modal_sweep",
    label_prefixes: str = "",
):
    directory = Path(input_dir)
    prefixes = tuple(item.strip() for item in label_prefixes.split(",") if item.strip()) or None
    payloads = load_payloads_from_directory(directory, label_prefixes=prefixes)
    if not payloads:
        raise SystemExit(f"No job JSON payloads found under {directory}")
    json_path, csv_path = write_merged_reports(payloads, Path("results"), output)
    print(f"Merged {len(payloads)} payloads.")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
