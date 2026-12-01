"""Modal GPU workers — one GPU container (configured type, see configs/modal_*.yaml) per evaluation job."""

from __future__ import annotations

import json
import traceback
from datetime import UTC, datetime
from pathlib import Path

import modal

from modal_app.image import MODEL_MOUNT, RESULTS_MOUNT, cuda_image, model_volume, results_volume
from modal_app.job_spec import EvalJobSpec, resolve_kpi_plan
from modal_app.settings import (
    SOURCE_FILE,
    check_device_matches_reference,
    check_model_source,
    gpu_spec,
    load_modal_config,
    reference_gpu_label,
    secret_name,
    timeout_seconds,
)

app = modal.App("kv-cache-engine-eval", image=cuda_image)

_HF_SECRET = modal.Secret.from_name(secret_name(), required_keys=["HF_TOKEN"])
_VOLUMES = {MODEL_MOUNT: model_volume, RESULTS_MOUNT: results_volume}


def _model_dir() -> Path:
    """Resolve volume-relative model directory from configs/model.yaml."""
    from framework.config import load_model_config

    local_path = load_model_config().get("local_path", "models/olmo2_1b")
    return Path(MODEL_MOUNT) / Path(local_path).name


def _ensure_model_weights() -> Path:
    """Download the configured HF model once into the persistent model volume."""
    from framework.config import load_model_config

    model_volume.reload()
    model_path = _model_dir()
    cfg = load_model_config()
    model_name = cfg.get("model_name", "allenai/OLMo-2-0425-1B")
    revision = cfg.get("revision")  # pinned HF commit; None = branch head (unpinned)
    marker = model_path / "config.json"
    source_file = model_path / SOURCE_FILE
    if marker.exists():
        check_model_source(source_file, model_name, revision)
        return model_path

    model_path.mkdir(parents=True, exist_ok=True)
    # Exact checkpoint files at the pinned commit, not a from_pretrained/save_pretrained round
    # trip: re-saving through a newer transformers rewrote the Gemma3 volume and changed what
    # loaded (2026-11-29). Multimodal wrappers (Qwen3.5) keep their config; ModelLayer loads
    # the text model from it.
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=model_name,
        revision=revision,
        local_dir=str(model_path),
        allow_patterns=MODEL_FILE_PATTERNS,
    )
    source_file.write_text(json.dumps({"model_name": model_name, "revision": revision}, indent=2))
    model_volume.commit()
    return model_path


@app.function(
    timeout=60 * 60,
    volumes=_VOLUMES,
    secrets=[_HF_SECRET],
)
def ensure_model() -> str:
    """One-time (or idempotent) model download into Modal Volume."""
    path = _ensure_model_weights()
    return str(path)


MODEL_FILE_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "LICENSE*"]


class WrongGPUError(RuntimeError):
    """The container's GPU is not the reference model; Modal retries in a fresh container."""


# A job that lands on the wrong GPU model fails before any work (seconds of GPU time) and is
# retried. single_use_containers gives every attempt a new container, re-rolling the device.
GPU_RETRIES = modal.Retries(max_retries=10, backoff_coefficient=1.0, initial_delay=1.0)


@app.function(
    gpu=gpu_spec(),
    timeout=timeout_seconds(),
    volumes=_VOLUMES,
    secrets=[_HF_SECRET],
    retries=GPU_RETRIES,
    single_use_containers=True,
)
def eval_worker(job: dict) -> dict:
    """Run one (compressor × context_length) evaluation on CUDA."""
    import gc

    import torch

    spec = EvalJobSpec.from_dict(job)
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        try:
            check_device_matches_reference(device_name, load_modal_config())
        except RuntimeError as exc:
            print(f"[gpu] {spec.result_stem}: {exc}; retrying in a new container")
            raise WrongGPUError(str(exc)) from exc
        print(f"[gpu] {spec.result_stem}: running on {device_name}")
    started_at = datetime.now(UTC).isoformat()
    runner = None
    model_layer = None

    try:
        model_volume.reload()
        results_volume.reload()

        from compressors.registry import get_compressor, seeded_compressor_kwargs
        from eval.hardware.profile import collect_hardware_profile, hardware_metrics_enabled
        from eval.runner import EvaluationRunner
        from framework.config import load_eval_config, load_model_config
        from framework.model import ModelLayer

        model_path = _ensure_model_weights()
        modal_cfg = load_modal_config()
        if spec.throughput_repeats:
            import os

            os.environ["KV_THROUGHPUT_REPEATS"] = str(int(spec.throughput_repeats))

        compressor = get_compressor(
            spec.compressor,
            **seeded_compressor_kwargs(spec.compressor, spec.get_compressor_kwargs(), spec.eval_seed),
        )

        model_layer = ModelLayer(model_path=model_path, mla_cache=spec.mla_cache)
        runner = EvaluationRunner(
            model_layer=model_layer,
            compressor=compressor,
            eval_config=load_eval_config(),
            model_config=load_model_config(),
        )
        hw_cfg = modal_cfg.get("hardware") or {}
        collect_hw = hardware_metrics_enabled()
        # Which opt-in passes run is decided (and recorded) by resolve_kpi_plan; gating is
        # OFF by default (audit S4) and only an explicit OOM workaround.
        kpi_effective = resolve_kpi_plan(spec, modal_cfg, collect_hw)
        run_reasoning = kpi_effective["run_reasoning"]
        run_peak = kpi_effective["run_peak_memory"]
        run_gpu_util = kpi_effective["run_gpu_utilization"]
        include_baselines = kpi_effective["include_baselines"]
        result = runner.run(
            spec.context_length,
            run_fidelity=spec.run_fidelity,
            run_behavior=spec.run_behavior,
            run_system=spec.run_system,
            run_perplexity=not spec.skip_perplexity,
            run_throughput=not spec.skip_throughput,
            run_retrieval=spec.run_retrieval,
            run_instruction_following=spec.run_instruction_following,
            run_ruler=spec.run_ruler,
            run_reasoning=run_reasoning,
            run_peak_memory=run_peak,
            run_gpu_utilization=run_gpu_util,
            run_kernel_cost=spec.run_kernel_cost,
            run_memory_bandwidth=spec.run_memory_bandwidth,
            collect_hardware_metrics=collect_hw,
            include_baselines=include_baselines,
            generated_tokens=spec.generated_tokens,
            eval_seed=int(spec.eval_seed or 0),
        )

        payload = result.to_dict()
        payload["label"] = spec.label
        payload["job"] = spec.to_dict()
        payload["kpi_effective"] = kpi_effective
        payload["model_name"] = load_model_config().get("model_name")
        payload["model_path"] = str(model_path)
        payload["model_revision"] = load_model_config().get("revision")
        payload["modal_gpu"] = gpu_spec(modal_cfg)
        payload["reference_gpu"] = reference_gpu_label(modal_cfg)
        if payload.get("hardware") is None:
            payload["hardware"] = collect_hardware_profile(
                runner.model_layer.device,
                configured_gpu=reference_gpu_label(modal_cfg),
                gpu_fallbacks=modal_cfg.get("gpu_fallbacks") or [modal_cfg.get("gpu", "a10g")],
                execution_platform="modal",
            ).to_dict()
        payload["started_at"] = started_at
        payload["finished_at"] = datetime.now(UTC).isoformat()
        payload["status"] = "ok"

        out_path = Path(RESULTS_MOUNT) / f"{spec.result_stem}.json"
        out_path.write_text(json.dumps(payload, indent=2))
        results_volume.commit()
        return payload

    except Exception as exc:  # noqa: BLE001 — persist failure for sweep resume
        error_payload = {
            "label": spec.label,
            "job": spec.to_dict(),
            "started_at": started_at,
            "finished_at": datetime.now(UTC).isoformat(),
            "status": "error",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        out_path = Path(RESULTS_MOUNT) / f"{spec.result_stem}.error.json"
        out_path.write_text(json.dumps(error_payload, indent=2))
        results_volume.commit()
        return error_payload
    finally:
        # Warm Modal containers reuse the process across .map inputs; without this,
        # a second ModelLayer load OOMs on A10G (~22GB) after the first job.
        try:
            if runner is not None and getattr(runner, "model_layer", None) is not None:
                model = getattr(runner.model_layer, "model", None)
                if model is not None:
                    try:
                        model.to("cpu")
                    except Exception:  # noqa: BLE001
                        pass
                    del model
                del runner.model_layer
            if model_layer is not None:
                model = getattr(model_layer, "model", None)
                if model is not None:
                    try:
                        model.to("cpu")
                    except Exception:  # noqa: BLE001
                        pass
                    del model
                del model_layer
            if runner is not None:
                del runner
        except Exception:  # noqa: BLE001
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:  # noqa: BLE001
                pass
            try:
                from quantizers.hadamard import _HADAMARD_MATRIX_CACHE

                _HADAMARD_MATRIX_CACHE.clear()
            except Exception:  # noqa: BLE001
                pass

@app.function(
    gpu=gpu_spec(),
    timeout=timeout_seconds(),
    volumes=_VOLUMES,
    secrets=[_HF_SECRET],
    retries=GPU_RETRIES,
    single_use_containers=True,
)
def eval_worker_batch(jobs: list[dict]) -> list[dict]:
    """Run several jobs in one container (``sweep.py --batch-by-seed``).

    Each job runs the unchanged ``eval_worker`` body in-process (same code path, same
    per-job result file and cleanup); only the container start and GPU check are shared.
    Meant for short FIDELITY-only presets (``h4_fidelity``), where container start would
    otherwise dominate the cost. A wrong GPU raises before any job and retries the batch.
    """
    import torch

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        try:
            check_device_matches_reference(device_name, load_modal_config())
        except RuntimeError as exc:
            print(f"[gpu] batch of {len(jobs)}: {exc}; retrying in a new container")
            raise WrongGPUError(str(exc)) from exc
    return [eval_worker.local(job) for job in jobs]


@app.function(volumes={RESULTS_MOUNT: results_volume})
def list_completed_jobs() -> list[str]:
    """Return result stems already stored on the results volume."""
    results_volume.reload()
    stems: list[str] = []
    for path in Path(RESULTS_MOUNT).glob("*.json"):
        if path.name.endswith(".error.json"):
            continue
        stems.append(path.stem)
    return sorted(stems)
