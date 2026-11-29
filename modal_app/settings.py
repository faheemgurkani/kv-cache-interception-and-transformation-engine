"""Load Modal runtime settings from configs/modal.yaml."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_MODAL_CONFIG_NAME = Path("configs") / "modal.yaml"


def project_root() -> Path:
    """Resolve repo root in local dev and Modal container mounts."""
    for key in ("KV_PROJECT_ROOT", "PYTHONPATH"):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        for part in raw.split(":"):
            candidate = Path(part)
            if (candidate / DEFAULT_MODAL_CONFIG_NAME).exists():
                return candidate

    candidate = Path(__file__).resolve().parent.parent
    if (candidate / DEFAULT_MODAL_CONFIG_NAME).exists():
        return candidate

    code_mount = Path("/root/kv-cache-engine")
    if (code_mount / DEFAULT_MODAL_CONFIG_NAME).exists():
        return code_mount

    return candidate


PROJECT_ROOT = project_root()
DEFAULT_MODAL_CONFIG = PROJECT_ROOT / DEFAULT_MODAL_CONFIG_NAME


@lru_cache(maxsize=8)
def _load_modal_config_cached(config_path: str) -> dict:
    with Path(config_path).open() as handle:
        return yaml.safe_load(handle)


def load_modal_config(path: Path | str | None = None) -> dict:
    if path is None:
        raw = os.environ.get("KV_MODAL_CONFIG", "").strip()
        path = raw or DEFAULT_MODAL_CONFIG
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = project_root() / config_path
    return _load_modal_config_cached(str(config_path))


def gpu_spec(config: dict | None = None) -> str | list[str]:
    """Return Modal ``gpu=`` argument with fallbacks (see Modal GPU guide)."""
    cfg = config or load_modal_config()
    fallbacks = cfg.get("gpu_fallbacks") or [cfg.get("gpu", "a10g")]
    if len(fallbacks) == 1:
        return fallbacks[0]
    return fallbacks


def hardware_config(config: dict | None = None) -> dict:
    """Phase 10 hardware collection policy from ``configs/modal.yaml``."""
    cfg = config or load_modal_config()
    return cfg.get("hardware") or {}


def reference_gpu_label(config: dict | None = None) -> str:
    return hardware_config(config).get("reference_gpu", "NVIDIA A10G")


SOURCE_FILE = ".kv_model_source.json"


def check_model_source(source_file: Path, model_name: str, revision: str | None) -> None:
    """Refuse a model volume whose weights came from another checkpoint or HF revision.

    Volumes written before revision pinning carry no source file; they are rejected when a
    revision is configured, so stale weights are never used silently.
    """
    if revision is None:
        return
    if not source_file.exists():
        raise RuntimeError(
            f"Model volume has no {source_file.name}; cannot confirm {model_name}@{revision}. "
            "Recreate the volume with ensure_model."
        )
    recorded = json.loads(source_file.read_text())
    if recorded.get("model_name") != model_name or recorded.get("revision") != revision:
        raise RuntimeError(f"Model volume holds {recorded}, config wants {model_name}@{revision}")


def check_device_matches_reference(device_name: str, config: dict | None = None) -> None:
    """With ``hardware.require_reference_gpu``, fail unless the job landed on the reference GPU."""
    hw = hardware_config(config)
    if not hw.get("require_reference_gpu"):
        return
    expected = reference_gpu_label(config)
    if device_name != expected:
        raise RuntimeError(f"Job landed on {device_name!r}, reference GPU is {expected!r}")


def collect_hardware_metrics(config: dict | None = None) -> bool:
    hw = hardware_config(config)
    return bool(hw.get("collect_peak_memory", True) or hw.get("collect_gpu_utilization", True))


def modal_runtime_env(config: dict | None = None) -> dict[str, str]:
    """Environment stamped into the Modal CUDA image for hardware-aware eval."""
    cfg = config or load_modal_config()
    primary_gpu = cfg.get("gpu_fallbacks", [cfg.get("gpu", "a10g")])[0]
    env = {
        "KV_EXECUTION_PLATFORM": "modal",
        "KV_HARDWARE_PROFILE": reference_gpu_label(cfg),
        "MODAL_GPU_REQUEST": str(primary_gpu),
    }
    if collect_hardware_metrics(cfg):
        env["KV_COLLECT_HARDWARE_METRICS"] = "1"
    model_cfg = os.environ.get("KV_MODEL_CONFIG", "").strip()
    if model_cfg:
        env["KV_MODEL_CONFIG"] = model_cfg
    modal_cfg = os.environ.get("KV_MODAL_CONFIG", "").strip()
    if modal_cfg:
        env["KV_MODAL_CONFIG"] = modal_cfg
    assert_expected_modal_profile()
    from eval.reproducibility.manifest import collect_git_state

    git = collect_git_state(cwd=project_root())
    if git["sha"]:
        env["KV_GIT_SHA"] = git["sha"]
    if git["dirty"] is not None:
        env["KV_GIT_DIRTY"] = "1" if git["dirty"] else "0"
    if git["dirty"]:
        import sys

        print(
            f"[kvbench] WARNING: working tree is dirty ({git['dirty_file_count']} files, diff "
            f"{(git['diff_sha256'] or '')[:12]}); Modal runs the working tree, not commit "
            f"{(git['sha'] or '?')[:7]}. The job JSON records git_state.dirty=true.",
            file=sys.stderr,
        )
    if git["diff_sha256"]:
        env["KV_GIT_DIFF_SHA256"] = git["diff_sha256"]
    return env


def timeout_seconds(config: dict | None = None) -> int:
    cfg = config or load_modal_config()
    hours = int(cfg.get("timeout_hours", 4))
    return hours * 60 * 60


def secret_name(config: dict | None = None) -> str:
    cfg = config or load_modal_config()
    return cfg.get("secrets", {}).get("huggingface", "huggingface-secret")


def volume_names(config: dict | None = None) -> tuple[str, str]:
    cfg = config or load_modal_config()
    volumes = cfg.get("volumes", {})
    return (
        volumes.get("model", "kv-engine-qwen3"),
        volumes.get("results", "kv-engine-results"),
    )


REQUIRED_MODAL_PROFILE = "faheemgurkani"  # faheemgurkani@gmail.com; override with KV_MODAL_PROFILE


def active_modal_profile() -> str | None:
    """Profile the Modal CLI/SDK will use: $MODAL_PROFILE, else the ``active = true`` entry."""
    import tomllib

    env = os.environ.get("MODAL_PROFILE", "").strip()
    if env:
        return env
    path = Path(os.environ.get("MODAL_CONFIG_PATH", "") or Path.home() / ".modal.toml")
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    for name, section in data.items():
        if isinstance(section, dict) and section.get("active"):
            return name
    return None


def running_in_modal_container() -> bool:
    """True inside a Modal container, where there is no ~/.modal.toml to check.

    The image module (and therefore this guard) is imported again inside every container;
    the account was already enforced on the launching machine, so the guard must not run
    there (it previously failed every remote job with "Active Modal profile is None").
    """
    if os.environ.get("MODAL_IS_REMOTE") == "1" or os.environ.get("MODAL_TASK_ID"):
        return True
    try:
        import modal
    except ImportError:
        return False
    return not modal.is_local()


def assert_expected_modal_profile() -> None:
    """Refuse to launch Modal work from the wrong account (runs must use faheemgurkani)."""
    if running_in_modal_container():
        return
    required = os.environ.get("KV_MODAL_PROFILE", "").strip() or REQUIRED_MODAL_PROFILE
    active = active_modal_profile()
    if active != required:
        raise RuntimeError(
            f"Active Modal profile is {active!r}, expected {required!r}. "
            f"Run: .venv/bin/python -m modal profile activate {required}"
        )
