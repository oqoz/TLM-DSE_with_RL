from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import cast

import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_FILE_NAME = "config.yaml"
ALLOWED_CONFIG_KEYS = frozenset(
    {
        "baseline_dir",
        "binary_path",
        "trusted",
        "cache_only",
        "sim_mode",
        "output_dir",
        "seed",
        "runs",
        "processors",
        "optimizer",
        "batch_size",
        "num_updates",
        "lr",
        "momentum",
        "clip_eps",
        "gspo_clip_eps",
        "tapo_clip_max",
        "tapo_clip_min",
        "ppo_epochs",
        "target_kl",
        "grad_clip_norm",
        "kl_delta",
        "kl_delta_max",
        "kl_delta_schedule",
        "inner_steps",
        "same_batch_estimator",
        "confidence_bound_standard_errors",
        "direction_rule",
        "alternating_half_batch_walk",
        "latency_critic",
        "latency_critic_free_samples",
        "sim_timeout",
    }
)
PATH_CONFIG_KEYS = ("baseline_dir", "binary_path", "output_dir")


def default_config_path() -> Path:
    return PROJECT_ROOT / DEFAULT_CONFIG_FILE_NAME


def resolve_path(base_directory: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_directory / path).resolve()


def load_run_config(config_path: Path) -> dict[str, object]:
    with config_path.resolve().open("r", encoding="utf-8") as handle:
        loaded = cast("object", yaml.safe_load(handle)) or {}
    if not isinstance(loaded, dict):
        message = f"{config_path} must hold a mapping at the top level"
        raise TypeError(message)
    normalized = {
        str(key): value for key, value in cast("dict[object, object]", loaded).items() if key in ALLOWED_CONFIG_KEYS
    }
    for key in PATH_CONFIG_KEYS:
        if normalized.get(key):
            normalized[key] = str(resolve_path(PROJECT_ROOT, str(normalized[key])))
    return normalized


def available_worker_budget() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    cpu_count = os.cpu_count()
    return max(1, 1 if cpu_count is None else cpu_count)


def resolve_processor_budget(*, requested_processor_count: int, run_count: int) -> int:
    available_processor_count = available_worker_budget()
    processor_count = available_processor_count if requested_processor_count <= 0 else requested_processor_count
    if processor_count > available_processor_count:
        logger.warning(
            "processors=%d requested but only %d available (CPU affinity); capping to %d",
            processor_count,
            available_processor_count,
            available_processor_count,
        )
        processor_count = available_processor_count
    if processor_count < run_count:
        logger.warning(
            "processors=%d < runs=%d: under one core per run, episode_parallelism falls back to 1",
            processor_count,
            run_count,
        )
    return max(1, processor_count)
