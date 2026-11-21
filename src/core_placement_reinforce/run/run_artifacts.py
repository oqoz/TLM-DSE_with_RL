from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core_placement_reinforce.environment.placement_environment import PlacementEnvironment
    from core_placement_reinforce.problem.tile_graph import TileGraph

PROJECT_ROOT = Path(__file__).resolve().parents[3]
UNTRACKED_CODE_DIRECTORIES = (PROJECT_ROOT / "src" / "core_placement_reinforce" / "problem" / "nettlm",)
GIT_TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class RunSpec:
    run_index: int
    seed: int
    run_directory: Path

    def as_json_object(self) -> dict[str, object]:
        return {"run_index": self.run_index, "seed": self.seed, "run_dir": str(self.run_directory)}


@dataclass(frozen=True)
class RunSummary:
    run_index: int
    seed: int
    run_directory: Path
    training_log_path: Path | None = None
    final_best_directory: Path | None = None
    trial_metadata_path: Path | None = None
    best_latency: float = math.inf
    best_objective: float = math.inf
    crashed: bool = False
    error: str | None = None

    def as_json_object(self) -> dict[str, object]:
        if self.crashed:
            return {
                "run_index": self.run_index,
                "seed": self.seed,
                "run_dir": str(self.run_directory),
                "crashed": True,
                "error": self.error,
            }
        return {
            "run_index": self.run_index,
            "seed": self.seed,
            "run_dir": str(self.run_directory),
            "training_log": None if self.training_log_path is None else str(self.training_log_path),
            "final_best_dir": None if self.final_best_directory is None else str(self.final_best_directory),
            "trial_metadata": None if self.trial_metadata_path is None else str(self.trial_metadata_path),
            "best_latency": self.best_latency,
            "best_objective": self.best_objective,
        }


@dataclass(frozen=True)
class RunMetadataInputs:
    batch_root: Path
    tile_graph: TileGraph
    environment: PlacementEnvironment
    config: dict[str, object]
    reproducibility: dict[str, object]
    run_specs: list[RunSpec]
    config_path: Path


@dataclass(frozen=True)
class TrialMetadataInputs:
    run_spec: RunSpec
    batch_root: Path
    shared_artifacts: dict[str, object]
    config: dict[str, object]
    reproducibility: dict[str, object]
    training_log_path: Path
    final_best_directory: Path | None
    best_latency: float
    best_objective: float


def run_git_command(arguments: list[str]) -> str | None:
    git_executable = shutil.which("git")
    if git_executable is None:
        return None
    try:
        completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [git_executable, *arguments],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def code_version() -> dict[str, object]:
    digest = hashlib.sha256()
    for root in UNTRACKED_CODE_DIRECTORIES:
        for path in sorted(root.rglob("*.py")) if root.is_dir() else ():
            digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
            digest.update(path.read_bytes())
    status = run_git_command(["status", "--porcelain", "--untracked-files=no"])
    return {
        "commit": run_git_command(["rev-parse", "HEAD"]),
        "tracked_changes": bool(status) if status is not None else None,
        "untracked_code_sha256": digest.hexdigest(),
    }


def write_indented_ascii_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def save_run_metadata(inputs: RunMetadataInputs) -> dict[str, object]:
    metadata_path = inputs.batch_root / "run_metadata.json"
    write_indented_ascii_json(
        metadata_path,
        {
            "group_key": inputs.tile_graph.group_key,
            "config_path": str(inputs.config_path),
            "config": inputs.config,
            "code": code_version(),
            "reproducibility": inputs.reproducibility,
            "hardware": {
                "grid_x": inputs.environment.grid_column_count,
                "grid_y": inputs.environment.grid_row_count,
                "core_router_ids": inputs.environment.core_router_ids,
                "dram_router_ids": inputs.environment.dram_router_ids,
            },
            "tile_names": inputs.tile_graph.tile_names,
            "tile_types": list(inputs.tile_graph.tile_node_types),
            "tile_depths": inputs.tile_graph.tile_node_depths,
            "compute_partitions": [list(partition) for partition in inputs.tile_graph.compute_partitions],
            "run_specs": [run_spec.as_json_object() for run_spec in inputs.run_specs],
        },
    )
    return {"run_metadata": str(metadata_path)}


def write_trial_metadata(inputs: TrialMetadataInputs) -> Path:
    metadata_path = inputs.run_spec.run_directory / "trial_metadata.json"
    write_indented_ascii_json(
        metadata_path,
        {
            "run_index": inputs.run_spec.run_index,
            "seed": inputs.run_spec.seed,
            "batch_root": str(inputs.batch_root),
            "run_dir": str(inputs.run_spec.run_directory),
            "config": inputs.config,
            "reproducibility": inputs.reproducibility,
            "shared_artifacts": inputs.shared_artifacts,
            "summary": {
                "training_log": str(inputs.training_log_path),
                "final_best_dir": (
                    str(inputs.final_best_directory) if inputs.final_best_directory is not None else None
                ),
                "best_latency": inputs.best_latency,
                "best_objective": inputs.best_objective,
            },
        },
    )
    return metadata_path


def best_run_summary(summaries: list[RunSummary]) -> RunSummary | None:
    return min(summaries, key=lambda summary: summary.best_latency, default=None)


def write_multi_run_summary(batch_root: Path, summaries: list[RunSummary]) -> Path:
    summary_path = batch_root / "multi_run_summary.json"
    best_summary = best_run_summary(summaries)
    write_indented_ascii_json(
        summary_path,
        {
            "batch_root": str(batch_root),
            "best_run": None if best_summary is None else best_summary.as_json_object(),
            "runs": [summary.as_json_object() for summary in sorted(summaries, key=lambda summary: summary.run_index)],
        },
    )
    return summary_path


def save_global_best(batch_root: Path, summaries: list[RunSummary]) -> Path | None:
    best_summary = best_run_summary(summaries)
    if best_summary is None or best_summary.final_best_directory is None:
        return None
    if not best_summary.final_best_directory.exists():
        return None
    destination = batch_root / "global_best"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(best_summary.final_best_directory, destination)
    return destination
