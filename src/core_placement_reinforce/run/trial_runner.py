from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from core_placement_reinforce.environment.placement_environment import PlacementEnvironment
from core_placement_reinforce.policy_optimization.best_placement_snapshots import SNAPSHOT_FILE_NAME
from core_placement_reinforce.policy_optimization.optimizer_registry import build_actor_and_update_rule
from core_placement_reinforce.policy_optimization.policy_training_loop import PolicyTrainingLoop, TrainingLoopContext
from core_placement_reinforce.policy_optimization.training_history import TRAINING_LOG_FILE_NAME
from core_placement_reinforce.run.live_progress_log import LiveProgressLog
from core_placement_reinforce.run.reproducibility import configure_reproducibility
from core_placement_reinforce.run.run_artifacts import RunSpec, RunSummary, TrialMetadataInputs, write_trial_metadata
from core_placement_reinforce.run_settings import read_float_setting
from core_placement_reinforce.tiles.tile_list import TileList

if TYPE_CHECKING:
    from core_placement_reinforce.problem.placement_problem_interface import PlacementProblemSource

DEFAULT_SIMULATION_TIMEOUT_SECONDS = 300.0


@dataclass(frozen=True)
class TrialPayload:
    config: dict[str, object]
    problem_source: PlacementProblemSource
    batch_root: Path
    shared_artifacts: dict[str, object]
    run_spec: RunSpec


@dataclass(frozen=True)
class BestLatencyAndObjective:
    latency: float
    objective: float


def read_best_latency_and_objective(final_best_directory: Path | None) -> BestLatencyAndObjective:
    if final_best_directory is None or not (final_best_directory / SNAPSHOT_FILE_NAME).exists():
        return BestLatencyAndObjective(latency=math.inf, objective=math.inf)
    snapshot: object = json.loads((final_best_directory / SNAPSHOT_FILE_NAME).read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict):
        return BestLatencyAndObjective(latency=math.inf, objective=math.inf)
    return BestLatencyAndObjective(
        latency=read_float_setting(snapshot, "latency", math.inf),
        objective=read_float_setting(snapshot, "objective", math.inf),
    )


def run_trial(payload: TrialPayload) -> RunSummary:
    config = dict(payload.config)
    run_spec = payload.run_spec
    run_spec.run_directory.mkdir(parents=True, exist_ok=True)
    reproducibility = configure_reproducibility(run_spec.seed)
    torch.set_num_threads(1)
    tile_list = TileList.from_layer_group(payload.problem_source.layer_group())
    environment = PlacementEnvironment(hardware=payload.problem_source.hardware(), tile_graph=tile_list.tile_graph)
    actor_and_update_rule = build_actor_and_update_rule(tile_list=tile_list, environment=environment, settings=config)
    training_log_path = run_spec.run_directory / TRAINING_LOG_FILE_NAME
    final_best_directory: Path | None = None
    with tempfile.TemporaryDirectory(
        prefix=f"core_placement_run_{run_spec.run_index:03d}_seed_{run_spec.seed}_"
    ) as scratch_directory:
        evaluator = payload.problem_source.evaluator(
            tile_graph=tile_list.tile_graph,
            mode=str(config["sim_mode"]),
            timeout_seconds=read_float_setting(config, "sim_timeout", DEFAULT_SIMULATION_TIMEOUT_SECONDS),
            scratch_directory=Path(scratch_directory),
        )
        training_loop = PolicyTrainingLoop(
            TrainingLoopContext(
                actor=actor_and_update_rule.actor,
                environment=environment,
                evaluator=evaluator,
                settings=config,
                run_directory=run_spec.run_directory,
                log_prefix=f"run {run_spec.run_index:03d} seed {run_spec.seed}: ",
                epoch_end_callback=LiveProgressLog(run_spec.run_directory / "progress.jsonl"),
            ),
            actor_and_update_rule.update_rule,
        )
        try:
            training_loop.train()
        finally:
            try:
                training_loop.history.export(training_log_path)
                final_best_directory = training_loop.export_final_best()
            finally:
                training_loop.shutdown()
    best = read_best_latency_and_objective(final_best_directory)
    trial_metadata_path = write_trial_metadata(
        TrialMetadataInputs(
            run_spec=run_spec,
            batch_root=payload.batch_root,
            shared_artifacts=payload.shared_artifacts,
            config=config,
            reproducibility=reproducibility,
            training_log_path=training_log_path,
            final_best_directory=final_best_directory,
            best_latency=best.latency,
            best_objective=best.objective,
        )
    )
    return RunSummary(
        run_index=run_spec.run_index,
        seed=run_spec.seed,
        run_directory=run_spec.run_directory,
        training_log_path=training_log_path,
        final_best_directory=final_best_directory,
        trial_metadata_path=trial_metadata_path,
        best_latency=best.latency,
        best_objective=best.objective,
    )
