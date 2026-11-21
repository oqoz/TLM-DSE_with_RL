from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from core_placement_reinforce.policy_optimization.best_placement_snapshots import (
    BestPlacementRecord,
    BestPlacementSnapshotWriter,
)
from core_placement_reinforce.policy_optimization.rollout_evaluation import EpisodeEvaluation, RolloutEvaluator
from core_placement_reinforce.policy_optimization.training_history import TrainingHistory
from core_placement_reinforce.run_settings import read_integer_setting

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.environment.placement_environment import PlacementEnvironment
    from core_placement_reinforce.problem.placement_problem_interface import PlacementEvaluator

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 64
DEFAULT_UPDATE_COUNT = 100
EVALUATION_COUNT_SEMANTICS = "one_per_sample_including_cache_hits_and_duplicates"

PlacementCountsByTileName = dict[str, dict[str, int]]


class PlacementActor(Protocol):
    @property
    def compute_tile_names_in_step_order(self) -> list[str]: ...

    @property
    def distribution_class_qualified_name(self) -> str: ...

    def distribution_parameters(self) -> dict[str, dict[str, object]]: ...


class PolicyUpdateRule(Protocol):
    def training_meta(self) -> dict[str, object]: ...

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch: ...

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float: ...

    def epoch_statistics(self) -> dict[str, object]: ...

    def epoch_log_tail(self, update_index: int, placement_counts: PlacementCountsByTileName) -> dict[str, object]: ...


@dataclass(frozen=True)
class TrainingLoopContext:
    actor: PlacementActor
    environment: PlacementEnvironment
    evaluator: PlacementEvaluator
    settings: Mapping[str, object]
    run_directory: Path | None
    log_prefix: str
    epoch_end_callback: Callable[[dict[str, object]], None] | None


@dataclass(frozen=True)
class BatchLatencySummary:
    latencies: list[float]
    valid_indices: list[int]
    valid_latencies: list[float]
    mean_latency: float | None
    max_latency: float | None
    best_index: int | None
    current_best_latency: float


def summarize_batch_latencies(evaluations: list[EpisodeEvaluation]) -> BatchLatencySummary:
    latencies = [evaluation.latency for evaluation in evaluations]
    valid_indices = [index for index, latency in enumerate(latencies) if math.isfinite(latency)]
    valid_latencies = [latencies[index] for index in valid_indices]
    best_index = min(valid_indices, key=latencies.__getitem__, default=None)
    return BatchLatencySummary(
        latencies=latencies,
        valid_indices=valid_indices,
        valid_latencies=valid_latencies,
        mean_latency=sum(valid_latencies) / len(valid_latencies) if valid_latencies else None,
        max_latency=max(valid_latencies, default=None),
        best_index=best_index,
        current_best_latency=latencies[best_index] if best_index is not None else float("inf"),
    )


def finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


class PolicyTrainingLoop:
    def __init__(self, context: TrainingLoopContext, update_rule: PolicyUpdateRule) -> None:
        self.context = context
        self.actor = context.actor
        self.environment = context.environment
        self.update_rule = update_rule
        self.batch_size = read_integer_setting(context.settings, "batch_size", DEFAULT_BATCH_SIZE)
        self.update_count = read_integer_setting(context.settings, "num_updates", DEFAULT_UPDATE_COUNT)
        episode_parallelism = max(1, read_integer_setting(context.settings, "episode_parallelism", 1))
        self.history = TrainingHistory()
        self.history.set_meta(
            {
                "dist_class": self.actor.distribution_class_qualified_name,
                "dist_fixed_kwargs": {},
                "tile_names": list(self.actor.compute_tile_names_in_step_order),
                "core_router_ids": list(self.environment.core_router_ids),
                "grid_x": int(self.environment.grid_column_count),
                "grid_y": int(self.environment.grid_row_count),
                "group_key": str(self.environment.tile_graph.group_key),
                "batch_size": int(self.batch_size),
                "num_updates": int(self.update_count),
                "evaluation_count_semantics": EVALUATION_COUNT_SEMANTICS,
                **update_rule.training_meta(),
            }
        )
        self.rollout_evaluator = RolloutEvaluator(context.evaluator, episode_parallelism)
        self.snapshot_writer = BestPlacementSnapshotWriter(
            run_directory=context.run_directory,
            environment=self.environment,
            evaluator=context.evaluator,
            batch_size=self.batch_size,
            learnable_tile_names=list(self.actor.compute_tile_names_in_step_order),
        )

    def compose_batch_placements(self, rollout: RolloutBatch) -> tuple[list[list[int]], PlacementCountsByTileName]:
        tile_names = self.actor.compute_tile_names_in_step_order
        placement_counts: PlacementCountsByTileName = {name: {} for name in tile_names}
        placements: list[list[int]] = []
        for actions in rollout.core_action_indices:
            compute_router_ids = self.environment.core_action_indices_to_router_ids(actions)
            for tile_name, router_id in zip(tile_names, compute_router_ids, strict=True):
                router_id_key = str(int(router_id))
                counts_for_tile = placement_counts[tile_name]
                counts_for_tile[router_id_key] = counts_for_tile.get(router_id_key, 0) + 1
            placements.append(
                self.environment.compose_placement(tile_names=tile_names, compute_router_ids=compute_router_ids)
            )
        return placements, placement_counts

    def router_ids_in_actor_step_order(self, placement: list[int]) -> list[int]:
        return [
            int(placement[self.environment.placement_index_by_tile_name[tile_name]])
            for tile_name in self.actor.compute_tile_names_in_step_order
        ]

    def train(self) -> None:
        best_latency = float("inf")
        best_objective = float("inf")
        for update_index in range(1, self.update_count + 1):
            rollout = self.update_rule.sample_rollout_batch(self.batch_size)
            placements, placement_counts = self.compose_batch_placements(rollout)
            evaluations = self.rollout_evaluator.evaluate_batch(placements)
            rewards = torch.tensor([evaluation.reward for evaluation in evaluations], dtype=torch.float32)
            loss = self.update_rule.update(rollout, rewards)
            summary = summarize_batch_latencies(evaluations)
            best_objective = min(best_objective, summary.current_best_latency)
            if summary.best_index is not None and summary.current_best_latency < best_latency:
                best_latency = summary.current_best_latency
                best_placement = evaluations[summary.best_index].placement
                self.snapshot_writer.save(
                    BestPlacementRecord(
                        epoch=update_index,
                        latency=summary.current_best_latency,
                        objective=summary.current_best_latency,
                        reward=float(evaluations[summary.best_index].reward),
                        placement_id=(update_index - 1) * self.batch_size + summary.best_index + 1,
                        placement=best_placement,
                        router_ids_in_actor_step_order=self.router_ids_in_actor_step_order(best_placement),
                        router_ids_in_simulator_input_order=(
                            self.context.evaluator.compute_router_ids_in_simulator_input_order(best_placement)
                        ),
                    )
                )
            epoch_log: dict[str, object] = {
                "epoch": update_index,
                "loss": float(loss),
                **self.update_rule.epoch_statistics(),
                "evaluation_count": len(evaluations),
                "evaluation_count_so_far": update_index * self.batch_size,
                "successful_evaluations": len(summary.valid_indices),
                "failed_evaluations": len(evaluations) - len(summary.valid_indices),
                "simulator_failures": list(self.rollout_evaluator.last_batch_failures),
                "batch_latencies": [finite_or_none(latency) for latency in summary.latencies],
                "mean_latency": summary.mean_latency,
                "best_latency": min(summary.valid_latencies, default=None),
                "max_latency": summary.max_latency,
                "best_latency_so_far": finite_or_none(best_latency),
                "mean_objective": summary.mean_latency,
                "best_objective": min(summary.valid_latencies, default=None),
                "max_objective": summary.max_latency,
                "best_objective_so_far": finite_or_none(best_objective),
                **self.update_rule.epoch_log_tail(update_index, placement_counts),
            }
            self.history.append_epoch(epoch_log)
            if not summary.valid_indices:
                message = (
                    f"all {len(evaluations)} simulator evaluations failed at update {update_index}; "
                    "see simulator_failures in training_log.json"
                )
                raise RuntimeError(message)
            self.run_epoch_end_callback(epoch_log)
            logger.info(
                "%supdate %d/%d, loss=%.4f, best_latency=%.2f, mean_latency=%.2f",
                self.context.log_prefix,
                update_index,
                self.update_count,
                float(loss),
                summary.current_best_latency,
                summary.mean_latency,
            )

    def run_epoch_end_callback(self, epoch_log: dict[str, object]) -> None:
        if self.context.epoch_end_callback is None:
            return
        try:
            self.context.epoch_end_callback(epoch_log)
        except Exception:
            logger.exception("%sepoch-end callback failed; training continues", self.context.log_prefix)

    def export_final_best(self) -> Path | None:
        return self.snapshot_writer.export_final_best()

    def shutdown(self) -> None:
        self.rollout_evaluator.shutdown()
