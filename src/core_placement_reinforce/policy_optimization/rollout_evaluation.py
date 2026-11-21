from __future__ import annotations

import os
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from core_placement_reinforce.problem.placement_problem_interface import PlacementEvaluator, SimulationResult

FAILURE_OUTPUT_TAIL_CHARACTERS = 4096
ROLLOUT_WORKER_EVALUATOR_KEY = "evaluator"
rollout_worker_evaluator_by_key: dict[str, PlacementEvaluator] = {}


@dataclass(frozen=True)
class EpisodeEvaluation:
    reward: float
    latency: float
    objective: float
    placement: list[int]


def initialize_rollout_worker(
    evaluator_factory: Callable[[Path | None], PlacementEvaluator], scratch_root: str | None
) -> None:
    worker_scratch_directory = None if scratch_root is None else Path(scratch_root) / f"slot_{os.getpid()}"
    rollout_worker_evaluator_by_key[ROLLOUT_WORKER_EVALUATOR_KEY] = evaluator_factory(worker_scratch_directory)


def evaluate_placement_in_rollout_worker(placement: list[int]) -> SimulationResult:
    evaluator = rollout_worker_evaluator_by_key.get(ROLLOUT_WORKER_EVALUATOR_KEY)
    if evaluator is None:
        message = "worker simulator not initialized"
        raise RuntimeError(message)
    return evaluator.evaluate(placement)


class RolloutEvaluator:
    def __init__(self, evaluator: PlacementEvaluator, episode_parallelism: int) -> None:
        self.evaluator = evaluator
        self.process_pool: ProcessPoolExecutor | None = None
        self.last_batch_failures: list[dict[str, object]] = []
        if episode_parallelism > 1:
            scratch_directory = evaluator.scratch_directory
            scratch_root = None if scratch_directory is None else str((scratch_directory / "episode_slots").resolve())
            self.process_pool = ProcessPoolExecutor(
                max_workers=episode_parallelism,
                initializer=initialize_rollout_worker,
                initargs=(evaluator.worker_factory(), scratch_root),
            )

    def evaluate_batch(self, placements: list[list[int]]) -> list[EpisodeEvaluation]:
        sample_indices_by_placement: dict[tuple[int, ...], list[int]] = {}
        for sample_index, placement in enumerate(placements):
            sample_indices_by_placement.setdefault(tuple(placement), []).append(sample_index)
        evaluations: list[EpisodeEvaluation | None] = [None] * len(placements)
        self.last_batch_failures = []

        def record(placement_key: tuple[int, ...], result: SimulationResult) -> None:
            latency = result.execution_time_ns if result.successful else float("inf")
            if not result.successful:
                self.last_batch_failures.append(
                    {
                        "sample_indices": sample_indices_by_placement[placement_key],
                        "placement": list(placement_key),
                        "returncode": result.returncode,
                        "stdout": result.stdout[-FAILURE_OUTPUT_TAIL_CHARACTERS:],
                        "stderr": result.stderr[-FAILURE_OUTPUT_TAIL_CHARACTERS:],
                    }
                )
            for sample_index in sample_indices_by_placement[placement_key]:
                evaluations[sample_index] = EpisodeEvaluation(
                    reward=-latency, latency=latency, objective=latency, placement=placements[sample_index]
                )

        if self.process_pool is None:
            for placement_key in sample_indices_by_placement:
                record(placement_key, self.evaluator.evaluate(list(placement_key)))
        else:
            placement_key_by_future: dict[Future[SimulationResult], tuple[int, ...]] = {
                self.process_pool.submit(evaluate_placement_in_rollout_worker, list(placement_key)): placement_key
                for placement_key in sample_indices_by_placement
            }
            for future in as_completed(placement_key_by_future):
                record(placement_key_by_future[future], future.result())
        return [evaluation for evaluation in evaluations if evaluation is not None]

    def shutdown(self) -> None:
        try:
            if self.process_pool is not None:
                self.process_pool.shutdown(wait=True, cancel_futures=False)
                self.process_pool = None
        finally:
            self.evaluator.close()
