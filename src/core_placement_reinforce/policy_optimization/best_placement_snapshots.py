from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from core_placement_reinforce.environment.placement_environment import PlacementEnvironment
    from core_placement_reinforce.problem.placement_problem_interface import PlacementEvaluator

SNAPSHOT_FILE_NAME = "snapshot.json"
FINAL_BEST_DIRECTORY_NAME = "final_best"


@dataclass(frozen=True)
class BestPlacementRecord:
    epoch: int
    latency: float
    objective: float
    reward: float
    placement_id: int
    placement: list[int]
    router_ids_in_actor_step_order: list[int]
    router_ids_in_simulator_input_order: list[int]


class BestPlacementSnapshotWriter:
    def __init__(
        self,
        *,
        run_directory: Path | None,
        environment: PlacementEnvironment,
        evaluator: PlacementEvaluator,
        batch_size: int,
        learnable_tile_names: list[str],
    ) -> None:
        self.run_directory = run_directory
        self.environment = environment
        self.evaluator = evaluator
        self.batch_size = batch_size
        self.learnable_tile_names = learnable_tile_names
        self.saved_snapshot_count = 0
        self.latest_snapshot_directory: Path | None = None

    def save(self, record: BestPlacementRecord) -> None:
        if self.run_directory is None:
            return
        self.saved_snapshot_count += 1
        snapshot_directory = self.run_directory / f"new_best_{self.saved_snapshot_count:03d}"
        snapshot_directory.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "saved_at_epoch": record.epoch,
            "evaluations_to_best": record.epoch * self.batch_size,
            "placement_id": record.placement_id,
            "save_count": self.saved_snapshot_count,
            "reward": record.reward,
            "latency": record.latency,
            "objective": record.objective,
            "tile_order": "actor_sorted",
            "learnable_tiles": self.learnable_tile_names,
            "router_ids_in_actor_step_order": record.router_ids_in_actor_step_order,
            "router_ids_in_simulator_input_order": record.router_ids_in_simulator_input_order,
            "placement": [
                placement_record.as_json_object()
                for placement_record in self.environment.placement_records(record.placement)
            ],
        }
        (snapshot_directory / SNAPSHOT_FILE_NAME).write_text(
            json.dumps(snapshot, ensure_ascii=True, indent=2), encoding="utf-8"
        )
        self.evaluator.write_placement_in_simulator_input_format(record.placement, snapshot_directory)
        self.latest_snapshot_directory = snapshot_directory

    def export_final_best(self) -> Path | None:
        if self.run_directory is None or self.latest_snapshot_directory is None:
            return None
        final_best_directory = self.run_directory / FINAL_BEST_DIRECTORY_NAME
        final_best_directory.mkdir(parents=True, exist_ok=True)
        for source_path in sorted(self.latest_snapshot_directory.iterdir()):
            if source_path.is_file():
                shutil.copy2(source_path, final_best_directory / source_path.name)
        return final_best_directory
