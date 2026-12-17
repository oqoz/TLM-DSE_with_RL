from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from core_placement_reinforce.problem.problem_model import Hardware, LayerGroup
    from core_placement_reinforce.problem.tile_graph import TileGraph


@dataclass(frozen=True)
class SimulationResult:
    execution_time_ns: float
    stdout: str
    stderr: str
    returncode: int

    @property
    def successful(self) -> bool:
        return self.returncode == 0 and math.isfinite(self.execution_time_ns) and self.execution_time_ns >= 0.0


class PlacementEvaluator(Protocol):
    @property
    def scratch_directory(self) -> Path | None: ...

    def evaluate(self, placement: Sequence[int]) -> SimulationResult: ...

    def worker_factory(self) -> Callable[[Path | None], PlacementEvaluator]: ...

    def compute_router_ids_in_simulator_input_order(self, placement: Sequence[int]) -> list[int]: ...

    def write_placement_in_simulator_input_format(self, placement: Sequence[int], directory: Path) -> None: ...

    def close(self) -> None: ...


class PlacementProblemSource(Protocol):
    def hardware(self) -> Hardware: ...

    def layer_group(self) -> LayerGroup: ...

    def evaluator(
        self,
        *,
        tile_graph: TileGraph,
        timeout_seconds: float,
        scratch_directory: Path | None,
    ) -> PlacementEvaluator: ...
