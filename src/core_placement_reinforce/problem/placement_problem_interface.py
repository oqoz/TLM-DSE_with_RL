from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from core_placement_reinforce.problem.problem_model import Hardware, LayerGroup
    from core_placement_reinforce.problem.tile_graph import TileGraph

NETTLM_PROBLEM_SOURCE_MODULE = "core_placement_reinforce.problem.nettlm.nettlm_problem_source"
SIMULATOR_IS_TRUSTED_SETTING_KEY = "trusted"
DEFAULT_SIMULATOR_IS_TRUSTED = True
MODE_SUPPORTED_BY_UNTRUSTED_SIMULATOR = "tlm"
STOPS_ON_CACHE_MISS_SETTING_KEY = "cache_only"
DEFAULT_STOPS_ON_CACHE_MISS = False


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

    def create_shared_evaluation_resources_before_parallel_runs(self) -> None: ...

    def layer_group(self) -> LayerGroup: ...

    def evaluator(
        self,
        *,
        tile_graph: TileGraph,
        mode: str,
        timeout_seconds: float,
        scratch_directory: Path | None,
    ) -> PlacementEvaluator: ...


def load_placement_problem_source(config: Mapping[str, object]) -> PlacementProblemSource:
    try:
        module = importlib.import_module(NETTLM_PROBLEM_SOURCE_MODULE)
    except ModuleNotFoundError as error:
        message = f"the NetTLM problem needs {NETTLM_PROBLEM_SOURCE_MODULE}, which is not in this checkout"
        raise ModuleNotFoundError(message) from error
    build_problem_source = cast(
        "Callable[[Mapping[str, object]], PlacementProblemSource]",
        module.build_nettlm_problem_source_from_config,
    )
    return build_problem_source(config)
