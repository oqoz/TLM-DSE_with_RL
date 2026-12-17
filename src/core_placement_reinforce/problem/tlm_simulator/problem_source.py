from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from core_placement_reinforce.problem.tlm_simulator.case_reader import (
    read_case_hardware,
    read_case_layer_group,
    select_case_layer_group,
)
from core_placement_reinforce.problem.tlm_simulator.evaluator import (
    TlmSimulatorEvaluator,
    TlmSimulatorSettings,
    install_tlm_simulator_binary_with_cargo_if_missing,
)
from core_placement_reinforce.problem.tlm_simulator.json_values import read_json_object_file

if TYPE_CHECKING:
    from collections.abc import Mapping

    from core_placement_reinforce.problem.problem_model import Hardware, LayerGroup
    from core_placement_reinforce.problem.tile_graph import TileGraph

CASE_SETTING_KEY = "case"
GROUP_SETTING_KEY = "group"
BINARY_PATH_SETTING_KEY = "binary_path"


@dataclass(frozen=True)
class TlmSimulatorProblemSource:
    case_path: Path
    group_id: str
    binary_path: Path | None = None

    def hardware(self) -> Hardware:
        return read_case_hardware(read_json_object_file(self.case_path))

    def install_binary_with_cargo_if_missing(self) -> None:
        install_tlm_simulator_binary_with_cargo_if_missing(self.required_binary_path())

    def required_binary_path(self) -> Path:
        if self.binary_path is None:
            message = f"set {BINARY_PATH_SETTING_KEY} to the path of the tlm_sim binary"
            raise ValueError(message)
        return self.binary_path

    def layer_group(self) -> LayerGroup:
        return read_case_layer_group(select_case_layer_group(read_json_object_file(self.case_path), self.group_id))

    def evaluator(
        self, *, tile_graph: TileGraph, timeout_seconds: float, scratch_directory: Path | None
    ) -> TlmSimulatorEvaluator:
        return TlmSimulatorEvaluator(
            TlmSimulatorSettings(
                case_path=self.case_path,
                group_id=self.group_id,
                binary_path=self.required_binary_path(),
                tile_graph=tile_graph,
                timeout_seconds=timeout_seconds,
            ),
            scratch_directory,
        )


def read_requested_group_id(config: Mapping[str, object]) -> str | None:
    group_id = config.get(GROUP_SETTING_KEY)
    return None if group_id is None else str(group_id)


def build_tlm_simulator_problem_source_from_config(config: Mapping[str, object]) -> TlmSimulatorProblemSource:
    case_path = Path(str(config[CASE_SETTING_KEY])).resolve()
    binary_path = config.get(BINARY_PATH_SETTING_KEY)
    group_data = select_case_layer_group(read_json_object_file(case_path), read_requested_group_id(config))
    return TlmSimulatorProblemSource(
        case_path=case_path,
        group_id=str(group_data["id"]),
        binary_path=Path(str(binary_path)).resolve() if binary_path else None,
    )
