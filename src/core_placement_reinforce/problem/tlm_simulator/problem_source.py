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
    read_installed_tlm_simulator_revision,
)
from core_placement_reinforce.problem.tlm_simulator.json_values import read_json_object_file

if TYPE_CHECKING:
    from collections.abc import Mapping

    from core_placement_reinforce.problem.problem_model import Hardware, LayerGroup
    from core_placement_reinforce.problem.tile_graph import TileGraph

CASE_SETTING_KEY = "case"
GROUP_SETTING_KEY = "group"
SIMULATOR_REVISION_SETTING_KEY = "simulator_revision"


@dataclass(frozen=True)
class TlmSimulatorProblemSource:
    case_path: Path
    group_id: str
    binary_path: Path
    pinned_simulator_revision: str | None

    def hardware(self) -> Hardware:
        return read_case_hardware(read_json_object_file(self.case_path))

    def install_binary_with_cargo_if_missing(self) -> None:
        install_tlm_simulator_binary_with_cargo_if_missing(self.binary_path, self.pinned_simulator_revision)

    def installed_simulator_revision(self) -> str | None:
        return read_installed_tlm_simulator_revision(self.binary_path)

    def layer_group(self) -> LayerGroup:
        return read_case_layer_group(select_case_layer_group(read_json_object_file(self.case_path), self.group_id))

    def evaluator(
        self, *, tile_graph: TileGraph, timeout_seconds: float, scratch_directory: Path | None
    ) -> TlmSimulatorEvaluator:
        return TlmSimulatorEvaluator(
            TlmSimulatorSettings(
                case_path=self.case_path,
                group_id=self.group_id,
                binary_path=self.binary_path,
                tile_graph=tile_graph,
                timeout_seconds=timeout_seconds,
            ),
            scratch_directory,
        )


def read_requested_group_id(config: Mapping[str, object]) -> str | None:
    group_id = config.get(GROUP_SETTING_KEY)
    return None if group_id is None else str(group_id)


def build_tlm_simulator_problem_source_from_config(
    config: Mapping[str, object], binary_path: Path
) -> TlmSimulatorProblemSource:
    case_path = Path(str(config[CASE_SETTING_KEY])).resolve()
    group_data = select_case_layer_group(read_json_object_file(case_path), read_requested_group_id(config))
    pinned_simulator_revision = config.get(SIMULATOR_REVISION_SETTING_KEY)
    return TlmSimulatorProblemSource(
        case_path=case_path,
        group_id=str(group_data["id"]),
        binary_path=binary_path,
        pinned_simulator_revision=None if pinned_simulator_revision is None else str(pinned_simulator_revision),
    )
