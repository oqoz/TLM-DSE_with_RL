from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from core_placement_reinforce.problem.nettlm.json_values import (
    as_integer,
    as_json_array,
    as_json_object,
    read_json_object_file,
)
from core_placement_reinforce.problem.nettlm.preset_case_reader import (
    preset_case_paths,
    read_group_key_of_layer_group,
    read_layer_group,
)
from core_placement_reinforce.problem.traffic_plan import plan_traffic

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy.typing as npt

    from core_placement_reinforce.problem.tile_graph import TileGraph
    from core_placement_reinforce.problem.traffic_plan import TrafficPlan

PICOSECONDS_PER_TIME_UNIT = {"ps": 1.0, "ns": 1.0e3, "us": 1.0e6, "ms": 1.0e9, "s": 1.0e12}
DEFAULT_MAC_UNITS_PER_CORE = 1024
NO_ENTITY = -1
DRAM_COMPONENT_TYPE = "dram"
NOC_CLOCK_KEY = "noc_clk_period"
NOP_CLOCK_KEY = "nop_clk_period"
CORE_CLOCK_KEY = "core_clk_period"
DRAM_CLOCK_KEY = "dram_clk_period"


def parse_clock_period_ps(text: str) -> int:
    stripped_text = text.strip()
    for unit in ("ps", "ns", "us", "ms", "s"):
        if stripped_text.endswith(unit):
            nanoseconds = float(stripped_text.removesuffix(unit).strip()) * PICOSECONDS_PER_TIME_UNIT[unit] / 1.0e3
            return int(nanoseconds * 1000.0 + 0.5)
    message = f"invalid clock period: {text!r}"
    raise ValueError(message)


def compute_delay_ps(operation_count: int, core_period_ps: int, mac_units_per_core: int) -> int:
    core_cycles_in_ps = int(float(core_period_ps) * float(operation_count) + 0.5)
    return int(float(core_cycles_in_ps) / float(mac_units_per_core) + 0.5)


@dataclass(frozen=True)
class LatencyCriticProblemData:
    grid_column_count: int
    grid_row_count: int
    router_is_dram: npt.NDArray[np.bool_]
    chiplet_column_of_x: npt.NDArray[np.int64]
    chiplet_row_of_y: npt.NDArray[np.int64]
    noc_period_ps: int
    nop_period_ps: int
    core_period_ps: int
    dram_period_ps: int
    compute_tile_count: int
    fixed_entity_router_ids: npt.NDArray[np.int64]
    entity_compute_finish_ps: npt.NDArray[np.int64]
    flow_source_entity: npt.NDArray[np.int64]
    flow_destination_entities: npt.NDArray[np.int64]
    flow_bytes: npt.NDArray[np.int64]
    core_router_ids: npt.NDArray[np.int64]

    @property
    def router_count(self) -> int:
        return self.grid_column_count * self.grid_row_count

    @property
    def entity_count(self) -> int:
        return self.compute_tile_count + len(self.fixed_entity_router_ids)

    def entity_routers_for_core_action_indices(
        self, core_action_indices: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.int64]:
        tile_routers = self.core_router_ids[core_action_indices]
        fixed_routers = np.broadcast_to(
            self.fixed_entity_router_ids, (core_action_indices.shape[0], len(self.fixed_entity_router_ids))
        )
        return np.ascontiguousarray(np.concatenate([tile_routers, fixed_routers], axis=1), dtype=np.int64)


def chiplet_index_of_each_cell(cuts: Sequence[int]) -> npt.NDArray[np.int64]:
    return np.asarray(
        [chiplet for chiplet, width in enumerate(cuts) for _ in range(int(width))],
        dtype=np.int64,
    )


@dataclass(frozen=True)
class HardwareDescription:
    grid_column_count: int
    grid_row_count: int
    router_is_dram: npt.NDArray[np.bool_]
    chiplet_column_of_x: npt.NDArray[np.int64]
    chiplet_row_of_y: npt.NDArray[np.int64]
    clock_periods_ps: dict[str, int]
    mac_units_per_core: int


def read_hardware_description(hardware_data: dict[str, object]) -> HardwareDescription:
    grid = as_json_object(hardware_data["grid_config"])
    grid_column_count = as_integer(grid["grid_x"])
    grid_row_count = as_integer(grid["grid_y"])
    component_types = [
        str(as_json_object(component)["type"]) for component in as_json_array(hardware_data["component_mapping"])
    ][: grid_column_count * grid_row_count]
    timing = as_json_object(hardware_data["timing_config"])
    chiplets = as_json_object(hardware_data["chiplet_config"])
    core_configuration = as_json_object(hardware_data.get("core_config", {}))
    return HardwareDescription(
        grid_column_count=grid_column_count,
        grid_row_count=grid_row_count,
        router_is_dram=np.asarray([kind == DRAM_COMPONENT_TYPE for kind in component_types], dtype=np.bool_),
        chiplet_column_of_x=chiplet_index_of_each_cell(
            [as_integer(width) for width in as_json_array(chiplets["cut_x"])]
        ),
        chiplet_row_of_y=chiplet_index_of_each_cell([as_integer(width) for width in as_json_array(chiplets["cut_y"])]),
        clock_periods_ps={name: parse_clock_period_ps(str(value)) for name, value in timing.items()},
        mac_units_per_core=as_integer(core_configuration.get("num_mac_units_per_core", DEFAULT_MAC_UNITS_PER_CORE)),
    )


def entity_index_by_router(
    plan: TrafficPlan, tile_graph: TileGraph, compute_tile_names_in_step_order: Sequence[str]
) -> tuple[dict[int, int], list[int]]:
    baseline_router_by_tile_name = dict(zip(tile_graph.tile_names, tile_graph.tile_baseline_router_ids, strict=True))
    entity_by_router = {
        int(baseline_router_by_tile_name[tile_name]): step_index
        for step_index, tile_name in enumerate(compute_tile_names_in_step_order)
    }
    fixed_routers = sorted(
        {
            int(router_id)
            for flow in plan.flows
            for router_id in (flow.source_router_id, *flow.recipient_router_ids)
            if int(router_id) not in entity_by_router
        }
    )
    tile_count = len(compute_tile_names_in_step_order)
    entity_by_router.update({router_id: tile_count + index for index, router_id in enumerate(fixed_routers)})
    return entity_by_router, fixed_routers


def entity_compute_finish_times_ps(
    plan: TrafficPlan, entity_by_router: dict[int, int], hardware: HardwareDescription
) -> npt.NDArray[np.int64]:
    core_period_ps = hardware.clock_periods_ps[CORE_CLOCK_KEY]
    finish_ps = np.zeros(len(entity_by_router), dtype=np.int64)
    operations_by_router: dict[int, int] = {}
    for operation in plan.compute_operations:
        router_id = int(operation.core_router_id)
        operations_by_router[router_id] = operations_by_router.get(router_id, 0) + int(
            operation.multiply_accumulate_count
        )
    for router_id, operation_count in operations_by_router.items():
        if operation_count > 0:
            finish_ps[entity_by_router[router_id]] = core_period_ps + compute_delay_ps(
                operation_count, core_period_ps, hardware.mac_units_per_core
            )
    return finish_ps


def flows_grouped_by_source_entity(
    plan: TrafficPlan, entity_by_router: dict[int, int]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    flow_entries = sorted(
        enumerate(plan.flows),
        key=lambda indexed_flow: (entity_by_router[int(indexed_flow[1].source_router_id)], indexed_flow[0]),
    )
    maximum_fanout = max((len(flow.recipient_router_ids) for flow in plan.flows), default=1)
    destination_entities = np.full((len(flow_entries), maximum_fanout), NO_ENTITY, dtype=np.int64)
    for flow_index, (_, flow) in enumerate(flow_entries):
        for destination_index, router_id in enumerate(flow.recipient_router_ids):
            destination_entities[flow_index, destination_index] = entity_by_router[int(router_id)]
    source_entities = np.asarray(
        [entity_by_router[int(flow.source_router_id)] for _, flow in flow_entries], dtype=np.int64
    )
    byte_counts = np.asarray([int(flow.element_count) for _, flow in flow_entries], dtype=np.int64)
    return source_entities, destination_entities, byte_counts


def build_latency_critic_problem_data(
    *,
    case_directory: Path,
    tile_graph: TileGraph,
    compute_tile_names_in_step_order: Sequence[str],
    core_router_ids: Sequence[int],
) -> LatencyCriticProblemData:
    case_paths = preset_case_paths(case_directory)
    layer_group_data = read_json_object_file(case_paths.layer_group_path)
    plan = plan_traffic(
        read_layer_group(
            layer_group_data,
            read_json_object_file(case_paths.lp_sm_path),
            read_group_key_of_layer_group(layer_group_data),
        )
    )
    hardware = read_hardware_description(read_json_object_file(case_paths.hardware_path))
    entity_by_router, fixed_routers = entity_index_by_router(plan, tile_graph, compute_tile_names_in_step_order)
    source_entities, destination_entities, byte_counts = flows_grouped_by_source_entity(plan, entity_by_router)
    return LatencyCriticProblemData(
        grid_column_count=hardware.grid_column_count,
        grid_row_count=hardware.grid_row_count,
        router_is_dram=hardware.router_is_dram,
        chiplet_column_of_x=hardware.chiplet_column_of_x,
        chiplet_row_of_y=hardware.chiplet_row_of_y,
        noc_period_ps=hardware.clock_periods_ps[NOC_CLOCK_KEY],
        nop_period_ps=hardware.clock_periods_ps[NOP_CLOCK_KEY],
        core_period_ps=hardware.clock_periods_ps[CORE_CLOCK_KEY],
        dram_period_ps=hardware.clock_periods_ps[DRAM_CLOCK_KEY],
        compute_tile_count=len(compute_tile_names_in_step_order),
        fixed_entity_router_ids=np.asarray(fixed_routers, dtype=np.int64),
        entity_compute_finish_ps=entity_compute_finish_times_ps(plan, entity_by_router, hardware),
        flow_source_entity=source_entities,
        flow_destination_entities=destination_entities,
        flow_bytes=byte_counts,
        core_router_ids=np.asarray([int(router_id) for router_id in core_router_ids], dtype=np.int64),
    )
