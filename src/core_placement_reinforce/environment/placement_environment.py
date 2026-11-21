from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from core_placement_reinforce.problem.tile_graph import COMPUTE_TILE_TYPE, TENSOR_TILE_TYPE

if TYPE_CHECKING:
    from collections.abc import Sequence

    from core_placement_reinforce.problem.problem_model import Hardware
    from core_placement_reinforce.problem.tile_graph import TileGraph

MISPLACED_ROUTERS_SHOWN_IN_ERROR = 3


@dataclass(frozen=True)
class PlacementRecord:
    index: int
    expanded_id: str
    base_node_id: str
    tile_index: int
    resource_kind: str
    router_id: int
    x: int
    y: int
    source: str

    def as_json_object(self) -> dict[str, object]:
        return {
            "index": self.index,
            "expanded_id": self.expanded_id,
            "base_node_id": self.base_node_id,
            "tile_index": self.tile_index,
            "resource_kind": self.resource_kind,
            "router_id": self.router_id,
            "x": self.x,
            "y": self.y,
            "source": self.source,
        }


class PlacementEnvironment:
    def __init__(self, *, hardware: Hardware, tile_graph: TileGraph) -> None:
        self.hardware = hardware
        self.tile_graph = tile_graph
        self.grid_column_count = int(hardware.grid_column_count)
        self.grid_row_count = int(hardware.grid_row_count)
        self.core_router_ids = [int(router_id) for router_id in hardware.core_router_ids]
        self.dram_router_ids = [int(router_id) for router_id in hardware.dram_router_ids]
        self.core_router_id_set = set(self.core_router_ids)
        self.placement_index_by_tile_name = {name: index for index, name in enumerate(tile_graph.tile_names)}
        self.validate_hardware_and_tile_graph_describe_one_chip()

    def validate_hardware_and_tile_graph_describe_one_chip(self) -> None:
        compute_tile_count = len(self.tile_graph.compute_tile_indices)
        if compute_tile_count > len(self.core_router_ids):
            message = (
                f"cannot place {compute_tile_count} compute tiles on "
                f"{len(self.core_router_ids)} core routers without overlap; placement is "
                "injective. Add cores or choose a smaller layer group."
            )
            raise ValueError(message)
        dram_router_id_set = set(self.dram_router_ids)
        misplaced = [
            (tile_name, node_type, router_id)
            for tile_name, node_type, router_id in zip(
                self.tile_graph.tile_names,
                self.tile_graph.tile_node_types,
                self.tile_graph.tile_baseline_router_ids,
                strict=True,
            )
            if router_id not in (self.core_router_id_set if node_type == COMPUTE_TILE_TYPE else dram_router_id_set)
        ]
        if misplaced:
            shown = ", ".join(
                f"{tile_name}({node_type})→router {router_id}"
                for tile_name, node_type, router_id in misplaced[:MISPLACED_ROUTERS_SHOWN_IN_ERROR]
            )
            ellipsis = " ..." if len(misplaced) > MISPLACED_ROUTERS_SHOWN_IN_ERROR else ""
            message = (
                f"{len(misplaced)} baseline routers have the wrong resource type in the "
                f"hardware: {shown}{ellipsis}. Check that both use the same router id numbering."
            )
            raise ValueError(message)

    @property
    def baseline_placement(self) -> list[int]:
        return list(self.tile_graph.tile_baseline_router_ids)

    def core_action_indices_to_router_ids(self, action_indices: torch.Tensor) -> list[int]:
        router_ids: list[int] = []
        used_router_ids: set[int] = set()
        for action_index in torch.as_tensor(action_indices, dtype=torch.long).view(-1).tolist():
            if action_index < 0 or action_index >= len(self.core_router_ids):
                message = f"core action index out of range: {action_index}"
                raise ValueError(message)
            router_id = int(self.core_router_ids[action_index])
            if router_id in used_router_ids:
                message = f"core router chosen twice: {router_id}"
                raise ValueError(message)
            used_router_ids.add(router_id)
            router_ids.append(router_id)
        return router_ids

    def compose_placement(self, *, tile_names: Sequence[str], compute_router_ids: Sequence[int]) -> list[int]:
        if len(tile_names) != len(compute_router_ids):
            message = "tile_names and compute_router_ids have different lengths"
            raise ValueError(message)
        placement = self.baseline_placement
        used_router_ids: set[int] = set()
        for tile_name, router_id in zip(tile_names, compute_router_ids, strict=True):
            if router_id not in self.core_router_id_set:
                message = f"not a core router id: {router_id}"
                raise ValueError(message)
            if router_id in used_router_ids:
                message = f"router_id placed twice: {router_id}"
                raise ValueError(message)
            used_router_ids.add(router_id)
            placement[self.placement_index_by_tile_name[tile_name]] = int(router_id)
        return placement

    def placement_records(self, placement: Sequence[int]) -> list[PlacementRecord]:
        records: list[PlacementRecord] = []
        for index, router_id in enumerate(placement):
            base_node_id, local_index = self.tile_graph.tile_names[index].rsplit("_", 1)
            node_type = self.tile_graph.tile_node_types[index]
            records.append(
                PlacementRecord(
                    index=index,
                    expanded_id=f"{self.tile_graph.group_key}:{base_node_id}[{local_index}]",
                    base_node_id=base_node_id,
                    tile_index=int(local_index),
                    resource_kind="core" if node_type == COMPUTE_TILE_TYPE else "dram",
                    router_id=int(router_id),
                    x=int(router_id) % self.grid_column_count,
                    y=int(router_id) // self.grid_column_count,
                    source="baseline_fixed" if node_type == TENSOR_TILE_TYPE else "rl",
                )
            )
        return records
