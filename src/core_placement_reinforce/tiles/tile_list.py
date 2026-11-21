from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from core_placement_reinforce.problem.tile_graph import COMPUTE_TILE_TYPE, TileGraph, build_tile_graph

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    from core_placement_reinforce.problem.problem_model import LayerGroup


@dataclass(frozen=True)
class TileProperties:
    baseline_router_id: int
    tile_name: str
    node_name: str
    node_type: str
    node_size: int
    node_depth: int
    tile_local_index: int
    outgoing_traffic_bytes: float
    incoming_traffic_bytes: float
    outgoing_tile_count: int
    incoming_tile_count: int

    def feature_values(self) -> list[float]:
        return [
            float(self.node_size),
            float(self.node_depth),
            float(self.tile_local_index),
            float(self.outgoing_traffic_bytes),
            float(self.incoming_traffic_bytes),
            float(self.outgoing_tile_count),
            float(self.incoming_tile_count),
        ]


@dataclass(frozen=True)
class Tile:
    graph_index: int
    properties: TileProperties


@dataclass(frozen=True)
class TileSortCriterion:
    read_sort_key: Callable[[TileProperties], str | int | float]
    descending: bool


class TileList:
    def __init__(
        self,
        *,
        tiles: list[Tile],
        traffic_bytes_from_tile_to_tile: npt.NDArray[np.float32],
        tile_graph: TileGraph,
    ) -> None:
        self.tiles = tiles
        self.traffic_bytes_from_tile_to_tile = traffic_bytes_from_tile_to_tile
        self.tile_graph = tile_graph

    @classmethod
    def from_layer_group(cls, group: LayerGroup) -> TileList:
        return cls.from_tile_graph(build_tile_graph(group))

    @classmethod
    def from_tile_graph(cls, tile_graph: TileGraph) -> TileList:
        traffic_bytes = tile_graph.traffic_bytes_from_tile_to_tile.astype(np.float32, copy=True)
        outgoing_traffic_bytes = traffic_bytes.sum(axis=1)
        incoming_traffic_bytes = traffic_bytes.sum(axis=0)
        outgoing_tile_counts = np.count_nonzero(traffic_bytes, axis=1)
        incoming_tile_counts = np.count_nonzero(traffic_bytes, axis=0)
        tiles = [
            Tile(
                graph_index=index,
                properties=TileProperties(
                    baseline_router_id=int(tile_graph.tile_baseline_router_ids[index]),
                    tile_name=tile_graph.tile_names[index],
                    node_name=tile_graph.tile_node_names[index],
                    node_type=tile_graph.tile_node_types[index],
                    node_size=int(tile_graph.tile_node_sizes[index]),
                    node_depth=int(tile_graph.tile_node_depths[index]),
                    tile_local_index=int(tile_graph.tile_local_indices[index]),
                    outgoing_traffic_bytes=float(outgoing_traffic_bytes[index]),
                    incoming_traffic_bytes=float(incoming_traffic_bytes[index]),
                    outgoing_tile_count=int(outgoing_tile_counts[index]),
                    incoming_tile_count=int(incoming_tile_counts[index]),
                ),
            )
            for index in range(tile_graph.tile_count)
        ]
        return cls(tiles=tiles, traffic_bytes_from_tile_to_tile=traffic_bytes, tile_graph=tile_graph)

    def copy_sorted_stably_by(self, criteria: Sequence[TileSortCriterion]) -> TileList:
        sorted_copy = copy.deepcopy(self)
        for criterion in reversed(criteria):
            sorted_copy.tiles.sort(
                key=lambda tile, read_sort_key=criterion.read_sort_key: read_sort_key(tile.properties),
                reverse=criterion.descending,
            )
        return sorted_copy

    def traffic_bytes_in_list_order(self) -> npt.NDArray[np.float32]:
        if not self.tiles:
            return np.empty((0, 0), dtype=np.float32)
        order = np.asarray([tile.graph_index for tile in self.tiles], dtype=np.int64)
        return self.traffic_bytes_from_tile_to_tile[np.ix_(order, order)].copy()

    def feature_matrix_in_list_order(self) -> npt.NDArray[np.float32]:
        if not self.tiles:
            return np.empty((0, 0), dtype=np.float32)
        return np.asarray([tile.properties.feature_values() for tile in self.tiles], dtype=np.float32)

    def list_indices_of_compute_tiles(self) -> list[int]:
        return [index for index, tile in enumerate(self.tiles) if tile.properties.node_type == COMPUTE_TILE_TYPE]
