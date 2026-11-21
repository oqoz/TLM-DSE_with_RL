from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from core_placement_reinforce.problem.traffic_plan import plan_traffic

if TYPE_CHECKING:
    import numpy.typing as npt

    from core_placement_reinforce.problem.problem_model import LayerGroup, LogicalEdge

COMPUTE_TILE_TYPE = "compute"
TENSOR_TILE_TYPE = "tensor"
MISSING_TILE_INDEX = -1


@dataclass(frozen=True)
class TileGraph:
    group_key: str
    traffic_bytes_from_tile_to_tile: npt.NDArray[np.float64]
    tile_names: list[str]
    tile_node_names: list[str]
    tile_node_types: list[str]
    tile_node_sizes: list[int]
    tile_node_depths: list[int]
    tile_local_indices: list[int]
    tile_baseline_router_ids: list[int]
    compute_partitions: list[tuple[str, int]]

    @property
    def tile_count(self) -> int:
        return len(self.tile_names)

    @property
    def compute_tile_indices(self) -> list[int]:
        return [index for index, node_type in enumerate(self.tile_node_types) if node_type == COMPUTE_TILE_TYPE]


@dataclass(frozen=True)
class NodePieces:
    tile_type: str
    router_ids: tuple[int, ...]


def collect_node_pieces(group: LayerGroup) -> dict[str, NodePieces]:
    pieces_by_node_name: dict[str, NodePieces] = {}
    for node_name, node in group.node_by_name.items():
        if not node.is_on_dram:
            pieces_by_node_name[node_name] = NodePieces(
                COMPUTE_TILE_TYPE, group.compute_partition_by_node_name[node_name].router_ids
            )
        elif not node.reads_weights:
            partition = group.tensor_partition_by_node_name.get(node_name)
            if partition is not None and partition.owner_group_key is None and partition.router_ids:
                pieces_by_node_name[node_name] = NodePieces(TENSOR_TILE_TYPE, partition.router_ids)
    weight_read_node_names = {node_name for node_name, node in group.node_by_name.items() if node.reads_weights}
    for edge in group.edges:
        if edge.source_node_name in weight_read_node_names:
            continue
        partition = group.tensor_partition_by_node_name.get(edge.source_node_name)
        if (
            edge.source_node_name not in pieces_by_node_name
            and partition is not None
            and partition.owner_group_key is not None
        ):
            pieces_by_node_name[edge.source_node_name] = NodePieces(TENSOR_TILE_TYPE, partition.router_ids)
    return pieces_by_node_name


def order_node_names(group: LayerGroup, pieces_by_node_name: dict[str, NodePieces]) -> list[str]:
    ordered_node_names = [
        node_name for node_name in group.compute_partition_by_node_name if node_name in pieces_by_node_name
    ]
    ordered_node_names += [
        node_name
        for node_name in group.tensor_partition_by_node_name
        if node_name in pieces_by_node_name and node_name not in ordered_node_names
    ]
    ordered_node_names += [node_name for node_name in pieces_by_node_name if node_name not in ordered_node_names]
    return ordered_node_names


@dataclass
class TileAttributeLists:
    tile_names: list[str] = field(default_factory=list)
    tile_node_names: list[str] = field(default_factory=list)
    tile_node_types: list[str] = field(default_factory=list)
    tile_node_sizes: list[int] = field(default_factory=list)
    tile_node_depths: list[int] = field(default_factory=list)
    tile_local_indices: list[int] = field(default_factory=list)
    tile_baseline_router_ids: list[int] = field(default_factory=list)
    compute_partitions: list[tuple[str, int]] = field(default_factory=list)
    tile_index_by_router_id_by_node_name: dict[str, dict[int, int]] = field(default_factory=dict)

    def add_node_tiles(self, node_name: str, pieces: NodePieces, node_depth: int) -> None:
        self.tile_index_by_router_id_by_node_name[node_name] = {
            int(router_id): len(self.tile_names) + local_index
            for local_index, router_id in enumerate(pieces.router_ids)
        }
        for local_index, router_id in enumerate(pieces.router_ids):
            self.tile_names.append(f"{node_name}_{local_index}")
            self.tile_node_names.append(node_name)
            self.tile_node_types.append(pieces.tile_type)
            self.tile_node_sizes.append(len(pieces.router_ids))
            self.tile_node_depths.append(node_depth)
            self.tile_local_indices.append(local_index)
            self.tile_baseline_router_ids.append(int(router_id))
            if pieces.tile_type == COMPUTE_TILE_TYPE:
                self.compute_partitions.append((node_name, local_index))


def accumulate_traffic_bytes_between_tiles(
    group: LayerGroup, edges: list[LogicalEdge], tiles: TileAttributeLists
) -> npt.NDArray[np.float64]:
    reader_edges_by_tensor_name: dict[str, list[tuple[str, str]]] = {}
    for edge in edges:
        reader_edges_by_tensor_name.setdefault(edge.tensor_name, []).append(
            (edge.source_node_name, edge.target_node_name)
        )
    traffic_bytes = np.zeros((len(tiles.tile_names), len(tiles.tile_names)), dtype=np.float64)
    for flow in plan_traffic(group).flows:
        linked_edges = reader_edges_by_tensor_name.get(flow.tensor_name, [])
        source_tile_index = find_tile_index(
            tiles.tile_index_by_router_id_by_node_name,
            [source for source, _ in linked_edges],
            flow.source_router_id,
        )
        if source_tile_index < 0:
            continue
        target_node_names = list(dict.fromkeys(target for _, target in linked_edges))
        for router_id in sorted(set(flow.recipient_router_ids)):
            recipient_tile_index = find_tile_index(
                tiles.tile_index_by_router_id_by_node_name, target_node_names, router_id
            )
            if recipient_tile_index >= 0:
                traffic_bytes[source_tile_index, recipient_tile_index] += float(flow.element_count)
    return traffic_bytes


def build_tile_graph(group: LayerGroup) -> TileGraph:
    pieces_by_node_name = collect_node_pieces(group)
    weight_read_node_names = {node_name for node_name, node in group.node_by_name.items() if node.reads_weights}
    edges = [edge for edge in group.edges if edge.source_node_name not in weight_read_node_names]
    depth_by_node_name = longest_path_depth_by_node_name(
        set(pieces_by_node_name), [(edge.source_node_name, edge.target_node_name) for edge in edges]
    )
    tiles = TileAttributeLists()
    for node_name in order_node_names(group, pieces_by_node_name):
        tiles.add_node_tiles(node_name, pieces_by_node_name[node_name], int(depth_by_node_name.get(node_name, 0)))
    return TileGraph(
        group_key=group.group_key,
        traffic_bytes_from_tile_to_tile=accumulate_traffic_bytes_between_tiles(group, edges, tiles),
        tile_names=tiles.tile_names,
        tile_node_names=tiles.tile_node_names,
        tile_node_types=tiles.tile_node_types,
        tile_node_sizes=tiles.tile_node_sizes,
        tile_node_depths=tiles.tile_node_depths,
        tile_local_indices=tiles.tile_local_indices,
        tile_baseline_router_ids=tiles.tile_baseline_router_ids,
        compute_partitions=tiles.compute_partitions,
    )


def find_tile_index(
    tile_index_by_router_id_by_node_name: dict[str, dict[int, int]], node_names: list[str], router_id: int
) -> int:
    for node_name in node_names:
        tile_index = tile_index_by_router_id_by_node_name.get(node_name, {}).get(router_id)
        if tile_index is not None:
            return tile_index
    return MISSING_TILE_INDEX


def longest_path_depth_by_node_name(node_names: set[str], edges: list[tuple[str, str]]) -> dict[str, int]:
    incoming_edge_count_by_node_name = dict.fromkeys(node_names, 0)
    successors_by_node_name: dict[str, list[str]] = {node_name: [] for node_name in node_names}
    for source, target in edges:
        incoming_edge_count_by_node_name.setdefault(target, 0)
        incoming_edge_count_by_node_name[target] += 1
        successors_by_node_name.setdefault(source, []).append(target)
        incoming_edge_count_by_node_name.setdefault(source, 0)
        successors_by_node_name.setdefault(target, [])
    queue = deque(sorted(node_name for node_name, count in incoming_edge_count_by_node_name.items() if count == 0))
    depth_by_node_name = dict.fromkeys(incoming_edge_count_by_node_name, 0)
    while queue:
        node_name = queue.popleft()
        for successor in successors_by_node_name.get(node_name, []):
            depth_by_node_name[successor] = max(depth_by_node_name.get(successor, 0), depth_by_node_name[node_name] + 1)
            incoming_edge_count_by_node_name[successor] -= 1
            if incoming_edge_count_by_node_name[successor] == 0:
                queue.append(successor)
    return depth_by_node_name
