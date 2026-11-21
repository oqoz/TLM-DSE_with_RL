from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class Hardware:
    grid_column_count: int
    grid_row_count: int
    core_router_ids: tuple[int, ...]
    dram_router_ids: tuple[int, ...]


@dataclass(frozen=True)
class TensorLayoutTransform:
    kind: str
    target_shape: tuple[int, ...] = ()
    permutation: tuple[int, ...] = ()


@dataclass(frozen=True)
class LogicalEdge:
    name: str
    source_node_name: str
    target_node_name: str
    tensor_name: str
    transforms: tuple[TensorLayoutTransform, ...] = ()


@dataclass(frozen=True)
class LogicalNode:
    name: str
    is_on_dram: bool
    reads_weights: bool
    einsum_equation: str
    partition_constraint_by_einsum_letter: Mapping[str, str]
    input_edge_names: tuple[str, ...]
    output_edge_names: tuple[str, ...]


@dataclass(frozen=True)
class NodePartition:
    router_ids: tuple[int, ...]
    piece_count_per_output_axis: tuple[int, ...]
    owner_group_key: str | None = None


@dataclass(frozen=True)
class LayerGroup:
    group_key: str
    node_by_name: Mapping[str, LogicalNode]
    edges: tuple[LogicalEdge, ...]
    tensor_shape_by_name: Mapping[str, tuple[int, ...]]
    compute_partition_by_node_name: Mapping[str, NodePartition]
    tensor_partition_by_node_name: Mapping[str, NodePartition]
