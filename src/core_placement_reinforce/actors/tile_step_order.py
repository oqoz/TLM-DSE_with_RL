from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from core_placement_reinforce.tiles.tile_list import TileList, TileProperties, TileSortCriterion

if TYPE_CHECKING:
    from collections.abc import Sequence


def read_node_type(properties: TileProperties) -> str:
    return properties.node_type


def read_node_depth(properties: TileProperties) -> int:
    return properties.node_depth


def read_incoming_traffic_bytes(properties: TileProperties) -> float:
    return properties.incoming_traffic_bytes


def read_outgoing_traffic_bytes(properties: TileProperties) -> float:
    return properties.outgoing_traffic_bytes


def read_node_name(properties: TileProperties) -> str:
    return properties.node_name


STEP_ORDER_CRITERIA = (
    TileSortCriterion(read_sort_key=read_node_type, descending=True),
    TileSortCriterion(read_sort_key=read_node_depth, descending=False),
    TileSortCriterion(read_sort_key=read_incoming_traffic_bytes, descending=True),
    TileSortCriterion(read_sort_key=read_outgoing_traffic_bytes, descending=True),
    TileSortCriterion(read_sort_key=read_node_name, descending=True),
)


def copy_tiles_in_step_order(tile_list: TileList) -> TileList:
    return tile_list.copy_sorted_stably_by(STEP_ORDER_CRITERIA)


def compute_traffic_bytes_in_step_order(tile_list: TileList, compute_list_indices: Sequence[int]) -> torch.Tensor:
    return torch.tensor(
        tile_list.traffic_bytes_in_list_order()[np.ix_(compute_list_indices, compute_list_indices)],
        dtype=torch.float32,
    )


def core_block_centre(core_router_ids: Sequence[int], grid_column_count: int) -> tuple[float, float]:
    if not core_router_ids:
        return 0.0, 0.0
    columns = [router_id % grid_column_count for router_id in core_router_ids]
    rows = [router_id // grid_column_count for router_id in core_router_ids]
    return (min(columns) + max(columns)) / 2.0, (min(rows) + max(rows)) / 2.0
