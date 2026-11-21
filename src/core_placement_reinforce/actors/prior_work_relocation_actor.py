from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import nn

from core_placement_reinforce.actors.rollout_batch import RolloutBatch
from core_placement_reinforce.actors.tile_step_order import (
    compute_traffic_bytes_in_step_order,
    copy_tiles_in_step_order,
    core_block_centre,
)
from core_placement_reinforce.policy_network.gaussian_tile_distribution_network import (
    NORMAL_DISTRIBUTION_QUALIFIED_NAME,
)
from core_placement_reinforce.policy_network.prior_work_graph_network import (
    AxisGaussianHead,
    PriorWorkGraphEmbedding,
    axis_softmax_of_densities,
    normalized_axis,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

    from core_placement_reinforce.tiles.tile_list import TileList

HALF_CELL = 0.5
EMPTY_CELL = 0
BLOCKED_CELL = -1
DIAMOND_WALK_DIRECTIONS = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def nearest_free_cell_on_diamond_walk(column: int, row: int, occupant_grid: npt.NDArray[np.int64]) -> tuple[int, int]:
    row_count, column_count = occupant_grid.shape
    for radius in range(1, row_count + column_count + 1):
        x = column
        y = row - radius
        for step_x, step_y in DIAMOND_WALK_DIRECTIONS:
            for _ in range(radius):
                x += step_x
                y += step_y
                if 0 <= x < column_count and 0 <= y < row_count and occupant_grid[y, x] == EMPTY_CELL:
                    return x, y
    message = "no free cell is left for a relocated tile"
    raise ValueError(message)


def relocate_drawn_cells_like_prior_work(
    drawn_cells: list[tuple[int, int]], blocked_grid: npt.NDArray[np.bool_]
) -> list[tuple[int, int]]:
    occupant_grid = np.where(blocked_grid, BLOCKED_CELL, EMPTY_CELL).astype(np.int64)
    final_cells = list(drawn_cells)
    waiting_tile_indices: list[int] = []
    for tile_index, (column, row) in enumerate(drawn_cells):
        if occupant_grid[row, column] == EMPTY_CELL:
            occupant_grid[row, column] = tile_index + 1
        else:
            waiting_tile_indices.append(tile_index)
    for tile_index in waiting_tile_indices:
        column, row = nearest_free_cell_on_diamond_walk(*drawn_cells[tile_index], occupant_grid)
        occupant_grid[row, column] = tile_index + 1
        final_cells[tile_index] = (column, row)
    return final_cells


class PriorWorkRelocationActor(nn.Module):
    grid_axis_x: torch.Tensor
    grid_axis_y: torch.Tensor

    def __init__(
        self,
        *,
        tile_list: TileList,
        core_router_ids: Sequence[int],
        grid_column_count: int,
        grid_row_count: int,
    ) -> None:
        super().__init__()
        self.tile_list = copy_tiles_in_step_order(tile_list)
        self.compute_list_indices_in_step_order = self.tile_list.list_indices_of_compute_tiles()
        self.compute_tile_names_in_step_order = [
            self.tile_list.tiles[index].properties.tile_name for index in self.compute_list_indices_in_step_order
        ]
        self.core_router_ids = [int(router_id) for router_id in core_router_ids]
        self.grid_column_count = int(grid_column_count)
        self.grid_row_count = int(grid_row_count)
        compute_tile_count = len(self.compute_list_indices_in_step_order)
        self.graph_embedding = PriorWorkGraphEmbedding(
            compute_traffic_bytes_in_step_order(self.tile_list, self.compute_list_indices_in_step_order)
        )
        self.head_x = AxisGaussianHead(compute_tile_count)
        self.head_y = AxisGaussianHead(compute_tile_count)
        self.register_buffer("grid_axis_x", normalized_axis(self.grid_column_count))
        self.register_buffer("grid_axis_y", normalized_axis(self.grid_row_count))
        self.core_block_centre = core_block_centre(self.core_router_ids, self.grid_column_count)
        self.blocked_grid = np.ones((self.grid_row_count, self.grid_column_count), dtype=bool)
        self.core_index_by_cell: dict[tuple[int, int], int] = {}
        for core_index, router_id in enumerate(self.core_router_ids):
            column, row = router_id % self.grid_column_count, router_id // self.grid_column_count
            self.blocked_grid[row, column] = False
            self.core_index_by_cell[column, row] = core_index
        self.eval()

    @property
    def distribution_class_qualified_name(self) -> str:
        return NORMAL_DISTRIBUTION_QUALIFIED_NAME

    def normalized_grid_distribution(self) -> torch.distributions.Normal:
        embedding = self.graph_embedding.compute_tile_embedding()
        mean_x, scale_x = self.head_x.compute_mean_and_scale(embedding)
        mean_y, scale_y = self.head_y.compute_mean_and_scale(embedding)
        return torch.distributions.Normal(
            torch.stack([mean_x, mean_y], dim=-1), torch.stack([scale_x, scale_y], dim=-1)
        )

    def axis_probabilities(self) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self.normalized_grid_distribution()
        location = distribution.loc
        scale = distribution.scale
        return (
            axis_softmax_of_densities(location[:, 0], scale[:, 0], self.grid_axis_x),
            axis_softmax_of_densities(location[:, 1], scale[:, 1], self.grid_axis_y),
        )

    def sample_batch(self, batch_size: int) -> RolloutBatch:
        with torch.no_grad():
            probability_x, probability_y = self.axis_probabilities()
            columns = cast("torch.Tensor", torch.distributions.Categorical(probability_x).sample((batch_size,)))
            rows = cast("torch.Tensor", torch.distributions.Categorical(probability_y).sample((batch_size,)))
            axis_cells = torch.stack([columns, rows], dim=-1)
            old_axis_probabilities = self.axis_probabilities_at(axis_cells)
        core_action_indices = torch.tensor(
            [
                [
                    self.core_index_by_cell[cell]
                    for cell in relocate_drawn_cells_like_prior_work(
                        [(int(column), int(row)) for column, row in sample.tolist()], self.blocked_grid
                    )
                ]
                for sample in axis_cells
            ],
            dtype=torch.long,
        )
        return RolloutBatch(
            core_action_indices=core_action_indices,
            log_probabilities=old_axis_probabilities.log().sum(dim=-1),
            masks_before_each_step=torch.zeros(
                (*core_action_indices.shape, len(self.core_router_ids)), dtype=torch.bool
            ),
            axis_cells=axis_cells,
            old_axis_probabilities=old_axis_probabilities,
        )

    def axis_probabilities_at(self, axis_cells: torch.Tensor) -> torch.Tensor:
        probability_x, probability_y = self.axis_probabilities()
        tiles = torch.arange(probability_x.shape[0])
        return torch.stack([probability_x[tiles, axis_cells[..., 0]], probability_y[tiles, axis_cells[..., 1]]], dim=-1)

    def distribution_parameters(self) -> dict[str, dict[str, object]]:
        with torch.no_grad():
            distribution = self.normalized_grid_distribution()
        location = distribution.loc.clone()
        scale = distribution.scale.clone()
        for axis, cell_count in ((0, self.grid_column_count), (1, self.grid_row_count)):
            half_span = max((cell_count - 1) / 2.0, HALF_CELL)
            location[:, axis] = location[:, axis] * half_span + (cell_count - 1) / 2.0 - self.core_block_centre[axis]
            scale[:, axis] *= half_span
        return {
            tile_name: {"loc": location[step].tolist(), "scale": scale[step].tolist()}
            for step, tile_name in enumerate(self.compute_tile_names_in_step_order)
        }
