from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from core_placement_reinforce.actors.rollout_batch import RolloutBatch
from core_placement_reinforce.actors.tile_step_order import copy_tiles_in_step_order, core_block_centre
from core_placement_reinforce.policy_network.gaussian_tile_distribution_network import (
    NORMAL_DISTRIBUTION_QUALIFIED_NAME,
    GaussianTileDistributionNetwork,
    RouterScoringNetwork,
)
from core_placement_reinforce.policy_network.prior_work_graph_network import (
    axis_softmax_of_densities,
    normalized_axis,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from core_placement_reinforce.tiles.tile_list import TileList

HALF_CELL = 0.5
ACTION_TENSOR_RANK = 2


def normalize_features_by_column_maximum(features: torch.Tensor) -> torch.Tensor:
    if features.numel() == 0:
        return features
    scale = features.abs().amax(dim=0, keepdim=True)
    scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    return features / scale


def build_router_coordinates_from_core_block_centre(
    core_router_ids: Sequence[int], grid_column_count: int
) -> tuple[torch.Tensor, float, float]:
    if not core_router_ids:
        return torch.empty((0, 2), dtype=torch.float32), 1.0, 1.0
    x_positions = [int(router_id % grid_column_count) for router_id in core_router_ids]
    y_positions = [int(router_id // grid_column_count) for router_id in core_router_ids]
    effective_x = float(max(x_positions) - min(x_positions))
    effective_y = float(max(y_positions) - min(y_positions))
    x_centre, y_centre = core_block_centre(core_router_ids, grid_column_count)
    coordinates = torch.tensor(
        [
            [float(x_position) - x_centre, float(y_position) - y_centre]
            for x_position, y_position in zip(x_positions, y_positions, strict=True)
        ],
        dtype=torch.float32,
    )
    return coordinates, effective_x / 2.0 + HALF_CELL, effective_y / 2.0 + HALF_CELL


class SequentialMaskedActor(nn.Module):
    tile_features: torch.Tensor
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
        tile_features = normalize_features_by_column_maximum(
            torch.tensor(self.tile_list.feature_matrix_in_list_order(), dtype=torch.float32)
        )
        self.register_buffer("tile_features", tile_features)
        self.compute_list_indices_in_step_order = self.tile_list.list_indices_of_compute_tiles()
        self.compute_tile_names_in_step_order = [
            self.tile_list.tiles[index].properties.tile_name for index in self.compute_list_indices_in_step_order
        ]
        self.core_router_ids = [int(router_id) for router_id in core_router_ids]
        self.grid_column_count = int(grid_column_count)
        self.grid_row_count = int(grid_row_count)
        if len(self.compute_list_indices_in_step_order) > len(self.core_router_ids):
            message = (
                f"cannot place {len(self.compute_list_indices_in_step_order)} compute tiles on "
                f"{len(self.core_router_ids)} core routers: no injection exists"
            )
            raise ValueError(message)
        router_coordinates, mean_range_x, mean_range_y = build_router_coordinates_from_core_block_centre(
            self.core_router_ids, self.grid_column_count
        )
        self.core_block_centre = core_block_centre(self.core_router_ids, self.grid_column_count)
        self.register_buffer("grid_axis_x", normalized_axis(self.grid_column_count))
        self.register_buffer("grid_axis_y", normalized_axis(self.grid_row_count))
        self.router_scoring_network = RouterScoringNetwork(
            GaussianTileDistributionNetwork(
                feature_count_per_tile=int(tile_features.shape[1]),
                mean_range_x=mean_range_x,
                mean_range_y=mean_range_y,
                output_tile_count=len(self.compute_list_indices_in_step_order),
                input_tile_count=len(self.tile_list.tiles),
            ),
            router_coordinates,
        )
        self.eval()

    @property
    def distribution_class_qualified_name(self) -> str:
        return NORMAL_DISTRIBUTION_QUALIFIED_NAME

    def router_log_density_matrix(self) -> torch.Tensor:
        return self.router_scoring_network.compute_router_log_density_matrix(self.tile_features)

    def axis_probabilities(self) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self.router_scoring_network.tile_distribution_network.compute_tile_distribution(
            self.tile_features
        )
        location = distribution.loc
        scale = distribution.scale
        probabilities: list[torch.Tensor] = []
        for axis, cell_count, grid_axis in (
            (0, self.grid_column_count, self.grid_axis_x),
            (1, self.grid_row_count, self.grid_axis_y),
        ):
            half_span = max((cell_count - 1) / 2.0, HALF_CELL)
            offset = self.core_block_centre[axis] - (cell_count - 1) / 2.0
            axis_location = (location[:, axis] + offset) / half_span
            axis_scale = scale[:, axis] / half_span
            probabilities.append(axis_softmax_of_densities(axis_location, axis_scale, grid_axis))
        return probabilities[0], probabilities[1]

    def sample_placements_from_router_scores(self, router_scores: torch.Tensor, batch_size: int) -> RolloutBatch:
        if batch_size <= 0:
            message = "batch_size must be at least 1"
            raise ValueError(message)
        if not self.compute_list_indices_in_step_order:
            return RolloutBatch(
                core_action_indices=torch.empty((batch_size, 0), dtype=torch.long),
                log_probabilities=router_scores.new_empty((batch_size, 0)),
                masks_before_each_step=torch.empty((batch_size, 0, router_scores.shape[1]), dtype=torch.bool),
            )
        batch_row_indices = torch.arange(batch_size)
        used_router_mask = torch.zeros((batch_size, router_scores.shape[1]), dtype=torch.bool)
        actions_per_step: list[torch.Tensor] = []
        log_probabilities_per_step: list[torch.Tensor] = []
        masks_per_step: list[torch.Tensor] = []
        for step in range(len(self.compute_list_indices_in_step_order)):
            tile_scores = router_scores[step].unsqueeze(0).expand(batch_size, -1)
            masks_per_step.append(used_router_mask)
            categorical = torch.distributions.Categorical(
                logits=tile_scores.masked_fill(used_router_mask, float("-inf"))
            )
            step_actions = cast("torch.Tensor", categorical.sample())
            actions_per_step.append(step_actions)
            log_probabilities_per_step.append(cast("torch.Tensor", categorical.log_prob(step_actions)))
            used_router_mask = used_router_mask.clone()
            used_router_mask[batch_row_indices, step_actions] = True
        return RolloutBatch(
            core_action_indices=torch.stack(actions_per_step, dim=1),
            log_probabilities=torch.stack(log_probabilities_per_step, dim=1),
            masks_before_each_step=torch.stack(masks_per_step, dim=1),
        )

    def sample_batch(self, batch_size: int) -> RolloutBatch:
        with torch.no_grad():
            return self.sample_placements_from_router_scores(self.router_log_density_matrix(), batch_size)

    def masked_step_scores(
        self, core_action_indices: torch.Tensor, masks_before_each_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        actions = torch.as_tensor(core_action_indices, dtype=torch.long)
        if actions.ndim != ACTION_TENSOR_RANK:
            message = "evaluate_batch expects a (batch, tile) action tensor"
            raise ValueError(message)
        if actions.shape[1] != len(self.compute_list_indices_in_step_order):
            message = "action tile count does not match the compute tile count"
            raise ValueError(message)
        router_scores = self.router_log_density_matrix()
        scores_per_step = router_scores.unsqueeze(0).expand(int(actions.shape[0]), -1, -1)
        return actions, scores_per_step.masked_fill(masks_before_each_step, float("-inf"))

    def evaluate_batch(self, core_action_indices: torch.Tensor, masks_before_each_step: torch.Tensor) -> torch.Tensor:
        actions, masked_scores = self.masked_step_scores(core_action_indices, masks_before_each_step)
        if actions.shape[1] == 0:
            return masked_scores.new_empty((int(actions.shape[0]), 0))
        return cast("torch.Tensor", torch.distributions.Categorical(logits=masked_scores).log_prob(actions))

    def evaluate_batch_with_log_probability_mass(
        self, core_action_indices: torch.Tensor, masks_before_each_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        actions, masked_scores = self.masked_step_scores(core_action_indices, masks_before_each_step)
        log_probability_mass = torch.log_softmax(masked_scores.double(), dim=-1)
        if actions.shape[1] == 0:
            return log_probability_mass.new_empty((int(actions.shape[0]), 0)), log_probability_mass
        return log_probability_mass.gather(-1, actions.unsqueeze(-1)).squeeze(-1), log_probability_mass

    def distribution_parameters(self) -> dict[str, dict[str, object]]:
        with torch.no_grad():
            distribution = self.router_scoring_network.tile_distribution_network.compute_tile_distribution(
                self.tile_features
            )
        location = distribution.loc
        scale = distribution.scale
        return {
            tile_name: {
                "loc": location[step].detach().cpu().tolist(),
                "scale": scale[step].detach().cpu().tolist(),
            }
            for step, tile_name in enumerate(self.compute_tile_names_in_step_order)
        }
