from __future__ import annotations

from typing import cast

import torch
from torch import nn

TRUNK_HIDDEN_WIDTH = 16
PARAMETER_BOUND_LEAK_SLOPE = 0.01
LOG_STANDARD_DEVIATION_MINIMUM = -5.0
LOG_STANDARD_DEVIATION_MAXIMUM = 2.0
HEAD_ORTHOGONAL_GAIN = 0.01
AXES_PER_TILE = 2
NORMAL_DISTRIBUTION_QUALIFIED_NAME = "torch.distributions.normal.Normal"


def leaky_clamp(
    value: torch.Tensor, lower_bound: float, upper_bound: float, leak_slope: float = PARAMETER_BOUND_LEAK_SLOPE
) -> torch.Tensor:
    clamped = value.clamp(lower_bound, upper_bound)
    return clamped + leak_slope * (value - clamped)


def initialize_linear_layer(layer: nn.Linear, orthogonal_gain: float) -> None:
    nn.init.constant_(layer.bias, 0.0)
    nn.init.orthogonal_(layer.weight, orthogonal_gain)


class GaussianTileDistributionNetwork(nn.Module):
    mean_range_per_axis: torch.Tensor

    def __init__(
        self,
        *,
        feature_count_per_tile: int,
        mean_range_x: float,
        mean_range_y: float,
        output_tile_count: int,
        input_tile_count: int,
    ) -> None:
        super().__init__()
        self.feature_count_per_tile = int(feature_count_per_tile)
        self.output_tile_count = int(output_tile_count)
        self.input_tile_count = int(input_tile_count)
        self.trunk_linear = nn.Linear(self.feature_count_per_tile * self.input_tile_count, TRUNK_HIDDEN_WIDTH)
        self.trunk_layer_norm = nn.LayerNorm(TRUNK_HIDDEN_WIDTH)
        self.mean_linear = nn.Linear(TRUNK_HIDDEN_WIDTH, self.output_tile_count * AXES_PER_TILE)
        self.log_standard_deviation_linear = nn.Linear(TRUNK_HIDDEN_WIDTH, self.output_tile_count * AXES_PER_TILE)
        self.register_buffer(
            "mean_range_per_axis", torch.tensor([float(mean_range_x), float(mean_range_y)], dtype=torch.float32)
        )
        nn.init.constant_(self.trunk_linear.bias, 0.0)
        nn.init.constant_(self.trunk_layer_norm.bias, 0.0)
        nn.init.orthogonal_(self.trunk_linear.weight, nn.init.calculate_gain("tanh"))
        initialize_linear_layer(self.mean_linear, HEAD_ORTHOGONAL_GAIN)
        initialize_linear_layer(self.log_standard_deviation_linear, HEAD_ORTHOGONAL_GAIN)

    def compute_tile_distribution(self, tile_features: torch.Tensor) -> torch.distributions.Normal:
        flattened_features = tile_features.reshape(1, self.input_tile_count * self.feature_count_per_tile)
        trunk_activation = torch.tanh(self.trunk_layer_norm.forward(self.trunk_linear.forward(flattened_features)))
        per_tile_axis_shape = (self.output_tile_count, AXES_PER_TILE)
        mean = (
            torch.tanh(self.mean_linear.forward(trunk_activation)).reshape(per_tile_axis_shape)
            * self.mean_range_per_axis
        )
        log_standard_deviation = leaky_clamp(
            self.log_standard_deviation_linear.forward(trunk_activation).reshape(per_tile_axis_shape),
            LOG_STANDARD_DEVIATION_MINIMUM,
            LOG_STANDARD_DEVIATION_MAXIMUM,
        )
        return torch.distributions.Normal(mean, log_standard_deviation.exp())


class RouterScoringNetwork(nn.Module):
    router_coordinates: torch.Tensor

    def __init__(
        self, tile_distribution_network: GaussianTileDistributionNetwork, router_coordinates: torch.Tensor
    ) -> None:
        super().__init__()
        self.tile_distribution_network = tile_distribution_network
        self.register_buffer("router_coordinates", router_coordinates)

    def compute_tile_distribution(self, tile_features: torch.Tensor) -> torch.distributions.Normal:
        return self.tile_distribution_network.compute_tile_distribution(tile_features)

    def compute_router_log_density_matrix(self, tile_features: torch.Tensor) -> torch.Tensor:
        distribution = self.compute_tile_distribution(tile_features)
        log_density_per_axis = cast("torch.Tensor", distribution.log_prob(self.router_coordinates.unsqueeze(1)))
        return log_density_per_axis.sum(-1).T
