from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as torch_functional
from torch import nn

GRAPH_CONVOLUTION_HIDDEN_WIDTHS = (32, 16)
GRAPH_CONVOLUTION_INITIALIZATION_GAIN = 0.02
AXIS_HEAD_HIDDEN_WIDTH = 512
AXIS_HEAD_MEAN_RANGE = 1.0


def laplacian_propagation_matrix(traffic_bytes: torch.Tensor) -> torch.Tensor:
    peak = traffic_bytes.max()
    adjacency = traffic_bytes / peak if float(peak) > 0.0 else traffic_bytes.clone()
    neighbour_count = (adjacency != 0).sum(dim=1).to(adjacency.dtype)
    inverse_square_root = torch.where(neighbour_count > 0, neighbour_count.rsqrt(), torch.zeros_like(neighbour_count))
    laplacian = torch.diag(neighbour_count) - adjacency
    return inverse_square_root[:, None] * laplacian * inverse_square_root[None, :]


def prior_work_node_features(traffic_bytes: torch.Tensor) -> torch.Tensor:
    incoming_degree = (traffic_bytes != 0).sum(dim=0).to(traffic_bytes.dtype)
    outgoing_degree = (traffic_bytes != 0).sum(dim=1).to(traffic_bytes.dtype)
    mean_incoming_bytes = traffic_bytes.sum(dim=0) / incoming_degree.clamp(min=1.0)
    mean_outgoing_bytes = traffic_bytes.sum(dim=1) / outgoing_degree.clamp(min=1.0)
    is_compute = torch.ones_like(incoming_degree)
    features = torch.stack(
        [is_compute, incoming_degree, outgoing_degree, mean_incoming_bytes, mean_outgoing_bytes], dim=1
    )
    peak = features.max(dim=0, keepdim=True).values
    return torch.where(peak > 0.0, features / torch.where(peak > 0.0, peak, 1.0), features)


class GraphConvolution(nn.Module):
    def __init__(self, input_feature_count: int, output_feature_count: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_feature_count, output_feature_count))
        self.bias = nn.Parameter(torch.zeros(output_feature_count))
        nn.init.xavier_normal_(self.weight, gain=GRAPH_CONVOLUTION_INITIALIZATION_GAIN)

    def propagate(self, features: torch.Tensor, propagation: torch.Tensor) -> torch.Tensor:
        return propagation @ (features @ self.weight) + self.bias


class PriorWorkGraphEmbedding(nn.Module):
    node_features: torch.Tensor
    propagation: torch.Tensor

    def __init__(self, compute_traffic_bytes_in_step_order: torch.Tensor) -> None:
        super().__init__()
        node_features = prior_work_node_features(compute_traffic_bytes_in_step_order)
        self.register_buffer("node_features", node_features)
        self.register_buffer("propagation", laplacian_propagation_matrix(compute_traffic_bytes_in_step_order))
        widths = (int(node_features.shape[1]), *GRAPH_CONVOLUTION_HIDDEN_WIDTHS, 1)
        self.layers = nn.ModuleList(
            GraphConvolution(widths[index], widths[index + 1]) for index in range(len(widths) - 1)
        )

    def compute_tile_embedding(self) -> torch.Tensor:
        hidden = self.node_features
        for layer in self.layers:
            hidden = torch_functional.relu(cast("GraphConvolution", layer).propagate(hidden, self.propagation))
        return hidden.squeeze(-1)


class AxisGaussianHead(nn.Module):
    def __init__(self, tile_count: int) -> None:
        super().__init__()
        self.read_out = nn.Linear(tile_count, AXIS_HEAD_HIDDEN_WIDTH)
        self.mean_linear = nn.Linear(AXIS_HEAD_HIDDEN_WIDTH, tile_count)
        self.scale_linear = nn.Linear(AXIS_HEAD_HIDDEN_WIDTH, tile_count)
        for layer in (self.read_out, self.mean_linear, self.scale_linear):
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def compute_mean_and_scale(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = torch.tanh(self.read_out.forward(embedding))
        mean = torch.tanh(self.mean_linear.forward(hidden)) * AXIS_HEAD_MEAN_RANGE
        scale = torch.sqrt(torch_functional.softplus(self.scale_linear.forward(hidden)))
        return mean, scale


def normalized_axis(cell_count: int) -> torch.Tensor:
    if cell_count <= 1:
        return torch.zeros(max(cell_count, 0), dtype=torch.float32)
    return torch.linspace(-1.0, 1.0, cell_count, dtype=torch.float32)


def axis_softmax_of_densities(
    location: torch.Tensor, scale: torch.Tensor, axis_cell_centres: torch.Tensor
) -> torch.Tensor:
    log_density = cast(
        "torch.Tensor",
        torch.distributions.Normal(location.unsqueeze(1), scale.unsqueeze(1)).log_prob(axis_cell_centres.unsqueeze(0)),
    )
    return torch.softmax(log_density.exp(), dim=1)
