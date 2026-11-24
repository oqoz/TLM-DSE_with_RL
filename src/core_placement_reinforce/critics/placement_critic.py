from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from core_placement_reinforce.actors.rollout_batch import RolloutBatch

if TYPE_CHECKING:
    from collections.abc import Callable

    RolloutSampler = Callable[[int], RolloutBatch]


@dataclass(frozen=True)
class CriticSamples:
    rollout: RolloutBatch
    scaled_advantages: torch.Tensor
    sample_weights: torch.Tensor
    group_sizes: torch.Tensor
    evaluated_sample_count: int
    critic_statistics: dict[str, object]

    @property
    def has_free_samples(self) -> bool:
        return int(self.scaled_advantages.numel()) > self.evaluated_sample_count


class PlacementCritic(Protocol):
    def critic_samples(self, rollout: RolloutBatch, rewards: torch.Tensor, reward_scale: float) -> CriticSamples: ...

    def observe(self, rollout: RolloutBatch, rewards: torch.Tensor) -> None: ...

    def training_meta(self) -> dict[str, object]: ...


def concatenate_optional_tensors(first: torch.Tensor | None, second: torch.Tensor | None) -> torch.Tensor | None:
    if first is None or second is None:
        return None
    return torch.cat([first, second])


def concatenate_rollouts(first: RolloutBatch, second: RolloutBatch) -> RolloutBatch:
    return RolloutBatch(
        core_action_indices=torch.cat([first.core_action_indices, second.core_action_indices]),
        log_probabilities=torch.cat([first.log_probabilities, second.log_probabilities]),
        masks_before_each_step=torch.cat([first.masks_before_each_step, second.masks_before_each_step]),
        axis_cells=concatenate_optional_tensors(first.axis_cells, second.axis_cells),
        old_axis_probabilities=concatenate_optional_tensors(
            first.old_axis_probabilities, second.old_axis_probabilities
        ),
    )


def evaluated_samples_only(
    rollout: RolloutBatch, scaled_advantages: torch.Tensor, critic_statistics: dict[str, object]
) -> CriticSamples:
    sample_count = int(scaled_advantages.numel())
    return CriticSamples(
        rollout=rollout,
        scaled_advantages=scaled_advantages,
        sample_weights=torch.full((sample_count,), 1.0 / sample_count, dtype=torch.float64),
        group_sizes=torch.full((sample_count,), float(sample_count), dtype=torch.float64),
        evaluated_sample_count=sample_count,
        critic_statistics=critic_statistics,
    )


def centred_and_scaled(values: torch.Tensor, reward_scale: float) -> torch.Tensor:
    if reward_scale <= 0.0:
        return torch.zeros_like(values)
    return (values - values.mean()) / reward_scale
