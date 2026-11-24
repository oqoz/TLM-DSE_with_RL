from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

import torch

from core_placement_reinforce.actors.tile_step_order import core_block_centre
from core_placement_reinforce.policy_network.prior_work_graph_network import (
    axis_softmax_of_densities,
    normalized_axis,
)
from core_placement_reinforce.policy_optimization.adam_step_optimizer import build_adam_step_optimizer
from core_placement_reinforce.policy_optimization.clipped_inner_epochs import (
    STANDARD_DEVIATION_EPSILON,
    InnerEpochMeasurement,
    read_inner_epoch_settings,
    run_inner_epochs,
)
from core_placement_reinforce.policy_optimization.clipped_surrogate_update_rules import (
    DEFAULT_CLIP_EPSILON,
    read_step_optimizer_settings,
)
from core_placement_reinforce.run_settings import read_float_setting

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.actors.sequential_masked_actor import SequentialMaskedActor
    from core_placement_reinforce.critics.placement_critic import CriticSamples, PlacementCritic
    from core_placement_reinforce.policy_optimization.policy_training_loop import PlacementCountsByTileName

logger = logging.getLogger(__name__)

PRIOR_WORK_DEFAULT_LEARNING_RATE = 1.0e-3
PRIOR_WORK_DEFAULT_INNER_EPOCH_COUNT = 16
REWARD_CLAMP_IN_STANDARD_DEVIATIONS = 10.0
AXIS_PROBABILITY_FLOOR = 1.0e-8
MINIMUM_SAMPLES_FOR_UNBIASED_STANDARD_DEVIATION = 2
HALF_CELL = 0.5


class AxisProbabilityActor(Protocol):
    def axis_probabilities(self) -> tuple[torch.Tensor, torch.Tensor]: ...

    def distribution_parameters(self) -> dict[str, dict[str, object]]: ...

    def parameters(self) -> Iterator[torch.nn.Parameter]: ...


def axis_probabilities_at_cells(actor: AxisProbabilityActor, axis_cells: torch.Tensor) -> torch.Tensor:
    probability_x, probability_y = actor.axis_probabilities()
    tiles = torch.arange(probability_x.shape[0])
    return torch.stack([probability_x[tiles, axis_cells[..., 0]], probability_y[tiles, axis_cells[..., 1]]], dim=-1)


def floored_log(probabilities: torch.Tensor) -> torch.Tensor:
    return torch.log(probabilities.clamp(min=AXIS_PROBABILITY_FLOOR))


def prior_work_surrogate(
    new_probabilities: torch.Tensor,
    old_probabilities: torch.Tensor,
    advantage: torch.Tensor,
    clip_epsilon_and_samples: tuple[float, CriticSamples],
) -> tuple[torch.Tensor, float]:
    clip_epsilon, samples = clip_epsilon_and_samples
    ratio = torch.exp(floored_log(new_probabilities) - floored_log(old_probabilities))
    weight = advantage.unsqueeze(-1)
    surrogate = torch.min(ratio * weight, torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * weight)
    if samples.has_free_samples:
        per_sample_surrogate = surrogate.mean(dim=1)
        loss = -(samples.sample_weights.to(surrogate.dtype).unsqueeze(-1) * per_sample_surrogate).sum()
    else:
        loss = -surrogate.mean(dim=(0, 1)).sum()
    clip_fraction = float(((ratio.detach() - 1.0).abs() > clip_epsilon).float().mean())
    return loss, clip_fraction


def core_cells_of_router_ids(core_router_ids: list[int], grid_column_count: int) -> torch.Tensor:
    routers = torch.tensor(core_router_ids, dtype=torch.long)
    return torch.stack([routers % grid_column_count, routers // grid_column_count], dim=1)


class SequentialActorAxisProbabilities:
    def __init__(self, actor: SequentialMaskedActor) -> None:
        self.actor = actor
        self.core_block_centre = core_block_centre(actor.core_router_ids, actor.grid_column_count)
        self.grid_axis_x = normalized_axis(actor.grid_column_count)
        self.grid_axis_y = normalized_axis(actor.grid_row_count)

    def axis_probabilities(self) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self.actor.router_scoring_network.tile_distribution_network.compute_tile_distribution(
            self.actor.tile_features
        )
        location = distribution.loc
        scale = distribution.scale
        probabilities: list[torch.Tensor] = []
        for axis, cell_count, grid_axis in (
            (0, self.actor.grid_column_count, self.grid_axis_x),
            (1, self.actor.grid_row_count, self.grid_axis_y),
        ):
            half_span = max((cell_count - 1) / 2.0, HALF_CELL)
            offset = self.core_block_centre[axis] - (cell_count - 1) / 2.0
            axis_location = (location[:, axis] + offset) / half_span
            axis_scale = scale[:, axis] / half_span
            probabilities.append(axis_softmax_of_densities(axis_location, axis_scale, grid_axis))
        return probabilities[0], probabilities[1]

    def distribution_parameters(self) -> dict[str, dict[str, object]]:
        return self.actor.distribution_parameters()

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        return self.actor.parameters()


class SequentialSamplerWithAxisCells:
    def __init__(self, axis_actor: SequentialActorAxisProbabilities) -> None:
        self.axis_actor = axis_actor
        self.core_cells = core_cells_of_router_ids(axis_actor.actor.core_router_ids, axis_actor.actor.grid_column_count)

    def sample_batch(self, batch_size: int) -> RolloutBatch:
        rollout = self.axis_actor.actor.sample_batch(batch_size)
        axis_cells = self.core_cells[rollout.core_action_indices]
        with torch.no_grad():
            old_axis_probabilities = axis_probabilities_at_cells(self.axis_actor, axis_cells)
        return replace(rollout, axis_cells=axis_cells, old_axis_probabilities=old_axis_probabilities)


class PriorWorkPerAxisUpdateRule:
    def __init__(
        self,
        *,
        optimizer_name: str,
        actor: AxisProbabilityActor,
        sample_batch: Callable[[int], RolloutBatch],
        settings: Mapping[str, object],
        critic: PlacementCritic,
    ) -> None:
        self.optimizer_name = optimizer_name
        self.actor = actor
        self.critic = critic
        self.parameters = list(actor.parameters())
        self.sample_batch = sample_batch
        self.step_optimizer_settings = read_step_optimizer_settings(settings, PRIOR_WORK_DEFAULT_LEARNING_RATE)
        self.inner_epoch_settings = read_inner_epoch_settings(settings, PRIOR_WORK_DEFAULT_INNER_EPOCH_COUNT)
        self.clip_epsilon = read_float_setting(settings, "clip_eps", DEFAULT_CLIP_EPSILON)
        self.step_optimizer = build_adam_step_optimizer(
            self.parameters, self.step_optimizer_settings.learning_rate, self.step_optimizer_settings.momentum
        )
        self.last_update_statistics: dict[str, object] = {
            "approx_kl": 0.0,
            "ppo_epochs_run": 0,
            "clip_fraction": 0.0,
        }

    def training_meta(self) -> dict[str, object]:
        return {
            "optimizer": self.optimizer_name,
            "lr": self.step_optimizer_settings.learning_rate,
            "momentum": self.step_optimizer_settings.momentum,
            "ppo_epochs": self.inner_epoch_settings.inner_epoch_count,
            "target_kl": self.inner_epoch_settings.target_kl,
            "grad_clip_norm": self.inner_epoch_settings.gradient_clip_norm,
            "clip_eps": self.clip_epsilon,
            **self.critic.training_meta(),
        }

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch:
        return self.sample_batch(batch_size)

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        if rollout.axis_cells is None or rollout.old_axis_probabilities is None:
            message = "update needs the axis cells of a sampled batch"
            raise RuntimeError(message)
        finite_reward_mask = torch.isfinite(rewards)
        if not bool(finite_reward_mask.all()):
            logger.warning(
                "dropping %d/%d non-finite rewards from this update (likely simulator failures)",
                int((~finite_reward_mask).sum()),
                rewards.numel(),
            )
            rollout = rollout.select_samples(finite_reward_mask)
            rewards = rewards[finite_reward_mask]
        if rewards.numel() < MINIMUM_SAMPLES_FOR_UNBIASED_STANDARD_DEVIATION:
            return 0.0
        samples = self.critic.critic_samples(rollout, rewards, float(rewards.std() + STANDARD_DEVIATION_EPSILON))
        self.critic.observe(rollout, rewards)
        axis_cells = cast("torch.Tensor", samples.rollout.axis_cells)
        old_probabilities = cast("torch.Tensor", samples.rollout.old_axis_probabilities)
        advantage = torch.clamp(
            samples.scaled_advantages.to(rewards.dtype),
            -REWARD_CLAMP_IN_STANDARD_DEVIATIONS,
            REWARD_CLAMP_IN_STANDARD_DEVIATIONS,
        ).unsqueeze(1)

        def measure_epoch() -> InnerEpochMeasurement:
            new_probabilities = axis_probabilities_at_cells(self.actor, axis_cells)
            log_ratio = (floored_log(new_probabilities) - floored_log(old_probabilities)).detach()
            loss, clip_fraction = prior_work_surrogate(
                new_probabilities, old_probabilities, advantage, (self.clip_epsilon, samples)
            )
            batch_log_ratio = log_ratio[: samples.evaluated_sample_count]
            return InnerEpochMeasurement(
                approximate_kl=float(((batch_log_ratio.exp() - 1.0) - batch_log_ratio).mean()),
                loss=loss,
                clip_fraction=clip_fraction,
            )

        outcome = run_inner_epochs(
            step_optimizer=self.step_optimizer,
            parameters=self.parameters,
            settings=self.inner_epoch_settings,
            measure_epoch=measure_epoch,
        )
        self.last_update_statistics = {
            "approx_kl": outcome.approximate_kl,
            "ppo_epochs_run": outcome.epochs_run,
            "clip_fraction": outcome.clip_fraction,
            **samples.critic_statistics,
        }
        return outcome.average_loss

    def epoch_statistics(self) -> dict[str, object]:
        return dict(self.last_update_statistics)

    def epoch_log_tail(self, update_index: int, placement_counts: PlacementCountsByTileName) -> dict[str, object]:
        del update_index
        return {"distribution": self.actor.distribution_parameters(), "placement_counts": placement_counts}
