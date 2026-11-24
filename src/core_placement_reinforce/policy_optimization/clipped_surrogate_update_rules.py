from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from core_placement_reinforce.policy_optimization.adam_step_optimizer import build_adam_step_optimizer
from core_placement_reinforce.policy_optimization.clipped_inner_epochs import (
    DEFAULT_INNER_EPOCH_COUNT,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MOMENTUM,
    STANDARD_DEVIATION_EPSILON,
    InnerEpochMeasurement,
    read_inner_epoch_settings,
    run_inner_epochs,
    warn_and_drop_non_finite_rewards,
)
from core_placement_reinforce.run_settings import read_float_setting

if TYPE_CHECKING:
    from collections.abc import Mapping

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.actors.sequential_masked_actor import SequentialMaskedActor
    from core_placement_reinforce.critics.placement_critic import CriticSamples, PlacementCritic
    from core_placement_reinforce.policy_optimization.policy_training_loop import PlacementCountsByTileName

DEFAULT_CLIP_EPSILON = 0.1
DEFAULT_SEQUENCE_CLIP_EPSILON = 0.02
DEFAULT_TRAJECTORY_CLIP_MAXIMUM = 0.1
DEFAULT_TRAJECTORY_CLIP_MINIMUM = 0.02


def per_step_clipped_objective(ratio: torch.Tensor, advantage: torch.Tensor, clip_epsilon: float) -> torch.Tensor:
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantage
    return torch.min(unclipped, clipped)


def per_step_clipped_surrogate(ratio: torch.Tensor, advantage: torch.Tensor, clip_epsilon: float) -> torch.Tensor:
    return -per_step_clipped_objective(ratio, advantage, clip_epsilon).mean()


def critic_weighted_loss(elementwise_objective: torch.Tensor, samples: CriticSamples) -> torch.Tensor:
    if not samples.has_free_samples:
        return -elementwise_objective.mean()
    per_sample_objective = (
        elementwise_objective if elementwise_objective.ndim == 1 else elementwise_objective.mean(dim=1)
    )
    return -(samples.sample_weights.to(per_sample_objective.dtype) * per_sample_objective).sum()


def sequence_clipped_objective(
    new_log_probabilities: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantage: torch.Tensor,
    clip_epsilon: float,
) -> tuple[torch.Tensor, float]:
    sequence_log_ratio = (new_log_probabilities - old_log_probabilities).mean(dim=1, keepdim=True)
    ratio = torch.exp(sequence_log_ratio.detach() + new_log_probabilities - new_log_probabilities.detach())
    sequence_ratio = torch.exp(sequence_log_ratio.detach())
    clip_fraction = float(((sequence_ratio - 1.0).abs() > clip_epsilon).float().mean())
    return per_step_clipped_objective(ratio, advantage, clip_epsilon), clip_fraction


def trajectory_clip_schedule(step_count: int, clip_maximum: float, clip_minimum: float) -> torch.Tensor:
    if step_count == 1:
        return torch.tensor([clip_maximum], dtype=torch.float64)
    inverse_root = torch.arange(1, step_count + 1, dtype=torch.float64).rsqrt()
    last_inverse_root = inverse_root[-1]
    return clip_minimum + (clip_maximum - clip_minimum) * (inverse_root - last_inverse_root) / (1.0 - last_inverse_root)


def trajectory_clipped_objective(
    new_log_probabilities: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantage: torch.Tensor,
    clip_bounds: tuple[float, float],
) -> tuple[torch.Tensor, float]:
    clip_maximum, clip_minimum = clip_bounds
    step_count = new_log_probabilities.shape[1]
    position = torch.arange(1, step_count + 1, dtype=new_log_probabilities.dtype)
    prefix_log_ratio = (new_log_probabilities - old_log_probabilities).detach().cumsum(dim=1) / position
    ratio = torch.exp(prefix_log_ratio + new_log_probabilities - new_log_probabilities.detach())
    epsilon = trajectory_clip_schedule(step_count, clip_maximum, clip_minimum).to(new_log_probabilities.dtype)
    clipped = torch.maximum(torch.minimum(ratio, 1 + epsilon), 1 - epsilon)
    clip_fraction = float(((prefix_log_ratio.exp() - 1.0).abs() > epsilon).float().mean())
    return torch.min(ratio * advantage, clipped * advantage), clip_fraction


@dataclass(frozen=True)
class StepOptimizerSettings:
    learning_rate: float
    momentum: float


def read_step_optimizer_settings(settings: Mapping[str, object], default_learning_rate: float) -> StepOptimizerSettings:
    return StepOptimizerSettings(
        learning_rate=read_float_setting(settings, "lr", default_learning_rate),
        momentum=read_float_setting(settings, "momentum", DEFAULT_MOMENTUM),
    )


def distribution_and_placement_counts_tail(
    actor: SequentialMaskedActor, placement_counts: PlacementCountsByTileName
) -> dict[str, object]:
    return {"distribution": actor.distribution_parameters(), "placement_counts": placement_counts}


def critic_samples_with_batch_reward_scale(
    critic: PlacementCritic, rollout: RolloutBatch, rewards: torch.Tensor
) -> CriticSamples:
    samples = critic.critic_samples(rollout, rewards, float(rewards.std(unbiased=False) + STANDARD_DEVIATION_EPSILON))
    critic.observe(rollout, rewards)
    return samples


def evaluated_rows_mean(values: torch.Tensor, samples: CriticSamples) -> float:
    return float(values[: samples.evaluated_sample_count].detach().mean())


class GroupRelativePolicyOptimizationRule:
    def __init__(self, actor: SequentialMaskedActor, settings: Mapping[str, object], critic: PlacementCritic) -> None:
        self.actor = actor
        self.critic = critic
        self.parameters = list(actor.parameters())
        self.clip_epsilon = read_float_setting(settings, "clip_eps", DEFAULT_CLIP_EPSILON)
        self.step_optimizer_settings = read_step_optimizer_settings(settings, DEFAULT_LEARNING_RATE)
        self.inner_epoch_settings = read_inner_epoch_settings(settings, DEFAULT_INNER_EPOCH_COUNT)
        self.step_optimizer = build_adam_step_optimizer(
            self.parameters, self.step_optimizer_settings.learning_rate, self.step_optimizer_settings.momentum
        )
        self.last_update_statistics: dict[str, object] = {"approx_kl": 0.0, "ppo_epochs_run": 0}

    def training_meta(self) -> dict[str, object]:
        return {
            "optimizer": "grpo",
            "lr": self.step_optimizer_settings.learning_rate,
            "momentum": self.step_optimizer_settings.momentum,
            "clip_eps": self.clip_epsilon,
            "ppo_epochs": self.inner_epoch_settings.inner_epoch_count,
            "target_kl": self.inner_epoch_settings.target_kl,
            "grad_clip_norm": self.inner_epoch_settings.gradient_clip_norm,
            **self.critic.training_meta(),
        }

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch:
        return self.actor.sample_batch(batch_size)

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        rollout, rewards = warn_and_drop_non_finite_rewards(rollout, rewards)
        if rewards.numel() == 0:
            return 0.0
        samples = critic_samples_with_batch_reward_scale(self.critic, rollout, rewards)
        advantage = samples.scaled_advantages.to(rewards.dtype).unsqueeze(1)

        def measure_epoch() -> InnerEpochMeasurement:
            new_log_probabilities = self.actor.evaluate_batch(
                samples.rollout.core_action_indices, samples.rollout.masks_before_each_step
            )
            log_ratio = new_log_probabilities - samples.rollout.log_probabilities
            ratio = torch.exp(log_ratio)
            return InnerEpochMeasurement(
                approximate_kl=evaluated_rows_mean((ratio - 1.0) - log_ratio, samples),
                loss=critic_weighted_loss(per_step_clipped_objective(ratio, advantage, self.clip_epsilon), samples),
                clip_fraction=0.0,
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
            **samples.critic_statistics,
        }
        return outcome.average_loss

    def epoch_statistics(self) -> dict[str, object]:
        return dict(self.last_update_statistics)

    def epoch_log_tail(self, update_index: int, placement_counts: PlacementCountsByTileName) -> dict[str, object]:
        del update_index
        return distribution_and_placement_counts_tail(self.actor, placement_counts)


class GroupSequencePolicyOptimizationRule:
    def __init__(
        self,
        actor: SequentialMaskedActor,
        settings: Mapping[str, object],
        critic: PlacementCritic,
        *,
        use_trajectory_prefix_ratio: bool,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.parameters = list(actor.parameters())
        self.use_trajectory_prefix_ratio = use_trajectory_prefix_ratio
        self.sequence_clip_epsilon = read_float_setting(settings, "gspo_clip_eps", DEFAULT_SEQUENCE_CLIP_EPSILON)
        self.trajectory_clip_maximum = read_float_setting(settings, "tapo_clip_max", DEFAULT_TRAJECTORY_CLIP_MAXIMUM)
        self.trajectory_clip_minimum = read_float_setting(settings, "tapo_clip_min", DEFAULT_TRAJECTORY_CLIP_MINIMUM)
        if use_trajectory_prefix_ratio and not 0.0 < self.trajectory_clip_minimum <= self.trajectory_clip_maximum:
            message = (
                "need 0 < tapo_clip_min <= tapo_clip_max, got "
                f"{self.trajectory_clip_minimum} and {self.trajectory_clip_maximum}"
            )
            raise ValueError(message)
        self.step_optimizer_settings = read_step_optimizer_settings(settings, DEFAULT_LEARNING_RATE)
        self.inner_epoch_settings = read_inner_epoch_settings(settings, DEFAULT_INNER_EPOCH_COUNT)
        self.step_optimizer = build_adam_step_optimizer(
            self.parameters, self.step_optimizer_settings.learning_rate, self.step_optimizer_settings.momentum
        )
        self.last_update_statistics: dict[str, object] = {
            "approx_kl": 0.0,
            "ppo_epochs_run": 0,
            "clip_fraction": 0.0,
        }

    def training_meta(self) -> dict[str, object]:
        shared_before_clip = {
            "optimizer": "tapo" if self.use_trajectory_prefix_ratio else "gspo",
            "lr": self.step_optimizer_settings.learning_rate,
            "momentum": self.step_optimizer_settings.momentum,
        }
        shared_after_clip = {
            "ppo_epochs": self.inner_epoch_settings.inner_epoch_count,
            "target_kl": self.inner_epoch_settings.target_kl,
            "grad_clip_norm": self.inner_epoch_settings.gradient_clip_norm,
            **self.critic.training_meta(),
        }
        if self.use_trajectory_prefix_ratio:
            return {
                **shared_before_clip,
                **shared_after_clip,
                "tapo_clip_max": self.trajectory_clip_maximum,
                "tapo_clip_min": self.trajectory_clip_minimum,
            }
        return {**shared_before_clip, "gspo_clip_eps": self.sequence_clip_epsilon, **shared_after_clip}

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch:
        return self.actor.sample_batch(batch_size)

    def clipped_objective(
        self, new_log_probabilities: torch.Tensor, old_log_probabilities: torch.Tensor, advantage: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        if self.use_trajectory_prefix_ratio:
            return trajectory_clipped_objective(
                new_log_probabilities,
                old_log_probabilities,
                advantage,
                (self.trajectory_clip_maximum, self.trajectory_clip_minimum),
            )
        return sequence_clipped_objective(
            new_log_probabilities, old_log_probabilities, advantage, self.sequence_clip_epsilon
        )

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        rollout, rewards = warn_and_drop_non_finite_rewards(rollout, rewards)
        if rewards.numel() == 0:
            return 0.0
        samples = critic_samples_with_batch_reward_scale(self.critic, rollout, rewards)
        advantage = samples.scaled_advantages.to(rewards.dtype).unsqueeze(1)

        def measure_epoch() -> InnerEpochMeasurement:
            new_log_probabilities = self.actor.evaluate_batch(
                samples.rollout.core_action_indices, samples.rollout.masks_before_each_step
            )
            log_ratio = new_log_probabilities - samples.rollout.log_probabilities
            ratio = torch.exp(log_ratio)
            objective, clip_fraction = self.clipped_objective(
                new_log_probabilities, samples.rollout.log_probabilities, advantage
            )
            return InnerEpochMeasurement(
                approximate_kl=evaluated_rows_mean((ratio - 1.0) - log_ratio, samples),
                loss=critic_weighted_loss(objective, samples),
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
        return distribution_and_placement_counts_tail(self.actor, placement_counts)


class ProximalPolicyOptimizationRule:
    def __init__(self, actor: SequentialMaskedActor, settings: Mapping[str, object], critic: PlacementCritic) -> None:
        self.actor = actor
        self.critic = critic
        self.parameters = list(actor.parameters())
        self.clip_epsilon = read_float_setting(settings, "clip_eps", DEFAULT_CLIP_EPSILON)
        self.step_optimizer_settings = read_step_optimizer_settings(settings, DEFAULT_LEARNING_RATE)
        self.inner_epoch_settings = read_inner_epoch_settings(settings, DEFAULT_INNER_EPOCH_COUNT)
        self.step_optimizer = build_adam_step_optimizer(
            self.parameters, self.step_optimizer_settings.learning_rate, self.step_optimizer_settings.momentum
        )
        self.last_update_statistics: dict[str, object] = {"approx_kl": 0.0, "ppo_epochs_run": 0}

    def training_meta(self) -> dict[str, object]:
        return {
            "optimizer": "ppo",
            "lr": self.step_optimizer_settings.learning_rate,
            "momentum": self.step_optimizer_settings.momentum,
            "clip_eps": self.clip_epsilon,
            "ppo_epochs": self.inner_epoch_settings.inner_epoch_count,
            "target_kl": self.inner_epoch_settings.target_kl,
            "grad_clip_norm": self.inner_epoch_settings.gradient_clip_norm,
            **self.critic.training_meta(),
        }

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch:
        return self.actor.sample_batch(batch_size)

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        rollout, rewards = warn_and_drop_non_finite_rewards(rollout, rewards)
        if rewards.numel() == 0:
            return 0.0
        samples = critic_samples_with_batch_reward_scale(self.critic, rollout, rewards)
        advantages = samples.scaled_advantages.to(rewards.dtype)
        old_joint_log_probabilities = samples.rollout.log_probabilities.sum(dim=1)

        def measure_epoch() -> InnerEpochMeasurement:
            new_log_probabilities = self.actor.evaluate_batch(
                samples.rollout.core_action_indices, samples.rollout.masks_before_each_step
            )
            joint_log_ratio = new_log_probabilities.sum(dim=1) - old_joint_log_probabilities
            joint_ratio = joint_log_ratio.double().exp().float()
            return InnerEpochMeasurement(
                approximate_kl=evaluated_rows_mean((joint_ratio - 1.0) - joint_log_ratio, samples),
                loss=critic_weighted_loss(
                    per_step_clipped_objective(joint_ratio, advantages, self.clip_epsilon), samples
                ),
                clip_fraction=0.0,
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
            **samples.critic_statistics,
        }
        return outcome.average_loss

    def epoch_statistics(self) -> dict[str, object]:
        return dict(self.last_update_statistics)

    def epoch_log_tail(self, update_index: int, placement_counts: PlacementCountsByTileName) -> dict[str, object]:
        del update_index
        return distribution_and_placement_counts_tail(self.actor, placement_counts)
