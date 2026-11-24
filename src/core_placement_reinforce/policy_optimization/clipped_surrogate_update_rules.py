from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from core_placement_reinforce.policy_optimization.adam_step_optimizer import build_adam_step_optimizer
from core_placement_reinforce.policy_optimization.clipped_inner_epochs import (
    DEFAULT_INNER_EPOCH_COUNT,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MOMENTUM,
    InnerEpochMeasurement,
    group_z_scored_rewards,
    read_inner_epoch_settings,
    run_inner_epochs,
    warn_and_drop_non_finite_rewards,
)
from core_placement_reinforce.run_settings import read_float_setting, read_integer_setting

if TYPE_CHECKING:
    from collections.abc import Mapping

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.actors.sequential_masked_actor import SequentialMaskedActor
    from core_placement_reinforce.latency_critic.link_load_critic import LinkLoadLatencyCritic
    from core_placement_reinforce.policy_optimization.policy_training_loop import PlacementCountsByTileName

DEFAULT_CLIP_EPSILON = 0.1
DEFAULT_SEQUENCE_CLIP_EPSILON = 0.02
DEFAULT_TRAJECTORY_CLIP_MAXIMUM = 0.1
DEFAULT_TRAJECTORY_CLIP_MINIMUM = 0.02
LATENCY_CRITIC_FREE_SAMPLES_SETTING_KEY = "latency_critic_free_samples"
DEFAULT_LATENCY_CRITIC_FREE_SAMPLE_COUNT = 1024
ADVANTAGE_STANDARD_DEVIATION_EPSILON = 1e-12


@dataclass(frozen=True)
class WeightedPlacementSamples:
    core_action_indices: torch.Tensor
    masks_before_each_step: torch.Tensor
    old_joint_log_probabilities: torch.Tensor
    advantages: torch.Tensor
    sample_weights: torch.Tensor
    batch_size: int


def per_step_clipped_surrogate(ratio: torch.Tensor, advantage: torch.Tensor, clip_epsilon: float) -> torch.Tensor:
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantage
    return -torch.min(unclipped, clipped).mean()


def sequence_clipped_surrogate(
    new_log_probabilities: torch.Tensor,
    old_log_probabilities: torch.Tensor,
    advantage: torch.Tensor,
    clip_epsilon: float,
) -> tuple[torch.Tensor, float]:
    sequence_log_ratio = (new_log_probabilities - old_log_probabilities).mean(dim=1, keepdim=True)
    ratio = torch.exp(sequence_log_ratio.detach() + new_log_probabilities - new_log_probabilities.detach())
    loss = per_step_clipped_surrogate(ratio, advantage, clip_epsilon)
    sequence_ratio = torch.exp(sequence_log_ratio.detach())
    clip_fraction = float(((sequence_ratio - 1.0).abs() > clip_epsilon).float().mean())
    return loss, clip_fraction


def trajectory_clip_schedule(step_count: int, clip_maximum: float, clip_minimum: float) -> torch.Tensor:
    if step_count == 1:
        return torch.tensor([clip_maximum], dtype=torch.float64)
    inverse_root = torch.arange(1, step_count + 1, dtype=torch.float64).rsqrt()
    last_inverse_root = inverse_root[-1]
    return clip_minimum + (clip_maximum - clip_minimum) * (inverse_root - last_inverse_root) / (1.0 - last_inverse_root)


def trajectory_clipped_surrogate(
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
    loss = -torch.min(ratio * advantage, clipped * advantage).mean()
    clip_fraction = float(((prefix_log_ratio.exp() - 1.0).abs() > epsilon).float().mean())
    return loss, clip_fraction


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


class GroupRelativePolicyOptimizationRule:
    def __init__(self, actor: SequentialMaskedActor, settings: Mapping[str, object]) -> None:
        self.actor = actor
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
        }

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch:
        return self.actor.sample_batch(batch_size)

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        rollout, rewards = warn_and_drop_non_finite_rewards(rollout, rewards)
        if rewards.numel() == 0:
            return 0.0
        advantage = group_z_scored_rewards(rewards).unsqueeze(1)

        def measure_epoch() -> InnerEpochMeasurement:
            new_log_probabilities = self.actor.evaluate_batch(
                rollout.core_action_indices, rollout.masks_before_each_step
            )
            log_ratio = new_log_probabilities - rollout.log_probabilities
            ratio = torch.exp(log_ratio)
            return InnerEpochMeasurement(
                approximate_kl=float(((ratio - 1.0) - log_ratio).detach().mean()),
                loss=per_step_clipped_surrogate(ratio, advantage, self.clip_epsilon),
                clip_fraction=0.0,
            )

        outcome = run_inner_epochs(
            step_optimizer=self.step_optimizer,
            parameters=self.parameters,
            settings=self.inner_epoch_settings,
            measure_epoch=measure_epoch,
        )
        self.last_update_statistics = {"approx_kl": outcome.approximate_kl, "ppo_epochs_run": outcome.epochs_run}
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
        *,
        use_trajectory_prefix_ratio: bool,
    ) -> None:
        self.actor = actor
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

    def clipped_surrogate(
        self, new_log_probabilities: torch.Tensor, old_log_probabilities: torch.Tensor, advantage: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        if self.use_trajectory_prefix_ratio:
            return trajectory_clipped_surrogate(
                new_log_probabilities,
                old_log_probabilities,
                advantage,
                (self.trajectory_clip_maximum, self.trajectory_clip_minimum),
            )
        return sequence_clipped_surrogate(
            new_log_probabilities, old_log_probabilities, advantage, self.sequence_clip_epsilon
        )

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        rollout, rewards = warn_and_drop_non_finite_rewards(rollout, rewards)
        if rewards.numel() == 0:
            return 0.0
        advantage = group_z_scored_rewards(rewards).unsqueeze(1)

        def measure_epoch() -> InnerEpochMeasurement:
            new_log_probabilities = self.actor.evaluate_batch(
                rollout.core_action_indices, rollout.masks_before_each_step
            )
            log_ratio = new_log_probabilities - rollout.log_probabilities
            ratio = torch.exp(log_ratio)
            loss, clip_fraction = self.clipped_surrogate(new_log_probabilities, rollout.log_probabilities, advantage)
            return InnerEpochMeasurement(
                approximate_kl=float(((ratio - 1.0) - log_ratio).detach().mean()),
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
        }
        return outcome.average_loss

    def epoch_statistics(self) -> dict[str, object]:
        return dict(self.last_update_statistics)

    def epoch_log_tail(self, update_index: int, placement_counts: PlacementCountsByTileName) -> dict[str, object]:
        del update_index
        return distribution_and_placement_counts_tail(self.actor, placement_counts)


def weighted_joint_clipped_surrogate(
    joint_ratio: torch.Tensor, samples: WeightedPlacementSamples, clip_epsilon: float
) -> torch.Tensor:
    unclipped = joint_ratio * samples.advantages
    clipped = torch.clamp(joint_ratio, 1 - clip_epsilon, 1 + clip_epsilon) * samples.advantages
    return -(samples.sample_weights * torch.min(unclipped, clipped)).sum()


class ProximalPolicyOptimizationRule:
    def __init__(
        self,
        actor: SequentialMaskedActor,
        settings: Mapping[str, object],
        latency_critic: LinkLoadLatencyCritic | None = None,
    ) -> None:
        self.actor = actor
        self.latency_critic = latency_critic
        self.latency_critic_free_sample_count = read_integer_setting(
            settings, LATENCY_CRITIC_FREE_SAMPLES_SETTING_KEY, DEFAULT_LATENCY_CRITIC_FREE_SAMPLE_COUNT
        )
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
            "latency_critic": "link_load" if self.latency_critic is not None else "none",
            LATENCY_CRITIC_FREE_SAMPLES_SETTING_KEY: self.latency_critic_free_sample_count,
        }

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch:
        return self.actor.sample_batch(batch_size)

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        rollout, rewards = warn_and_drop_non_finite_rewards(rollout, rewards)
        if rewards.numel() == 0:
            return 0.0
        if self.latency_critic is not None:
            statistics = self.latency_critic.statistics()
            samples = self.samples_with_latency_critic(rollout, rewards, statistics)
            self.latency_critic.observe(rollout.core_action_indices.numpy(), -rewards.double().numpy())
            if samples is not None:
                return self.update_weighted_samples(samples, statistics)
        advantages = group_z_scored_rewards(rewards)
        old_joint_log_probabilities = rollout.log_probabilities.sum(dim=1)

        def measure_epoch() -> InnerEpochMeasurement:
            new_log_probabilities = self.actor.evaluate_batch(
                rollout.core_action_indices, rollout.masks_before_each_step
            )
            joint_log_ratio = new_log_probabilities.sum(dim=1) - old_joint_log_probabilities
            joint_ratio = joint_log_ratio.double().exp().float()
            return InnerEpochMeasurement(
                approximate_kl=float(((joint_ratio - 1.0) - joint_log_ratio).detach().mean()),
                loss=per_step_clipped_surrogate(joint_ratio, advantages, self.clip_epsilon),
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
            **(self.latency_critic.statistics() if self.latency_critic is not None else {}),
        }
        return outcome.average_loss

    def samples_with_latency_critic(
        self, rollout: RolloutBatch, rewards: torch.Tensor, statistics: dict[str, object]
    ) -> WeightedPlacementSamples | None:
        reward_scale = float(rewards.double().std(unbiased=False))
        if self.latency_critic is None or not self.latency_critic.is_ready or reward_scale <= 0.0:
            return None
        batch_rewards = rewards.double()
        critic_rewards = -torch.as_tensor(
            self.latency_critic.predicted_latencies_ns(rollout.core_action_indices.numpy()), dtype=torch.float64
        )
        residuals = batch_rewards - critic_rewards
        statistics["critic_batch_pearson"] = float(torch.corrcoef(torch.stack([batch_rewards, critic_rewards]))[0, 1])
        statistics["critic_residual_variance_ratio"] = float(
            residuals.var(unbiased=False) / batch_rewards.var(unbiased=False)
        )
        free_rollout = self.actor.sample_batch(self.latency_critic_free_sample_count)
        free_critic_rewards = -torch.as_tensor(
            self.latency_critic.predicted_latencies_ns(free_rollout.core_action_indices.numpy()), dtype=torch.float64
        )
        batch_size = int(rewards.numel())
        free_sample_count = int(free_critic_rewards.numel())
        scale = reward_scale + ADVANTAGE_STANDARD_DEVIATION_EPSILON
        return WeightedPlacementSamples(
            core_action_indices=torch.cat([rollout.core_action_indices, free_rollout.core_action_indices]),
            masks_before_each_step=torch.cat([rollout.masks_before_each_step, free_rollout.masks_before_each_step]),
            old_joint_log_probabilities=torch.cat(
                [rollout.log_probabilities.sum(dim=1), free_rollout.log_probabilities.sum(dim=1)]
            ),
            advantages=torch.cat(
                [(residuals - residuals.mean()) / scale, (free_critic_rewards - free_critic_rewards.mean()) / scale]
            ).float(),
            sample_weights=torch.cat(
                [torch.full((batch_size,), 1.0 / batch_size), torch.full((free_sample_count,), 1.0 / free_sample_count)]
            ),
            batch_size=batch_size,
        )

    def update_weighted_samples(self, samples: WeightedPlacementSamples, statistics: dict[str, object]) -> float:
        def measure_epoch() -> InnerEpochMeasurement:
            new_log_probabilities = self.actor.evaluate_batch(
                samples.core_action_indices, samples.masks_before_each_step
            )
            joint_log_ratio = new_log_probabilities.sum(dim=1) - samples.old_joint_log_probabilities
            joint_ratio = joint_log_ratio.double().exp().float()
            batch_log_ratio = joint_log_ratio[: samples.batch_size]
            return InnerEpochMeasurement(
                approximate_kl=float(((batch_log_ratio.exp() - 1.0) - batch_log_ratio).detach().mean()),
                loss=weighted_joint_clipped_surrogate(joint_ratio, samples, self.clip_epsilon),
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
            **statistics,
        }
        return outcome.average_loss

    def epoch_statistics(self) -> dict[str, object]:
        return dict(self.last_update_statistics)

    def epoch_log_tail(self, update_index: int, placement_counts: PlacementCountsByTileName) -> dict[str, object]:
        del update_index
        return distribution_and_placement_counts_tail(self.actor, placement_counts)
