from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from core_placement_reinforce.run_settings import read_float_setting, read_integer_setting

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch

logger = logging.getLogger(__name__)

STANDARD_DEVIATION_EPSILON = 1e-12
DEFAULT_INNER_EPOCH_COUNT = 5
DEFAULT_LEARNING_RATE = 3.0e-4
DEFAULT_MOMENTUM = 0.9


@dataclass(frozen=True)
class InnerEpochSettings:
    inner_epoch_count: int
    target_kl: float
    gradient_clip_norm: float


@dataclass(frozen=True)
class InnerEpochMeasurement:
    approximate_kl: float
    loss: torch.Tensor
    clip_fraction: float


@dataclass(frozen=True)
class InnerEpochOutcome:
    average_loss: float
    approximate_kl: float
    epochs_run: int
    clip_fraction: float


def read_inner_epoch_settings(settings: Mapping[str, object], default_inner_epoch_count: int) -> InnerEpochSettings:
    return InnerEpochSettings(
        inner_epoch_count=read_integer_setting(settings, "ppo_epochs", default_inner_epoch_count),
        target_kl=read_float_setting(settings, "target_kl", 0.0),
        gradient_clip_norm=read_float_setting(settings, "grad_clip_norm", 0.0),
    )


def warn_and_drop_non_finite_rewards(rollout: RolloutBatch, rewards: torch.Tensor) -> tuple[RolloutBatch, torch.Tensor]:
    finite_reward_mask = torch.isfinite(rewards)
    if bool(finite_reward_mask.all()):
        return rollout, rewards
    logger.warning(
        "dropping %d/%d non-finite rewards from this update (likely simulator failures)",
        int((~finite_reward_mask).sum()),
        rewards.numel(),
    )
    return rollout.select_samples(finite_reward_mask), rewards[finite_reward_mask]


def group_z_scored_rewards(rewards: torch.Tensor) -> torch.Tensor:
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + STANDARD_DEVIATION_EPSILON)


def run_inner_epochs(
    *,
    step_optimizer: torch.optim.Optimizer,
    parameters: list[torch.nn.Parameter],
    settings: InnerEpochSettings,
    measure_epoch: Callable[[], InnerEpochMeasurement],
) -> InnerEpochOutcome:
    total_loss = 0.0
    epochs_run = 0
    approximate_kl = 0.0
    clip_fraction = 0.0
    for _ in range(settings.inner_epoch_count):
        measurement = measure_epoch()
        approximate_kl = measurement.approximate_kl
        if settings.target_kl > 0.0 and approximate_kl > settings.target_kl:
            break
        clip_fraction = measurement.clip_fraction
        step_optimizer.zero_grad(set_to_none=True)
        measurement.loss.backward()
        if settings.gradient_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(parameters, settings.gradient_clip_norm)
        step_optimizer.step()
        total_loss += float(measurement.loss.item())
        epochs_run += 1
    return InnerEpochOutcome(
        average_loss=total_loss / max(epochs_run, 1),
        approximate_kl=approximate_kl,
        epochs_run=epochs_run,
        clip_fraction=clip_fraction,
    )
