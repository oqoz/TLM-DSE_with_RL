from __future__ import annotations

from typing import TYPE_CHECKING

from core_placement_reinforce.critics.placement_critic import centred_and_scaled, evaluated_samples_only

if TYPE_CHECKING:
    import torch

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.critics.placement_critic import CriticSamples

BATCH_MEAN_BASELINE_CRITIC_NAME = "batch_mean_baseline"


class BatchMeanBaselineCritic:
    @staticmethod
    def critic_samples(rollout: RolloutBatch, rewards: torch.Tensor, reward_scale: float) -> CriticSamples:
        return evaluated_samples_only(rollout, centred_and_scaled(rewards, reward_scale), {})

    @staticmethod
    def observe(rollout: RolloutBatch, rewards: torch.Tensor) -> None:
        del rollout, rewards

    @staticmethod
    def training_meta() -> dict[str, object]:
        return {"critic": BATCH_MEAN_BASELINE_CRITIC_NAME}
