from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from core_placement_reinforce.run_settings import (
    read_boolean_setting,
    read_float_setting,
    read_integer_setting,
    read_string_setting,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.actors.sequential_masked_actor import SequentialMaskedActor
    from core_placement_reinforce.latency_critic.link_load_critic import LinkLoadLatencyCritic
    from core_placement_reinforce.policy_optimization.policy_training_loop import PlacementCountsByTileName

logger = logging.getLogger(__name__)

ADAM_FIRST_MOMENT_DECAY = 0.9
ADAM_SECOND_MOMENT_DECAY = 0.999
ADAM_EPSILON = 1.0e-8
KL_RADIUS_FRACTIONS = (0.125, 0.25, 0.5, 1.0)
FULL_KL_RADIUS_FRACTION = 1.0
REWARD_SCALE_SAMPLE_COUNT = 64
DELTA_WINDOW_SAMPLE_COUNT = 640
IMPROVED_MEAN_LATENCY_RATIO = 0.99
DELTA_GROWTH_FACTOR = 1.5
DELTA_SHRINK_FACTOR = 0.5
DELTA_FLOOR = 1.0e-6
DISTRIBUTION_LOG_SAMPLE_COUNT = 64
PROBE_STEP_NORM = 1.0e-2
BRACKET_ITERATION_LIMIT = 40
BISECTION_ITERATION_LIMIT = 40
BISECTION_RELATIVE_TOLERANCE = 1.0e-3
DEFAULT_KL_DELTA = 0.1
DEFAULT_KL_DELTA_MAXIMUM = 0.1
KL_DELTA_SCHEDULE_SETTING_KEY = "kl_delta_schedule"
DEFAULT_ADAPTS_KL_DELTA_TO_MEAN_LATENCY = True
DEFAULT_INNER_STEP_COUNT = 1
MINIMUM_SAMPLES_FOR_LEAVE_ONE_OUT = 2
DEFAULT_BATCH_SIZE = 64
DEFAULT_UPDATE_COUNT = 100
SAME_BATCH_ESTIMATOR_SETTING_KEY = "same_batch_estimator"
IMPORTANCE_SAMPLED_ESTIMATOR = "importance_sampled"
SELF_NORMALIZED_ESTIMATOR = "self_normalized"
LOWER_CONFIDENCE_BOUND_ESTIMATOR = "lower_confidence_bound"
SAME_BATCH_ESTIMATORS = (IMPORTANCE_SAMPLED_ESTIMATOR, SELF_NORMALIZED_ESTIMATOR, LOWER_CONFIDENCE_BOUND_ESTIMATOR)
CONFIDENCE_BOUND_STANDARD_ERRORS_SETTING_KEY = "confidence_bound_standard_errors"
DEFAULT_CONFIDENCE_BOUND_STANDARD_ERRORS = 1.0
DIRECTION_RULE_SETTING_KEY = "direction_rule"
ADAM_DIRECTION_RULE = "adam"
EXACT_NATURAL_GRADIENT_DIRECTION_RULE = "exact_natural_gradient"
DIRECTION_RULES = (ADAM_DIRECTION_RULE, EXACT_NATURAL_GRADIENT_DIRECTION_RULE)
DISTRIBUTION_PARAMETERS_PER_TILE = 4
ALTERNATING_HALF_BATCH_WALK_SETTING_KEY = "alternating_half_batch_walk"
DEFAULT_WALKS_WITH_ALTERNATING_HALF_BATCHES = False
HALF_BATCH_COUNT = 2
LATENCY_CRITIC_FREE_SAMPLES_SETTING_KEY = "latency_critic_free_samples"
DEFAULT_LATENCY_CRITIC_FREE_SAMPLE_COUNT = 1024


def no_op_update_statistics() -> dict[str, object]:
    return {
        "kl_delta": 0.0,
        "delta_ratio": None,
        "gradient_norm": 0.0,
        "direction_cosine": 0.0,
        "step_fraction": 0.0,
        "step_kl": 0.0,
        "step_gain": 0.0,
        "step_gain_ns": 0.0,
        "step_gains": [],
        "step_estimator_gain": 0.0,
        "step_estimator_gains": [],
        "step_judged_gains": [],
        "inner_steps": 0,
        "inner_gains": [],
        "inner_estimator_gains": [],
        "inner_judged_gains": [],
        "inner_alphas": [],
        "entropy": 0.0,
        "joint_entropy": 0.0,
        "tile_changes": 0.0,
        "joint_ess": 0.0,
    }


def exact_categorical_kl(
    old_log_probability_mass: torch.Tensor, new_log_probability_mass: torch.Tensor
) -> torch.Tensor:
    old_probability = old_log_probability_mass.exp()
    has_old_mass = old_probability > 0
    zero_fill = torch.zeros_like(old_log_probability_mass)
    masked_old_log_probability = torch.where(has_old_mass, old_log_probability_mass, zero_fill)
    masked_new_log_probability = torch.where(has_old_mass, new_log_probability_mass, zero_fill)
    return (old_probability * (masked_old_log_probability - masked_new_log_probability)).sum(dim=-1)


def placement_kl_from_per_step_kl(per_step_kl: torch.Tensor) -> torch.Tensor:
    if per_step_kl.numel() == 0:
        return per_step_kl.new_zeros(())
    return per_step_kl.sum(dim=1).mean()


def placement_effective_sample_ratio(per_step_log_ratio: torch.Tensor) -> float:
    placement_log_ratio = per_step_log_ratio.sum(dim=1).double()
    if placement_log_ratio.numel() == 0:
        return 0.0
    log_effective_sample_ratio = (
        2.0 * torch.logsumexp(placement_log_ratio, dim=0)
        - torch.logsumexp(2.0 * placement_log_ratio, dim=0)
        - math.log(placement_log_ratio.numel())
    )
    return float(log_effective_sample_ratio.exp())


def expected_changed_tile_count(
    old_log_probability_mass: torch.Tensor, new_log_probability_mass: torch.Tensor
) -> torch.Tensor:
    total_variation_per_step = 0.5 * (old_log_probability_mass.exp() - new_log_probability_mass.exp()).abs().sum(dim=-1)
    return total_variation_per_step.sum(dim=-1).mean()


def rewards_scaled_by_recent_standard_deviation(rewards: torch.Tensor, recent_rewards: torch.Tensor) -> torch.Tensor:
    standard_deviation = recent_rewards.std(unbiased=False)
    if not bool(standard_deviation.any()):
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / standard_deviation


def masked_categorical_entropy(log_probability_mass: torch.Tensor) -> torch.Tensor:
    probability = log_probability_mass.exp()
    return -(
        probability * torch.where(probability > 0, log_probability_mass, torch.zeros_like(log_probability_mass))
    ).sum(dim=-1)


def flat_gradient(scalar_output: torch.Tensor, parameters: Sequence[torch.Tensor]) -> torch.Tensor:
    gradients = cast(
        "tuple[torch.Tensor | None, ...]", torch.autograd.grad(scalar_output, list(parameters), allow_unused=True)
    )
    return torch.cat(
        [
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for gradient, parameter in zip(gradients, parameters, strict=True)
        ]
    )


def parameter_jacobian(outputs: torch.Tensor, parameters: Sequence[torch.Tensor]) -> torch.Tensor:
    flat_outputs = outputs.reshape(-1)
    rows: list[torch.Tensor] = []
    for output_index in range(flat_outputs.numel()):
        gradients = cast(
            "tuple[torch.Tensor | None, ...]",
            torch.autograd.grad(flat_outputs[output_index], list(parameters), retain_graph=True, allow_unused=True),
        )
        rows.append(
            torch.cat(
                [
                    (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
                    for gradient, parameter in zip(gradients, parameters, strict=True)
                ]
            )
        )
    return torch.stack(rows)


@dataclass(frozen=True)
class SameBatchEstimate:
    gain: torch.Tensor
    gradient_weights: torch.Tensor


def estimate_same_batch_gain(
    estimator: str,
    placement_ratio: torch.Tensor,
    scaled_rewards: torch.Tensor,
    confidence_bound_standard_errors: float,
) -> SameBatchEstimate:
    sample_count = placement_ratio.numel()
    weighted_rewards = placement_ratio * scaled_rewards
    if estimator == SELF_NORMALIZED_ESTIMATOR:
        normalized_weights = placement_ratio / placement_ratio.sum()
        self_normalized_gain = (normalized_weights * scaled_rewards).sum()
        return SameBatchEstimate(
            gain=self_normalized_gain,
            gradient_weights=sample_count
            / (sample_count - 1)
            * normalized_weights
            * (scaled_rewards - self_normalized_gain),
        )
    importance_sampled_gain = weighted_rewards.mean()
    if estimator == LOWER_CONFIDENCE_BOUND_ESTIMATOR:
        sample_standard_deviation = weighted_rewards.std(unbiased=True)
        if bool(sample_standard_deviation > 0):
            square_root_count = math.sqrt(sample_count)
            standard_deviation_derivative = (weighted_rewards - importance_sampled_gain) / (
                (sample_count - 1) * sample_standard_deviation
            )
            return SameBatchEstimate(
                gain=importance_sampled_gain
                - confidence_bound_standard_errors * sample_standard_deviation / square_root_count,
                gradient_weights=sample_count
                / (sample_count - 1)
                * weighted_rewards
                * (
                    1.0 / sample_count
                    - confidence_bound_standard_errors * standard_deviation_derivative / square_root_count
                ),
            )
    return SameBatchEstimate(gain=importance_sampled_gain, gradient_weights=weighted_rewards / (sample_count - 1))


def masked_router_log_probability_mass(
    distribution_parameters: torch.Tensor, router_coordinates: torch.Tensor, masks_before_each_step: torch.Tensor
) -> torch.Tensor:
    location = distribution_parameters[:, :2]
    log_scale = distribution_parameters[:, 2:]
    standardized_offset = (router_coordinates.unsqueeze(0) - location.unsqueeze(1)) / log_scale.exp().unsqueeze(1)
    router_scores = (-0.5 * standardized_offset**2 - log_scale.unsqueeze(1) - 0.5 * math.log(2.0 * math.pi)).sum(-1)
    sample_count = masks_before_each_step.shape[0]
    masked_scores = (
        router_scores.unsqueeze(0).expand(sample_count, -1, -1).masked_fill(masks_before_each_step, float("-inf"))
    )
    return torch.log_softmax(masked_scores, dim=-1)


def router_score_jacobian(distribution_parameters: torch.Tensor, router_coordinates: torch.Tensor) -> torch.Tensor:
    location = distribution_parameters[:, :2]
    scale = distribution_parameters[:, 2:].exp()
    standardized_offset = (router_coordinates.unsqueeze(0) - location.unsqueeze(1)) / scale.unsqueeze(1)
    return torch.cat([standardized_offset / scale.unsqueeze(1), standardized_offset**2 - 1.0], dim=-1)


def tile_fisher_blocks(log_probability_mass: torch.Tensor, score_jacobian: torch.Tensor) -> torch.Tensor:
    probability = log_probability_mass.exp()
    sample_count = probability.shape[0]
    second_moment = torch.einsum("btr,tra,trc->tac", probability, score_jacobian, score_jacobian) / sample_count
    mean_score = torch.einsum("btr,tra->bta", probability, score_jacobian)
    return second_moment - torch.einsum("bta,btc->tac", mean_score, mean_score) / sample_count


def half_batch_sample_masks(sample_count: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    first_half_size = sample_count // HALF_BATCH_COUNT
    if min(first_half_size, sample_count - first_half_size) < MINIMUM_SAMPLES_FOR_LEAVE_ONE_OUT:
        return None
    is_in_first_half = torch.arange(sample_count) < first_half_size
    return is_in_first_half, ~is_in_first_half


@dataclass(frozen=True)
class CandidateMeasurement:
    placement_kl: float
    same_batch_gain: float
    estimator_gain: float
    judging_gains: tuple[float, ...]
    new_log_probability_mass: torch.Tensor
    per_step_log_ratio: torch.Tensor


@dataclass(frozen=True)
class RadiusCandidate:
    fraction: float
    step_length: float
    measurement: CandidateMeasurement


@dataclass(frozen=True)
class RadiusTarget:
    floor: float
    increment: float
    reached_kl: float


class KlRadiusLineSearch:
    def __init__(
        self,
        measure: Callable[[torch.Tensor], CandidateMeasurement],
        base_parameters: torch.Tensor,
        direction: torch.Tensor,
    ) -> None:
        self.measure = measure
        self.base_parameters = base_parameters
        self.direction = direction
        self.measurement_by_step_length: dict[float, CandidateMeasurement] = {}

    def evaluate(self, step_length: float) -> CandidateMeasurement:
        if step_length not in self.measurement_by_step_length:
            self.measurement_by_step_length[step_length] = self.measure(
                self.base_parameters + step_length * self.direction
            )
        return self.measurement_by_step_length[step_length]

    def bracket_upward(self, target_kl: float, initial_step_length: float) -> tuple[float, float | None]:
        lower = 0.0
        step_length = initial_step_length
        for _ in range(BRACKET_ITERATION_LIMIT):
            lower = step_length
            step_length *= 2.0
            if self.evaluate(step_length).placement_kl > target_kl:
                return lower, step_length
        return lower, None

    def bracket_downward(self, target_kl: float, initial_step_length: float) -> tuple[float, float]:
        lower = 0.0
        upper = initial_step_length
        step_length = initial_step_length
        for _ in range(BRACKET_ITERATION_LIMIT):
            step_length *= 0.5
            if self.evaluate(step_length).placement_kl <= target_kl:
                return step_length, upper
            upper = step_length
        return lower, upper

    def step_length_for_kl(self, target_kl: float, guess: float) -> float:
        if self.evaluate(guess).placement_kl <= target_kl:
            lower, upper = self.bracket_upward(target_kl, guess)
            if upper is None:
                return lower
        else:
            lower, upper = self.bracket_downward(target_kl, guess)
        for _ in range(BISECTION_ITERATION_LIMIT):
            if upper - lower <= BISECTION_RELATIVE_TOLERANCE * upper:
                break
            middle = 0.5 * (lower + upper)
            if self.evaluate(middle).placement_kl <= target_kl:
                lower = middle
            else:
                upper = middle
        return lower

    def candidates(self, target: RadiusTarget) -> list[RadiusCandidate]:
        probe = PROBE_STEP_NORM / float(self.direction.norm())
        probe_rise = self.evaluate(probe).placement_kl - target.reached_kl
        full_target = target.floor + target.increment
        full_guess = probe * math.sqrt((full_target - target.reached_kl) / probe_rise) if probe_rise > 0.0 else probe
        full_step_length = self.step_length_for_kl(full_target, full_guess)
        found: list[RadiusCandidate] = []
        for fraction in KL_RADIUS_FRACTIONS:
            step_length = (
                full_step_length
                if fraction == FULL_KL_RADIUS_FRACTION
                else self.step_length_for_kl(
                    target.floor + fraction * target.increment, full_step_length * math.sqrt(fraction)
                )
            )
            found.append(RadiusCandidate(fraction, step_length, self.evaluate(step_length)))
        return found


@dataclass
class InnerWalkRecord:
    exact_gains: list[float] = field(default_factory=list)
    estimator_gains: list[float] = field(default_factory=list)
    judged_gains: list[float] = field(default_factory=list)
    step_lengths: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class SameBatchObjective:
    core_action_indices: torch.Tensor
    masks_before_each_step: torch.Tensor
    old_log_probabilities: torch.Tensor
    old_log_probability_mass: torch.Tensor
    old_placement_log_probabilities: torch.Tensor
    scaled_rewards: torch.Tensor
    sample_count: int
    half_batch_masks: tuple[torch.Tensor, torch.Tensor] | None
    sample_weights: torch.Tensor | None = None
    gradient_weight_scales: torch.Tensor | None = None
    kl_sample_count: int = 0


@dataclass(frozen=True)
class ControlVariateSamples:
    core_action_indices: torch.Tensor
    masks_before_each_step: torch.Tensor
    old_log_probabilities: torch.Tensor
    old_log_probability_mass: torch.Tensor
    scaled_advantages: torch.Tensor


def measure_control_variate_parameters(
    objective: SameBatchObjective,
    new_log_probabilities: torch.Tensor,
    new_log_probability_mass: torch.Tensor,
) -> CandidateMeasurement:
    weights = cast("torch.Tensor", objective.sample_weights)
    batch_size = objective.kl_sample_count
    ratio = (new_log_probabilities.sum(dim=1) - objective.old_placement_log_probabilities).exp()
    gain = float((weights * ratio * objective.scaled_rewards).sum())
    return CandidateMeasurement(
        placement_kl=float(
            placement_kl_from_per_step_kl(
                exact_categorical_kl(
                    objective.old_log_probability_mass[:batch_size], new_log_probability_mass[:batch_size]
                )
            )
        ),
        same_batch_gain=gain,
        estimator_gain=gain,
        judging_gains=(gain,),
        new_log_probability_mass=new_log_probability_mass[:batch_size],
        per_step_log_ratio=new_log_probabilities[:batch_size] - objective.old_log_probabilities[:batch_size],
    )


class ReinforceKlRadiusUpdateRule:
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
        self.batch_size = read_integer_setting(settings, "batch_size", DEFAULT_BATCH_SIZE)
        self.update_count = read_integer_setting(settings, "num_updates", DEFAULT_UPDATE_COUNT)
        self.kl_delta = read_float_setting(settings, "kl_delta", DEFAULT_KL_DELTA)
        self.kl_delta_maximum = read_float_setting(settings, "kl_delta_max", DEFAULT_KL_DELTA_MAXIMUM)
        self.adapts_kl_delta_to_mean_latency = read_boolean_setting(
            settings, KL_DELTA_SCHEDULE_SETTING_KEY, default=DEFAULT_ADAPTS_KL_DELTA_TO_MEAN_LATENCY
        )
        self.inner_step_count = read_integer_setting(settings, "inner_steps", DEFAULT_INNER_STEP_COUNT)
        if self.inner_step_count < 1:
            message = f"inner_steps must be at least 1, got {self.inner_step_count}"
            raise ValueError(message)
        self.same_batch_estimator = read_string_setting(
            settings, SAME_BATCH_ESTIMATOR_SETTING_KEY, IMPORTANCE_SAMPLED_ESTIMATOR
        )
        if self.same_batch_estimator not in SAME_BATCH_ESTIMATORS:
            message = f"same_batch_estimator must be one of {SAME_BATCH_ESTIMATORS}, got {self.same_batch_estimator!r}"
            raise ValueError(message)
        self.confidence_bound_standard_errors = read_float_setting(
            settings, CONFIDENCE_BOUND_STANDARD_ERRORS_SETTING_KEY, DEFAULT_CONFIDENCE_BOUND_STANDARD_ERRORS
        )
        self.direction_rule = read_string_setting(settings, DIRECTION_RULE_SETTING_KEY, ADAM_DIRECTION_RULE)
        if self.direction_rule not in DIRECTION_RULES:
            message = f"direction_rule must be one of {DIRECTION_RULES}, got {self.direction_rule!r}"
            raise ValueError(message)
        self.walks_with_alternating_half_batches = read_boolean_setting(
            settings, ALTERNATING_HALF_BATCH_WALK_SETTING_KEY, default=DEFAULT_WALKS_WITH_ALTERNATING_HALF_BATCHES
        )
        uses_paper_walk = (
            self.same_batch_estimator == IMPORTANCE_SAMPLED_ESTIMATOR
            and self.direction_rule == ADAM_DIRECTION_RULE
            and not self.walks_with_alternating_half_batches
        )
        if latency_critic is not None and not uses_paper_walk:
            message = "the latency critic runs only with importance_sampled, adam and no alternating half batches"
            raise ValueError(message)
        self.recent_rewards: deque[float] = deque(maxlen=max(self.batch_size, REWARD_SCALE_SAMPLE_COUNT))
        self.delta_window_update_count = max(1, round(DELTA_WINDOW_SAMPLE_COUNT / self.batch_size))
        self.distribution_log_every_update_count = max(1, DISTRIBUTION_LOG_SAMPLE_COUNT // self.batch_size)
        if not 0.0 < self.kl_delta <= self.kl_delta_maximum:
            message = f"need 0 < kl_delta <= kl_delta_max, got {self.kl_delta} and {self.kl_delta_maximum}"
            raise ValueError(message)
        self.delta = self.kl_delta
        self.live_parameters = [parameter for parameter in actor.parameters() if parameter.requires_grad]
        parameter_count = sum(parameter.numel() for parameter in self.live_parameters)
        self.first_moment = torch.zeros(parameter_count, dtype=torch.float64)
        self.second_moment = torch.zeros(parameter_count, dtype=torch.float64)
        self.gradient_count = 0
        self.mean_latencies: list[float] = []
        self.last_update_statistics = no_op_update_statistics()

    def training_meta(self) -> dict[str, object]:
        return {
            "optimizer": "reinforce",
            "kl_delta": self.kl_delta,
            "kl_delta_max": self.kl_delta_maximum,
            KL_DELTA_SCHEDULE_SETTING_KEY: self.adapts_kl_delta_to_mean_latency,
            "inner_steps": self.inner_step_count,
            SAME_BATCH_ESTIMATOR_SETTING_KEY: self.same_batch_estimator,
            CONFIDENCE_BOUND_STANDARD_ERRORS_SETTING_KEY: self.confidence_bound_standard_errors,
            DIRECTION_RULE_SETTING_KEY: self.direction_rule,
            ALTERNATING_HALF_BATCH_WALK_SETTING_KEY: self.walks_with_alternating_half_batches,
            "latency_critic": "link_load" if self.latency_critic is not None else "none",
            LATENCY_CRITIC_FREE_SAMPLES_SETTING_KEY: self.latency_critic_free_sample_count,
        }

    def sample_rollout_batch(self, batch_size: int) -> RolloutBatch:
        return self.actor.sample_batch(batch_size)

    def epoch_statistics(self) -> dict[str, object]:
        return dict(self.last_update_statistics)

    def epoch_log_tail(self, update_index: int, placement_counts: PlacementCountsByTileName) -> dict[str, object]:
        tail: dict[str, object] = {"placement_counts": placement_counts}
        if update_index % self.distribution_log_every_update_count == 0 or update_index in {1, self.update_count}:
            tail["distribution"] = self.actor.distribution_parameters()
        return tail

    def update(self, rollout: RolloutBatch, rewards: torch.Tensor) -> float:
        statistics = no_op_update_statistics()
        self.last_update_statistics = statistics
        statistics["kl_delta"] = self.delta
        if rollout.core_action_indices.numel() == 0:
            return 0.0
        finite = torch.isfinite(rewards)
        if not bool(finite.all()):
            logger.warning(
                "dropping %d/%d non-finite rewards from this update (likely simulator failures)",
                int((~finite).sum()),
                rewards.numel(),
            )
        actions = rollout.core_action_indices[finite]
        masks = rollout.masks_before_each_step[finite]
        finite_rewards = rewards[finite].double()
        if finite_rewards.numel() == 0:
            return 0.0
        statistics["delta_ratio"] = self.adapt_delta(float(-finite_rewards.mean()))
        statistics["kl_delta"] = self.delta
        if finite_rewards.numel() < MINIMUM_SAMPLES_FOR_LEAVE_ONE_OUT:
            return 0.0
        self.recent_rewards.extend(finite_rewards.tolist())
        recent = torch.tensor(list(self.recent_rewards), dtype=torch.float64)
        scaled = rewards_scaled_by_recent_standard_deviation(finite_rewards, recent)
        statistics["reward_scale"] = float(recent.std(unbiased=False))
        with torch.no_grad():
            old_log_probabilities, old_log_probability_mass = self.actor.evaluate_batch_with_log_probability_mass(
                actions, masks
            )
        old_entropy = masked_categorical_entropy(old_log_probability_mass)
        statistics["entropy"] = float(old_entropy.mean())
        statistics["joint_entropy"] = float(old_entropy.sum(dim=1).mean())
        if not bool(scaled.any()):
            self.accumulate_gradient_and_return_direction(torch.zeros_like(self.first_moment))
            return 0.0
        objective = SameBatchObjective(
            core_action_indices=actions,
            masks_before_each_step=masks,
            old_log_probabilities=old_log_probabilities,
            old_log_probability_mass=old_log_probability_mass,
            old_placement_log_probabilities=old_log_probabilities.sum(dim=1),
            scaled_rewards=scaled,
            sample_count=finite_rewards.numel(),
            half_batch_masks=half_batch_sample_masks(finite_rewards.numel())
            if self.walks_with_alternating_half_batches
            else None,
        )
        if self.latency_critic is not None:
            objective = self.objective_with_latency_critic(objective, finite_rewards, recent, statistics)
            self.latency_critic.observe(actions.numpy(), -finite_rewards.numpy())
        final_measurement = self.walk_kl_radius(objective, statistics)
        if final_measurement is None:
            return 0.0
        statistics["step_kl"] = final_measurement.placement_kl
        statistics["step_gain"] = final_measurement.same_batch_gain
        statistics["step_gain_ns"] = final_measurement.same_batch_gain * float(finite_rewards.std(unbiased=False))
        statistics["step_estimator_gain"] = final_measurement.estimator_gain
        statistics["tile_changes"] = float(
            expected_changed_tile_count(old_log_probability_mass, final_measurement.new_log_probability_mass)
        )
        statistics["joint_ess"] = placement_effective_sample_ratio(final_measurement.per_step_log_ratio)
        return -final_measurement.same_batch_gain

    def control_variate_samples(self, recent_reward_scale: float) -> ControlVariateSamples:
        if self.latency_critic is None:
            message = "control variate samples need a latency critic"
            raise RuntimeError(message)
        free_rollout = self.actor.sample_batch(self.latency_critic_free_sample_count)
        with torch.no_grad():
            free_log_probabilities, free_log_probability_mass = self.actor.evaluate_batch_with_log_probability_mass(
                free_rollout.core_action_indices, free_rollout.masks_before_each_step
            )
        free_critic_rewards = -torch.as_tensor(
            self.latency_critic.predicted_latencies_ns(free_rollout.core_action_indices.numpy()), dtype=torch.float64
        )
        return ControlVariateSamples(
            core_action_indices=free_rollout.core_action_indices,
            masks_before_each_step=free_rollout.masks_before_each_step,
            old_log_probabilities=free_log_probabilities,
            old_log_probability_mass=free_log_probability_mass,
            scaled_advantages=(free_critic_rewards - free_critic_rewards.mean()) / recent_reward_scale,
        )

    def objective_with_latency_critic(
        self,
        objective: SameBatchObjective,
        finite_rewards: torch.Tensor,
        recent: torch.Tensor,
        statistics: dict[str, object],
    ) -> SameBatchObjective:
        statistics.update(self.latency_critic.statistics() if self.latency_critic is not None else {})
        recent_reward_scale = float(recent.std(unbiased=False))
        if self.latency_critic is None or not self.latency_critic.is_ready or recent_reward_scale <= 0.0:
            return objective
        critic_rewards = -torch.as_tensor(
            self.latency_critic.predicted_latencies_ns(objective.core_action_indices.numpy()), dtype=torch.float64
        )
        residuals = finite_rewards - critic_rewards
        statistics["critic_batch_pearson"] = float(torch.corrcoef(torch.stack([finite_rewards, critic_rewards]))[0, 1])
        statistics["critic_residual_variance_ratio"] = float(
            residuals.var(unbiased=False) / finite_rewards.var(unbiased=False)
        )
        free_samples = self.control_variate_samples(recent_reward_scale)
        batch_size = objective.sample_count
        free_sample_count = int(free_samples.scaled_advantages.numel())
        combined_old_log_probabilities = torch.cat(
            [objective.old_log_probabilities, free_samples.old_log_probabilities]
        )
        return SameBatchObjective(
            core_action_indices=torch.cat([objective.core_action_indices, free_samples.core_action_indices]),
            masks_before_each_step=torch.cat([objective.masks_before_each_step, free_samples.masks_before_each_step]),
            old_log_probabilities=combined_old_log_probabilities,
            old_log_probability_mass=torch.cat(
                [objective.old_log_probability_mass, free_samples.old_log_probability_mass]
            ),
            old_placement_log_probabilities=combined_old_log_probabilities.sum(dim=1),
            scaled_rewards=torch.cat(
                [(residuals - residuals.mean()) / recent_reward_scale, free_samples.scaled_advantages]
            ),
            sample_count=batch_size + free_sample_count,
            half_batch_masks=None,
            sample_weights=torch.cat(
                [
                    torch.full((batch_size,), 1.0 / batch_size, dtype=torch.float64),
                    torch.full((free_sample_count,), 1.0 / free_sample_count, dtype=torch.float64),
                ]
            ),
            gradient_weight_scales=torch.cat(
                [
                    torch.full((batch_size,), 1.0 / (batch_size - 1), dtype=torch.float64),
                    torch.full((free_sample_count,), 1.0 / (free_sample_count - 1), dtype=torch.float64),
                ]
            ),
            kl_sample_count=batch_size,
        )

    def measure_parameters(self, objective: SameBatchObjective, parameters: torch.Tensor) -> CandidateMeasurement:
        vector_to_parameters(parameters.float(), self.live_parameters)
        with torch.no_grad():
            new_log_probabilities, new_log_probability_mass = self.actor.evaluate_batch_with_log_probability_mass(
                objective.core_action_indices, objective.masks_before_each_step
            )
        if objective.sample_weights is not None:
            return measure_control_variate_parameters(objective, new_log_probabilities, new_log_probability_mass)
        placement_kl = float(
            placement_kl_from_per_step_kl(
                exact_categorical_kl(objective.old_log_probability_mass, new_log_probability_mass)
            )
        )
        ratio = (new_log_probabilities.sum(dim=1) - objective.old_placement_log_probabilities).exp()
        estimator_gain = float(self.estimate(ratio, objective.scaled_rewards).gain)
        return CandidateMeasurement(
            placement_kl=placement_kl,
            same_batch_gain=float((ratio * objective.scaled_rewards).mean()),
            estimator_gain=estimator_gain,
            judging_gains=self.judging_gains(objective, ratio, estimator_gain),
            new_log_probability_mass=new_log_probability_mass,
            per_step_log_ratio=new_log_probabilities - objective.old_log_probabilities,
        )

    def estimate(self, placement_ratio: torch.Tensor, scaled_rewards: torch.Tensor) -> SameBatchEstimate:
        return estimate_same_batch_gain(
            self.same_batch_estimator, placement_ratio, scaled_rewards, self.confidence_bound_standard_errors
        )

    def judging_gains(
        self, objective: SameBatchObjective, placement_ratio: torch.Tensor, estimator_gain: float
    ) -> tuple[float, ...]:
        if objective.half_batch_masks is None:
            return (estimator_gain,)
        return tuple(
            float(self.estimate(placement_ratio[half_mask], objective.scaled_rewards[half_mask]).gain)
            for half_mask in objective.half_batch_masks
        )

    def judging_gains_at_old_parameters(self, objective: SameBatchObjective) -> tuple[float, ...]:
        if objective.sample_weights is not None:
            return (float((objective.sample_weights * objective.scaled_rewards).sum()),)
        unit_ratio = torch.ones_like(objective.scaled_rewards)
        return self.judging_gains(
            objective, unit_ratio, float(self.estimate(unit_ratio, objective.scaled_rewards).gain)
        )

    def direction_gradient_weights(
        self, objective: SameBatchObjective, placement_ratio: torch.Tensor, direction_sample_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if objective.gradient_weight_scales is not None:
            return objective.gradient_weight_scales * placement_ratio * objective.scaled_rewards
        if direction_sample_mask is None:
            return self.estimate(placement_ratio, objective.scaled_rewards).gradient_weights
        weights = torch.zeros_like(placement_ratio)
        weights[direction_sample_mask] = self.estimate(
            placement_ratio[direction_sample_mask], objective.scaled_rewards[direction_sample_mask]
        ).gradient_weights
        return weights

    def same_batch_gradient(
        self, objective: SameBatchObjective, parameters: torch.Tensor, direction_sample_mask: torch.Tensor | None
    ) -> torch.Tensor:
        vector_to_parameters(parameters.float(), self.live_parameters)
        current_placement_log_probabilities = self.actor.evaluate_batch_with_log_probability_mass(
            objective.core_action_indices, objective.masks_before_each_step
        )[0].sum(dim=1)
        ratio = (current_placement_log_probabilities.detach() - objective.old_placement_log_probabilities).exp()
        weights = self.direction_gradient_weights(objective, ratio, direction_sample_mask)
        same_batch_objective = (weights * current_placement_log_probabilities).sum()
        return flat_gradient(same_batch_objective, self.live_parameters).double()

    def exact_natural_gradient_direction(
        self, objective: SameBatchObjective, parameters: torch.Tensor, direction_sample_mask: torch.Tensor | None
    ) -> torch.Tensor:
        vector_to_parameters(parameters.float(), self.live_parameters)
        tile_distribution = self.actor.router_scoring_network.tile_distribution_network.compute_tile_distribution(
            self.actor.tile_features
        )
        distribution_parameters = torch.cat([tile_distribution.loc, tile_distribution.scale.log()], dim=1)
        distribution_parameter_jacobian = parameter_jacobian(distribution_parameters, self.live_parameters).double()
        distribution_parameter_leaf = distribution_parameters.detach().double().requires_grad_()
        router_coordinates = self.actor.router_scoring_network.router_coordinates.double()
        log_probability_mass = masked_router_log_probability_mass(
            distribution_parameter_leaf, router_coordinates, objective.masks_before_each_step
        )
        placement_log_probabilities = (
            log_probability_mass.gather(-1, objective.core_action_indices.unsqueeze(-1)).squeeze(-1).sum(dim=1)
        )
        ratio = (placement_log_probabilities.detach() - objective.old_placement_log_probabilities).exp()
        weights = self.direction_gradient_weights(objective, ratio, direction_sample_mask).detach()
        distribution_parameter_gradient = torch.autograd.grad(
            (weights * placement_log_probabilities).sum(), distribution_parameter_leaf
        )[0]
        fisher_blocks = tile_fisher_blocks(
            log_probability_mass.detach(),
            router_score_jacobian(distribution_parameter_leaf.detach(), router_coordinates),
        )
        natural_distribution_step = torch.einsum(
            "tac,tc->ta", torch.linalg.pinv(fisher_blocks, hermitian=True), distribution_parameter_gradient
        )
        return torch.matmul(torch.linalg.pinv(distribution_parameter_jacobian), natural_distribution_step.reshape(-1))

    def walk_kl_radius(
        self, objective: SameBatchObjective, statistics: dict[str, object]
    ) -> CandidateMeasurement | None:
        parameters = parameters_to_vector(self.live_parameters).detach().double()
        reached_kl = 0.0
        reached_judging_gains = self.judging_gains_at_old_parameters(objective)
        final_measurement: CandidateMeasurement | None = None
        record = InnerWalkRecord()
        increment = self.delta / self.inner_step_count
        for inner_step in range(self.inner_step_count):
            direction_sample_mask, judging_index = direction_mask_and_judging_index(objective, inner_step)
            gradient = self.same_batch_gradient(objective, parameters, direction_sample_mask)
            direction = (
                self.exact_natural_gradient_direction(objective, parameters, direction_sample_mask)
                if self.direction_rule == EXACT_NATURAL_GRADIENT_DIRECTION_RULE
                else self.accumulate_gradient_and_return_direction(gradient)
            )
            if inner_step == 0:
                record_first_step_direction_statistics(statistics, gradient, direction)
            if not bool(direction.any()) or not bool(torch.isfinite(direction).all()):
                break
            line_search = KlRadiusLineSearch(
                lambda candidate: self.measure_parameters(objective, candidate), parameters, direction
            )
            candidates = line_search.candidates(
                RadiusTarget(floor=increment * inner_step, increment=increment, reached_kl=reached_kl)
            )
            judged_gains = [candidate.measurement.judging_gains[judging_index] for candidate in candidates]
            if inner_step == 0:
                statistics["step_gains"] = [candidate.measurement.same_batch_gain for candidate in candidates]
                statistics["step_estimator_gains"] = [candidate.measurement.estimator_gain for candidate in candidates]
                statistics["step_judged_gains"] = judged_gains
            best_index = max(range(len(candidates)), key=judged_gains.__getitem__)
            if judged_gains[best_index] <= reached_judging_gains[judging_index]:
                break
            best_candidate = candidates[best_index]
            final_measurement = best_candidate.measurement
            parameters += best_candidate.step_length * direction
            reached_kl = final_measurement.placement_kl
            reached_judging_gains = final_measurement.judging_gains
            record.exact_gains.append(final_measurement.same_batch_gain)
            record.estimator_gains.append(final_measurement.estimator_gain)
            record.judged_gains.append(final_measurement.judging_gains[judging_index])
            record.step_lengths.append(float(best_candidate.step_length))
            statistics["step_fraction"] = (increment * inner_step + best_candidate.fraction * increment) / self.delta
        vector_to_parameters(parameters.float(), self.live_parameters)
        statistics["inner_steps"] = len(record.exact_gains)
        statistics["inner_gains"] = record.exact_gains
        statistics["inner_estimator_gains"] = record.estimator_gains
        statistics["inner_judged_gains"] = record.judged_gains
        statistics["inner_alphas"] = record.step_lengths
        return final_measurement

    def accumulate_gradient_and_return_direction(self, gradient: torch.Tensor) -> torch.Tensor:
        self.gradient_count += 1
        self.first_moment = ADAM_FIRST_MOMENT_DECAY * self.first_moment + (1.0 - ADAM_FIRST_MOMENT_DECAY) * gradient
        self.second_moment = (
            ADAM_SECOND_MOMENT_DECAY * self.second_moment + (1.0 - ADAM_SECOND_MOMENT_DECAY) * gradient**2
        )
        first = self.first_moment / (1.0 - ADAM_FIRST_MOMENT_DECAY**self.gradient_count)
        second = self.second_moment / (1.0 - ADAM_SECOND_MOMENT_DECAY**self.gradient_count)
        return first / (second.sqrt() + ADAM_EPSILON)

    def adapt_delta(self, mean_latency: float) -> float | None:
        self.mean_latencies.append(mean_latency)
        count = len(self.mean_latencies)
        window = self.delta_window_update_count
        if count < 2 * window or count % window:
            return None
        recent_mean = sum(self.mean_latencies[-window:]) / window
        earlier_mean = sum(self.mean_latencies[-2 * window : -window]) / window
        ratio = recent_mean / earlier_mean
        if not self.adapts_kl_delta_to_mean_latency:
            return ratio
        if ratio < IMPROVED_MEAN_LATENCY_RATIO:
            self.delta = min(self.delta * DELTA_GROWTH_FACTOR, self.kl_delta_maximum)
        elif ratio >= 1.0:
            self.delta = max(self.delta * DELTA_SHRINK_FACTOR, DELTA_FLOOR)
        return ratio


def direction_mask_and_judging_index(objective: SameBatchObjective, inner_step: int) -> tuple[torch.Tensor | None, int]:
    if objective.half_batch_masks is None:
        return None, 0
    return objective.half_batch_masks[inner_step % HALF_BATCH_COUNT], (inner_step + 1) % HALF_BATCH_COUNT


def record_first_step_direction_statistics(
    statistics: dict[str, object], gradient: torch.Tensor, direction: torch.Tensor
) -> None:
    statistics["gradient_norm"] = float(gradient.norm())
    if bool(direction.any()) and bool(gradient.any()):
        statistics["direction_cosine"] = float(torch.dot(direction, gradient) / (direction.norm() * gradient.norm()))
