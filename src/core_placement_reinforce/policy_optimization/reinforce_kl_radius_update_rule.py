from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from core_placement_reinforce.run_settings import read_boolean_setting, read_float_setting, read_integer_setting

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.actors.sequential_masked_actor import SequentialMaskedActor
    from core_placement_reinforce.critics.placement_critic import CriticSamples, PlacementCritic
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
        "inner_steps": 0,
        "inner_gains": [],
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


@dataclass(frozen=True)
class CandidateMeasurement:
    placement_kl: float
    same_batch_gain: float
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
    sample_weights: torch.Tensor | None = None
    gradient_weight_scales: torch.Tensor | None = None
    kl_sample_count: int = 0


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
        new_log_probability_mass=new_log_probability_mass[:batch_size],
        per_step_log_ratio=new_log_probabilities[:batch_size] - objective.old_log_probabilities[:batch_size],
    )


class ReinforceKlRadiusUpdateRule:
    def __init__(
        self,
        actor: SequentialMaskedActor,
        settings: Mapping[str, object],
        critic: PlacementCritic,
    ) -> None:
        self.actor = actor
        self.critic = critic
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
            **self.critic.training_meta(),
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
        finite_rollout = rollout.select_samples(finite)
        finite_rewards = rewards[finite].double()
        if finite_rewards.numel() == 0:
            return 0.0
        statistics["delta_ratio"] = self.adapt_delta(float(-finite_rewards.mean()))
        statistics["kl_delta"] = self.delta
        if finite_rewards.numel() < MINIMUM_SAMPLES_FOR_LEAVE_ONE_OUT:
            return 0.0
        self.recent_rewards.extend(finite_rewards.tolist())
        reward_scale = float(torch.tensor(list(self.recent_rewards), dtype=torch.float64).std(unbiased=False))
        statistics["reward_scale"] = reward_scale
        samples = self.critic.critic_samples(finite_rollout, finite_rewards, reward_scale)
        self.critic.observe(finite_rollout, finite_rewards)
        statistics.update(samples.critic_statistics)
        objective = self.same_batch_objective(samples, statistics)
        if not bool(samples.scaled_advantages.any()):
            self.accumulate_gradient_and_return_direction(torch.zeros_like(self.first_moment))
            return 0.0
        final_measurement = self.walk_kl_radius(objective, statistics)
        if final_measurement is None:
            return 0.0
        statistics["step_kl"] = final_measurement.placement_kl
        statistics["step_gain"] = final_measurement.same_batch_gain
        statistics["step_gain_ns"] = final_measurement.same_batch_gain * float(finite_rewards.std(unbiased=False))
        statistics["tile_changes"] = float(
            expected_changed_tile_count(
                objective.old_log_probability_mass[: samples.evaluated_sample_count],
                final_measurement.new_log_probability_mass,
            )
        )
        statistics["joint_ess"] = placement_effective_sample_ratio(final_measurement.per_step_log_ratio)
        return -final_measurement.same_batch_gain

    def same_batch_objective(self, samples: CriticSamples, statistics: dict[str, object]) -> SameBatchObjective:
        with torch.no_grad():
            old_log_probabilities, old_log_probability_mass = self.actor.evaluate_batch_with_log_probability_mass(
                samples.rollout.core_action_indices, samples.rollout.masks_before_each_step
            )
        evaluated_sample_count = samples.evaluated_sample_count
        old_entropy = masked_categorical_entropy(old_log_probability_mass[:evaluated_sample_count])
        statistics["entropy"] = float(old_entropy.mean())
        statistics["joint_entropy"] = float(old_entropy.sum(dim=1).mean())
        sample_count = int(samples.scaled_advantages.numel())
        weighted = samples.has_free_samples
        return SameBatchObjective(
            core_action_indices=samples.rollout.core_action_indices,
            masks_before_each_step=samples.rollout.masks_before_each_step,
            old_log_probabilities=old_log_probabilities,
            old_log_probability_mass=old_log_probability_mass,
            old_placement_log_probabilities=old_log_probabilities.sum(dim=1),
            scaled_rewards=samples.scaled_advantages,
            sample_count=sample_count,
            sample_weights=samples.sample_weights if weighted else None,
            gradient_weight_scales=1.0 / (samples.group_sizes - 1.0) if weighted else None,
            kl_sample_count=evaluated_sample_count,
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
        return CandidateMeasurement(
            placement_kl=placement_kl,
            same_batch_gain=float((ratio * objective.scaled_rewards).mean()),
            new_log_probability_mass=new_log_probability_mass,
            per_step_log_ratio=new_log_probabilities - objective.old_log_probabilities,
        )

    @staticmethod
    def same_batch_gain_at_old_parameters(objective: SameBatchObjective) -> float:
        if objective.sample_weights is not None:
            return float((objective.sample_weights * objective.scaled_rewards).sum())
        return float((torch.ones_like(objective.scaled_rewards) * objective.scaled_rewards).mean())

    @staticmethod
    def gradient_weights(objective: SameBatchObjective, placement_ratio: torch.Tensor) -> torch.Tensor:
        if objective.gradient_weight_scales is not None:
            return objective.gradient_weight_scales * placement_ratio * objective.scaled_rewards
        return placement_ratio * objective.scaled_rewards / (objective.sample_count - 1)

    def same_batch_gradient(self, objective: SameBatchObjective, parameters: torch.Tensor) -> torch.Tensor:
        vector_to_parameters(parameters.float(), self.live_parameters)
        current_placement_log_probabilities = self.actor.evaluate_batch_with_log_probability_mass(
            objective.core_action_indices, objective.masks_before_each_step
        )[0].sum(dim=1)
        ratio = (current_placement_log_probabilities.detach() - objective.old_placement_log_probabilities).exp()
        weights = self.gradient_weights(objective, ratio)
        same_batch_objective = (weights * current_placement_log_probabilities).sum()
        return flat_gradient(same_batch_objective, self.live_parameters).double()

    def walk_kl_radius(
        self, objective: SameBatchObjective, statistics: dict[str, object]
    ) -> CandidateMeasurement | None:
        parameters = parameters_to_vector(self.live_parameters).detach().double()
        reached_kl = 0.0
        reached_gain = self.same_batch_gain_at_old_parameters(objective)
        final_measurement: CandidateMeasurement | None = None
        record = InnerWalkRecord()
        increment = self.delta / self.inner_step_count
        for inner_step in range(self.inner_step_count):
            gradient = self.same_batch_gradient(objective, parameters)
            direction = self.accumulate_gradient_and_return_direction(gradient)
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
            gains = [candidate.measurement.same_batch_gain for candidate in candidates]
            if inner_step == 0:
                statistics["step_gains"] = gains
            best_index = max(range(len(candidates)), key=gains.__getitem__)
            if gains[best_index] <= reached_gain:
                break
            best_candidate = candidates[best_index]
            final_measurement = best_candidate.measurement
            parameters += best_candidate.step_length * direction
            reached_kl = final_measurement.placement_kl
            reached_gain = final_measurement.same_batch_gain
            record.exact_gains.append(final_measurement.same_batch_gain)
            record.step_lengths.append(float(best_candidate.step_length))
            statistics["step_fraction"] = (increment * inner_step + best_candidate.fraction * increment) / self.delta
        vector_to_parameters(parameters.float(), self.live_parameters)
        statistics["inner_steps"] = len(record.exact_gains)
        statistics["inner_gains"] = record.exact_gains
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


def record_first_step_direction_statistics(
    statistics: dict[str, object], gradient: torch.Tensor, direction: torch.Tensor
) -> None:
    statistics["gradient_norm"] = float(gradient.norm())
    if bool(direction.any()) and bool(gradient.any()):
        statistics["direction_cosine"] = float(torch.dot(direction, gradient) / (direction.norm() * gradient.norm()))
