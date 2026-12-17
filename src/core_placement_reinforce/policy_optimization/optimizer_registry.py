from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from core_placement_reinforce.actors.prior_work_relocation_actor import PriorWorkRelocationActor
from core_placement_reinforce.actors.sequential_masked_actor import SequentialMaskedActor
from core_placement_reinforce.critics.batch_mean_baseline_critic import BatchMeanBaselineCritic
from core_placement_reinforce.critics.latency_critic_problem_data import build_latency_critic_problem_data
from core_placement_reinforce.critics.link_load_critic import LinkLoadLatencyCritic
from core_placement_reinforce.policy_optimization.clipped_surrogate_update_rules import (
    GroupRelativePolicyOptimizationRule,
    GroupSequencePolicyOptimizationRule,
    ProximalPolicyOptimizationRule,
)
from core_placement_reinforce.policy_optimization.prior_work_per_axis_update_rule import (
    PriorWorkPerAxisUpdateRule,
    SequentialActorAxisProbabilities,
)
from core_placement_reinforce.policy_optimization.reinforce_kl_radius_update_rule import ReinforceKlRadiusUpdateRule
from core_placement_reinforce.problem.tlm_simulator.problem_source import CASE_SETTING_KEY, read_requested_group_id
from core_placement_reinforce.run_settings import read_string_setting

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from core_placement_reinforce.critics.placement_critic import PlacementCritic, RolloutSampler
    from core_placement_reinforce.environment.placement_environment import PlacementEnvironment
    from core_placement_reinforce.policy_optimization.policy_training_loop import PolicyUpdateRule
    from core_placement_reinforce.tiles.tile_list import TileList

DEFAULT_OPTIMIZER_NAME = "gspo"
PRIOR_WORK_OPTIMIZER_NAME = "prior_work"
PRIOR_WORK_SEQUENTIAL_OPTIMIZER_NAME = "prior_work_sequential"
LINK_LOAD_CRITIC_OPTIMIZER_SUFFIX = "_link_load_critic"
ALGORITHM_NAMES = frozenset(
    {"grpo", "ppo", "gspo", "tapo", "reinforce", PRIOR_WORK_OPTIMIZER_NAME, PRIOR_WORK_SEQUENTIAL_OPTIMIZER_NAME}
)
OPTIMIZER_NAMES = ALGORITHM_NAMES | frozenset(
    algorithm_name + LINK_LOAD_CRITIC_OPTIMIZER_SUFFIX for algorithm_name in ALGORITHM_NAMES
)


@dataclass(frozen=True)
class ActorAndUpdateRule:
    actor: SequentialMaskedActor | PriorWorkRelocationActor
    update_rule: PolicyUpdateRule


@dataclass(frozen=True)
class OptimizerChoice:
    algorithm_name: str
    uses_link_load_critic: bool


@dataclass(frozen=True)
class CriticInputs:
    settings: Mapping[str, object]
    environment: PlacementEnvironment
    compute_tile_names_in_step_order: Sequence[str]
    sample_free_rollout: RolloutSampler


def read_optimizer_name(settings: Mapping[str, object]) -> str:
    return read_string_setting(settings, "optimizer", DEFAULT_OPTIMIZER_NAME).strip().lower()


def read_optimizer_choice(settings: Mapping[str, object]) -> OptimizerChoice:
    optimizer_name = read_optimizer_name(settings)
    if optimizer_name not in OPTIMIZER_NAMES:
        message = f"unknown optimizer {optimizer_name!r}; choose from {sorted(OPTIMIZER_NAMES)}"
        raise ValueError(message)
    return OptimizerChoice(
        algorithm_name=optimizer_name.removesuffix(LINK_LOAD_CRITIC_OPTIMIZER_SUFFIX),
        uses_link_load_critic=optimizer_name.endswith(LINK_LOAD_CRITIC_OPTIMIZER_SUFFIX),
    )


def build_critic(choice: OptimizerChoice, inputs: CriticInputs) -> PlacementCritic:
    if not choice.uses_link_load_critic:
        return BatchMeanBaselineCritic()
    return LinkLoadLatencyCritic(
        build_latency_critic_problem_data(
            case_path=Path(str(inputs.settings[CASE_SETTING_KEY])),
            group_id=read_requested_group_id(inputs.settings),
            tile_graph=inputs.environment.tile_graph,
            compute_tile_names_in_step_order=inputs.compute_tile_names_in_step_order,
            core_router_ids=inputs.environment.core_router_ids,
        ),
        inputs.sample_free_rollout,
    )


def build_sequential_update_rule(
    choice: OptimizerChoice,
    actor: SequentialMaskedActor,
    settings: Mapping[str, object],
    environment: PlacementEnvironment,
) -> PolicyUpdateRule:
    algorithm_name = choice.algorithm_name
    if algorithm_name == PRIOR_WORK_SEQUENTIAL_OPTIMIZER_NAME:
        axis_actor = SequentialActorAxisProbabilities(actor)
        sample_batch = axis_actor.sample_batch_with_axis_cells
        return PriorWorkPerAxisUpdateRule(
            optimizer_name=PRIOR_WORK_SEQUENTIAL_OPTIMIZER_NAME,
            actor=axis_actor,
            sample_batch=sample_batch,
            settings=settings,
            critic=build_critic(
                choice,
                CriticInputs(
                    settings=settings,
                    environment=environment,
                    compute_tile_names_in_step_order=actor.compute_tile_names_in_step_order,
                    sample_free_rollout=sample_batch,
                ),
            ),
        )
    critic = build_critic(
        choice,
        CriticInputs(
            settings=settings,
            environment=environment,
            compute_tile_names_in_step_order=actor.compute_tile_names_in_step_order,
            sample_free_rollout=actor.sample_batch,
        ),
    )
    if algorithm_name == "grpo":
        return GroupRelativePolicyOptimizationRule(actor, settings, critic)
    if algorithm_name == "ppo":
        return ProximalPolicyOptimizationRule(actor, settings, critic)
    if algorithm_name in {"gspo", "tapo"}:
        return GroupSequencePolicyOptimizationRule(
            actor, settings, critic, use_trajectory_prefix_ratio=algorithm_name == "tapo"
        )
    return ReinforceKlRadiusUpdateRule(actor, settings, critic)


def build_actor_and_update_rule(
    *, tile_list: TileList, environment: PlacementEnvironment, settings: Mapping[str, object]
) -> ActorAndUpdateRule:
    choice = read_optimizer_choice(settings)
    if choice.algorithm_name == PRIOR_WORK_OPTIMIZER_NAME:
        prior_work_actor = PriorWorkRelocationActor(
            tile_list=tile_list,
            core_router_ids=environment.core_router_ids,
            grid_column_count=environment.grid_column_count,
            grid_row_count=environment.grid_row_count,
        )
        return ActorAndUpdateRule(
            actor=prior_work_actor,
            update_rule=PriorWorkPerAxisUpdateRule(
                optimizer_name=PRIOR_WORK_OPTIMIZER_NAME,
                actor=prior_work_actor,
                sample_batch=prior_work_actor.sample_batch,
                settings=settings,
                critic=build_critic(
                    choice,
                    CriticInputs(
                        settings=settings,
                        environment=environment,
                        compute_tile_names_in_step_order=prior_work_actor.compute_tile_names_in_step_order,
                        sample_free_rollout=prior_work_actor.sample_batch,
                    ),
                ),
            ),
        )
    sequential_actor = SequentialMaskedActor(
        tile_list=tile_list,
        core_router_ids=environment.core_router_ids,
        grid_column_count=environment.grid_column_count,
        grid_row_count=environment.grid_row_count,
    )
    return ActorAndUpdateRule(
        actor=sequential_actor,
        update_rule=build_sequential_update_rule(choice, sequential_actor, settings, environment),
    )
