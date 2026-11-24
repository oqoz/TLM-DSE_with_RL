from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from core_placement_reinforce.actors.prior_work_relocation_actor import PriorWorkRelocationActor
from core_placement_reinforce.actors.sequential_masked_actor import SequentialMaskedActor
from core_placement_reinforce.latency_critic.latency_critic_problem_data import build_latency_critic_problem_data
from core_placement_reinforce.latency_critic.link_load_critic import LinkLoadLatencyCritic
from core_placement_reinforce.policy_optimization.clipped_surrogate_update_rules import (
    GroupRelativePolicyOptimizationRule,
    GroupSequencePolicyOptimizationRule,
    ProximalPolicyOptimizationRule,
)
from core_placement_reinforce.policy_optimization.prior_work_per_axis_update_rule import (
    PriorWorkPerAxisUpdateRule,
    SequentialSamplerWithAxisCells,
)
from core_placement_reinforce.policy_optimization.reinforce_kl_radius_update_rule import ReinforceKlRadiusUpdateRule
from core_placement_reinforce.run_settings import read_string_setting

if TYPE_CHECKING:
    from collections.abc import Mapping

    from core_placement_reinforce.environment.placement_environment import PlacementEnvironment
    from core_placement_reinforce.policy_optimization.policy_training_loop import PolicyUpdateRule
    from core_placement_reinforce.tiles.tile_list import TileList

DEFAULT_OPTIMIZER_NAME = "gspo"
LATENCY_CRITIC_SETTING_KEY = "latency_critic"
NO_LATENCY_CRITIC = "none"
LINK_LOAD_LATENCY_CRITIC = "link_load"
OPTIMIZERS_WITH_LATENCY_CRITIC = frozenset({"ppo", "reinforce"})
PRIOR_WORK_OPTIMIZER_NAME = "prior_work"
PRIOR_WORK_SEQUENTIAL_OPTIMIZER_NAME = "prior_work_sequential"
OPTIMIZER_NAMES = frozenset(
    {"grpo", "ppo", "gspo", "tapo", "reinforce", PRIOR_WORK_OPTIMIZER_NAME, PRIOR_WORK_SEQUENTIAL_OPTIMIZER_NAME}
)


@dataclass(frozen=True)
class ActorAndUpdateRule:
    actor: SequentialMaskedActor | PriorWorkRelocationActor
    update_rule: PolicyUpdateRule


def read_optimizer_name(settings: Mapping[str, object]) -> str:
    return read_string_setting(settings, "optimizer", DEFAULT_OPTIMIZER_NAME).strip().lower()


def build_latency_critic(
    settings: Mapping[str, object], environment: PlacementEnvironment, actor: SequentialMaskedActor
) -> LinkLoadLatencyCritic | None:
    critic_name = read_string_setting(settings, LATENCY_CRITIC_SETTING_KEY, NO_LATENCY_CRITIC)
    if critic_name == NO_LATENCY_CRITIC:
        return None
    if critic_name != LINK_LOAD_LATENCY_CRITIC:
        message = f"latency_critic must be {NO_LATENCY_CRITIC!r} or {LINK_LOAD_LATENCY_CRITIC!r}, got {critic_name!r}"
        raise ValueError(message)
    return LinkLoadLatencyCritic(
        build_latency_critic_problem_data(
            case_directory=Path(str(settings["baseline_dir"])),
            tile_graph=environment.tile_graph,
            compute_tile_names_in_step_order=actor.compute_tile_names_in_step_order,
            core_router_ids=environment.core_router_ids,
        )
    )


def build_sequential_update_rule(
    optimizer_name: str,
    actor: SequentialMaskedActor,
    settings: Mapping[str, object],
    latency_critic: LinkLoadLatencyCritic | None,
) -> PolicyUpdateRule:
    if latency_critic is not None and optimizer_name not in OPTIMIZERS_WITH_LATENCY_CRITIC:
        message = f"latency_critic is implemented for {sorted(OPTIMIZERS_WITH_LATENCY_CRITIC)}, not {optimizer_name!r}"
        raise ValueError(message)
    if optimizer_name == "grpo":
        return GroupRelativePolicyOptimizationRule(actor, settings)
    if optimizer_name == "ppo":
        return ProximalPolicyOptimizationRule(actor, settings, latency_critic)
    if optimizer_name in {"gspo", "tapo"}:
        return GroupSequencePolicyOptimizationRule(
            actor, settings, use_trajectory_prefix_ratio=optimizer_name == "tapo"
        )
    if optimizer_name == "reinforce":
        return ReinforceKlRadiusUpdateRule(actor, settings, latency_critic)
    return PriorWorkPerAxisUpdateRule(
        optimizer_name=PRIOR_WORK_SEQUENTIAL_OPTIMIZER_NAME,
        actor=actor,
        parameters=list(actor.parameters()),
        sample_batch=SequentialSamplerWithAxisCells(actor).sample_batch,
        settings=settings,
    )


def build_actor_and_update_rule(
    *, tile_list: TileList, environment: PlacementEnvironment, settings: Mapping[str, object]
) -> ActorAndUpdateRule:
    optimizer_name = read_optimizer_name(settings)
    if optimizer_name not in OPTIMIZER_NAMES:
        message = f"unknown optimizer {optimizer_name!r}; choose from {sorted(OPTIMIZER_NAMES)}"
        raise ValueError(message)
    if optimizer_name == PRIOR_WORK_OPTIMIZER_NAME:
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
                parameters=list(prior_work_actor.parameters()),
                sample_batch=prior_work_actor.sample_batch,
                settings=settings,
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
        update_rule=build_sequential_update_rule(
            optimizer_name, sequential_actor, settings, build_latency_critic(settings, environment, sequential_actor)
        ),
    )
