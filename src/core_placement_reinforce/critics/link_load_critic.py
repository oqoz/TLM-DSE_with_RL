from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from numba import njit

from core_placement_reinforce.critics.hypothesis_posterior import HypothesisPosterior, hypothesis_posterior
from core_placement_reinforce.critics.placement_critic import (
    CriticSamples,
    centred_and_scaled,
    concatenate_rollouts,
    evaluated_samples_only,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from core_placement_reinforce.actors.rollout_batch import RolloutBatch
    from core_placement_reinforce.critics.latency_critic_problem_data import LatencyCriticProblemData
    from core_placement_reinforce.critics.placement_critic import RolloutSampler

    IntegerArray = npt.NDArray[np.int64]
    FloatArray = npt.NDArray[np.float64]

PORT_COUNT = 5
EAST_PORT = 2
WEST_PORT = 4
NORTH_PORT = 1
SOUTH_PORT = 3
NO_ENTITY = -1
NEVER_STAMPED = -1
FLOW_SOURCE_ENTITY = 0
FLOW_FIRST_DESTINATION = 1
PACKET_PAYLOAD_BYTES = 512
FLIT_PAYLOAD_BYTES = 32
RECENCY_HALF_LIFE_SAMPLES = 640.0
LINK_LOAD_HYPOTHESES = ((True, True), (True, False), (False, True), (False, False))
LINK_LOAD_CRITIC_NAME = "link_load"
LINK_LOAD_CRITIC_FREE_SAMPLE_COUNT = 1024


@njit(cache=True, error_model="numpy")
def link_index(router: int, port: int) -> int:
    return router * PORT_COUNT + port


@njit(cache=True, error_model="numpy")
def add_path_load(
    loads_and_stamps: tuple[IntegerArray, IntegerArray],
    grid: tuple[int, int],
    routers: tuple[int, int],
    flits_and_stamp: tuple[int, int],
) -> None:
    loads, stamps = loads_and_stamps
    grid_column_count, routes_x_before_y = grid
    source, destination = routers
    flits, stamp = flits_and_stamp
    x, y = source % grid_column_count, source // grid_column_count
    destination_x, destination_y = destination % grid_column_count, destination // grid_column_count
    for phase in range(2):
        moves_horizontally = (phase == 0) == (routes_x_before_y != 0)
        while (x != destination_x) if moves_horizontally else (y != destination_y):
            if moves_horizontally:
                port = EAST_PORT if destination_x > x else WEST_PORT
            else:
                port = SOUTH_PORT if destination_y > y else NORTH_PORT
            link = link_index(y * grid_column_count + x, port)
            if stamps[link] != stamp:
                stamps[link] = stamp
                loads[link] += flits
            if moves_horizontally:
                x += 1 if port == EAST_PORT else -1
            else:
                y += 1 if port == SOUTH_PORT else -1


@njit(cache=True, error_model="numpy")
def maximum_link_loads(
    entity_routers_per_placement: IntegerArray,
    flow_info: IntegerArray,
    flow_flits: IntegerArray,
    grid_and_rules: tuple[int, int, int, int],
) -> IntegerArray:
    grid_column_count, router_count, routes_x_before_y, multicast_shares_tree = grid_and_rules
    maxima = np.zeros(entity_routers_per_placement.shape[0], dtype=np.int64)
    loads = np.zeros(router_count * PORT_COUNT, dtype=np.int64)
    stamps = np.full(router_count * PORT_COUNT, NEVER_STAMPED, dtype=np.int64)
    for placement in range(entity_routers_per_placement.shape[0]):
        entity_routers = entity_routers_per_placement[placement]
        loads[:] = 0
        stamps[:] = NEVER_STAMPED
        stamp = 0
        for flow in range(flow_info.shape[0]):
            source = entity_routers[flow_info[flow, FLOW_SOURCE_ENTITY]]
            for column in range(FLOW_FIRST_DESTINATION, flow_info.shape[1]):
                entity = flow_info[flow, column]
                if entity == NO_ENTITY:
                    continue
                add_path_load(
                    (loads, stamps),
                    (grid_column_count, routes_x_before_y),
                    (source, entity_routers[entity]),
                    (flow_flits[flow], stamp),
                )
                if multicast_shares_tree == 0:
                    stamp += 1
            stamp += 1
        maxima[placement] = loads.max()
    return maxima


def all_rewards_equal(rewards: torch.Tensor) -> bool:
    return bool((rewards == rewards[0]).all())


def flits_of_flow(byte_count: int) -> int:
    packet_count = math.ceil(byte_count / PACKET_PAYLOAD_BYTES)
    return sum(
        math.ceil(min(PACKET_PAYLOAD_BYTES, byte_count - index * PACKET_PAYLOAD_BYTES) / FLIT_PAYLOAD_BYTES) + 1
        for index in range(packet_count)
    )


@dataclass
class LinkLoadCriticHistory:
    features_per_hypothesis: list[FloatArray] = field(default_factory=list)
    latencies_ns: list[FloatArray] = field(default_factory=list)


class LinkLoadLatencyCritic:
    def __init__(self, problem: LatencyCriticProblemData, sample_free_rollout: RolloutSampler) -> None:
        self.problem = problem
        self.sample_free_rollout = sample_free_rollout
        self.free_sample_count = LINK_LOAD_CRITIC_FREE_SAMPLE_COUNT
        self.flow_info = np.ascontiguousarray(
            np.concatenate([problem.flow_source_entity[:, None], problem.flow_destination_entities], axis=1),
            dtype=np.int64,
        )
        self.flow_flits = np.asarray(
            [flits_of_flow(int(byte_count)) for byte_count in problem.flow_bytes], dtype=np.int64
        )
        self.history = LinkLoadCriticHistory()
        self.posterior: HypothesisPosterior | None = None
        self.last_batch_statistics: dict[str, object] = {}

    @property
    def is_ready(self) -> bool:
        return self.posterior is not None

    def link_load_features(self, core_action_indices: IntegerArray) -> FloatArray:
        entity_routers = self.problem.entity_routers_for_core_action_indices(
            np.asarray(core_action_indices, dtype=np.int64)
        )
        return np.stack(
            [
                maximum_link_loads(
                    entity_routers,
                    self.flow_info,
                    self.flow_flits,
                    (self.problem.grid_column_count, self.problem.router_count, int(routes_x_first), int(shares_tree)),
                ).astype(np.float64)
                * self.problem.noc_period_ps
                / 1000.0
                for routes_x_first, shares_tree in LINK_LOAD_HYPOTHESES
            ]
        )

    def predicted_latencies_ns(self, core_action_indices: IntegerArray) -> FloatArray:
        if self.posterior is None:
            message = "the link-load critic has not observed any evaluation yet"
            raise RuntimeError(message)
        return self.posterior.mixture_prediction(self.link_load_features(core_action_indices))

    def critic_rewards(self, rollout: RolloutBatch) -> torch.Tensor:
        return -torch.as_tensor(self.predicted_latencies_ns(rollout.core_action_indices.numpy()), dtype=torch.float64)

    def critic_samples(self, rollout: RolloutBatch, rewards: torch.Tensor, reward_scale: float) -> CriticSamples:
        self.last_batch_statistics = {}
        if not self.is_ready or reward_scale <= 0.0 or all_rewards_equal(rewards):
            return evaluated_samples_only(rollout, centred_and_scaled(rewards, reward_scale), self.statistics())
        batch_rewards = rewards.double()
        residuals = batch_rewards - self.critic_rewards(rollout)
        self.last_batch_statistics = {
            "critic_batch_pearson": float(
                torch.corrcoef(torch.stack([batch_rewards, batch_rewards - residuals]))[0, 1]
            ),
            "critic_residual_variance_ratio": float(residuals.var(unbiased=False) / batch_rewards.var(unbiased=False)),
        }
        free_rollout = self.sample_free_rollout(self.free_sample_count)
        free_critic_rewards = self.critic_rewards(free_rollout)
        batch_size = int(batch_rewards.numel())
        free_sample_count = int(free_critic_rewards.numel())
        return CriticSamples(
            rollout=concatenate_rollouts(rollout, free_rollout),
            scaled_advantages=torch.cat(
                [centred_and_scaled(residuals, reward_scale), centred_and_scaled(free_critic_rewards, reward_scale)]
            ),
            sample_weights=torch.cat(
                [
                    torch.full((batch_size,), 1.0 / batch_size, dtype=torch.float64),
                    torch.full((free_sample_count,), 1.0 / free_sample_count, dtype=torch.float64),
                ]
            ),
            group_sizes=torch.cat(
                [
                    torch.full((batch_size,), float(batch_size), dtype=torch.float64),
                    torch.full((free_sample_count,), float(free_sample_count), dtype=torch.float64),
                ]
            ),
            evaluated_sample_count=batch_size,
            critic_statistics=self.statistics(),
        )

    def observe(self, rollout: RolloutBatch, rewards: torch.Tensor) -> None:
        latencies_ns = -rewards.double().numpy()
        finite = np.isfinite(latencies_ns)
        if not finite.any():
            return
        self.history.features_per_hypothesis.append(
            self.link_load_features(rollout.core_action_indices.numpy()[finite])
        )
        self.history.latencies_ns.append(latencies_ns[finite])
        features = np.concatenate(self.history.features_per_hypothesis, axis=1)
        latencies = np.concatenate(self.history.latencies_ns)
        age_in_samples = np.arange(len(latencies) - 1, -1, -1, dtype=np.float64)
        self.posterior = hypothesis_posterior(features, latencies, 0.5 ** (age_in_samples / RECENCY_HALF_LIFE_SAMPLES))

    def statistics(self) -> dict[str, object]:
        if self.posterior is None:
            return {"critic_ready": False}
        best = int(np.argmax(self.posterior.probabilities))
        routes_x_first, shares_tree = LINK_LOAD_HYPOTHESES[best]
        return {
            "critic_ready": True,
            "critic_routes_x_before_y": routes_x_first,
            "critic_multicast_shares_tree_links": shares_tree,
            "critic_top_probability": float(self.posterior.probabilities[best]),
            "critic_slope": self.posterior.fits[best].slope,
            "critic_intercept_ns": self.posterior.fits[best].intercept,
            "critic_weighted_r_squared": self.posterior.fits[best].weighted_coefficient_of_determination,
            **self.last_batch_statistics,
        }

    def training_meta(self) -> dict[str, object]:
        return {"critic": LINK_LOAD_CRITIC_NAME, "critic_free_samples": self.free_sample_count}
