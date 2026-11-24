from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from core_placement_reinforce.latency_critic.hypothesis_posterior import HypothesisPosterior, hypothesis_posterior

if TYPE_CHECKING:
    import numpy.typing as npt

    from core_placement_reinforce.latency_critic.latency_critic_problem_data import LatencyCriticProblemData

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
    def __init__(self, problem: LatencyCriticProblemData) -> None:
        self.problem = problem
        self.flow_info = np.ascontiguousarray(
            np.concatenate([problem.flow_source_entity[:, None], problem.flow_destination_entities], axis=1),
            dtype=np.int64,
        )
        self.flow_flits = np.asarray(
            [flits_of_flow(int(byte_count)) for byte_count in problem.flow_bytes], dtype=np.int64
        )
        self.history = LinkLoadCriticHistory()
        self.posterior: HypothesisPosterior | None = None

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

    def observe(self, core_action_indices: IntegerArray, latencies_ns: FloatArray) -> None:
        finite = np.isfinite(latencies_ns)
        if not finite.any():
            return
        self.history.features_per_hypothesis.append(self.link_load_features(core_action_indices[finite]))
        self.history.latencies_ns.append(np.asarray(latencies_ns[finite], dtype=np.float64))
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
        }
