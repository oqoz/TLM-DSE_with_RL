from __future__ import annotations

import copy
import json
import logging
import math
import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from core_placement_reinforce.problem.placement_problem_interface import SimulationResult
from core_placement_reinforce.problem.tlm_simulator.json_values import (
    as_json_array,
    as_json_object,
    read_json_object_file,
    write_indented_json_file,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from core_placement_reinforce.problem.tile_graph import TileGraph

logger = logging.getLogger(__name__)

CASE_FILE_NAME = "case.json"
TLM_SIMULATOR_GIT_URL = "https://github.com/oqoz/tlm-simulator.git"
TLM_SIMULATOR_BINARY_NAME = "tlm_sim"
CARGO_INSTALLED_BINARY_DIRECTORY_NAME = "bin"
INSTALLED_REVISION_FILE_SUFFIX = ".revision"
SIMULATION_TIME_LINE_PATTERN = re.compile(r"^Total simulation time: (\S+) ns$", re.MULTILINE)


@dataclass(frozen=True)
class TlmSimulatorSettings:
    case_path: Path
    group_id: str
    binary_path: Path
    tile_graph: TileGraph
    timeout_seconds: float


@dataclass(frozen=True)
class ComputeRouterOverrideTarget:
    placement_index: int
    node_name: str
    tile_local_index: int


@dataclass(frozen=True)
class TlmSimulatorEvaluatorFactory:
    settings: TlmSimulatorSettings

    def __call__(self, scratch_directory: Path | None) -> TlmSimulatorEvaluator:
        return TlmSimulatorEvaluator(self.settings, scratch_directory)


class TlmSimulatorEvaluator:
    def __init__(self, settings: TlmSimulatorSettings, scratch_directory: Path | None) -> None:
        self.settings = settings
        self.binary_path = settings.binary_path.resolve()
        if not math.isfinite(settings.timeout_seconds) or settings.timeout_seconds <= 0.0:
            message = "timeout_seconds must be finite and positive"
            raise ValueError(message)
        if not self.binary_path.is_file():
            message = f"tlm_sim binary not found: {self.binary_path}"
            raise FileNotFoundError(message)
        self.owns_scratch_directory = scratch_directory is None
        self.scratch_directory_path = (
            Path(tempfile.mkdtemp(prefix="core_placement_simulator_")).resolve()
            if scratch_directory is None
            else scratch_directory.resolve()
        )
        self.scratch_directory_path.mkdir(parents=True, exist_ok=True)
        self.case_template = read_json_object_file(settings.case_path)
        self.compute_router_override_targets = build_compute_router_override_targets(settings.tile_graph)

    @property
    def scratch_directory(self) -> Path | None:
        return self.scratch_directory_path

    def worker_factory(self) -> TlmSimulatorEvaluatorFactory:
        return TlmSimulatorEvaluatorFactory(self.settings)

    def evaluate(self, placement: Sequence[int]) -> SimulationResult:
        case_path = self.scratch_directory_path / CASE_FILE_NAME
        case_path.write_text(json.dumps(self.build_case(placement)), encoding="utf-8")
        return self.run_simulator(case_path)

    def write_placement_in_simulator_input_format(self, placement: Sequence[int], directory: Path) -> None:
        write_indented_json_file(directory / CASE_FILE_NAME, self.build_case(placement))

    def close(self) -> None:
        if self.owns_scratch_directory and self.scratch_directory_path.exists():
            shutil.rmtree(self.scratch_directory_path, ignore_errors=True)

    def compute_router_ids_in_simulator_input_order(self, placement: Sequence[int]) -> list[int]:
        required_length = self.settings.tile_graph.tile_count
        if len(placement) < required_length:
            message = (
                f"placement is shorter than the tile count: expected at least {required_length}, got {len(placement)}."
            )
            raise ValueError(message)
        return [int(placement[target.placement_index]) for target in self.compute_router_override_targets]

    def build_case(self, placement: Sequence[int]) -> dict[str, object]:
        case = copy.deepcopy(self.case_template)
        group = next(
            as_json_object(group)
            for group in as_json_array(case["layer_groups"])
            if as_json_object(group)["id"] == self.settings.group_id
        )
        nodes = as_json_object(group["nodes"])
        compute_router_ids = self.compute_router_ids_in_simulator_input_order(placement)
        for target, router_id in zip(self.compute_router_override_targets, compute_router_ids, strict=True):
            routers = as_json_array(as_json_object(as_json_object(nodes[target.node_name])["placement"])["routers"])
            routers[target.tile_local_index] = int(router_id)
        return case

    def run_simulator(self, case_path: Path) -> SimulationResult:
        command = [str(self.binary_path), f"--case={case_path}", f"--group={self.settings.group_id}"]
        try:
            completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.settings.timeout_seconds,
                cwd=self.scratch_directory_path,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            return SimulationResult(
                execution_time_ns=math.inf,
                stdout=decode_process_output(error.stdout),
                stderr=f"tlm_sim timed out after {self.settings.timeout_seconds}s\n"
                + decode_process_output(error.stderr),
                returncode=-1,
            )
        except OSError as error:
            return SimulationResult(
                execution_time_ns=math.inf, stdout="", stderr=f"could not execute tlm_sim: {error}", returncode=-1
            )
        latency_ns = parse_simulation_time_ns(completed.stdout) if completed.returncode == 0 else math.inf
        stderr = completed.stderr
        if completed.returncode == 0 and not math.isfinite(latency_ns):
            stderr = f"{stderr}\ntlm_sim did not report a valid simulation time".strip()
        return SimulationResult(
            execution_time_ns=latency_ns, stdout=completed.stdout, stderr=stderr, returncode=completed.returncode
        )


def build_compute_router_override_targets(tile_graph: TileGraph) -> list[ComputeRouterOverrideTarget]:
    ordered_tile_indices = sorted(
        tile_graph.compute_tile_indices,
        key=lambda tile_index: (tile_graph.tile_local_indices[tile_index], tile_index),
    )
    return [
        ComputeRouterOverrideTarget(
            placement_index=tile_index,
            node_name=tile_graph.tile_node_names[tile_index],
            tile_local_index=tile_graph.tile_local_indices[tile_index],
        )
        for tile_index in ordered_tile_indices
    ]


def decode_process_output(output: str | bytes | None) -> str:
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output or ""


def parse_simulation_time_ns(stdout: str) -> float:
    match = SIMULATION_TIME_LINE_PATTERN.search(stdout)
    if match is None:
        return math.inf
    try:
        latency_ns = float(match.group(1))
    except ValueError:
        return math.inf
    return latency_ns if math.isfinite(latency_ns) and latency_ns >= 0.0 else math.inf


def installed_revision_file_path(binary_path: Path) -> Path:
    return binary_path.with_name(f"{binary_path.name}{INSTALLED_REVISION_FILE_SUFFIX}")


def read_installed_tlm_simulator_revision(binary_path: Path) -> str | None:
    revision_file_path = installed_revision_file_path(binary_path)
    if not revision_file_path.is_file():
        return None
    return revision_file_path.read_text(encoding="utf-8").strip() or None


def install_tlm_simulator_binary_with_cargo_if_missing(binary_path: Path, pinned_revision: str | None) -> None:
    if binary_path.is_file():
        return
    if pinned_revision is None:
        message = f"{binary_path} does not exist; set simulator_revision to the tlm-simulator commit to install"
        raise ValueError(message)
    cargo_path = shutil.which("cargo")
    if cargo_path is None:
        message = f"{binary_path} does not exist and cargo is not on PATH to install {TLM_SIMULATOR_GIT_URL}"
        raise FileNotFoundError(message)
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Installing simulator")
    logger.info("  source=%s revision=%s binary=%s", TLM_SIMULATOR_GIT_URL, pinned_revision, binary_path)
    with tempfile.TemporaryDirectory(prefix="cargo_install_", dir=binary_path.parent) as cargo_install_root:
        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [
                cargo_path,
                "install",
                "--locked",
                "--git",
                TLM_SIMULATOR_GIT_URL,
                "--rev",
                pinned_revision,
                "--root",
                cargo_install_root,
                TLM_SIMULATOR_BINARY_NAME,
            ],
            check=True,
        )
        installed_revision_file_path(binary_path).write_text(f"{pinned_revision}\n", encoding="utf-8")
        Path(cargo_install_root, CARGO_INSTALLED_BINARY_DIRECTORY_NAME, TLM_SIMULATOR_BINARY_NAME).replace(binary_path)
