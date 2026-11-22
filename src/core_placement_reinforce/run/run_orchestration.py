from __future__ import annotations

import logging
import time
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

from core_placement_reinforce.environment.placement_environment import PlacementEnvironment
from core_placement_reinforce.policy_optimization.policy_training_loop import DEFAULT_BATCH_SIZE, DEFAULT_UPDATE_COUNT
from core_placement_reinforce.problem.placement_problem_interface import (
    DEFAULT_SIMULATOR_IS_TRUSTED,
    MODE_SUPPORTED_BY_UNTRUSTED_SIMULATOR,
    SIMULATOR_IS_TRUSTED_SETTING_KEY,
    load_placement_problem_source,
)
from core_placement_reinforce.result_diagrams.best_latency_by_evaluation_plot import (
    write_best_latency_by_evaluation_svg,
)
from core_placement_reinforce.run.reproducibility import configure_reproducibility
from core_placement_reinforce.run.run_artifacts import (
    RunMetadataInputs,
    RunSpec,
    RunSummary,
    save_global_best,
    save_run_metadata,
    write_multi_run_summary,
)
from core_placement_reinforce.run.run_configuration import load_run_config, resolve_path, resolve_processor_budget
from core_placement_reinforce.run.terminal_progress_display import (
    PROGRESS_LOG_FILE_NAME,
    RunProgressSource,
    TerminalRunProgressDisplay,
)
from core_placement_reinforce.run.trial_runner import TrialPayload, run_trial
from core_placement_reinforce.run_settings import read_boolean_setting, read_integer_setting
from core_placement_reinforce.tiles.tile_list import TileList

logger = logging.getLogger(__name__)

SECONDS_PER_HOUR = 3600
SECONDS_PER_MINUTE = 60


def format_elapsed(elapsed_seconds: float) -> str:
    hours, remainder = divmod(int(elapsed_seconds), SECONDS_PER_HOUR)
    minutes, seconds = divmod(remainder, SECONDS_PER_MINUTE)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def format_relative_to_working_directory(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def crashed_run_summary(run_spec: RunSpec, error: Exception) -> RunSummary:
    return RunSummary(
        run_index=run_spec.run_index,
        seed=run_spec.seed,
        run_directory=run_spec.run_directory,
        crashed=True,
        error=repr(error),
    )


def collect_run_summaries(payloads: list[TrialPayload], futures: list[Future[RunSummary]]) -> list[RunSummary]:
    summaries: list[RunSummary] = []
    for payload, future in zip(payloads, futures, strict=True):
        try:
            summaries.append(future.result())
        except Exception as error:
            logger.exception("run %03d seed %d crashed", payload.run_spec.run_index, payload.run_spec.seed)
            summaries.append(crashed_run_summary(payload.run_spec, error))
    return summaries


def run_all_trials(payloads: list[TrialPayload], progress_display: TerminalRunProgressDisplay) -> list[RunSummary]:
    executor: Executor = (
        ThreadPoolExecutor(max_workers=1)
        if len(payloads) == 1
        else ProcessPoolExecutor(max_workers=len(payloads), mp_context=get_context("fork"))
    )
    with executor:
        futures = [executor.submit(run_trial, payload) for payload in payloads]
        progress_display.redraw_until_done(futures)
        return collect_run_summaries(payloads, futures)


def build_progress_display(config: dict[str, object], run_specs: list[RunSpec]) -> TerminalRunProgressDisplay:
    return TerminalRunProgressDisplay(
        [
            RunProgressSource(
                run_index=run_spec.run_index, progress_log_path=run_spec.run_directory / PROGRESS_LOG_FILE_NAME
            )
            for run_spec in run_specs
        ],
        total_sample_count_per_run=(
            read_integer_setting(config, "num_updates", DEFAULT_UPDATE_COUNT)
            * read_integer_setting(config, "batch_size", DEFAULT_BATCH_SIZE)
        ),
    )


def build_run_specs(batch_root: Path, base_seed: int, run_count: int) -> list[RunSpec]:
    return [
        RunSpec(
            run_index=run_index,
            seed=base_seed + run_index,
            run_directory=(
                batch_root if run_count == 1 else batch_root / f"run_{run_index:03d}_seed_{base_seed + run_index}"
            ),
        )
        for run_index in range(run_count)
    ]


@dataclass(frozen=True)
class RunParallelism:
    run_count: int
    processor_count: int
    episode_parallelism: int


def resolve_run_parallelism(config: dict[str, object]) -> RunParallelism:
    run_count = max(1, read_integer_setting(config, "runs", 1))
    processor_count = resolve_processor_budget(
        requested_processor_count=read_integer_setting(config, "processors", 0), run_count=run_count
    )
    return RunParallelism(
        run_count=run_count,
        processor_count=processor_count,
        episode_parallelism=max(1, processor_count // run_count),
    )


def create_batch_root(config: dict[str, object], config_path: Path) -> Path:
    output_directory = resolve_path(config_path.parent, str(config["output_dir"]))
    batch_root = output_directory / datetime.now(UTC).astimezone().strftime("%Y%m%d_%H%M%S")
    batch_root.mkdir(parents=True, exist_ok=True)
    return batch_root


def build_trial_payloads(base_payload: TrialPayload, run_specs: list[RunSpec]) -> list[TrialPayload]:
    if len(run_specs) == 1:
        return [base_payload]
    return [
        replace(base_payload, config={**base_payload.config, "seed": run_spec.seed}, run_spec=run_spec)
        for run_spec in run_specs
    ]


def report_batch_results(batch_root: Path, summaries: list[RunSummary]) -> None:
    summary_path = write_multi_run_summary(batch_root, summaries)
    global_best_directory = save_global_best(batch_root, summaries)
    best_latency_svg_path = write_best_latency_by_evaluation_svg(batch_root, summaries)
    logger.info("Done")
    logger.info(
        "  summary=%s global_best=%s best_latency_svg=%s",
        format_relative_to_working_directory(summary_path),
        "-" if global_best_directory is None else format_relative_to_working_directory(global_best_directory),
        "-" if best_latency_svg_path is None else format_relative_to_working_directory(best_latency_svg_path),
    )


def warn_when_untrusted_simulator_gets_unsupported_mode(config: dict[str, object]) -> None:
    simulator_is_trusted = read_boolean_setting(
        config, SIMULATOR_IS_TRUSTED_SETTING_KEY, default=DEFAULT_SIMULATOR_IS_TRUSTED
    )
    simulation_mode = str(config["sim_mode"]).strip().lower()
    if not simulator_is_trusted and simulation_mode != MODE_SUPPORTED_BY_UNTRUSTED_SIMULATOR:
        logger.warning(
            "trusted: false runs %s as fast_sim, which supports only sim_mode %s; "
            "sim_mode %s will make every evaluation fail",
            config.get("binary_path"),
            MODE_SUPPORTED_BY_UNTRUSTED_SIMULATOR,
            simulation_mode,
        )


def run_from_config_path(config_path: Path) -> int:
    started_at_monotonic_seconds = time.monotonic()
    config = load_run_config(config_path)
    warn_when_untrusted_simulator_gets_unsupported_mode(config)
    problem_source = load_placement_problem_source(config)
    problem_source.create_shared_evaluation_resources_before_parallel_runs()
    batch_root = create_batch_root(config, config_path)
    tile_graph = TileList.from_layer_group(problem_source.layer_group()).tile_graph
    environment = PlacementEnvironment(hardware=problem_source.hardware(), tile_graph=tile_graph)
    base_seed = read_integer_setting(config, "seed", 0)
    reproducibility = configure_reproducibility(base_seed)
    parallelism = resolve_run_parallelism(config)
    config["episode_parallelism"] = parallelism.episode_parallelism
    run_specs = build_run_specs(batch_root, base_seed, parallelism.run_count)
    shared_artifacts = save_run_metadata(
        RunMetadataInputs(
            batch_root=batch_root,
            tile_graph=tile_graph,
            environment=environment,
            config=config,
            reproducibility=reproducibility,
            run_specs=run_specs,
            config_path=config_path,
        )
    )
    logger.info("Training")
    logger.info(
        "  group=%s tiles=%d runs=%d processors=%d episode_parallelism=%d batch_root=%s",
        tile_graph.group_key,
        tile_graph.tile_count,
        parallelism.run_count,
        parallelism.processor_count,
        parallelism.episode_parallelism,
        format_relative_to_working_directory(batch_root),
    )
    summaries = run_all_trials(
        build_trial_payloads(
            TrialPayload(
                config=config,
                problem_source=problem_source,
                batch_root=batch_root,
                shared_artifacts=shared_artifacts,
                run_spec=run_specs[0],
            ),
            run_specs,
        ),
        build_progress_display(config, run_specs),
    )
    report_batch_results(batch_root, summaries)
    logger.info("Total time: %s", format_elapsed(time.monotonic() - started_at_monotonic_seconds))
    return 1 if any(summary.crashed for summary in summaries) else 0
