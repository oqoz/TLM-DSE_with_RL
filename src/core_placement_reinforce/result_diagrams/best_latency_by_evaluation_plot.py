from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import matplotlib as mpl
import orjson
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from core_placement_reinforce.policy_optimization.training_history import TRAINING_LOG_FILE_NAME

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from matplotlib.axes import Axes

BEST_LATENCY_BY_EVALUATION_SVG_FILE_NAME = "best_latency_by_evaluation.svg"
FIGURE_SIZE_INCHES = (16.0, 9.0)
AXIS_TICK_COUNT = 5
RUN_COLOR_MAP_NAME = "tab20"
RUN_COLOR_COUNT = 20
LATENCY_AXIS_BOTTOM_MARGIN_FRACTION = 0.03
LATENCY_AXIS_TOP_MARGIN_FRACTION = 0.05
EVALUATION_AXIS_RIGHT_MARGIN_FRACTION = 0.02
BEST_LATENCY_LINE_WIDTH_POINTS = 1.2
PERPENDICULAR_LINE_WIDTH_POINTS = 0.5
PERPENDICULAR_LINE_ALPHA = 0.45
IMPROVEMENT_MARKER_SIZE_POINTS = 3.5
IMPROVEMENT_LABEL_FONT_SIZE_POINTS = 5.0
IMPROVEMENT_LABEL_OFFSET_POINTS = (3.0, 3.0)
RUN_LEGEND_FONT_SIZE_POINTS = 7.0


class RunWithTrainingLog(Protocol):
    @property
    def run_index(self) -> int: ...

    @property
    def seed(self) -> int: ...

    @property
    def run_directory(self) -> Path: ...


@dataclass(frozen=True)
class BestLatencyImprovement:
    evaluation_count: int
    best_latency: float


@dataclass(frozen=True)
class RunBestLatencyTrace:
    run_index: int
    seed: int
    improvements: list[BestLatencyImprovement]
    final_evaluation_count: int


def read_run_best_latency_trace(run_summary: RunWithTrainingLog) -> RunBestLatencyTrace | None:
    training_log_path = run_summary.run_directory / TRAINING_LOG_FILE_NAME
    if not training_log_path.exists():
        return None
    training_log = cast("object", orjson.loads(training_log_path.read_bytes()))
    epochs = cast("dict[str, object]", training_log).get("epochs") if isinstance(training_log, dict) else None
    if not isinstance(epochs, list):
        return None
    improvements: list[BestLatencyImprovement] = []
    best_latency = math.inf
    final_evaluation_count = 0
    for epoch in cast("list[object]", epochs):
        if not isinstance(epoch, dict):
            continue
        epoch_fields = cast("dict[str, object]", epoch)
        evaluation_count = epoch_fields.get("evaluation_count_so_far")
        best_latency_so_far = epoch_fields.get("best_latency_so_far")
        if not isinstance(evaluation_count, int):
            continue
        final_evaluation_count = evaluation_count
        if isinstance(best_latency_so_far, int | float) and best_latency_so_far < best_latency:
            best_latency = float(best_latency_so_far)
            improvements.append(BestLatencyImprovement(evaluation_count=evaluation_count, best_latency=best_latency))
    if not improvements:
        return None
    return RunBestLatencyTrace(
        run_index=run_summary.run_index,
        seed=run_summary.seed,
        improvements=improvements,
        final_evaluation_count=final_evaluation_count,
    )


def run_colors(run_count: int) -> list[tuple[float, float, float, float]]:
    colormap = mpl.colormaps[RUN_COLOR_MAP_NAME]
    dark_then_light_indices = [*range(0, RUN_COLOR_COUNT, 2), *range(1, RUN_COLOR_COUNT, 2)]
    return [colormap(dark_then_light_indices[run_position % RUN_COLOR_COUNT]) for run_position in range(run_count)]


def format_latency(latency: float) -> str:
    return str(int(latency)) if float(latency).is_integer() else f"{latency:.1f}"


@dataclass(frozen=True)
class PlotLimits:
    evaluation_left: float
    evaluation_right: float
    latency_bottom: float
    latency_top: float


def plot_limits(traces: Sequence[RunBestLatencyTrace]) -> PlotLimits:
    latencies = [improvement.best_latency for trace in traces for improvement in trace.improvements]
    latency_span = max(max(latencies) - min(latencies), 1.0)
    evaluation_right = max(trace.final_evaluation_count for trace in traces)
    return PlotLimits(
        evaluation_left=0.0,
        evaluation_right=evaluation_right * (1.0 + EVALUATION_AXIS_RIGHT_MARGIN_FRACTION),
        latency_bottom=min(latencies) - LATENCY_AXIS_BOTTOM_MARGIN_FRACTION * latency_span,
        latency_top=max(latencies) + LATENCY_AXIS_TOP_MARGIN_FRACTION * latency_span,
    )


def draw_run_best_latency_trace(
    axes: Axes,
    trace: RunBestLatencyTrace,
    color: tuple[float, float, float, float],
    limits: PlotLimits,
) -> None:
    evaluation_counts = [improvement.evaluation_count for improvement in trace.improvements]
    best_latencies = [improvement.best_latency for improvement in trace.improvements]
    axes.step(
        [*evaluation_counts, trace.final_evaluation_count],
        [*best_latencies, best_latencies[-1]],
        where="post",
        color=color,
        linewidth=BEST_LATENCY_LINE_WIDTH_POINTS,
        label=f"R{trace.run_index:02d} seed {trace.seed}",
    )
    axes.vlines(
        evaluation_counts,
        limits.latency_bottom,
        best_latencies,
        colors=[color],
        linestyles="dotted",
        linewidth=PERPENDICULAR_LINE_WIDTH_POINTS,
        alpha=PERPENDICULAR_LINE_ALPHA,
    )
    axes.hlines(
        best_latencies,
        limits.evaluation_left,
        evaluation_counts,
        colors=[color],
        linestyles="dotted",
        linewidth=PERPENDICULAR_LINE_WIDTH_POINTS,
        alpha=PERPENDICULAR_LINE_ALPHA,
    )
    axes.plot(
        evaluation_counts,
        best_latencies,
        linestyle="none",
        marker="o",
        markersize=IMPROVEMENT_MARKER_SIZE_POINTS,
        markerfacecolor="none",
        color=color,
    )
    for improvement in trace.improvements:
        axes.annotate(
            f"{improvement.evaluation_count}, {format_latency(improvement.best_latency)}",
            xy=(improvement.evaluation_count, improvement.best_latency),
            xytext=IMPROVEMENT_LABEL_OFFSET_POINTS,
            textcoords="offset points",
            fontsize=IMPROVEMENT_LABEL_FONT_SIZE_POINTS,
            color=color,
        )


def build_best_latency_by_evaluation_figure(traces: Sequence[RunBestLatencyTrace]) -> Figure:
    figure = Figure(figsize=FIGURE_SIZE_INCHES, layout="constrained")
    axes = figure.add_subplot()
    limits = plot_limits(traces)
    axes.set_xlim(limits.evaluation_left, limits.evaluation_right)
    axes.set_ylim(limits.latency_bottom, limits.latency_top)
    colors = run_colors(len(traces))
    for trace, color in zip(traces, colors, strict=True):
        draw_run_best_latency_trace(axes, trace, color, limits)
    axes.set_xlabel("eval")
    axes.set_ylabel("latency (ns)")
    axes.xaxis.set_major_locator(MaxNLocator(AXIS_TICK_COUNT, integer=True))
    axes.yaxis.set_major_locator(MaxNLocator(AXIS_TICK_COUNT))
    run_legend = axes.legend(loc="upper right", fontsize=RUN_LEGEND_FONT_SIZE_POINTS)
    for legend_text, color in zip(run_legend.get_texts(), colors, strict=True):
        legend_text.set_color(color)
    return figure


def write_best_latency_by_evaluation_svg(batch_root: Path, run_summaries: Sequence[RunWithTrainingLog]) -> Path | None:
    traces = [trace for run_summary in run_summaries if (trace := read_run_best_latency_trace(run_summary)) is not None]
    if not traces:
        return None
    svg_path = batch_root / BEST_LATENCY_BY_EVALUATION_SVG_FILE_NAME
    with mpl.rc_context({"svg.fonttype": "none"}):
        build_best_latency_by_evaluation_figure(traces).savefig(svg_path, format="svg", metadata={"Date": None})
    return svg_path
