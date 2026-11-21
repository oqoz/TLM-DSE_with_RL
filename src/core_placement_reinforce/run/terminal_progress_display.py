from __future__ import annotations

import json
import sys
from concurrent.futures import ALL_COMPLETED, Future, wait
from dataclasses import dataclass
from typing import TYPE_CHECKING, TextIO, TypeVar

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

PROGRESS_LOG_FILE_NAME = "progress.jsonl"
POLL_INTERVAL_SECONDS = 1.0
CURSOR_TO_START_OF_LINES_ABOVE = "\x1b[{line_count}F"
CLEAR_WHOLE_LINE = "\x1b[2K"

RunResult = TypeVar("RunResult")


@dataclass(frozen=True)
class RunProgressSource:
    run_index: int
    progress_log_path: Path


def read_evaluated_sample_count(progress_log_path: Path) -> int:
    try:
        lines = progress_log_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return 0
    for line in reversed(lines):
        try:
            entry: object = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            evaluations: object = entry.get("evaluations")
            if isinstance(evaluations, int):
                return evaluations
    return 0


class TerminalRunProgressDisplay:
    def __init__(
        self,
        sources: Sequence[RunProgressSource],
        total_sample_count_per_run: int,
        stream: TextIO = sys.stdout,
    ) -> None:
        self.sources = list(sources)
        self.total_sample_count_per_run = total_sample_count_per_run
        self.stream = stream
        self.lines_drawn = 0

    def format_line(self, run_index: int, evaluated_sample_count: int) -> str:
        width = len(str(self.total_sample_count_per_run))
        return f"R{run_index:02d} : [{evaluated_sample_count:>{width}}/{self.total_sample_count_per_run}]"

    def redraw(self, evaluated_sample_counts: Sequence[int]) -> None:
        if self.lines_drawn:
            self.stream.write(CURSOR_TO_START_OF_LINES_ABOVE.format(line_count=self.lines_drawn))
        for source, evaluated_sample_count in zip(self.sources, evaluated_sample_counts, strict=True):
            self.stream.write(f"{CLEAR_WHOLE_LINE}{self.format_line(source.run_index, evaluated_sample_count)}\n")
        self.stream.flush()
        self.lines_drawn = len(self.sources)

    def current_counts(self, futures: Sequence[Future[RunResult]]) -> list[int]:
        return [
            self.total_sample_count_per_run
            if future.done() and future.exception() is None
            else read_evaluated_sample_count(source.progress_log_path)
            for source, future in zip(self.sources, futures, strict=True)
        ]

    def redraw_until_done(self, futures: Sequence[Future[RunResult]]) -> None:
        if not self.stream.isatty():
            wait(futures, return_when=ALL_COMPLETED)
            return
        while True:
            self.redraw(self.current_counts(futures))
            _, not_done = wait(futures, timeout=POLL_INTERVAL_SECONDS, return_when=ALL_COMPLETED)
            if not not_done:
                self.redraw(self.current_counts(futures))
                return
