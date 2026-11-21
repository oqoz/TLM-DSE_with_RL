from __future__ import annotations

import json
import math
import time
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pathlib import Path

PROGRESS_BLOCK_SAMPLE_COUNT = 64
FIELDS_LEFT_OUT_OF_PROGRESS_LINE = frozenset(
    {
        "epoch",
        "evaluation_count",
        "evaluation_count_so_far",
        "batch_latencies",
        "best_latency_so_far",
        "best_objective_so_far",
        "mean_objective",
        "best_objective",
        "max_objective",
    }
)


class LiveProgressLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.unlink(missing_ok=True)
        self.started_at_monotonic_seconds = time.monotonic()
        self.block_latencies: list[float] = []
        self.block_failure_count = 0
        self.block_scalar_values_by_key: dict[str, list[float]] = {}

    def __call__(self, epoch_log: dict[str, object]) -> None:
        batch_latencies = epoch_log.get("batch_latencies", [])
        for latency in cast("list[object]", batch_latencies) if isinstance(batch_latencies, list) else []:
            if latency is None:
                self.block_failure_count += 1
            elif isinstance(latency, int | float):
                self.block_latencies.append(float(latency))
        for key, value in epoch_log.items():
            if key in FIELDS_LEFT_OUT_OF_PROGRESS_LINE or isinstance(value, bool):
                continue
            if isinstance(value, int | float) and math.isfinite(value):
                self.block_scalar_values_by_key.setdefault(key, []).append(float(value))
        if len(self.block_latencies) + self.block_failure_count < PROGRESS_BLOCK_SAMPLE_COUNT:
            return
        line = {
            "epoch": epoch_log["epoch"],
            "evaluations": epoch_log["evaluation_count_so_far"],
            "elapsed_s": round(time.monotonic() - self.started_at_monotonic_seconds, 1),
            "block_samples": len(self.block_latencies) + self.block_failure_count,
            "block_failures": self.block_failure_count,
            "block_mean_latency": (
                sum(self.block_latencies) / len(self.block_latencies) if self.block_latencies else None
            ),
            "block_best_latency": min(self.block_latencies, default=None),
            "best_so_far": epoch_log.get("best_latency_so_far"),
            **{key: sum(values) / len(values) for key, values in self.block_scalar_values_by_key.items()},
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        self.block_latencies = []
        self.block_failure_count = 0
        self.block_scalar_values_by_key = {}
