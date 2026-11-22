from __future__ import annotations

from typing import TYPE_CHECKING

import orjson

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

TRAINING_LOG_SCHEMA_VERSION = 2
TRAINING_LOG_FILE_NAME = "training_log.json"


class TrainingHistory:
    def __init__(self) -> None:
        self.meta: dict[str, object] = {}
        self.epochs: list[dict[str, object]] = []

    def set_meta(self, entries: Mapping[str, object]) -> None:
        self.meta.update(entries)

    def append_epoch(self, epoch_log: dict[str, object]) -> None:
        self.epochs.append(epoch_log)

    def export(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": TRAINING_LOG_SCHEMA_VERSION,
            "meta": dict(self.meta),
            "epochs": list(self.epochs),
        }
        path.write_bytes(orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY))
