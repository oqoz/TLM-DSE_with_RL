from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pathlib import Path


def as_json_object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        message = f"expected a JSON object, got {type(value).__name__}"
        raise TypeError(message)
    return cast("dict[str, object]", value)


def as_json_array(value: object) -> list[object]:
    if not isinstance(value, list):
        message = f"expected a JSON array, got {type(value).__name__}"
        raise TypeError(message)
    return cast("list[object]", value)


def as_integer(value: object) -> int:
    if isinstance(value, int | float | str):
        return int(value)
    message = f"expected a number, got {type(value).__name__}"
    raise TypeError(message)


def as_float(value: object) -> float:
    if isinstance(value, int | float | str):
        return float(value)
    message = f"expected a number, got {type(value).__name__}"
    raise TypeError(message)


def read_json_object_file(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        loaded: object = json.load(handle)
    return as_json_object(loaded)


def write_indented_json_file(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
