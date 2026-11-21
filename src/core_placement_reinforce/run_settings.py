from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


def read_float_setting(settings: Mapping[str, object], key: str, default: float) -> float:
    value = settings.get(key, default)
    if isinstance(value, int | float | str):
        return float(value)
    message = f"setting {key!r} must be a number, got {type(value).__name__}"
    raise TypeError(message)


def read_integer_setting(settings: Mapping[str, object], key: str, default: int) -> int:
    value = settings.get(key, default)
    if isinstance(value, int | float | str):
        return int(value)
    message = f"setting {key!r} must be a number, got {type(value).__name__}"
    raise TypeError(message)


def read_boolean_setting(settings: Mapping[str, object], key: str, *, default: bool) -> bool:
    value = settings.get(key, default)
    if isinstance(value, bool):
        return value
    message = f"setting {key!r} must be true or false, got {value!r}"
    raise TypeError(message)


def read_string_setting(settings: Mapping[str, object], key: str, default: str) -> str:
    return str(settings.get(key, default))
