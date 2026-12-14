"""Shared identifier, scalar/mapping validation, and YAML loading utilities."""

from __future__ import annotations

from collections.abc import Mapping, Set
import math
import os
import re
from typing import Any, TypeGuard, cast

import yaml

RESERVED_IDENTIFIER: str = "type"
_IDENTIFIER_RE: re.Pattern[str] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_valid_identifier(name: object) -> bool:
    """Return True if name is a strict str matching identifier rules and not reserved."""
    return (
        type(name) is str
        and name != RESERVED_IDENTIFIER
        and _IDENTIFIER_RE.fullmatch(name) is not None
    )


def validate_identifier(name: object, context: str = "identifier") -> str:
    """Validate an identifier string, raising TypeError or ValueError on failure."""
    if type(name) is not str:
        raise TypeError(f"{context} must be str, got {type(name).__name__}")
    if name == RESERVED_IDENTIFIER:
        raise ValueError(f"{context} cannot be reserved keyword {RESERVED_IDENTIFIER!r}")
    if _IDENTIFIER_RE.fullmatch(name) is None:
        raise ValueError(f"Invalid {context}: {name!r}")
    return name


def split_path(path: object, context: str = "path") -> tuple[str, ...]:
    """Validate a dot-separated identifier path and return its segments."""
    if type(path) is not str:
        raise TypeError(f"{context} must be str, got {type(path).__name__}")
    if not path:
        raise ValueError(f"{context} must be a non-empty string")
    segments = path.split(".")
    for segment in segments:
        if not is_valid_identifier(segment):
            raise ValueError(
                f"Invalid segment {segment!r} in {context} {path!r}"
            )
    return tuple(segments)


def is_strict_bool(value: object) -> TypeGuard[bool]:
    """Return True iff value has exact type bool."""
    return type(value) is bool


def is_strict_int(value: object) -> TypeGuard[int]:
    """Return True iff value has exact type int (excluding bool and subclasses)."""
    return type(value) is int


def is_strict_str(value: object) -> TypeGuard[str]:
    """Return True iff value has exact type str (excluding subclasses)."""
    return type(value) is str


def validate_finite_float(value: object, context: str = "float value") -> float:
    """Validate that value is a strict finite float."""
    if type(value) is not float:
        raise TypeError(f"{context} must be float, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return value


def validate_finite_real(value: object, context: str = "number") -> int | float:
    """Validate a strict int or finite strict float, preserving exact value."""
    if not (type(value) is int or type(value) is float):
        raise TypeError(
            f"{context} must be int or float, got {type(value).__name__}"
        )
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(f"{context} overflows float: {value!r}") from exc
    if not math.isfinite(as_float):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return value


def parse_optional_int_bounds(
    mapping: Mapping[str, Any], context: str
) -> tuple[int | None, int | None]:
    """Parse optional strict int 'min' and 'max' keys and verify min <= max."""
    min_bound: int | None = None
    if "min" in mapping:
        raw_min = mapping["min"]
        if not is_strict_int(raw_min):
            raise TypeError(
                f"{context} 'min' must be int, got {type(raw_min).__name__}"
            )
        min_bound = raw_min

    max_bound: int | None = None
    if "max" in mapping:
        raw_max = mapping["max"]
        if not is_strict_int(raw_max):
            raise TypeError(
                f"{context} 'max' must be int, got {type(raw_max).__name__}"
            )
        max_bound = raw_max

    if min_bound is not None and max_bound is not None and min_bound > max_bound:
        raise ValueError(
            f"{context} has min ({min_bound}) > max ({max_bound})"
        )
    return min_bound, max_bound


def parse_optional_real_bounds(
    mapping: Mapping[str, Any], context: str, *, strict: bool = False
) -> tuple[int | float | None, int | float | None]:
    """Parse optional finite real 'min' and 'max' keys and verify ordering."""
    min_bound = (
        validate_finite_real(mapping["min"], f"{context} 'min'")
        if "min" in mapping
        else None
    )
    max_bound = (
        validate_finite_real(mapping["max"], f"{context} 'max'")
        if "max" in mapping
        else None
    )
    if min_bound is not None and max_bound is not None:
        if strict and not (min_bound < max_bound):
            raise ValueError(
                f"{context} requires min ({min_bound}) < max ({max_bound})"
            )
        if not strict and min_bound > max_bound:
            raise ValueError(
                f"{context} has min ({min_bound}) > max ({max_bound})"
            )
    return min_bound, max_bound


def validate_str_dict(mapping: object, context: str = "mapping") -> dict[str, Any]:
    """Validate that mapping is a strict dict whose keys are all strict str."""
    if type(mapping) is not dict:
        raise TypeError(f"{context} must be dict, got {type(mapping).__name__}")
    raw_dict = cast(dict[Any, Any], mapping)
    for key in raw_dict:
        if type(key) is not str:
            raise TypeError(
                f"{context} keys must be str, got {type(key).__name__}"
            )
    return cast(dict[str, Any], raw_dict)


def validate_allowed_keys(
    actual: Set[str],
    allowed: Set[str],
    context: str,
    required: Set[str] = frozenset(),
) -> None:
    """Validate that actual keys contain required keys and no keys outside allowed."""
    missing = sorted(required - actual)
    extra = sorted(actual - allowed)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys {missing!r}")
        if extra:
            parts.append(f"unexpected keys {extra!r}")
        raise ValueError(f"{context}: {', '.join(parts)}")


def validate_exact_keys(
    actual: Set[str], expected: Set[str], context: str
) -> None:
    """Validate that actual and expected key sets match, reporting missing/extra keys."""
    validate_allowed_keys(actual, expected, context, required=expected)


def load_yaml_dict(filename: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a UTF-8 YAML file with safe_load and require a top-level dict."""
    with open(filename, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if type(data) is not dict:
        raise TypeError(
            f"Expected top-level YAML mapping (dict) in {os.fspath(filename)!r}, "
            f"got {type(data).__name__}"
        )
    return cast(dict[str, Any], data)
