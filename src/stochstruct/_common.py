"""Shared identifier, scalar type guard, and YAML loading utilities."""

from __future__ import annotations

import math
import os
import re
from typing import Any, TypeGuard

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


def is_finite_float(value: object) -> TypeGuard[float]:
    """Return True iff value has exact type float and is finite."""
    return type(value) is float and math.isfinite(value)


def is_finite_real(value: object) -> TypeGuard[int | float]:
    """Return True iff value is a strict int or a finite strict float."""
    return type(value) is int or (type(value) is float and math.isfinite(value))


def load_yaml_dict(filename: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a UTF-8 YAML file with safe_load and require a top-level dict."""
    with open(filename, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if type(data) is not dict:
        raise TypeError(
            f"Expected top-level YAML mapping (dict) in {os.fspath(filename)!r}, "
            f"got {type(data).__name__}"
        )
    return data
