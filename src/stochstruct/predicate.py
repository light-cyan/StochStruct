"""Static compilation and short-circuit evaluation of external parameter predicates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from stochstruct._common import split_path
from stochstruct.schema import FloatLeaf, IntLeaf, Schema
from stochstruct.struct import Struct


class Predicate(ABC):
    """Abstract base class for compiled immutable external parameter predicates."""

    @abstractmethod
    def evaluate(self, params: Mapping[str, Struct]) -> bool:
        """Evaluate this predicate against bound external parameter Structs."""


@dataclass(frozen=True)
class AllPred(Predicate):
    """Logical conjunction (AND) over one or more child predicates."""

    children: tuple[Predicate, ...]

    def evaluate(self, params: Mapping[str, Struct]) -> bool:
        return all(child.evaluate(params) for child in self.children)


@dataclass(frozen=True)
class AnyPred(Predicate):
    """Logical disjunction (OR) over one or more child predicates."""

    children: tuple[Predicate, ...]

    def evaluate(self, params: Mapping[str, Struct]) -> bool:
        return any(child.evaluate(params) for child in self.children)


@dataclass(frozen=True)
class NotPred(Predicate):
    """Logical negation (NOT) of a single child predicate."""

    child: Predicate

    def evaluate(self, params: Mapping[str, Struct]) -> bool:
        return not self.child.evaluate(params)


@dataclass(frozen=True)
class ExactLeafPred(Predicate):
    """Exact scalar equality check on an external parameter leaf."""

    param_name: str
    subpath: tuple[str, ...]
    target: bool | str | int | float

    def evaluate(self, params: Mapping[str, Struct]) -> bool:
        val: Any = params[self.param_name]
        for seg in self.subpath:
            val = val[seg]
        return bool(val == self.target)


@dataclass(frozen=True)
class RangeLeafPred(Predicate):
    """Inclusive closed interval check on an int or float external parameter leaf."""

    param_name: str
    subpath: tuple[str, ...]
    min_val: int | float | None = None
    max_val: int | float | None = None

    def evaluate(self, params: Mapping[str, Struct]) -> bool:
        val: Any = params[self.param_name]
        for seg in self.subpath:
            val = val[seg]
        return (self.min_val is None or val >= self.min_val) and (
            self.max_val is None or val <= self.max_val
        )


def compile_predicate(raw: object, param_schema: Schema | None) -> Predicate:
    """Validate and compile a raw predicate mapping against merged param_schema."""
    if param_schema is not None and not isinstance(param_schema, Schema):
        raise TypeError(
            f"param_schema must be Schema or None, got {type(param_schema).__name__}"
        )
    if type(raw) is not dict:
        raise TypeError(f"Predicate must be dict, got {type(raw).__name__}")
    for k in raw:
        if type(k) is not str:
            raise TypeError(f"Predicate keys must be str, got {type(k).__name__}")
    if len(raw) != 1:
        raise ValueError(
            f"Predicate must be a single-key dict, got {len(raw)} keys"
        )

    key, operand = next(iter(raw.items()))

    if key == "all" or key == "any":
        if type(operand) is not list:
            raise TypeError(
                f"Predicate {key!r} operand must be list, got {type(operand).__name__}"
            )
        if len(operand) == 0:
            raise ValueError(f"Predicate {key!r} operand must be non-empty")
        children = tuple(compile_predicate(item, param_schema) for item in operand)
        return AllPred(children=children) if key == "all" else AnyPred(children=children)

    if key == "not":
        return NotPred(child=compile_predicate(operand, param_schema))

    segments = split_path(key, context="predicate path")
    if param_schema is None:
        raise ValueError("External parameters are not declared")
    if len(segments) < 2:
        raise ValueError(
            f"Predicate leaf path must be '<param_name>.<leaf_path>', got {key!r}"
        )
    leaf_node = param_schema.get_leaf(key)
    param_name = segments[0]
    subpath = segments[1:]

    if type(operand) is dict:
        if not isinstance(leaf_node, (IntLeaf, FloatLeaf)):
            raise ValueError(
                f"Range condition on {key!r} is only supported for int and float leaves"
            )
        for k in operand:
            if type(k) is not str:
                raise TypeError(
                    f"Range condition keys on {key!r} must be str, got {type(k).__name__}"
                )
        if len(operand) == 0:
            raise ValueError(f"Range condition on {key!r} must be non-empty")
        extra_keys = set(operand.keys()) - {"min", "max"}
        if extra_keys:
            raise ValueError(
                f"Unexpected keys {sorted(extra_keys)!r} in range condition on {key!r}"
            )

        min_val: int | float | None = None
        if "min" in operand:
            min_val = leaf_node.validate_value(operand["min"])
        max_val: int | float | None = None
        if "max" in operand:
            max_val = leaf_node.validate_value(operand["max"])
        if min_val is not None and max_val is not None and min_val > max_val:
            raise ValueError(
                f"Range condition on {key!r} has min ({min_val}) > max ({max_val})"
            )
        return RangeLeafPred(
            param_name=param_name,
            subpath=subpath,
            min_val=min_val,
            max_val=max_val,
        )

    target = leaf_node.validate_value(operand)
    return ExactLeafPred(
        param_name=param_name,
        subpath=subpath,
        target=target,
    )
