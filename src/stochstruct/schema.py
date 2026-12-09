"""Immutable schema tree, leaf domain validation, lookup, and parameter merging."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from stochstruct._common import (
    is_strict_bool,
    is_strict_int,
    is_strict_str,
    load_yaml_dict,
    split_path,
    validate_identifier,
)


@dataclass(frozen=True)
class BoolLeaf:
    """Boolean leaf domain definition."""

    def validate_value(self, value: object) -> bool:
        """Validate that value is a strict bool."""
        if not is_strict_bool(value):
            raise TypeError(f"Expected bool, got {type(value).__name__}")
        return value


@dataclass(frozen=True)
class EnumLeaf:
    """Enumeration leaf domain definition with a uniform base scalar type."""

    elem_type: type[str] | type[int] | type[float]
    values: tuple[str | int | float, ...]
    value_set: frozenset[str | int | float]

    def validate_value(self, value: object) -> str | int | float:
        """Validate that value matches elem_type and belongs to value_set."""
        if self.elem_type is str:
            if not is_strict_str(value):
                raise TypeError(f"Expected str for enum, got {type(value).__name__}")
        elif self.elem_type is int:
            if not is_strict_int(value):
                raise TypeError(f"Expected int for enum, got {type(value).__name__}")
        elif self.elem_type is float:
            if type(value) is not float:
                raise TypeError(f"Expected float for enum, got {type(value).__name__}")
            if not math.isfinite(value):
                raise ValueError(f"Expected finite float for enum, got {value!r}")
        else:
            raise TypeError(f"Unsupported enum element type: {self.elem_type!r}")
        if value not in self.value_set:
            raise ValueError(f"Value {value!r} is not in enum values {self.values!r}")
        return value


@dataclass(frozen=True)
class IntLeaf:
    """Integer leaf domain definition with optional inclusive bounds."""

    min_bound: int | None = None
    max_bound: int | None = None

    def validate_value(self, value: object) -> int:
        """Validate that value is a strict int within [min_bound, max_bound]."""
        if not is_strict_int(value):
            raise TypeError(f"Expected int, got {type(value).__name__}")
        if self.min_bound is not None and value < self.min_bound:
            raise ValueError(f"Value {value} is below minimum {self.min_bound}")
        if self.max_bound is not None and value > self.max_bound:
            raise ValueError(f"Value {value} is above maximum {self.max_bound}")
        return value


@dataclass(frozen=True)
class FloatLeaf:
    """Finite float leaf domain definition with optional inclusive bounds."""

    min_bound: int | float | None = None
    max_bound: int | float | None = None

    def validate_value(self, value: object) -> float:
        """Validate that value is a finite strict float within [min_bound, max_bound]."""
        if type(value) is not float:
            raise TypeError(f"Expected float, got {type(value).__name__}")
        if not math.isfinite(value):
            raise ValueError(f"Expected finite float, got {value!r}")
        if self.min_bound is not None and value < self.min_bound:
            raise ValueError(f"Value {value} is below minimum {self.min_bound}")
        if self.max_bound is not None and value > self.max_bound:
            raise ValueError(f"Value {value} is above maximum {self.max_bound}")
        return value


LeafNode = BoolLeaf | EnumLeaf | IntLeaf | FloatLeaf


@dataclass(frozen=True)
class GroupNode:
    """Internal grouping node mapping valid field identifiers to child nodes."""

    children: Mapping[str, GroupNode | LeafNode]

    def __post_init__(self) -> None:
        if not isinstance(self.children, MappingProxyType):
            object.__setattr__(self, "children", MappingProxyType(dict(self.children)))


def _parse_float_bound(value: object, bound_name: str, path: str) -> int | float:
    """Parse a finite real number bound (int or finite float), preserving exact value."""
    if type(value) not in (int, float):
        raise TypeError(
            f"Float leaf {bound_name!r} at {path!r} must be int or float, "
            f"got {type(value).__name__}"
        )
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"Float leaf {bound_name!r} at {path!r} overflows float: {value!r}"
        ) from exc
    if not math.isfinite(as_float):
        raise ValueError(
            f"Float leaf {bound_name!r} at {path!r} must be finite, got {value!r}"
        )
    return value


def _parse_leaf(defn: dict[Any, Any], path: str) -> LeafNode:
    """Parse a leaf definition mapping containing 'type'."""
    for key in defn:
        if type(key) is not str:
            raise TypeError(
                f"Leaf definition keys at {path!r} must be str, got {type(key).__name__}"
            )

    leaf_type = defn["type"]
    if type(leaf_type) is not str:
        raise TypeError(
            f"Leaf 'type' at {path!r} must be str, got {type(leaf_type).__name__}"
        )

    keys = set(defn.keys())

    if leaf_type == "bool":
        extra = keys - {"type"}
        if extra:
            raise ValueError(
                f"Unexpected keys {sorted(extra)!r} in bool leaf at {path!r}"
            )
        return BoolLeaf()

    if leaf_type == "enum":
        if keys != {"type", "values"}:
            missing = {"values"} - keys
            extra = keys - {"type", "values"}
            if missing:
                raise ValueError(f"Missing required key 'values' in enum leaf at {path!r}")
            raise ValueError(
                f"Unexpected keys {sorted(extra)!r} in enum leaf at {path!r}"
            )
        raw_values = defn["values"]
        if type(raw_values) is not list:
            raise TypeError(
                f"Enum 'values' at {path!r} must be list, got {type(raw_values).__name__}"
            )
        if len(raw_values) == 0:
            raise ValueError(f"Enum 'values' at {path!r} must be non-empty")

        elem_type = type(raw_values[0])
        if elem_type not in (str, int, float):
            raise TypeError(
                f"Enum values at {path!r} must be str, int, or float, "
                f"got {elem_type.__name__}"
            )
        for item in raw_values:
            if type(item) is not elem_type:
                raise TypeError(
                    f"Enum values at {path!r} must have uniform type {elem_type.__name__}, "
                    f"got {type(item).__name__}"
                )
            if elem_type is float and not math.isfinite(item):
                raise ValueError(
                    f"Enum float values at {path!r} must be finite, got {item!r}"
                )

        values_tuple = tuple(raw_values)
        value_set = frozenset(values_tuple)
        if len(value_set) != len(values_tuple):
            raise ValueError(f"Enum 'values' at {path!r} must not contain duplicates")
        return EnumLeaf(elem_type=elem_type, values=values_tuple, value_set=value_set)

    if leaf_type == "int":
        extra = keys - {"type", "min", "max"}
        if extra:
            raise ValueError(
                f"Unexpected keys {sorted(extra)!r} in int leaf at {path!r}"
            )
        min_bound: int | None = None
        if "min" in defn:
            raw_min = defn["min"]
            if not is_strict_int(raw_min):
                raise TypeError(
                    f"Int leaf 'min' at {path!r} must be int, got {type(raw_min).__name__}"
                )
            min_bound = raw_min
        max_bound: int | None = None
        if "max" in defn:
            raw_max = defn["max"]
            if not is_strict_int(raw_max):
                raise TypeError(
                    f"Int leaf 'max' at {path!r} must be int, got {type(raw_max).__name__}"
                )
            max_bound = raw_max
        if min_bound is not None and max_bound is not None and min_bound > max_bound:
            raise ValueError(
                f"Int leaf at {path!r} has min ({min_bound}) > max ({max_bound})"
            )
        return IntLeaf(min_bound=min_bound, max_bound=max_bound)

    if leaf_type == "float":
        extra = keys - {"type", "min", "max"}
        if extra:
            raise ValueError(
                f"Unexpected keys {sorted(extra)!r} in float leaf at {path!r}"
            )
        fmin_bound = (
            _parse_float_bound(defn["min"], "min", path) if "min" in defn else None
        )
        fmax_bound = (
            _parse_float_bound(defn["max"], "max", path) if "max" in defn else None
        )
        if (
            fmin_bound is not None
            and fmax_bound is not None
            and fmin_bound > fmax_bound
        ):
            raise ValueError(
                f"Float leaf at {path!r} has min ({fmin_bound}) > max ({fmax_bound})"
            )
        return FloatLeaf(min_bound=fmin_bound, max_bound=fmax_bound)

    raise ValueError(f"Unknown leaf type {leaf_type!r} at {path!r}")


def _parse_group(mapping: dict[Any, Any], prefix: str) -> GroupNode:
    """Recursively parse an internal group mapping into a GroupNode."""
    if type(mapping) is not dict:
        location = f"at {prefix!r}" if prefix else "at schema root"
        raise TypeError(f"Expected dict {location}, got {type(mapping).__name__}")
    if len(mapping) == 0:
        location = f"at {prefix!r}" if prefix else "at schema root"
        raise ValueError(f"Group mapping {location} must be non-empty")

    children: dict[str, GroupNode | LeafNode] = {}
    for key, child in mapping.items():
        validate_identifier(key, context="field name")
        child_path = f"{prefix}.{key}" if prefix else key
        if type(child) is not dict:
            raise TypeError(
                f"Node at {child_path!r} must be dict, got {type(child).__name__}"
            )
        if len(child) == 0:
            raise ValueError(f"Node at {child_path!r} must be non-empty")
        if "type" in child:
            children[key] = _parse_leaf(child, child_path)
        else:
            children[key] = _parse_group(child, child_path)

    return GroupNode(children=MappingProxyType(children))


def _collect_leaves(
    group: GroupNode,
    prefix: str,
    leaves: list[tuple[str, LeafNode]],
    leaf_map: dict[str, LeafNode],
) -> None:
    """Populate leaves list and path lookup table in deterministic depth-first order."""
    for key, child in group.children.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(child, GroupNode):
            _collect_leaves(child, path, leaves, leaf_map)
        else:
            leaves.append((path, child))
            leaf_map[path] = child


def _nodes_equal(a: GroupNode | LeafNode, b: GroupNode | LeafNode) -> bool:
    """Compare two schema tree nodes for structural and domain equality."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, GroupNode):
        assert isinstance(b, GroupNode)
        if a.children.keys() != b.children.keys():
            return False
        return all(_nodes_equal(a.children[k], b.children[k]) for k in a.children)
    if isinstance(a, EnumLeaf):
        assert isinstance(b, EnumLeaf)
        return a.elem_type is b.elem_type and a.value_set == b.value_set
    return a == b


class Schema:
    """Immutable compiled schema tree describing fixed topology and leaf domains."""

    _root: GroupNode
    _leaves: tuple[tuple[str, LeafNode], ...]
    _leaf_map: dict[str, LeafNode]
    _child_schemas: dict[str, Schema]

    def __init__(self, data: dict[str, Any]) -> None:
        if type(data) is not dict:
            raise TypeError(f"Schema data must be dict, got {type(data).__name__}")
        if len(data) == 0:
            raise ValueError("Schema data must be a non-empty dict")
        root = _parse_group(data, prefix="")
        self._init_from_group(root)

    def _init_from_group(self, root: GroupNode) -> None:
        self._root = root
        leaves: list[tuple[str, LeafNode]] = []
        leaf_map: dict[str, LeafNode] = {}
        _collect_leaves(root, "", leaves, leaf_map)
        self._leaves = tuple(leaves)
        self._leaf_map = leaf_map
        self._child_schemas = {
            key: Schema._from_group(child)
            for key, child in root.children.items()
            if isinstance(child, GroupNode)
        }

    @classmethod
    def _from_group(cls, root: GroupNode) -> Schema:
        """Construct a Schema directly from an already-validated GroupNode."""
        instance = cls.__new__(cls)
        instance._init_from_group(root)
        return instance

    @classmethod
    def from_yaml(cls, filename: str | os.PathLike[str]) -> Schema:
        """Load a Schema from a YAML file."""
        return cls(load_yaml_dict(filename))

    @property
    def root(self) -> GroupNode:
        """Return the root GroupNode of this schema."""
        return self._root

    @property
    def leaves(self) -> tuple[tuple[str, LeafNode], ...]:
        """Return all (path, LeafNode) pairs in deterministic depth-first order."""
        return self._leaves

    @property
    def leaf_count(self) -> int:
        """Return the total number of leaves in this schema."""
        return len(self._leaves)

    def get_leaf(self, path: str) -> LeafNode:
        """Look up a leaf node by dot-separated path in O(1) time."""
        split_path(path, context="leaf path")
        leaf = self._leaf_map.get(path)
        if leaf is None:
            raise ValueError(f"Leaf path {path!r} does not exist in schema")
        return leaf

    def child_schema(self, key: str) -> Schema:
        """Return the cached child Schema for a direct GroupNode field."""
        if key in self._child_schemas:
            return self._child_schemas[key]
        if key in self._root.children:
            raise ValueError(f"Field {key!r} is a leaf node, not a group")
        raise KeyError(key)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Schema):
            return NotImplemented
        return _nodes_equal(self._root, other._root)

    def __repr__(self) -> str:
        return f"Schema(leaf_count={len(self._leaves)})"


def merge_param_schemas(param_schemas: dict[str, Schema]) -> Schema:
    """Merge a non-empty dict of named parameter Schemas into one unified Schema."""
    if type(param_schemas) is not dict:
        raise TypeError(
            f"param_schemas must be dict, got {type(param_schemas).__name__}"
        )
    if len(param_schemas) == 0:
        raise ValueError("param_schemas must be non-empty")

    children: dict[str, GroupNode] = {}
    for key, schema in param_schemas.items():
        validate_identifier(key, context="param_schemas key")
        if not isinstance(schema, Schema):
            raise TypeError(
                f"param_schemas[{key!r}] must be a Schema instance, "
                f"got {type(schema).__name__}"
            )
        children[key] = schema.root

    return Schema._from_group(GroupNode(children=MappingProxyType(children)))
