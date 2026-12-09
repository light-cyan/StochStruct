"""Immutable schema-bound structured data entity and batch assembly."""

from __future__ import annotations

from collections.abc import Sequence
import os
from typing import Any

from stochstruct._common import (
    load_yaml_dict,
    validate_exact_keys,
    validate_str_dict,
)
from stochstruct.schema import GroupNode, Schema

_PlanNode = tuple[Schema, tuple[tuple[str, bool, Any], ...]]


def _compile_column_plan(
    schema: Schema,
    columns: Sequence[Sequence[Any]],
    cursor: list[int],
) -> _PlanNode:
    """Build a depth-first assembly plan binding leaf slots to column sequences."""
    entries: list[tuple[str, bool, Any]] = []
    for key, child_node in schema._root.children.items():
        if isinstance(child_node, GroupNode):
            child_plan = _compile_column_plan(
                schema._child_schema(key), columns, cursor
            )
            entries.append((key, True, child_plan))
        else:
            entries.append((key, False, columns[cursor[0]]))
            cursor[0] += 1
    return (schema, tuple(entries))


def _assemble_row(cls: type[Struct], plan: _PlanNode, row_index: int) -> Struct:
    """Assemble one Struct instance bottom-up for sample index row_index."""
    node_schema, entries = plan
    fields: dict[str, Any] = {}
    for key, is_group, payload in entries:
        if is_group:
            fields[key] = _assemble_row(cls, payload, row_index)
        else:
            fields[key] = payload[row_index]
    instance = cls.__new__(cls)
    object.__setattr__(instance, "_schema", node_schema)
    object.__setattr__(instance, "_fields", fields)
    return instance


class Struct:
    """Immutable structured data entity bound to and validated against a Schema."""

    __slots__ = ("_schema", "_fields")

    _schema: Schema
    _fields: dict[str, Any]

    def __init__(self, schema: Schema, data: dict[str, Any]) -> None:
        if not isinstance(schema, Schema):
            raise TypeError(
                f"schema must be a Schema instance, got {type(schema).__name__}"
            )
        validate_str_dict(data, "Struct data")
        validate_exact_keys(
            data.keys(),
            schema._root.children.keys(),
            "Struct keys do not match schema",
        )

        fields: dict[str, Any] = {}
        for key, child_node in schema._root.children.items():
            raw_value = data[key]
            if isinstance(child_node, GroupNode):
                fields[key] = Struct(schema._child_schema(key), raw_value)
            else:
                fields[key] = child_node.validate_value(raw_value)

        object.__setattr__(self, "_schema", schema)
        object.__setattr__(self, "_fields", fields)

    @classmethod
    def from_yaml(
        cls, schema: Schema, filename: str | os.PathLike[str]
    ) -> Struct:
        """Load and validate a Struct from a UTF-8 YAML file."""
        if not isinstance(schema, Schema):
            raise TypeError(
                f"schema must be a Schema instance, got {type(schema).__name__}"
            )
        data = load_yaml_dict(filename)
        return cls(schema, data)

    @property
    def schema(self) -> Schema:
        """Return the Schema bound to this Struct."""
        return self._schema

    def __getitem__(self, key: str) -> Any:
        """Return the scalar value for a leaf field or child Struct for a group."""
        if type(key) is not str:
            raise KeyError(key)
        return self._fields[key]

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("Struct instances are immutable")

    def __delattr__(self, name: str) -> None:
        raise TypeError("Struct instances are immutable")

    def to_dict(self) -> dict[str, Any]:
        """Export this Struct as a new nested native Python dict."""
        result: dict[str, Any] = {}
        for key, value in self._fields.items():
            if isinstance(value, Struct):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    @classmethod
    def _from_columns(
        cls,
        schema: Schema,
        columns: Sequence[Sequence[Any]],
        n: int,
    ) -> list[Struct]:
        """Assemble n Struct instances from d pre-validated leaf columns."""
        if n == 0:
            return []
        if len(columns) != schema._leaf_count:
            raise ValueError(
                f"Expected {schema._leaf_count} columns, got {len(columns)}"
            )
        plan = _compile_column_plan(schema, columns, [0])
        return [_assemble_row(cls, plan, i) for i in range(n)]
