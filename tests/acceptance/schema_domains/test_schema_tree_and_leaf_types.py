"""Acceptance tests for Schema tree rules and leaf data types/domains.

Traceability:
- design/schema.md: Tree structure (non-empty root/group mappings, leaf nodes
  identified by 'type', dot-joined leaf paths).
- design/schema.md: Leaf data types - bool, enum (str/int/finite float), int
  (optional integer min <= max), float (optional finite real min <= max, finite
  float value domain).
- design/schema.md: Complete reference YAML example.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from stochstruct import Schema, Struct


STANDARD_ERRORS = (TypeError, ValueError, KeyError, RuntimeError)


class _IntSub(int):
    pass


class _FloatSub(float):
    pass


class _StrSub(str):
    pass


class TestSchemaTreeStructure:
    """Traceability: design/schema.md - Tree structure rules."""

    def test_non_empty_root_and_internal_group_requirements(
        self, tmp_path: Path
    ) -> None:
        """design/schema.md: Root and internal groups must be non-empty mappings."""
        with pytest.raises(STANDARD_ERRORS):
            Schema({})

        with pytest.raises(STANDARD_ERRORS):
            Schema({"empty_group": {}})

        with pytest.raises(STANDARD_ERRORS):
            Schema({"outer": {"inner": {}}})

        for non_mapping in (None, [], "a: 1", 42, True):
            with pytest.raises(STANDARD_ERRORS):
                Schema(non_mapping)  # type: ignore[arg-type]

        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("{}\n", encoding="utf-8")
        with pytest.raises(STANDARD_ERRORS):
            Schema.from_yaml(empty_yaml)

    def test_leaf_detection_by_reserved_type_keyword(self) -> None:
        """design/schema.md: Any mapping containing 'type' is parsed as a leaf node."""
        # Root itself cannot be a leaf definition because root is a group and 'type' is reserved.
        with pytest.raises(STANDARD_ERRORS):
            Schema({"type": "bool"})

        # Unknown leaf type rejected.
        for unknown_type in ("str", "string", "number", "list", "dict", "", 123, None):
            with pytest.raises(STANDARD_ERRORS):
                Schema({"field": {"type": unknown_type}})

        # Group-like dict accidentally containing 'type' is treated as malformed leaf and rejected.
        with pytest.raises(STANDARD_ERRORS):
            Schema(
                {
                    "group": {
                        "type": {"nested": {"type": "bool"}},
                        "other": {"type": "int"},
                    }
                }
            )


class TestBoolLeafDomain:
    """Traceability: design/schema.md - Boolean leaf ({ type: bool })."""

    def test_bool_syntax_and_strict_domain(self) -> None:
        """design/schema.md: Bool leaf accepts only True and False (type(x) is bool)."""
        schema = Schema({"flag": {"type": "bool"}})

        s_true = Struct(schema, {"flag": True})
        s_false = Struct(schema, {"flag": False})
        assert s_true["flag"] is True and type(s_true["flag"]) is bool
        assert s_false["flag"] is False and type(s_false["flag"]) is bool

        for invalid_val in (0, 1, 0.0, 1.0, "true", "False", None, [True]):
            with pytest.raises(STANDARD_ERRORS):
                Struct(schema, {"flag": invalid_val})

    def test_bool_rejects_extra_parameters(self) -> None:
        """design/schema.md: Bool syntax is strictly { type: bool }."""
        for extra_key in ("values", "min", "max", "default"):
            with pytest.raises(STANDARD_ERRORS):
                Schema({"flag": {"type": "bool", extra_key: True}})


class TestEnumLeafDomain:
    """Traceability: design/schema.md - Enumeration leaf ({ type: enum, values: [...] })."""

    def test_enum_uniform_str_int_and_finite_float_domains(self) -> None:
        """design/schema.md: Enum supports uniform str, int, or finite float candidates."""
        schema = Schema(
            {
                "s": {"type": "enum", "values": ["warm", "cool", "\u4e2d\u6027"]},
                "i": {"type": "enum", "values": [-10, 0, 1, 42]},
                "f": {"type": "enum", "values": [-0.5, 0.0, 1.0, 2.25]},
            }
        )

        instance = Struct(schema, {"s": "\u4e2d\u6027", "i": 1, "f": 1.0})
        assert instance["s"] == "\u4e2d\u6027" and type(instance["s"]) is str
        assert instance["i"] == 1 and type(instance["i"]) is int
        assert instance["f"] == 1.0 and type(instance["f"]) is float

        # Strict type + value matching: 1 != 1.0 != True across int and float enums.
        for bad_i in (True, False, 1.0, 0.0, "1", _IntSub(1), 99):
            with pytest.raises(STANDARD_ERRORS):
                Struct(schema, {"s": "warm", "i": bad_i, "f": 1.0})

        for bad_f in (1, 0, True, False, "1.0", _FloatSub(1.0), 3.5, math.nan, math.inf):
            with pytest.raises(STANDARD_ERRORS):
                Struct(schema, {"s": "warm", "i": 1, "f": bad_f})

        for bad_s in (1, True, None, _StrSub("warm"), "unknown"):
            with pytest.raises(STANDARD_ERRORS):
                Struct(schema, {"s": bad_s, "i": 1, "f": 1.0})

    @pytest.mark.parametrize(
        "bad_defn",
        [
            {"type": "enum"},
            {"type": "enum", "values": [], "extra": 1},
            {"type": "enum", "values": ["a"], "min": 0},
            {"type": "enum", "values": []},
            {"type": "enum", "values": ("a", "b")},
            {"type": "enum", "values": {"a", "b"}},
            {"type": "enum", "values": "ab"},
            {"type": "enum", "values": [True, False]},
            {"type": "enum", "values": [None]},
            {"type": "enum", "values": [[1], [2]]},
            {"type": "enum", "values": [1, "1"]},
            {"type": "enum", "values": [1, 1.0]},
            {"type": "enum", "values": [1, True]},
            {"type": "enum", "values": [0, False]},
            {"type": "enum", "values": ["dup", "dup"]},
            {"type": "enum", "values": [7, 7]},
            {"type": "enum", "values": [1.5, 1.5]},
            {"type": "enum", "values": [0.0, -0.0]},
            {"type": "enum", "values": [1.0, math.nan]},
            {"type": "enum", "values": [1.0, math.inf]},
            {"type": "enum", "values": [-math.inf]},
            {"type": "enum", "values": [_StrSub("a")]},
            {"type": "enum", "values": [_IntSub(1)]},
            {"type": "enum", "values": [_FloatSub(1.0)]},
        ],
    )
    def test_enum_definition_errors(self, bad_defn: dict[str, Any]) -> None:
        """design/schema.md: Enum rejects empty, duplicate, mixed-type, bool, or non-finite values."""
        with pytest.raises(STANDARD_ERRORS):
            Schema({"e": bad_defn})


class TestIntLeafDomain:
    """Traceability: design/schema.md - Integer leaf ({ type: int, min?: <int>, max?: <int> })."""

    def test_int_unbounded_one_sided_two_sided_and_singleton_bounds(self) -> None:
        """design/schema.md: Int leaf supports optional closed [min, max] bounds with min <= max."""
        schema = Schema(
            {
                "unbounded": {"type": "int"},
                "lower_only": {"type": "int", "min": -5},
                "upper_only": {"type": "int", "max": 10},
                "bounded": {"type": "int", "min": 1, "max": 12},
                "singleton": {"type": "int", "min": 7, "max": 7},
            }
        )

        big = 10**50
        s = Struct(
            schema,
            {
                "unbounded": -big,
                "lower_only": -5,
                "upper_only": 10,
                "bounded": 12,
                "singleton": 7,
            },
        )
        assert s["unbounded"] == -big
        assert s["lower_only"] == -5
        assert s["upper_only"] == 10
        assert s["bounded"] == 12
        assert s["singleton"] == 7

        # Out-of-range values fail closed boundary checks.
        with pytest.raises(STANDARD_ERRORS):
            Struct(
                schema,
                {
                    "unbounded": 0,
                    "lower_only": -6,
                    "upper_only": 10,
                    "bounded": 1,
                    "singleton": 7,
                },
            )
        with pytest.raises(STANDARD_ERRORS):
            Struct(
                schema,
                {
                    "unbounded": 0,
                    "lower_only": -5,
                    "upper_only": 11,
                    "bounded": 1,
                    "singleton": 7,
                },
            )
        with pytest.raises(STANDARD_ERRORS):
            Struct(
                schema,
                {
                    "unbounded": 0,
                    "lower_only": -5,
                    "upper_only": 10,
                    "bounded": 0,
                    "singleton": 7,
                },
            )
        with pytest.raises(STANDARD_ERRORS):
            Struct(
                schema,
                {
                    "unbounded": 0,
                    "lower_only": -5,
                    "upper_only": 10,
                    "bounded": 1,
                    "singleton": 8,
                },
            )

        # Strict int check rejects bool, float, str, and int subclasses.
        for bad_val in (True, False, 5.0, "5", None, _IntSub(5)):
            with pytest.raises(STANDARD_ERRORS):
                Struct(
                    schema,
                    {
                        "unbounded": bad_val,
                        "lower_only": -5,
                        "upper_only": 10,
                        "bounded": 5,
                        "singleton": 7,
                    },
                )

    def test_int_definition_errors(self) -> None:
        """design/schema.md: Int bounds must be strict ints satisfying min <= max."""
        with pytest.raises(STANDARD_ERRORS):
            Schema({"x": {"type": "int", "min": 6, "max": 5}})
        with pytest.raises(STANDARD_ERRORS):
            Schema({"x": {"type": "int", "extra": 1}})

        for bad_bound in (True, False, 1.0, "1", None, _IntSub(1)):
            with pytest.raises(STANDARD_ERRORS):
                Schema({"x": {"type": "int", "min": bad_bound}})
            with pytest.raises(STANDARD_ERRORS):
                Schema({"x": {"type": "int", "max": bad_bound}})


class TestFloatLeafDomain:
    """Traceability: design/schema.md - Float leaf ({ type: float, min?: <number>, max?: <number> })."""

    def test_float_bounds_and_strict_finite_float_values(self) -> None:
        """design/schema.md: Float accepts int/float bounds (min <= max) and finite float values."""
        schema = Schema(
            {
                "unbounded": {"type": "float"},
                "int_bounds": {"type": "float", "min": -2, "max": 5},
                "float_bounds": {"type": "float", "min": 0.5, "max": 50.0},
                "singleton": {"type": "float", "min": 1.25, "max": 1.25},
            }
        )

        s = Struct(
            schema,
            {
                "unbounded": -1e100,
                "int_bounds": -2.0,
                "float_bounds": 50.0,
                "singleton": 1.25,
            },
        )
        assert s["int_bounds"] == -2.0 and type(s["int_bounds"]) is float
        assert s["float_bounds"] == 50.0 and type(s["float_bounds"]) is float
        assert s["singleton"] == 1.25 and type(s["singleton"]) is float

        # Values must be strict finite float (int, bool, nan, inf, out-of-bounds rejected).
        for bad_val in (
            0,
            1,
            True,
            False,
            "1.0",
            None,
            _FloatSub(1.0),
            math.nan,
            math.inf,
            -math.inf,
        ):
            with pytest.raises(STANDARD_ERRORS):
                Struct(
                    schema,
                    {
                        "unbounded": bad_val,
                        "int_bounds": 0.0,
                        "float_bounds": 1.0,
                        "singleton": 1.25,
                    },
                )

        with pytest.raises(STANDARD_ERRORS):
            Struct(
                schema,
                {
                    "unbounded": 0.0,
                    "int_bounds": -2.0001,
                    "float_bounds": 1.0,
                    "singleton": 1.25,
                },
            )
        with pytest.raises(STANDARD_ERRORS):
            Struct(
                schema,
                {
                    "unbounded": 0.0,
                    "int_bounds": 0.0,
                    "float_bounds": 50.0001,
                    "singleton": 1.25,
                },
            )

    def test_float_definition_errors(self) -> None:
        """design/schema.md: Float bounds reject bool, non-finite floats, min > max, and extra keys."""
        with pytest.raises(STANDARD_ERRORS):
            Schema({"x": {"type": "float", "min": 2.5, "max": 2.4}})
        with pytest.raises(STANDARD_ERRORS):
            Schema({"x": {"type": "float", "extra": 0.0}})

        for bad_bound in (
            True,
            False,
            "1.0",
            None,
            _IntSub(1),
            _FloatSub(1.0),
            math.nan,
            math.inf,
            -math.inf,
        ):
            with pytest.raises(STANDARD_ERRORS):
                Schema({"x": {"type": "float", "min": bad_bound}})
            with pytest.raises(STANDARD_ERRORS):
                Schema({"x": {"type": "float", "max": bad_bound}})

    def test_float_large_integer_bounds_preserve_exact_ordering_and_closed_interval(
        self,
    ) -> None:
        """design/schema.md: Float min/max accept int (min <= max) and require x >= min, x <= max.

        At 2**53 + 1 (9007199254740993), naive float(min) rounds down to 2**53
        (9007199254740992.0). Specification requires min <= max and x >= min, x <= max.
        """
        low_unrepresentable = 2**53 + 1
        below_min_float = float(2**53)  # 9007199254740992.0 < 2**53 + 1
        inside_float = float(2**53 + 2)  # 9007199254740994.0 >= 2**53 + 1

        # min = 2**53 + 1 > 2**53 = max violates min <= max and must be rejected.
        with pytest.raises(STANDARD_ERRORS):
            Schema(
                {
                    "x": {
                        "type": "float",
                        "min": low_unrepresentable,
                        "max": 2**53,
                    }
                }
            )

        # Value x = float(2**53) < 2**53 + 1 violates x >= min and must be rejected.
        schema = Schema(
            {
                "x": {
                    "type": "float",
                    "min": low_unrepresentable,
                    "max": 2**53 + 4,
                }
            }
        )
        valid_struct = Struct(schema, {"x": inside_float})
        assert valid_struct["x"] >= low_unrepresentable

        with pytest.raises(STANDARD_ERRORS):
            Struct(schema, {"x": below_min_float})


def test_design_schema_yaml_example(tmp_path: Path) -> None:
    """Traceability: design/schema.md - Verbatim YAML example in specification."""
    yaml_text = (
        "object_count:\n"
        "  type: int\n"
        "  min: 1\n"
        "  max: 12\n"
        "appearance:\n"
        "  palette:\n"
        "    type: enum\n"
        "    values: [warm, cool, neutral]\n"
        "  priority:\n"
        "    type: enum\n"
        "    values: [1, 2, 3]\n"
        "  scale_factor:\n"
        "    type: enum\n"
        "    values: [0.25, 0.5, 1.0, 2.0]\n"
        "  visible:\n"
        "    type: bool\n"
        "geometry:\n"
        "  radius:\n"
        "    type: float\n"
        "    min: 0.5\n"
        "    max: 50.0\n"
        "  offset_x:\n"
        "    type: float\n"
    )
    schema_file = tmp_path / "design_schema.yaml"
    schema_file.write_text(yaml_text, encoding="utf-8")

    schema = Schema.from_yaml(schema_file)
    s = Struct(
        schema,
        {
            "object_count": 12,
            "appearance": {
                "palette": "neutral",
                "priority": 3,
                "scale_factor": 0.25,
                "visible": True,
            },
            "geometry": {
                "radius": 0.5,
                "offset_x": -123.45,
            },
        },
    )
    assert s["object_count"] == 12
    assert s["appearance"]["palette"] == "neutral"
    assert s["appearance"]["priority"] == 3
    assert s["appearance"]["scale_factor"] == 0.25
    assert s["appearance"]["visible"] is True
    assert s["geometry"]["radius"] == 0.5
    assert s["geometry"]["offset_x"] == -123.45
