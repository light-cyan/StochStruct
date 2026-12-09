"""Unit tests for stochstruct.schema."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import MappingProxyType

import pytest

from stochstruct.schema import (
    BoolLeaf,
    EnumLeaf,
    FloatLeaf,
    GroupNode,
    IntLeaf,
    Schema,
    merge_param_schemas,
)


from conftest import (
    DictSub as _DictSub,
    FloatSub as _FloatSub,
    IntSub as _IntSub,
    StrSub as _StrSub,
)


def _sample_schema_dict() -> dict:
    return {
        "object_count": {"type": "int", "min": 1, "max": 12},
        "appearance": {
            "palette": {"type": "enum", "values": ["warm", "cool", "neutral"]},
            "priority": {"type": "enum", "values": [1, 2, 3]},
            "scale_factor": {"type": "enum", "values": [0.25, 0.5, 1.0, 2.0]},
            "visible": {"type": "bool"},
        },
        "geometry": {
            "radius": {"type": "float", "min": 0.5, "max": 50.0},
            "offset_x": {"type": "float"},
        },
    }


class TestSchemaParsingAndStructure:
    def test_valid_nested_schema_and_dfs_leaves(self) -> None:
        schema = Schema(_sample_schema_dict())
        assert isinstance(schema._root, GroupNode)
        assert isinstance(schema._root.children, MappingProxyType)
        assert schema._leaf_count == 7

        expected_paths = [
            "object_count",
            "appearance.palette",
            "appearance.priority",
            "appearance.scale_factor",
            "appearance.visible",
            "geometry.radius",
            "geometry.offset_x",
        ]
        assert list(schema._leaf_map) == expected_paths
        assert isinstance(schema._get_leaf("object_count"), IntLeaf)
        assert schema._get_leaf("object_count") == IntLeaf(min_bound=1, max_bound=12)
        assert schema._get_leaf("appearance.palette") == EnumLeaf(
            elem_type=str,
            values=("warm", "cool", "neutral"),
            value_set=frozenset({"warm", "cool", "neutral"}),
        )
        assert schema._get_leaf("appearance.priority") == EnumLeaf(
            elem_type=int,
            values=(1, 2, 3),
            value_set=frozenset({1, 2, 3}),
        )
        assert schema._get_leaf("appearance.scale_factor") == EnumLeaf(
            elem_type=float,
            values=(0.25, 0.5, 1.0, 2.0),
            value_set=frozenset({0.25, 0.5, 1.0, 2.0}),
        )
        assert schema._get_leaf("appearance.visible") == BoolLeaf()
        assert schema._get_leaf("geometry.radius") == FloatLeaf(
            min_bound=0.5, max_bound=50.0
        )
        assert schema._get_leaf("geometry.offset_x") == FloatLeaf(
            min_bound=None, max_bound=None
        )
        assert "leaf_count=7" in repr(schema)

    def test_immutability_of_nodes(self) -> None:
        raw = {"flag": {"type": "bool"}, "sub": {"n": {"type": "int"}}}
        schema = Schema(raw)
        with pytest.raises(TypeError):
            schema._root.children["extra"] = BoolLeaf()  # type: ignore[index]
        with pytest.raises(dataclasses.FrozenInstanceError):
            schema._root.children = MappingProxyType({})  # type: ignore[misc]
        leaf = schema._get_leaf("sub.n")
        with pytest.raises(dataclasses.FrozenInstanceError):
            leaf.min_bound = 0  # type: ignore[misc]

        # GroupNode wraps plain dict in MappingProxyType and isolates mutations
        backing = {"a": BoolLeaf()}
        node = GroupNode(backing)
        backing["b"] = BoolLeaf()
        assert isinstance(node.children, MappingProxyType)
        assert list(node.children.keys()) == ["a"]

    def test_from_yaml(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "schema.yaml"
        yaml_file.write_text(
            "object_count:\n"
            "  type: int\n"
            "  min: 1\n"
            "  max: 12\n"
            "geometry:\n"
            "  radius:\n"
            "    type: float\n"
            "    min: 0\n"
            "    max: 10.5\n",
            encoding="utf-8",
        )
        schema = Schema.from_yaml(yaml_file)
        assert schema._leaf_count == 2
        assert schema._get_leaf("object_count") == IntLeaf(1, 12)
        assert schema._get_leaf("geometry.radius") == FloatLeaf(0.0, 10.5)

    def test_from_yaml_non_dict_raises_type_error(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "bad.yaml"
        yaml_file.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(TypeError):
            Schema.from_yaml(yaml_file)

    def test_float_int_bounds_preserve_exact_int(self) -> None:
        schema = Schema({"x": {"type": "float", "min": -5, "max": 10}})
        leaf = schema._get_leaf("x")
        assert isinstance(leaf, FloatLeaf)
        assert type(leaf.min_bound) is int and leaf.min_bound == -5
        assert type(leaf.max_bound) is int and leaf.max_bound == 10

    def test_float_large_int_bounds_exact_ordering_and_validation(self) -> None:
        with pytest.raises(ValueError):
            Schema({"x": {"type": "float", "min": 2**53 + 1, "max": 2**53}})

        schema = Schema({"x": {"type": "float", "min": 2**53 + 1, "max": 2**53 + 4}})
        leaf = schema._get_leaf("x")
        assert isinstance(leaf, FloatLeaf)
        assert leaf.validate_value(float(2**53 + 2)) == float(2**53 + 2)
        with pytest.raises(ValueError):
            leaf.validate_value(float(2**53))
        assert schema != Schema({"x": {"type": "float", "min": float(2**53), "max": 2**53 + 4}})

    def test_equal_min_max_bounds_allowed(self) -> None:
        schema = Schema(
            {
                "i": {"type": "int", "min": 3, "max": 3},
                "f": {"type": "float", "min": 2.5, "max": 2.5},
            }
        )
        assert schema._get_leaf("i") == IntLeaf(3, 3)
        assert schema._get_leaf("f") == FloatLeaf(2.5, 2.5)


class TestSchemaParsingErrors:
    @pytest.mark.parametrize("bad_root", [None, [], "abc", 123, _DictSub(a={"type": "bool"})])
    def test_root_non_dict_raises_type_error(self, bad_root: object) -> None:
        with pytest.raises(TypeError):
            Schema(bad_root)  # type: ignore[arg-type]

    def test_root_empty_dict_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            Schema({})

    def test_root_leaf_with_reserved_type_key_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            Schema({"type": "int"})

    @pytest.mark.parametrize("bad_key", [123, None, ("a",), _StrSub("a")])
    def test_non_str_group_key_raises_type_error(self, bad_key: object) -> None:
        with pytest.raises(TypeError):
            Schema({bad_key: {"type": "bool"}})  # type: ignore[dict-item]

    @pytest.mark.parametrize("bad_key", ["", "1abc", "a-b", "a.b", "type", "\u4e2d\u6587"])
    def test_invalid_identifier_group_key_raises_value_error(self, bad_key: str) -> None:
        with pytest.raises(ValueError):
            Schema({bad_key: {"type": "bool"}})

    def test_non_dict_child_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            Schema({"a": 123})
        with pytest.raises(TypeError):
            Schema({"a": _DictSub(type="bool")})

    def test_empty_child_dict_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            Schema({"a": {}})

    def test_leaf_non_str_key_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            Schema({"a": {"type": "bool", 1: "bad"}})

    def test_leaf_non_str_type_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            Schema({"a": {"type": 123}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": _StrSub("bool")}})

    def test_leaf_unknown_type_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            Schema({"a": {"type": "string"}})

    def test_bool_leaf_extra_keys_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            Schema({"a": {"type": "bool", "default": True}})

    def test_enum_leaf_errors(self) -> None:
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum"}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": ["x"], "extra": 1}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": ("x", "y")}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": "xy"}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": []}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": [True, False]}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": [1, "a"]}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": [1, 1.0]}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": [1, True]}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": [_StrSub("a")]}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": [_IntSub(1)]}})
        with pytest.raises(TypeError):
            Schema({"a": {"type": "enum", "values": [_FloatSub(1.0)]}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": [1.0, float("nan")]}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": [1.0, float("inf")]}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": [float("-inf")]}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": ["a", "a"]}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": [1, 1]}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "enum", "values": [0.0, -0.0]}})

    def test_int_leaf_errors(self) -> None:
        with pytest.raises(ValueError):
            Schema({"a": {"type": "int", "step": 1}})
        for bad in (True, False, 1.0, "1", None, _IntSub(1)):
            with pytest.raises(TypeError):
                Schema({"a": {"type": "int", "min": bad}})
            with pytest.raises(TypeError):
                Schema({"a": {"type": "int", "max": bad}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "int", "min": 5, "max": 4}})

    def test_float_leaf_errors(self) -> None:
        with pytest.raises(ValueError):
            Schema({"a": {"type": "float", "step": 0.5}})
        for bad in (True, False, "1.0", None, _IntSub(1), _FloatSub(1.0)):
            with pytest.raises(TypeError):
                Schema({"a": {"type": "float", "min": bad}})
            with pytest.raises(TypeError):
                Schema({"a": {"type": "float", "max": bad}})
        for bad_num in (float("nan"), float("inf"), float("-inf"), 10**400):
            with pytest.raises(ValueError):
                Schema({"a": {"type": "float", "min": bad_num}})
            with pytest.raises(ValueError):
                Schema({"a": {"type": "float", "max": bad_num}})
        with pytest.raises(ValueError):
            Schema({"a": {"type": "float", "min": 2.0, "max": 1.0}})


class TestLeafValidateValue:
    def test_bool_leaf_validate_value(self) -> None:
        leaf = BoolLeaf()
        assert leaf.validate_value(True) is True
        assert leaf.validate_value(False) is False
        for bad in (0, 1, "true", None, 0.0):
            with pytest.raises(TypeError):
                leaf.validate_value(bad)

    def test_enum_leaf_str_validate_value(self) -> None:
        leaf = EnumLeaf(str, ("a", "b"), frozenset({"a", "b"}))
        assert leaf.validate_value("a") == "a"
        with pytest.raises(TypeError):
            leaf.validate_value(1)
        with pytest.raises(TypeError):
            leaf.validate_value(_StrSub("a"))
        with pytest.raises(ValueError):
            leaf.validate_value("c")

    def test_enum_leaf_int_validate_value(self) -> None:
        leaf = EnumLeaf(int, (1, 2), frozenset({1, 2}))
        assert leaf.validate_value(1) == 1
        for bad in (True, 1.0, "1", _IntSub(1)):
            with pytest.raises(TypeError):
                leaf.validate_value(bad)
        with pytest.raises(ValueError):
            leaf.validate_value(3)

    def test_enum_leaf_float_validate_value(self) -> None:
        leaf = EnumLeaf(float, (0.0, 1.5), frozenset({0.0, 1.5}))
        assert leaf.validate_value(1.5) == 1.5
        assert leaf.validate_value(-0.0) == 0.0
        for bad in (0, 1, True, "1.5", _FloatSub(1.5)):
            with pytest.raises(TypeError):
                leaf.validate_value(bad)
        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                leaf.validate_value(non_finite)
        with pytest.raises(ValueError):
            leaf.validate_value(2.5)

    def test_int_leaf_validate_value(self) -> None:
        leaf = IntLeaf(min_bound=-2, max_bound=5)
        assert leaf.validate_value(-2) == -2
        assert leaf.validate_value(0) == 0
        assert leaf.validate_value(5) == 5
        for bad in (True, False, 0.0, "0", _IntSub(0)):
            with pytest.raises(TypeError):
                leaf.validate_value(bad)
        with pytest.raises(ValueError):
            leaf.validate_value(-3)
        with pytest.raises(ValueError):
            leaf.validate_value(6)

        unbounded = IntLeaf()
        assert unbounded.validate_value(-10**9) == -10**9

    def test_float_leaf_validate_value(self) -> None:
        leaf = FloatLeaf(min_bound=0.0, max_bound=10.0)
        assert leaf.validate_value(0.0) == 0.0
        assert leaf.validate_value(5.5) == 5.5
        assert leaf.validate_value(10.0) == 10.0
        for bad in (0, 5, True, False, "5.0", _FloatSub(5.0)):
            with pytest.raises(TypeError):
                leaf.validate_value(bad)
        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                leaf.validate_value(non_finite)
        with pytest.raises(ValueError):
            leaf.validate_value(-math.ulp(0.0))
        with pytest.raises(ValueError):
            leaf.validate_value(10.0001)


class TestSchemaLookupAndChildSchema:
    def test_get_leaf_errors(self) -> None:
        schema = Schema(_sample_schema_dict())
        with pytest.raises(TypeError):
            schema._get_leaf(123)  # type: ignore[arg-type]
        for bad_path in ("", ".object_count", "geometry.", "a..b", "type", "geometry.type"):
            with pytest.raises(ValueError):
                schema._get_leaf(bad_path)
        with pytest.raises(ValueError):
            schema._get_leaf("missing")
        with pytest.raises(ValueError):
            schema._get_leaf("geometry")

    def test_child_schema_lazy_cached_and_errors(self) -> None:
        schema = Schema(
            {
                "leaf": {"type": "bool"},
                "outer": {"inner": {"x": {"type": "int"}}},
            }
        )
        assert schema._child_schemas == {}
        outer1 = schema._child_schema("outer")
        assert set(schema._child_schemas.keys()) == {"outer"}
        outer2 = schema._child_schema("outer")
        assert outer1 is outer2
        assert outer1 == Schema({"inner": {"x": {"type": "int"}}})
        assert outer1._child_schemas == {}

        inner = outer1._child_schema("inner")
        assert inner == Schema({"x": {"type": "int"}})
        assert inner._get_leaf("x") == IntLeaf()

        with pytest.raises(ValueError):
            schema._child_schema("leaf")
        with pytest.raises(KeyError):
            schema._child_schema("nonexistent")


class TestSchemaEquality:
    def test_equality_order_independent_and_identity(self) -> None:
        s1 = Schema(
            {
                "a": {"type": "int", "min": 0, "max": 10},
                "b": {
                    "x": {"type": "enum", "values": ["r", "g", "b"]},
                    "y": {"type": "float", "min": 0, "max": 1},
                },
            }
        )
        s2 = Schema(
            {
                "b": {
                    "y": {"type": "float", "min": 0.0, "max": 1.0},
                    "x": {"type": "enum", "values": ["b", "r", "g"]},
                },
                "a": {"type": "int", "min": 0, "max": 10},
            }
        )
        assert s1 == s1
        assert s1 == s2
        assert s2 == s1
        assert (s1 == {}) is False
        assert s1.__eq__("not a schema") is NotImplemented

    def test_enum_int_vs_float_strictly_unequal(self) -> None:
        s_int = Schema({"v": {"type": "enum", "values": [1, 2]}})
        s_float = Schema({"v": {"type": "enum", "values": [1.0, 2.0]}})
        assert s_int != s_float
        assert s_float != s_int

    def test_structural_and_domain_inequality(self) -> None:
        base = Schema({"a": {"type": "int", "min": 0, "max": 10}})
        assert base != Schema({"a": {"type": "int", "min": 1, "max": 10}})
        assert base != Schema({"a": {"type": "float", "min": 0, "max": 10}})
        assert base != Schema({"b": {"type": "int", "min": 0, "max": 10}})
        assert base != Schema({"a": {"nested": {"type": "int", "min": 0, "max": 10}}})


class TestMergeParamSchemas:
    def test_merge_multiple_param_schemas(self) -> None:
        ctx = Schema({"size": {"tier": {"type": "enum", "values": ["s", "l"]}}})
        env = Schema({"temp": {"type": "float", "min": -10.0, "max": 50.0}})
        merged = merge_param_schemas({"context": ctx, "env": env})

        assert merged._leaf_count == 2
        assert merged._get_leaf("context.size.tier") == ctx._get_leaf("size.tier")
        assert merged._get_leaf("env.temp") == env._get_leaf("temp")
        assert merged._child_schema("context") == ctx
        assert merged._child_schema("env") == env

    def test_merge_param_schemas_errors(self) -> None:
        s = Schema({"a": {"type": "bool"}})
        with pytest.raises(TypeError):
            merge_param_schemas([])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            merge_param_schemas(_DictSub(a=s))
        with pytest.raises(ValueError):
            merge_param_schemas({})
        with pytest.raises(TypeError):
            merge_param_schemas({1: s})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            merge_param_schemas({"type": s})
        with pytest.raises(ValueError):
            merge_param_schemas({"bad-key": s})
        with pytest.raises(TypeError):
            merge_param_schemas({"ctx": {"a": {"type": "bool"}}})  # type: ignore[dict-item]
