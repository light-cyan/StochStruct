"""Unit tests for stochstruct.struct."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from stochstruct.schema import Schema
from stochstruct.struct import Struct


from conftest import (
    DictSub as _DictSub,
    FloatSub as _FloatSub,
    IntSub as _IntSub,
    StrSub as _StrSub,
)


def _make_nested_schema() -> Schema:
    return Schema(
        {
            "object_count": {"type": "int", "min": 1, "max": 12},
            "appearance": {
                "palette": {
                    "type": "enum",
                    "values": ["warm", "cool", "neutral", "\u4e2d\u6587"],
                },
                "priority": {"type": "enum", "values": [1, 2, 3]},
                "scale_factor": {"type": "enum", "values": [0.25, 0.5, 1.0, 2.0]},
                "visible": {"type": "bool"},
            },
            "geometry": {
                "radius": {"type": "float", "min": 0.5, "max": 50.0},
                "offset_x": {"type": "float"},
                "bounds": {
                    "depth": {"type": "int"},
                    "active": {"type": "bool"},
                },
            },
        }
    )


def _make_valid_data() -> dict[str, Any]:
    return {
        "object_count": 4,
        "appearance": {
            "palette": "\u4e2d\u6587",
            "priority": 2,
            "scale_factor": 1.0,
            "visible": True,
        },
        "geometry": {
            "radius": 12.5,
            "offset_x": -3.25,
            "bounds": {
                "depth": -10,
                "active": False,
            },
        },
    }


class TestStructConstructionAndAccess:
    def test_nested_construction_all_leaf_types_and_child_access(self) -> None:
        schema = _make_nested_schema()
        data = _make_valid_data()
        s = Struct(schema, data)

        assert s.schema is schema
        assert s["object_count"] == 4
        assert type(s["object_count"]) is int

        appearance = s["appearance"]
        assert isinstance(appearance, Struct)
        assert appearance.schema is schema._child_schema("appearance")
        assert appearance["palette"] == "\u4e2d\u6587"
        assert appearance["priority"] == 2
        assert appearance["scale_factor"] == 1.0
        assert appearance["visible"] is True

        geometry = s["geometry"]
        assert isinstance(geometry, Struct)
        assert geometry.schema is schema._child_schema("geometry")
        assert geometry["radius"] == 12.5
        assert geometry["offset_x"] == -3.25

        bounds = geometry["bounds"]
        assert isinstance(bounds, Struct)
        assert bounds.schema is schema._child_schema("geometry")._child_schema("bounds")
        assert bounds["depth"] == -10
        assert bounds["active"] is False

        assert s.to_dict() == data
        assert appearance.to_dict() == data["appearance"]
        assert geometry.to_dict() == data["geometry"]
        assert bounds.to_dict() == data["geometry"]["bounds"]

    def test_boundary_values_for_int_and_float(self) -> None:
        schema = Schema(
            {
                "i": {"type": "int", "min": -5, "max": 5},
                "f": {"type": "float", "min": 0, "max": 10.5},
            }
        )
        low = Struct(schema, {"i": -5, "f": 0.0})
        high = Struct(schema, {"i": 5, "f": 10.5})
        assert low["i"] == -5
        assert low["f"] == 0.0
        assert high["i"] == 5
        assert high["f"] == 10.5

    def test_from_yaml_path_and_str(self, tmp_path: Path) -> None:
        schema = _make_nested_schema()
        yaml_file = tmp_path / "instance.yaml"
        yaml_file.write_text(
            "object_count: 7\n"
            "appearance:\n"
            "  palette: warm\n"
            "  priority: 3\n"
            "  scale_factor: 0.5\n"
            "  visible: false\n"
            "geometry:\n"
            "  radius: 1.5\n"
            "  offset_x: 0.0\n"
            "  bounds:\n"
            "    depth: 99\n"
            "    active: true\n",
            encoding="utf-8",
        )

        s_path = Struct.from_yaml(schema, yaml_file)
        s_str = Struct.from_yaml(schema, str(yaml_file))
        expected = {
            "object_count": 7,
            "appearance": {
                "palette": "warm",
                "priority": 3,
                "scale_factor": 0.5,
                "visible": False,
            },
            "geometry": {
                "radius": 1.5,
                "offset_x": 0.0,
                "bounds": {
                    "depth": 99,
                    "active": True,
                },
            },
        }
        assert s_path.schema is schema
        assert s_path.to_dict() == expected
        assert s_str.to_dict() == expected


class TestStructIsolationAndImmutability:
    def test_input_dict_mutation_does_not_affect_struct(self) -> None:
        schema = _make_nested_schema()
        data = _make_valid_data()
        s = Struct(schema, data)

        data["object_count"] = 12
        data["appearance"]["palette"] = "cool"
        data["geometry"]["bounds"]["depth"] = 999
        data["geometry"]["extra"] = "injected"
        data["new_root_key"] = True

        assert s["object_count"] == 4
        assert s["appearance"]["palette"] == "\u4e2d\u6587"
        assert s["geometry"]["bounds"]["depth"] == -10
        assert s.to_dict() == _make_valid_data()

    def test_to_dict_returns_fresh_isolated_nested_dicts(self) -> None:
        schema = _make_nested_schema()
        s = Struct(schema, _make_valid_data())

        exported_1 = s.to_dict()
        exported_2 = s.to_dict()
        assert exported_1 == exported_2
        assert exported_1 is not exported_2
        assert exported_1["appearance"] is not exported_2["appearance"]
        assert exported_1["geometry"] is not exported_2["geometry"]
        assert exported_1["geometry"]["bounds"] is not exported_2["geometry"]["bounds"]

        exported_1["object_count"] = 1
        exported_1["appearance"]["visible"] = False
        exported_1["geometry"]["bounds"]["active"] = True
        exported_1["injected"] = 123

        assert s["object_count"] == 4
        assert s["appearance"]["visible"] is True
        assert s["geometry"]["bounds"]["active"] is False
        assert s.to_dict() == _make_valid_data()

    def test_immutability_guards_reject_item_and_attr_mutations(self) -> None:
        schema = _make_nested_schema()
        s = Struct(schema, _make_valid_data())
        child = s["geometry"]

        with pytest.raises(TypeError):
            s["object_count"] = 5  # type: ignore[index]
        with pytest.raises(TypeError):
            del s["object_count"]  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            child["radius"] = 2.0  # type: ignore[index]
        with pytest.raises(TypeError):
            del child["radius"]  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            s.schema = schema  # type: ignore[misc]
        with pytest.raises(TypeError):
            del s.schema  # type: ignore[misc]
        with pytest.raises(TypeError):
            s.foo = "bar"  # type: ignore[attr-defined]
        with pytest.raises(TypeError):
            del s._fields  # type: ignore[misc]
        with pytest.raises(TypeError):
            child.bar = 1  # type: ignore[attr-defined]


class TestStructErrors:
    @pytest.mark.parametrize("bad_schema", [None, {}, "schema", 123])
    def test_invalid_schema_raises_type_error(self, bad_schema: object) -> None:
        with pytest.raises(TypeError):
            Struct(bad_schema, {"a": True})  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_schema", [None, {}, "schema"])
    def test_from_yaml_invalid_schema_raises_type_error(
        self, bad_schema: object, tmp_path: Path
    ) -> None:
        with pytest.raises(TypeError):
            Struct.from_yaml(bad_schema, tmp_path / "missing.yaml")  # type: ignore[arg-type]

    def test_from_yaml_non_dict_raises_type_error(self, tmp_path: Path) -> None:
        schema = Schema({"a": {"type": "bool"}})
        yaml_file = tmp_path / "list.yaml"
        yaml_file.write_text("- true\n- false\n", encoding="utf-8")
        with pytest.raises(TypeError):
            Struct.from_yaml(schema, yaml_file)

    @pytest.mark.parametrize(
        "bad_data", [None, [], "abc", 123, _DictSub(a=True)]
    )
    def test_non_dict_data_raises_type_error(self, bad_data: object) -> None:
        schema = Schema({"a": {"type": "bool"}})
        with pytest.raises(TypeError):
            Struct(schema, bad_data)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_key", [123, None, ("a",), _StrSub("a")])
    def test_non_str_data_keys_raise_type_error(self, bad_key: object) -> None:
        schema = Schema({"a": {"type": "bool"}})
        with pytest.raises(TypeError):
            Struct(schema, {bad_key: True})  # type: ignore[dict-item]

    def test_missing_and_extra_keys_raise_value_error(self) -> None:
        schema = Schema(
            {
                "a": {"type": "bool"},
                "g": {"x": {"type": "int"}, "y": {"type": "int"}},
            }
        )
        with pytest.raises(ValueError):
            Struct(schema, {"a": True})
        with pytest.raises(ValueError):
            Struct(schema, {"a": True, "g": {"x": 1, "y": 2}, "extra": 0})
        with pytest.raises(ValueError):
            Struct(schema, {"other": True, "g": {"x": 1, "y": 2}})
        with pytest.raises(ValueError):
            Struct(schema, {"a": True, "g": {"x": 1}})
        with pytest.raises(ValueError):
            Struct(schema, {"a": True, "g": {"x": 1, "y": 2, "z": 3}})

    @pytest.mark.parametrize(
        "bad_group", [None, 123, [], _DictSub(x=1)]
    )
    def test_non_dict_nested_group_raises_type_error(
        self, bad_group: object
    ) -> None:
        schema = Schema({"g": {"x": {"type": "int"}}})
        with pytest.raises(TypeError):
            Struct(schema, {"g": bad_group})

    def test_nested_non_str_key_raises_type_error(self) -> None:
        schema = Schema({"g": {"x": {"type": "int"}}})
        with pytest.raises(TypeError):
            Struct(schema, {"g": {_StrSub("x"): 1}})

    def test_leaf_type_errors(self) -> None:
        schema = _make_nested_schema()

        cases: list[tuple[tuple[str, ...], Any]] = [
            (("object_count",), True),
            (("object_count",), 4.0),
            (("object_count",), "4"),
            (("object_count",), _IntSub(4)),
            (("appearance", "palette"), 1),
            (("appearance", "palette"), _StrSub("warm")),
            (("appearance", "priority"), True),
            (("appearance", "priority"), 2.0),
            (("appearance", "priority"), _IntSub(2)),
            (("appearance", "scale_factor"), 1),
            (("appearance", "scale_factor"), _FloatSub(1.0)),
            (("appearance", "visible"), 1),
            (("appearance", "visible"), "true"),
            (("geometry", "radius"), 12),
            (("geometry", "radius"), True),
            (("geometry", "radius"), _FloatSub(12.5)),
        ]
        for path, bad_val in cases:
            data = _make_valid_data()
            target = data
            for seg in path[:-1]:
                target = target[seg]
            target[path[-1]] = bad_val
            with pytest.raises(TypeError):
                Struct(schema, data)

    def test_leaf_value_errors(self) -> None:
        schema = _make_nested_schema()

        cases: list[tuple[tuple[str, ...], Any]] = [
            (("object_count",), 0),
            (("object_count",), 13),
            (("appearance", "palette"), "unknown"),
            (("appearance", "priority"), 99),
            (("appearance", "scale_factor"), 3.0),
            (("appearance", "scale_factor"), float("nan")),
            (("geometry", "radius"), 0.49),
            (("geometry", "radius"), 50.01),
            (("geometry", "radius"), float("inf")),
            (("geometry", "offset_x"), float("nan")),
            (("geometry", "offset_x"), float("-inf")),
        ]
        for path, bad_val in cases:
            data = _make_valid_data()
            target = data
            for seg in path[:-1]:
                target = target[seg]
            target[path[-1]] = bad_val
            with pytest.raises(ValueError):
                Struct(schema, data)

    @pytest.mark.parametrize("bad_key", ["unknown", "", 123, None, _StrSub("object_count"), []])
    def test_getitem_unknown_or_non_str_key_raises_key_error(
        self, bad_key: object
    ) -> None:
        schema = _make_nested_schema()
        s = Struct(schema, _make_valid_data())
        with pytest.raises(KeyError):
            _ = s[bad_key]  # type: ignore[index]


class TestStructFromColumns:
    def test_from_columns_zero_samples(self) -> None:
        schema = _make_nested_schema()
        empty_cols = [[] for _ in range(schema._leaf_count)]
        assert Struct._from_columns(schema, empty_cols, 0) == []
        assert Struct._from_columns(schema, [], 0) == []

    @pytest.mark.parametrize("n", [1, 10])
    def test_from_columns_matches_regular_construction(self, n: int) -> None:
        schema = _make_nested_schema()
        palettes = ["warm", "cool", "neutral", "\u4e2d\u6587"]
        priorities = [1, 2, 3]
        scales = [0.25, 0.5, 1.0, 2.0]

        expected_dicts: list[dict[str, Any]] = []
        col_object_count: list[int] = []
        col_palette: list[str] = []
        col_priority: list[int] = []
        col_scale: list[float] = []
        col_visible: list[bool] = []
        col_radius: list[float] = []
        col_offset_x: list[float] = []
        col_depth: list[int] = []
        col_active: list[bool] = []

        for i in range(n):
            obj_count = (i % 12) + 1
            pal = palettes[i % len(palettes)]
            prio = priorities[i % len(priorities)]
            sc = scales[i % len(scales)]
            vis = (i % 2) == 0
            rad = 0.5 + float(i)
            off = -2.5 + float(i) * 0.5
            dep = i - 5
            act = (i % 3) == 0

            col_object_count.append(obj_count)
            col_palette.append(pal)
            col_priority.append(prio)
            col_scale.append(sc)
            col_visible.append(vis)
            col_radius.append(rad)
            col_offset_x.append(off)
            col_depth.append(dep)
            col_active.append(act)

            expected_dicts.append(
                {
                    "object_count": obj_count,
                    "appearance": {
                        "palette": pal,
                        "priority": prio,
                        "scale_factor": sc,
                        "visible": vis,
                    },
                    "geometry": {
                        "radius": rad,
                        "offset_x": off,
                        "bounds": {
                            "depth": dep,
                            "active": act,
                        },
                    },
                }
            )

        columns = (
            col_object_count,
            col_palette,
            col_priority,
            col_scale,
            col_visible,
            col_radius,
            col_offset_x,
            col_depth,
            col_active,
        )
        assert len(columns) == schema._leaf_count

        assembled = Struct._from_columns(schema, columns, n)
        assert len(assembled) == n

        for idx, item in enumerate(assembled):
            reference = Struct(schema, expected_dicts[idx])
            assert isinstance(item, Struct)
            assert item.schema is schema
            assert item["appearance"].schema is schema._child_schema("appearance")
            assert item["geometry"].schema is schema._child_schema("geometry")
            assert (
                item["geometry"]["bounds"].schema
                is schema._child_schema("geometry")._child_schema("bounds")
            )
            assert item.to_dict() == reference.to_dict()
            assert list(item.to_dict().keys()) == list(reference.to_dict().keys())
            assert item["appearance"].to_dict() == reference["appearance"].to_dict()
            assert item["geometry"].to_dict() == reference["geometry"].to_dict()
            assert (
                item["geometry"]["bounds"].to_dict()
                == reference["geometry"]["bounds"].to_dict()
            )
            with pytest.raises(TypeError):
                item["object_count"] = 1  # type: ignore[index]
            with pytest.raises(TypeError):
                item.extra = 1  # type: ignore[attr-defined]

    def test_from_columns_mismatched_column_count_raises_value_error(self) -> None:
        schema = Schema({"a": {"type": "int"}, "b": {"type": "bool"}})
        with pytest.raises(ValueError):
            Struct._from_columns(schema, [[1]], 1)
        with pytest.raises(ValueError):
            Struct._from_columns(schema, [[1], [True], [2]], 1)
