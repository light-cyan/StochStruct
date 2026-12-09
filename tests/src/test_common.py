"""Unit tests for stochstruct._common."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from stochstruct._common import (
    is_finite_float,
    is_finite_real,
    is_strict_bool,
    is_strict_int,
    is_strict_str,
    is_valid_identifier,
    load_yaml_dict,
    split_path,
    validate_identifier,
)


class _IntSubclass(int):
    pass


class _FloatSubclass(float):
    pass


class _StrSubclass(str):
    pass


class TestIdentifiers:
    @pytest.mark.parametrize(
        "name",
        [
            "a",
            "Z",
            "_",
            "_private",
            "field_1",
            "CamelCase99",
            "types",
            "Type",
            "my_type",
        ],
    )
    def test_valid_identifiers(self, name: str) -> None:
        assert is_valid_identifier(name) is True
        assert validate_identifier(name) == name

    @pytest.mark.parametrize(
        "name",
        [
            "",
            "type",
            "0abc",
            "1",
            "a-b",
            "a.b",
            "a b",
            "foo\n",
            "\u53d8\u91cf",
            "caf\u00e9",
            "a$b",
        ],
    )
    def test_invalid_string_identifiers(self, name: str) -> None:
        assert is_valid_identifier(name) is False
        with pytest.raises(ValueError):
            validate_identifier(name, context="field name")

    @pytest.mark.parametrize(
        "value",
        [
            None,
            123,
            True,
            1.5,
            ["a"],
            _StrSubclass("valid_name"),
        ],
    )
    def test_non_strict_str_identifiers(self, value: object) -> None:
        assert is_valid_identifier(value) is False
        with pytest.raises(TypeError):
            validate_identifier(value, context="field name")


class TestSplitPath:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("radius", ("radius",)),
            ("geometry.radius", ("geometry", "radius")),
            ("context.size.tier", ("context", "size", "tier")),
            ("_a._b1.C_2", ("_a", "_b1", "C_2")),
        ],
    )
    def test_valid_paths(self, path: str, expected: tuple[str, ...]) -> None:
        assert split_path(path) == expected

    @pytest.mark.parametrize(
        "path",
        [
            "",
            ".",
            ".a",
            "a.",
            "a..b",
            "type",
            "a.type",
            "type.a",
            "a.type.b",
            "a.1b",
            "a.b-c",
            "a.b\n",
            "a.\u53d8\u91cf",
        ],
    )
    def test_invalid_paths(self, path: str) -> None:
        with pytest.raises(ValueError):
            split_path(path, context="leaf path")

    @pytest.mark.parametrize(
        "value",
        [
            None,
            42,
            ("a", "b"),
            ["a", "b"],
            _StrSubclass("a.b"),
        ],
    )
    def test_non_strict_str_paths(self, value: object) -> None:
        with pytest.raises(TypeError):
            split_path(value, context="leaf path")


class TestScalarTypeGuards:
    def test_is_strict_bool(self) -> None:
        assert is_strict_bool(True) is True
        assert is_strict_bool(False) is True
        for val in [0, 1, 0.0, 1.0, "True", None, _IntSubclass(1)]:
            assert is_strict_bool(val) is False

    def test_is_strict_int(self) -> None:
        assert is_strict_int(0) is True
        assert is_strict_int(-42) is True
        assert is_strict_int(10**30) is True
        for val in [True, False, 1.0, -0.0, "1", None, _IntSubclass(5)]:
            assert is_strict_int(val) is False

    def test_is_strict_str(self) -> None:
        assert is_strict_str("") is True
        assert is_strict_str("hello") is True
        for val in [b"hello", None, 123, True, _StrSubclass("hello")]:
            assert is_strict_str(val) is False

    def test_is_finite_float(self) -> None:
        assert is_finite_float(0.0) is True
        assert is_finite_float(-0.0) is True
        assert is_finite_float(3.14) is True
        assert is_finite_float(-1e100) is True
        for val in [
            float("nan"),
            float("inf"),
            float("-inf"),
            0,
            1,
            True,
            False,
            "1.0",
            None,
            _FloatSubclass(1.5),
            _IntSubclass(1),
        ]:
            assert is_finite_float(val) is False

    def test_is_finite_real(self) -> None:
        for val in [0, -7, 10**20, 0.0, -0.0, 2.5, -1e-9]:
            assert is_finite_real(val) is True
        for val in [
            True,
            False,
            float("nan"),
            float("inf"),
            float("-inf"),
            "1",
            None,
            _IntSubclass(3),
            _FloatSubclass(3.0),
        ]:
            assert is_finite_real(val) is False


class TestLoadYamlDict:
    def test_valid_yaml_dict_str_and_path(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "valid.yaml"
        yaml_file.write_text(
            "name: demo\ncount: 3\nnested:\n  flag: true\n  label: \u4e2d\u6587\n",
            encoding="utf-8",
        )
        expected = {
            "name": "demo",
            "count": 3,
            "nested": {"flag": True, "label": "\u4e2d\u6587"},
        }
        assert load_yaml_dict(yaml_file) == expected
        assert load_yaml_dict(str(yaml_file)) == expected

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "# comment only\n",
            "- a\n- b\n",
            "42\n",
            "hello\n",
            "true\n",
            "null\n",
        ],
    )
    def test_non_dict_top_level_raises_type_error(
        self, tmp_path: Path, content: str
    ) -> None:
        yaml_file = tmp_path / "non_dict.yaml"
        yaml_file.write_text(content, encoding="utf-8")
        with pytest.raises(TypeError):
            load_yaml_dict(yaml_file)

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_yaml_dict(tmp_path / "does_not_exist.yaml")

    def test_invalid_yaml_syntax_raises_yaml_error(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "broken.yaml"
        yaml_file.write_text("a: [1, 2\n", encoding="utf-8")
        with pytest.raises(yaml.YAMLError):
            load_yaml_dict(yaml_file)
