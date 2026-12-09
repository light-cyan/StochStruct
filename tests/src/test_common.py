"""Unit tests for stochstruct._common."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from stochstruct._common import (
    is_strict_bool,
    is_strict_int,
    is_strict_str,
    is_valid_identifier,
    load_yaml_dict,
    parse_optional_int_bounds,
    parse_optional_real_bounds,
    split_path,
    validate_allowed_keys,
    validate_exact_keys,
    validate_finite_float,
    validate_finite_real,
    validate_identifier,
    validate_str_dict,
)
from _helpers import DictSub, FloatSub, IntSub, StrSub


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
            StrSub("valid_name"),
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
            StrSub("a.b"),
        ],
    )
    def test_non_strict_str_paths(self, value: object) -> None:
        with pytest.raises(TypeError):
            split_path(value, context="leaf path")


class TestScalarAndMappingValidators:
    def test_is_strict_bool(self) -> None:
        assert is_strict_bool(True) is True
        assert is_strict_bool(False) is True
        for val in [0, 1, 0.0, 1.0, "True", None, IntSub(1)]:
            assert is_strict_bool(val) is False

    def test_is_strict_int(self) -> None:
        assert is_strict_int(0) is True
        assert is_strict_int(-42) is True
        assert is_strict_int(10**30) is True
        for val in [True, False, 1.0, -0.0, "1", None, IntSub(5)]:
            assert is_strict_int(val) is False

    def test_is_strict_str(self) -> None:
        assert is_strict_str("") is True
        assert is_strict_str("hello") is True
        for val in [b"hello", None, 123, True, StrSub("hello")]:
            assert is_strict_str(val) is False

    def test_validate_finite_float(self) -> None:
        for val in [0.0, -0.0, 3.14, -1e100]:
            out = validate_finite_float(val)
            assert type(out) is float and out == val
        for bad_type in [0, 1, True, False, "1.0", None, FloatSub(1.5), IntSub(1)]:
            with pytest.raises(TypeError):
                validate_finite_float(bad_type)
        for non_finite in [float("nan"), float("inf"), float("-inf")]:
            with pytest.raises(ValueError):
                validate_finite_float(non_finite)

    def test_validate_finite_real_preserves_exact_type_and_catches_overflow(
        self,
    ) -> None:
        exact_int = 2**53 + 1
        assert validate_finite_real(exact_int) == exact_int
        assert type(validate_finite_real(exact_int)) is int
        assert validate_finite_real(-2.5) == -2.5
        assert type(validate_finite_real(-2.5)) is float

        for bad_type in [True, False, "1", None, IntSub(3), FloatSub(3.0)]:
            with pytest.raises(TypeError):
                validate_finite_real(bad_type)
        for bad_val in [float("nan"), float("inf"), float("-inf"), 10**400, -(10**400)]:
            with pytest.raises(ValueError):
                validate_finite_real(bad_val)

    def test_parse_optional_int_bounds(self) -> None:
        assert parse_optional_int_bounds({}, "ctx") == (None, None)
        assert parse_optional_int_bounds({"min": -3}, "ctx") == (-3, None)
        assert parse_optional_int_bounds({"max": 5}, "ctx") == (None, 5)
        assert parse_optional_int_bounds({"min": 4, "max": 4}, "ctx") == (4, 4)

        for bad in (True, 1.0, "1", IntSub(1)):
            with pytest.raises(TypeError):
                parse_optional_int_bounds({"min": bad}, "ctx")
            with pytest.raises(TypeError):
                parse_optional_int_bounds({"max": bad}, "ctx")
        with pytest.raises(ValueError):
            parse_optional_int_bounds({"min": 5, "max": 4}, "ctx")

    def test_parse_optional_real_bounds(self) -> None:
        assert parse_optional_real_bounds({}, "ctx") == (None, None)
        assert parse_optional_real_bounds({"min": -3}, "ctx") == (-3, None)
        assert parse_optional_real_bounds({"max": 5.5}, "ctx") == (None, 5.5)
        assert parse_optional_real_bounds({"min": 4.0, "max": 4.0}, "ctx") == (4.0, 4.0)

        with pytest.raises(ValueError):
            parse_optional_real_bounds({"min": 4.0, "max": 4.0}, "ctx", strict=True)
        assert parse_optional_real_bounds(
            {"min": 3.5, "max": 4.0}, "ctx", strict=True
        ) == (3.5, 4.0)

        for bad in (True, "1.0", IntSub(1), FloatSub(1.0)):
            with pytest.raises(TypeError):
                parse_optional_real_bounds({"min": bad}, "ctx")
            with pytest.raises(TypeError):
                parse_optional_real_bounds({"max": bad}, "ctx")
        with pytest.raises(ValueError):
            parse_optional_real_bounds({"min": 5.0, "max": 4.0}, "ctx")
        with pytest.raises(ValueError):
            parse_optional_real_bounds({"min": 2**53 + 1, "max": 2**53}, "ctx")

    def test_validate_str_dict_and_exact_keys(self) -> None:
        d = {"a": 1, "b": 2}
        assert validate_str_dict(d, "mapping") is d
        validate_exact_keys(d.keys(), {"a", "b"}, "keys")
        validate_allowed_keys(d.keys(), {"a", "b", "c"}, "keys", required={"a"})

        for bad_map in (None, [], "a", DictSub(a=1)):
            with pytest.raises(TypeError):
                validate_str_dict(bad_map, "mapping")
        for bad_key in (1, None, StrSub("a")):
            with pytest.raises(TypeError):
                validate_str_dict({bad_key: 1}, "mapping")

        with pytest.raises(ValueError, match="missing keys"):
            validate_exact_keys({"a"}, {"a", "b"}, "keys")
        with pytest.raises(ValueError, match="unexpected keys"):
            validate_exact_keys({"a", "b", "c"}, {"a", "b"}, "keys")
        with pytest.raises(ValueError, match="missing keys"):
            validate_allowed_keys({"b"}, {"a", "b"}, "keys", required={"a"})
        with pytest.raises(ValueError, match="unexpected keys"):
            validate_allowed_keys({"a", "d"}, {"a", "b"}, "keys", required={"a"})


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
