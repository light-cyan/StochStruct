"""Unit tests for stochstruct.predicate."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import FrozenInstanceError
import math
import pytest

from stochstruct.predicate import (
    AllPred,
    AnyPred,
    ExactLeafPred,
    NotPred,
    Predicate,
    RangeLeafPred,
    compile_predicate,
)
from stochstruct.schema import Schema, merge_param_schemas
from stochstruct.struct import Struct


from conftest import (
    DictSub as _DictSub,
    ListSub as _ListSub,
    StrSub as _StrSub,
)


class _SpyPred(Predicate):
    """Test helper predicate that records evaluation calls."""

    def __init__(self, result: bool) -> None:
        self.result = result
        self.calls = 0

    def evaluate(self, params: Mapping[str, Struct]) -> bool:
        self.calls += 1
        return self.result


@pytest.fixture
def param_schemas() -> dict[str, Schema]:
    context_schema = Schema(
        {
            "size": {
                "tier": {"type": "enum", "values": ["small", "medium", "large"]},
                "label": {"type": "enum", "values": ["\u4e2d", "\u5927"]},
            },
            "priority": {"type": "enum", "values": [1, 2, 3]},
            "scale": {"type": "enum", "values": [0.5, 1.0, 2.0]},
            "deep": {
                "nested": {
                    "count": {"type": "int", "min": 0, "max": 100},
                }
            },
            "unbounded_int": {"type": "int"},
            "unbounded_float": {"type": "float"},
        }
    )
    env_schema = Schema(
        {
            "temperature": {"type": "float", "min": -50.0, "max": 100.0},
            "indoor": {"type": "bool"},
            "level": {"type": "int", "min": 1, "max": 10},
        }
    )
    return {"context": context_schema, "env": env_schema}


@pytest.fixture
def merged_param_schema(param_schemas: dict[str, Schema]) -> Schema:
    return merge_param_schemas(param_schemas)


def _make_params(
    param_schemas: dict[str, Schema],
    *,
    tier: str = "medium",
    label: str = "\u4e2d",
    priority: int = 2,
    scale: float = 1.0,
    count: int = 50,
    unbounded_int: int = 0,
    unbounded_float: float = 0.0,
    temperature: float = 20.0,
    indoor: bool = True,
    level: int = 5,
) -> dict[str, Struct]:
    return {
        "context": Struct(
            param_schemas["context"],
            {
                "size": {"tier": tier, "label": label},
                "priority": priority,
                "scale": scale,
                "deep": {"nested": {"count": count}},
                "unbounded_int": unbounded_int,
                "unbounded_float": unbounded_float,
            },
        ),
        "env": Struct(
            param_schemas["env"],
            {
                "temperature": temperature,
                "indoor": indoor,
                "level": level,
            },
        ),
    }


class TestAstImmutabilityAndStructure:
    def test_compiled_nodes_are_immutable_predicates(
        self, merged_param_schema: Schema
    ) -> None:
        exact = compile_predicate({"env.indoor": True}, merged_param_schema)
        assert isinstance(exact, Predicate)
        assert isinstance(exact, ExactLeafPred)
        assert exact.param_name == "env"
        assert exact.subpath == ("indoor",)
        assert exact.target is True
        with pytest.raises(FrozenInstanceError):
            exact.target = False  # type: ignore[misc]

        rng = compile_predicate(
            {"env.level": {"min": 2, "max": 8}}, merged_param_schema
        )
        assert isinstance(rng, RangeLeafPred)
        assert rng.param_name == "env"
        assert rng.subpath == ("level",)
        assert rng.min_val == 2
        assert rng.max_val == 8
        with pytest.raises(FrozenInstanceError):
            rng.min_val = 3  # type: ignore[misc]

        all_p = compile_predicate(
            {"all": [{"env.indoor": True}]}, merged_param_schema
        )
        assert isinstance(all_p, AllPred)
        with pytest.raises(FrozenInstanceError):
            all_p.children = ()  # type: ignore[misc]

        any_p = compile_predicate(
            {"any": [{"env.indoor": True}]}, merged_param_schema
        )
        assert isinstance(any_p, AnyPred)
        with pytest.raises(FrozenInstanceError):
            any_p.children = ()  # type: ignore[misc]

        not_p = compile_predicate(
            {"not": {"env.indoor": True}}, merged_param_schema
        )
        assert isinstance(not_p, NotPred)
        with pytest.raises(FrozenInstanceError):
            not_p.child = exact  # type: ignore[misc]


class TestExactLeafEvaluation:
    def test_bool_leaf(
        self, param_schemas: dict[str, Schema], merged_param_schema: Schema
    ) -> None:
        pred_true = compile_predicate({"env.indoor": True}, merged_param_schema)
        pred_false = compile_predicate({"env.indoor": False}, merged_param_schema)
        p_true = _make_params(param_schemas, indoor=True)
        p_false = _make_params(param_schemas, indoor=False)

        assert pred_true.evaluate(p_true) is True
        assert pred_true.evaluate(p_false) is False
        assert pred_false.evaluate(p_true) is False
        assert pred_false.evaluate(p_false) is True

    def test_enum_str_int_float_leaves(
        self, param_schemas: dict[str, Schema], merged_param_schema: Schema
    ) -> None:
        p_str = compile_predicate(
            {"context.size.tier": "small"}, merged_param_schema
        )
        p_unicode = compile_predicate(
            {"context.size.label": "\u5927"}, merged_param_schema
        )
        p_int = compile_predicate(
            {"context.priority": 1}, merged_param_schema
        )
        p_float = compile_predicate(
            {"context.scale": 2.0}, merged_param_schema
        )

        params_match = _make_params(
            param_schemas, tier="small", label="\u5927", priority=1, scale=2.0
        )
        params_other = _make_params(
            param_schemas, tier="large", label="\u4e2d", priority=3, scale=0.5
        )

        assert p_str.evaluate(params_match) is True
        assert p_str.evaluate(params_other) is False
        assert p_unicode.evaluate(params_match) is True
        assert p_unicode.evaluate(params_other) is False
        assert p_int.evaluate(params_match) is True
        assert p_int.evaluate(params_other) is False
        assert p_float.evaluate(params_match) is True
        assert p_float.evaluate(params_other) is False

    def test_int_and_float_exact_and_deep_path(
        self, param_schemas: dict[str, Schema], merged_param_schema: Schema
    ) -> None:
        p_deep_int = compile_predicate(
            {"context.deep.nested.count": 42}, merged_param_schema
        )
        p_unbounded_int = compile_predicate(
            {"context.unbounded_int": -999}, merged_param_schema
        )
        p_float = compile_predicate(
            {"env.temperature": -50.0}, merged_param_schema
        )
        p_unbounded_float = compile_predicate(
            {"context.unbounded_float": 3.25}, merged_param_schema
        )

        assert isinstance(p_deep_int, ExactLeafPred)
        assert p_deep_int.subpath == ("deep", "nested", "count")

        params = _make_params(
            param_schemas,
            count=42,
            unbounded_int=-999,
            temperature=-50.0,
            unbounded_float=3.25,
        )
        assert p_deep_int.evaluate(params) is True
        assert p_unbounded_int.evaluate(params) is True
        assert p_float.evaluate(params) is True
        assert p_unbounded_float.evaluate(params) is True

        params_diff = _make_params(
            param_schemas,
            count=41,
            unbounded_int=0,
            temperature=0.0,
            unbounded_float=3.5,
        )
        assert p_deep_int.evaluate(params_diff) is False
        assert p_unbounded_int.evaluate(params_diff) is False
        assert p_float.evaluate(params_diff) is False
        assert p_unbounded_float.evaluate(params_diff) is False


class TestRangeLeafEvaluation:
    def test_int_range_min_only_max_only_both_and_equal(
        self, param_schemas: dict[str, Schema], merged_param_schema: Schema
    ) -> None:
        p_min = compile_predicate({"env.level": {"min": 5}}, merged_param_schema)
        p_max = compile_predicate({"env.level": {"max": 5}}, merged_param_schema)
        p_both = compile_predicate(
            {"env.level": {"min": 3, "max": 7}}, merged_param_schema
        )
        p_eq = compile_predicate(
            {"env.level": {"min": 5, "max": 5}}, merged_param_schema
        )

        assert p_min.evaluate(_make_params(param_schemas, level=4)) is False
        assert p_min.evaluate(_make_params(param_schemas, level=5)) is True
        assert p_min.evaluate(_make_params(param_schemas, level=10)) is True

        assert p_max.evaluate(_make_params(param_schemas, level=1)) is True
        assert p_max.evaluate(_make_params(param_schemas, level=5)) is True
        assert p_max.evaluate(_make_params(param_schemas, level=6)) is False

        assert p_both.evaluate(_make_params(param_schemas, level=2)) is False
        assert p_both.evaluate(_make_params(param_schemas, level=3)) is True
        assert p_both.evaluate(_make_params(param_schemas, level=5)) is True
        assert p_both.evaluate(_make_params(param_schemas, level=7)) is True
        assert p_both.evaluate(_make_params(param_schemas, level=8)) is False

        assert p_eq.evaluate(_make_params(param_schemas, level=4)) is False
        assert p_eq.evaluate(_make_params(param_schemas, level=5)) is True
        assert p_eq.evaluate(_make_params(param_schemas, level=6)) is False

    def test_float_range_min_only_max_only_both_and_equal(
        self, param_schemas: dict[str, Schema], merged_param_schema: Schema
    ) -> None:
        p_min = compile_predicate(
            {"env.temperature": {"min": 25.0}}, merged_param_schema
        )
        p_max = compile_predicate(
            {"env.temperature": {"max": 5.0}}, merged_param_schema
        )
        p_both = compile_predicate(
            {"env.temperature": {"min": -10.5, "max": 10.5}}, merged_param_schema
        )
        p_eq = compile_predicate(
            {"env.temperature": {"min": 0.0, "max": 0.0}}, merged_param_schema
        )

        assert p_min.evaluate(_make_params(param_schemas, temperature=24.99)) is False
        assert p_min.evaluate(_make_params(param_schemas, temperature=25.0)) is True
        assert p_min.evaluate(_make_params(param_schemas, temperature=100.0)) is True

        assert p_max.evaluate(_make_params(param_schemas, temperature=-50.0)) is True
        assert p_max.evaluate(_make_params(param_schemas, temperature=5.0)) is True
        assert p_max.evaluate(_make_params(param_schemas, temperature=5.01)) is False

        assert p_both.evaluate(_make_params(param_schemas, temperature=-10.6)) is False
        assert p_both.evaluate(_make_params(param_schemas, temperature=-10.5)) is True
        assert p_both.evaluate(_make_params(param_schemas, temperature=0.0)) is True
        assert p_both.evaluate(_make_params(param_schemas, temperature=10.5)) is True
        assert p_both.evaluate(_make_params(param_schemas, temperature=10.6)) is False

        assert p_eq.evaluate(_make_params(param_schemas, temperature=-0.1)) is False
        assert p_eq.evaluate(_make_params(param_schemas, temperature=0.0)) is True
        assert p_eq.evaluate(_make_params(param_schemas, temperature=0.1)) is False


class TestLogicalCombinatorsAndShortCircuit:
    def test_all_any_not_and_design_example(
        self, param_schemas: dict[str, Schema], merged_param_schema: Schema
    ) -> None:
        branch1 = compile_predicate(
            {
                "any": [
                    {"context.size.tier": "small"},
                    {
                        "all": [
                            {"env.temperature": {"max": 5.0}},
                            {"env.indoor": False},
                        ]
                    },
                ]
            },
            merged_param_schema,
        )
        branch2 = compile_predicate(
            {
                "all": [
                    {"context.size.tier": "large"},
                    {"env.temperature": {"min": 25.0}},
                ]
            },
            merged_param_schema,
        )

        # Matches first branch via context.size.tier == small
        assert (
            branch1.evaluate(
                _make_params(
                    param_schemas, tier="small", temperature=30.0, indoor=True
                )
            )
            is True
        )
        # Matches first branch via temperature <= 5.0 and indoor == False
        assert (
            branch1.evaluate(
                _make_params(
                    param_schemas, tier="large", temperature=5.0, indoor=False
                )
            )
            is True
        )
        # Fails first branch when temperature <= 5.0 but indoor == True
        assert (
            branch1.evaluate(
                _make_params(
                    param_schemas, tier="large", temperature=5.0, indoor=True
                )
            )
            is False
        )
        # Matches second branch
        assert (
            branch2.evaluate(
                _make_params(param_schemas, tier="large", temperature=25.0)
            )
            is True
        )
        assert (
            branch2.evaluate(
                _make_params(param_schemas, tier="medium", temperature=30.0)
            )
            is False
        )

    def test_deeply_nested_with_not(
        self, param_schemas: dict[str, Schema], merged_param_schema: Schema
    ) -> None:
        pred = compile_predicate(
            {
                "not": {
                    "any": [
                        {"not": {"env.indoor": True}},
                        {
                            "all": [
                                {"env.level": {"min": 8}},
                                {"context.deep.nested.count": {"max": 10}},
                            ]
                        },
                    ]
                }
            },
            merged_param_schema,
        )
        # indoor=True and NOT (level>=8 and count<=10) -> True
        assert (
            pred.evaluate(
                _make_params(param_schemas, indoor=True, level=5, count=5)
            )
            is True
        )
        # indoor=False -> inner not is True -> any is True -> outer not is False
        assert (
            pred.evaluate(
                _make_params(param_schemas, indoor=False, level=5, count=50)
            )
            is False
        )
        # indoor=True and level=9 and count=10 -> all is True -> any is True -> outer not is False
        assert (
            pred.evaluate(
                _make_params(param_schemas, indoor=True, level=9, count=10)
            )
            is False
        )

    def test_short_circuit_all(self) -> None:
        first = _SpyPred(False)
        second = _SpyPred(True)
        pred = AllPred(children=(first, second))

        assert pred.evaluate({}) is False
        assert first.calls == 1
        assert second.calls == 0

    def test_short_circuit_any(self) -> None:
        first = _SpyPred(True)
        second = _SpyPred(False)
        pred = AnyPred(children=(first, second))

        assert pred.evaluate({}) is True
        assert first.calls == 1
        assert second.calls == 0


class TestCompileValidationErrors:
    def test_invalid_param_schema_type(self) -> None:
        with pytest.raises(TypeError):
            compile_predicate({"env.indoor": True}, {})  # type: ignore[arg-type]

    def test_param_schema_none_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="External parameters"):
            compile_predicate({"env.indoor": True}, None)
        with pytest.raises(ValueError, match="External parameters"):
            compile_predicate({"not": {"env.indoor": True}}, None)
        with pytest.raises(ValueError, match="External parameters"):
            compile_predicate({"all": [{"env.indoor": True}]}, None)

    @pytest.mark.parametrize(
        "raw",
        [None, True, 42, "env.indoor", ["env.indoor"], _DictSub({"env.indoor": True})],
    )
    def test_non_dict_raw_raises_type_error(
        self, raw: object, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(TypeError):
            compile_predicate(raw, merged_param_schema)

    @pytest.mark.parametrize("bad_key", [1, True, None, _StrSub("env.indoor")])
    def test_non_str_predicate_key_raises_type_error(
        self, bad_key: object, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(TypeError):
            compile_predicate({bad_key: True}, merged_param_schema)

    def test_zero_or_multiple_keys_raises_value_error(
        self, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(ValueError):
            compile_predicate({}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate(
                {"env.indoor": True, "env.level": 5}, merged_param_schema
            )

    @pytest.mark.parametrize("combinator", ["all", "any"])
    @pytest.mark.parametrize(
        "bad_operand",
        [
            {"env.indoor": True},
            ({"env.indoor": True},),
            "env.indoor",
            123,
            None,
            _ListSub([{"env.indoor": True}]),
        ],
    )
    def test_combinator_non_list_raises_type_error(
        self,
        combinator: str,
        bad_operand: object,
        merged_param_schema: Schema,
    ) -> None:
        with pytest.raises(TypeError):
            compile_predicate({combinator: bad_operand}, merged_param_schema)

    @pytest.mark.parametrize("combinator", ["all", "any"])
    def test_combinator_empty_list_raises_value_error(
        self, combinator: str, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(ValueError):
            compile_predicate({combinator: []}, merged_param_schema)

    def test_not_invalid_child_raises_error(
        self, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(TypeError):
            compile_predicate({"not": [{"env.indoor": True}]}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate({"not": {}}, merged_param_schema)

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            ".env.indoor",
            "env.indoor.",
            "env..indoor",
            "1env.indoor",
            "env.type",
            "type.indoor",
            "env.in-door",
            "env",
        ],
    )
    def test_invalid_path_raises_value_error(
        self, bad_path: str, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(ValueError):
            compile_predicate({bad_path: True}, merged_param_schema)

    def test_single_segment_path_rejected_even_on_unmerged_schema(self) -> None:
        unmerged = Schema({"flag": {"type": "bool"}})
        with pytest.raises(ValueError):
            compile_predicate({"flag": True}, unmerged)

    @pytest.mark.parametrize(
        "missing_or_group_path",
        [
            "context.size",
            "context.deep",
            "context.deep.nested",
            "unknown.indoor",
            "env.missing",
            "env.indoor.extra",
        ],
    )
    def test_group_or_unknown_path_raises_value_error(
        self, missing_or_group_path: str, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(ValueError):
            compile_predicate({missing_or_group_path: True}, merged_param_schema)

    @pytest.mark.parametrize(
        "path",
        [
            "env.indoor",
            "context.size.tier",
            "context.priority",
            "context.scale",
        ],
    )
    def test_range_dict_on_bool_or_enum_raises_value_error(
        self, path: str, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(ValueError):
            compile_predicate({path: {"min": 1}}, merged_param_schema)

    def test_range_empty_or_extra_or_non_str_keys(
        self, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(ValueError):
            compile_predicate({"env.level": {}}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate({"env.temperature": {}}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate(
                {"env.level": {"min": 1, "extra": 5}}, merged_param_schema
            )
        with pytest.raises(ValueError):
            compile_predicate({"env.level": {"lower": 1}}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"env.level": {1: 5}}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate(
                {"env.level": {_StrSub("min"): 5}}, merged_param_schema
            )

    def test_dict_subclass_operand_raises_type_error(
        self, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(TypeError):
            compile_predicate(
                {"env.level": _DictSub({"min": 1})}, merged_param_schema
            )
        with pytest.raises(TypeError):
            compile_predicate(
                {"env.indoor": _DictSub({"min": 1})}, merged_param_schema
            )

    def test_out_of_domain_literal_and_range_endpoints_raise_value_error(
        self, merged_param_schema: Schema
    ) -> None:
        # Int literal out of domain [1, 10]
        with pytest.raises(ValueError):
            compile_predicate({"env.level": 0}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate({"env.level": 11}, merged_param_schema)

        # Float literal out of domain [-50.0, 100.0]
        with pytest.raises(ValueError):
            compile_predicate({"env.temperature": -50.1}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate({"env.temperature": 100.1}, merged_param_schema)

        # Enum literal out of domain
        with pytest.raises(ValueError):
            compile_predicate({"context.size.tier": "xlarge"}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate({"context.priority": 4}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate({"context.scale": 3.0}, merged_param_schema)

        # Range endpoints out of domain
        with pytest.raises(ValueError):
            compile_predicate({"env.level": {"min": 0}}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate({"env.level": {"max": 11}}, merged_param_schema)
        with pytest.raises(ValueError):
            compile_predicate(
                {"env.temperature": {"min": -51.0}}, merged_param_schema
            )
        with pytest.raises(ValueError):
            compile_predicate(
                {"env.temperature": {"max": 101.0}}, merged_param_schema
            )

    def test_range_min_greater_than_max_raises_value_error(
        self, merged_param_schema: Schema
    ) -> None:
        with pytest.raises(ValueError):
            compile_predicate(
                {"env.level": {"min": 6, "max": 5}}, merged_param_schema
            )
        with pytest.raises(ValueError):
            compile_predicate(
                {"env.temperature": {"min": 10.0, "max": 9.9}}, merged_param_schema
            )

    def test_strict_type_checks_for_int_float_bool_enum(
        self, merged_param_schema: Schema
    ) -> None:
        # bool passed to int
        with pytest.raises(TypeError):
            compile_predicate({"env.level": True}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"env.level": {"min": True}}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"env.level": {"max": False}}, merged_param_schema)

        # float passed to int
        with pytest.raises(TypeError):
            compile_predicate({"env.level": 5.0}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"env.level": {"min": 5.0}}, merged_param_schema)

        # int passed to float
        with pytest.raises(TypeError):
            compile_predicate({"env.temperature": 25}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate(
                {"env.temperature": {"min": 25}}, merged_param_schema
            )
        with pytest.raises(TypeError):
            compile_predicate(
                {"env.temperature": {"max": 25}}, merged_param_schema
            )

        # bool passed to float
        with pytest.raises(TypeError):
            compile_predicate({"env.temperature": True}, merged_param_schema)

        # non-finite float
        for bad_float in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError):
                compile_predicate({"env.temperature": bad_float}, merged_param_schema)
            with pytest.raises(ValueError):
                compile_predicate(
                    {"env.temperature": {"min": bad_float}}, merged_param_schema
                )
            with pytest.raises(ValueError):
                compile_predicate(
                    {"env.temperature": {"max": bad_float}}, merged_param_schema
                )

        # int vs float vs bool in enum
        with pytest.raises(TypeError):
            compile_predicate({"context.priority": 1.0}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"context.priority": True}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"context.scale": 1}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"context.size.tier": 1}, merged_param_schema)

        # non-bool in bool leaf
        with pytest.raises(TypeError):
            compile_predicate({"env.indoor": 1}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"env.indoor": "true"}, merged_param_schema)
        with pytest.raises(TypeError):
            compile_predicate({"env.indoor": [True]}, merged_param_schema)
