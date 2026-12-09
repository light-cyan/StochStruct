"""Unit tests for stochstruct.distribution."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
from typing import Any

import pytest

from stochstruct.algorithms import normal_cdf
from stochstruct.distribution import (
    BranchDistNode,
    ConstantSpec,
    Distribution,
    DistributionSpec,
    FloatTruncNormSpec,
    GroupDistNode,
    IntTruncNormSpec,
    WeightsSpec,
)
from stochstruct.schema import Schema
from stochstruct.struct import Struct
from conftest import (
    DictSub as _DictSub,
    FloatSub as _FloatSub,
    IntSub as _IntSub,
    ListSub as _ListSub,
    StrSub as _StrSub,
)


def _design_schema() -> Schema:
    return Schema(
        {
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
    )


def _design_param_schemas() -> dict[str, Schema]:
    return {
        "context": Schema(
            {
                "size": {
                    "tier": {"type": "enum", "values": ["small", "medium", "large"]}
                }
            }
        ),
        "env": Schema(
            {
                "temperature": {"type": "float"},
                "indoor": {"type": "bool"},
            }
        ),
    }


def _design_spec_dict() -> dict[str, Any]:
    return {
        "object_count": {
            "truncnorm": {"mean": 6.0, "std": 2.0, "min": 1, "max": 12}
        },
        "appearance": {
            "palette": {"weights": {"warm": 3, "cool": 2, "neutral": 1}},
            "priority": {"weights": {1: 5, 2: 3, 3: 1}},
            "scale_factor": {"weights": {0.5: 1, 1.0: 3, 2.0: 1}},
            "visible": True,
        },
        "geometry": {
            "radius": [
                {
                    "when": {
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
                    "then": {
                        "truncnorm": {
                            "mean": 5.0,
                            "std": 1.5,
                            "min": 0.5,
                            "max": 10.0,
                        }
                    },
                },
                {
                    "when": {
                        "all": [
                            {"context.size.tier": "large"},
                            {"env.temperature": {"min": 25.0}},
                        ]
                    },
                    "then": {
                        "truncnorm": {
                            "mean": 30.0,
                            "std": 5.0,
                            "min": 10.0,
                            "max": 50.0,
                        }
                    },
                },
                {
                    "default": {
                        "truncnorm": {
                            "mean": 15.0,
                            "std": 3.0,
                            "min": 0.5,
                            "max": 50.0,
                        }
                    }
                },
            ],
            "offset_x": {"truncnorm": {"mean": 0.0, "std": 4.0}},
        },
    }


def _make_design_params(
    param_schemas: dict[str, Schema],
    *,
    tier: str,
    temperature: float,
    indoor: bool,
) -> dict[str, Struct]:
    return {
        "context": Struct(param_schemas["context"], {"size": {"tier": tier}}),
        "env": Struct(
            param_schemas["env"],
            {"temperature": temperature, "indoor": indoor},
        ),
    }


class TestDistributionSpec:
    def test_deep_copy_isolation(self) -> None:
        raw: dict[str, Any] = {
            "nested": {"flag": True},
            "choice": {"weights": {"a": 1, "b": 2}},
        }
        spec = DistributionSpec(raw)
        raw["nested"]["flag"] = False
        raw["choice"]["weights"]["a"] = 999
        raw["extra"] = 123

        schema = Schema(
            {
                "nested": {"flag": {"type": "bool"}},
                "choice": {"type": "enum", "values": ["a", "b"]},
            }
        )
        dist = Distribution(schema, spec)
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == ConstantSpec(value=True)
        assert leaves[1] == WeightsSpec(
            candidates=("a", "b"), probs=(1.0 / 3.0, 2.0 / 3.0)
        )

    @pytest.mark.parametrize(
        "bad_data",
        [None, [], "abc", 42, True, _DictSub({"a": True})],
    )
    def test_non_dict_raises_type_error(self, bad_data: object) -> None:
        with pytest.raises(TypeError):
            DistributionSpec(bad_data)  # type: ignore[arg-type]

    def test_from_yaml_valid(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "dist.yaml"
        yaml_file.write_text(
            "flag: true\ncount:\n  weights:\n    1: 2\n    2: 3\n",
            encoding="utf-8",
        )
        spec = DistributionSpec.from_yaml(yaml_file)
        schema = Schema(
            {
                "flag": {"type": "bool"},
                "count": {"type": "int", "min": 1, "max": 2},
            }
        )
        dist = Distribution(schema, spec)
        leaves = dist._resolve_leaves(None)
        assert leaves == [
            ConstantSpec(value=True),
            WeightsSpec(candidates=(1, 2), probs=(0.4, 0.6)),
        ]

    def test_from_yaml_non_dict_raises_type_error(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "list.yaml"
        yaml_file.write_text("- 1\n- 2\n", encoding="utf-8")
        with pytest.raises(TypeError):
            DistributionSpec.from_yaml(yaml_file)

    def test_from_yaml_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            DistributionSpec.from_yaml(tmp_path / "missing.yaml")


class TestDesignExampleAndBranchResolution:
    def test_design_example_compile_and_resolve(self) -> None:
        schema = _design_schema()
        param_schemas = _design_param_schemas()
        spec = DistributionSpec(_design_spec_dict())
        dist = Distribution(schema, spec, param_schemas=param_schemas)

        assert dist._schema is schema
        assert set(dist._param_schemas.keys()) == {"context", "env"}
        with pytest.raises(TypeError):
            dist._param_schemas["other"] = schema  # type: ignore[index]

        # Mutating caller dict does not affect stored param_schemas
        param_schemas["extra"] = schema
        assert set(dist._param_schemas.keys()) == {"context", "env"}

        base_params = _design_param_schemas()

        # Branch 1 via tier == "small"
        leaves_b1_tier = dist._resolve_leaves(
            _make_design_params(
                base_params, tier="small", temperature=30.0, indoor=True
            )
        )
        assert len(leaves_b1_tier) == schema._leaf_count == 7
        assert leaves_b1_tier[0] == IntTruncNormSpec(
            mean=6.0,
            std=2.0,
            cdf_a=normal_cdf((0.5 - 6.0) / 2.0),
            cdf_b=normal_cdf((12.5 - 6.0) / 2.0),
            min_bound=1,
            max_bound=12,
        )
        assert leaves_b1_tier[1] == WeightsSpec(
            candidates=("warm", "cool", "neutral"),
            probs=(3.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0),
        )
        assert leaves_b1_tier[2] == WeightsSpec(
            candidates=(1, 2, 3),
            probs=(5.0 / 9.0, 3.0 / 9.0, 1.0 / 9.0),
        )
        assert leaves_b1_tier[3] == WeightsSpec(
            candidates=(0.5, 1.0, 2.0),
            probs=(1.0 / 5.0, 3.0 / 5.0, 1.0 / 5.0),
        )
        assert leaves_b1_tier[4] == ConstantSpec(value=True)
        assert leaves_b1_tier[5] == FloatTruncNormSpec(
            mean=5.0,
            std=1.5,
            cdf_a=normal_cdf((0.5 - 5.0) / 1.5),
            cdf_b=normal_cdf((10.0 - 5.0) / 1.5),
            min_bound=0.5,
            max_bound=10.0,
        )
        assert leaves_b1_tier[6] == FloatTruncNormSpec(
            mean=0.0,
            std=4.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
        )

        # Branch 1 via temperature <= 5.0 and indoor == False
        leaves_b1_env = dist._resolve_leaves(
            _make_design_params(
                base_params, tier="large", temperature=5.0, indoor=False
            )
        )
        assert leaves_b1_env[5] == leaves_b1_tier[5]

        # Branch 2 via tier == "large" and temperature >= 25.0
        leaves_b2 = dist._resolve_leaves(
            _make_design_params(
                base_params, tier="large", temperature=25.0, indoor=True
            )
        )
        assert leaves_b2[5] == FloatTruncNormSpec(
            mean=30.0,
            std=5.0,
            cdf_a=normal_cdf((10.0 - 30.0) / 5.0),
            cdf_b=normal_cdf((50.0 - 30.0) / 5.0),
            min_bound=10.0,
            max_bound=50.0,
        )

        # Default branch
        leaves_default = dist._resolve_leaves(
            _make_design_params(
                base_params, tier="medium", temperature=20.0, indoor=True
            )
        )
        assert leaves_default[5] == FloatTruncNormSpec(
            mean=15.0,
            std=3.0,
            cdf_a=normal_cdf((0.5 - 15.0) / 3.0),
            cdf_b=normal_cdf((50.0 - 15.0) / 3.0),
            min_bound=0.5,
            max_bound=50.0,
        )

    def test_group_level_and_nested_branches_and_first_match(self) -> None:
        schema = Schema(
            {
                "grp": {
                    "a": {"type": "int", "min": 0, "max": 10},
                    "b": {"type": "bool"},
                }
            }
        )
        param_schemas = {
            "p": Schema(
                {
                    "x": {"type": "int", "min": 0, "max": 10},
                    "flag": {"type": "bool"},
                }
            )
        }
        spec = DistributionSpec(
            {
                "grp": [
                    {
                        "when": {"p.x": {"min": 5}},
                        "then": [
                            {
                                "when": {"p.flag": True},
                                "then": {"b": True, "a": 9},
                            },
                            {
                                "default": {"a": 5, "b": False},
                            },
                        ],
                    },
                    {
                        "when": {"p.x": {"min": 3}},
                        "then": {"a": 3, "b": True},
                    },
                    {
                        "default": [
                            {
                                "when": {"p.flag": True},
                                "then": {"a": 1, "b": True},
                            },
                            {
                                "default": {"a": 0, "b": False},
                            },
                        ],
                    },
                ]
            }
        )
        dist = Distribution(schema, spec, param_schemas=param_schemas)

        def _p(x: int, flag: bool) -> dict[str, Struct]:
            return {"p": Struct(param_schemas["p"], {"x": x, "flag": flag})}

        # x=6 matches both >=5 and >=3; first branch wins, nested flag=True wins.
        # Note spec had keys ("b", "a"), but resolve_leaves must follow schema order ("a", "b").
        assert dist._resolve_leaves(_p(6, True)) == [
            ConstantSpec(9),
            ConstantSpec(True),
        ]
        assert dist._resolve_leaves(_p(6, False)) == [
            ConstantSpec(5),
            ConstantSpec(False),
        ]
        assert dist._resolve_leaves(_p(4, False)) == [
            ConstantSpec(3),
            ConstantSpec(True),
        ]
        assert dist._resolve_leaves(_p(2, True)) == [
            ConstantSpec(1),
            ConstantSpec(True),
        ]
        assert dist._resolve_leaves(_p(2, False)) == [
            ConstantSpec(0),
            ConstantSpec(False),
        ]

    def test_schema_order_preserved_when_spec_keys_reordered(self) -> None:
        schema = Schema(
            {
                "first": {"type": "int"},
                "second": {"type": "bool"},
                "third": {"type": "float"},
            }
        )
        spec = DistributionSpec({"third": 3.5, "first": 1, "second": False})
        dist = Distribution(schema, spec)
        assert dist._resolve_leaves(None) == [
            ConstantSpec(1),
            ConstantSpec(False),
            ConstantSpec(3.5),
        ]

    def test_compiled_nodes_are_frozen(self) -> None:
        c = ConstantSpec(value=1)
        w = WeightsSpec(candidates=(1,), probs=(1.0,))
        t = IntTruncNormSpec(
            mean=0.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
        )
        tf = FloatTruncNormSpec(
            mean=0.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
        )
        g = GroupDistNode(children=(("a", c),))
        b = BranchDistNode(branches=(), default=c)

        with pytest.raises(FrozenInstanceError):
            c.value = 2  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            w.probs = ()  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            t.mean = 1.0  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            tf.mean = 1.0  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            g.children = ()  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            b.default = w  # type: ignore[misc]


class TestPrimitivesCompilation:
    def test_constants_all_leaf_types(self) -> None:
        schema = Schema(
            {
                "b": {"type": "bool"},
                "es": {"type": "enum", "values": ["\u4e2d", "\u5927"]},
                "ei": {"type": "enum", "values": [10, 20]},
                "ef": {"type": "enum", "values": [0.5, 1.5]},
                "i": {"type": "int", "min": -5, "max": 5},
                "f": {"type": "float", "min": -1.0, "max": 1.0},
            }
        )
        spec = DistributionSpec(
            {
                "b": False,
                "es": "\u5927",
                "ei": 20,
                "ef": 0.5,
                "i": -5,
                "f": 1.0,
            }
        )
        dist = Distribution(schema, spec)
        assert dist._resolve_leaves(None) == [
            ConstantSpec(False),
            ConstantSpec("\u5927"),
            ConstantSpec(20),
            ConstantSpec(0.5),
            ConstantSpec(-5),
            ConstantSpec(1.0),
        ]

    def test_weights_zero_filtering_and_all_compatible_types(self) -> None:
        schema = Schema(
            {
                "b": {"type": "bool"},
                "es": {"type": "enum", "values": ["a", "b", "c"]},
                "ei": {"type": "enum", "values": [1, 2, 3]},
                "ef": {"type": "enum", "values": [0.25, 0.5, 1.0]},
                "i": {"type": "int", "min": 0, "max": 10},
            }
        )
        spec = DistributionSpec(
            {
                "b": {"weights": {True: 0, False: 2.5}},
                "es": {"weights": {"a": 0.0, "b": 1, "c": 3.0}},
                "ei": {"weights": {1: 2, 2: 0, 3: 6}},
                "ef": {"weights": {0.25: 1.5, 0.5: 0.0, 1.0: 4.5}},
                "i": {"weights": {0: 0, 5: 1, 10: 3}},
            }
        )
        dist = Distribution(schema, spec)
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == WeightsSpec(candidates=(False,), probs=(1.0,))
        assert leaves[1] == WeightsSpec(candidates=("b", "c"), probs=(0.25, 0.75))
        assert leaves[2] == WeightsSpec(candidates=(1, 3), probs=(0.25, 0.75))
        assert leaves[3] == WeightsSpec(candidates=(0.25, 1.0), probs=(0.25, 0.75))
        assert leaves[4] == WeightsSpec(candidates=(5, 10), probs=(0.25, 0.75))

    def test_truncnorm_int_equal_bounds_and_unbounded(self) -> None:
        schema = Schema(
            {
                "eq": {"type": "int", "min": 0, "max": 10},
                "unbounded": {"type": "int"},
                "min_only": {"type": "int", "min": 0},
                "max_only": {"type": "int", "max": 10},
            }
        )
        spec = DistributionSpec(
            {
                "eq": {"truncnorm": {"mean": 5, "std": 1, "min": 5, "max": 5}},
                "unbounded": {"truncnorm": {"mean": 0.0, "std": 2.0}},
                "min_only": {"truncnorm": {"mean": 2.0, "std": 1.0, "min": 1}},
                "max_only": {"truncnorm": {"mean": 8.0, "std": 1.0, "max": 9}},
            }
        )
        dist = Distribution(schema, spec)
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == IntTruncNormSpec(
            mean=5.0,
            std=1.0,
            cdf_a=normal_cdf(-0.5),
            cdf_b=normal_cdf(0.5),
            min_bound=5,
            max_bound=5,
        )
        assert leaves[1] == IntTruncNormSpec(
            mean=0.0,
            std=2.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
        )
        assert leaves[2] == IntTruncNormSpec(
            mean=2.0,
            std=1.0,
            cdf_a=normal_cdf((0.5 - 2.0) / 1.0),
            cdf_b=1.0,
            min_bound=1,
            max_bound=None,
        )
        assert leaves[3] == IntTruncNormSpec(
            mean=8.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=normal_cdf((9.5 - 8.0) / 1.0),
            min_bound=None,
            max_bound=9,
        )

    def test_truncnorm_float_unbounded_and_int_bounds_accepted(self) -> None:
        schema = Schema(
            {
                "bounded": {"type": "float", "min": 0, "max": 10},
                "unbounded": {"type": "float"},
                "min_only": {"type": "float", "min": -5.0},
                "max_only": {"type": "float", "max": 5.0},
            }
        )
        spec = DistributionSpec(
            {
                "bounded": {
                    "truncnorm": {"mean": 5, "std": 2, "min": 1, "max": 9}
                },
                "unbounded": {"truncnorm": {"mean": 0, "std": 1}},
                "min_only": {"truncnorm": {"mean": 0.0, "std": 1.0, "min": -2}},
                "max_only": {"truncnorm": {"mean": 0.0, "std": 1.0, "max": 2}},
            }
        )
        dist = Distribution(schema, spec)
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == FloatTruncNormSpec(
            mean=5.0,
            std=2.0,
            cdf_a=normal_cdf((1.0 - 5.0) / 2.0),
            cdf_b=normal_cdf((9.0 - 5.0) / 2.0),
            min_bound=1.0,
            max_bound=9.0,
        )
        assert type(leaves[0].min_bound) is float
        assert type(leaves[0].max_bound) is float
        assert leaves[1] == FloatTruncNormSpec(
            mean=0.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
        )
        assert leaves[2].min_bound == -2.0 and leaves[2].max_bound is None
        assert leaves[3].min_bound is None and leaves[3].max_bound == 2.0

    def test_truncnorm_zero_probability_mass_rejected(self) -> None:
        int_schema = Schema({"x": {"type": "int"}})
        with pytest.raises(ValueError, match="zero probability mass"):
            Distribution(
                int_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 0.0, "std": 1.0, "min": 100, "max": 200}}}
                ),
            )
        float_schema = Schema({"x": {"type": "float"}})
        with pytest.raises(ValueError, match="zero probability mass"):
            Distribution(
                float_schema,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": 0.0,
                                "std": 1.0,
                                "min": 100.0,
                                "max": 200.0,
                            }
                        }
                    }
                ),
            )


class TestConstructorAndParamSchemasValidation:
    def test_invalid_constructor_argument_types(self) -> None:
        schema = Schema({"a": {"type": "bool"}})
        spec = DistributionSpec({"a": True})

        with pytest.raises(TypeError):
            Distribution({"a": {"type": "bool"}}, spec)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Distribution(schema, {"a": True})  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Distribution(schema, spec, param_schemas=[])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Distribution(
                schema, spec, param_schemas=_DictSub({"p": schema})
            )

    def test_empty_and_none_param_schemas(self) -> None:
        schema = Schema({"a": {"type": "bool"}})
        spec = DistributionSpec({"a": True})

        d_none = Distribution(schema, spec, param_schemas=None)
        d_empty = Distribution(schema, spec, param_schemas={})
        assert len(d_none._param_schemas) == 0
        assert len(d_empty._param_schemas) == 0

        branch_spec = DistributionSpec(
            {
                "a": [
                    {"when": {"p.x": True}, "then": True},
                    {"default": False},
                ]
            }
        )
        with pytest.raises(ValueError):
            Distribution(schema, branch_spec, param_schemas=None)
        with pytest.raises(ValueError):
            Distribution(schema, branch_spec, param_schemas={})

    def test_invalid_param_schemas_keys_and_values(self) -> None:
        schema = Schema({"a": {"type": "bool"}})
        spec = DistributionSpec({"a": True})

        with pytest.raises(TypeError):
            Distribution(schema, spec, param_schemas={1: schema})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            Distribution(schema, spec, param_schemas={"type": schema})
        with pytest.raises(ValueError):
            Distribution(schema, spec, param_schemas={"bad-name": schema})
        with pytest.raises(TypeError):
            Distribution(schema, spec, param_schemas={"p": {"a": {"type": "bool"}}})  # type: ignore[dict-item]

    def test_resolve_leaves_none_with_branch_raises_value_error(self) -> None:
        schema = Schema({"a": {"type": "bool"}})
        p_schema = Schema({"flag": {"type": "bool"}})
        spec = DistributionSpec(
            {
                "a": [
                    {"when": {"p.flag": True}, "then": True},
                    {"default": False},
                ]
            }
        )
        dist = Distribution(schema, spec, param_schemas={"p": p_schema})
        with pytest.raises(ValueError):
            dist._resolve_leaves(None)


class TestStructureAndBranchValidation:
    def test_group_isomorphism_and_type_errors(self) -> None:
        schema = Schema(
            {
                "g": {
                    "a": {"type": "bool"},
                    "b": {"type": "int"},
                }
            }
        )
        # Missing key
        with pytest.raises(ValueError):
            Distribution(schema, DistributionSpec({"g": {"a": True}}))
        # Extra key
        with pytest.raises(ValueError):
            Distribution(
                schema, DistributionSpec({"g": {"a": True, "b": 1, "c": 2}})
            )
        # Missing root key
        with pytest.raises(ValueError):
            Distribution(schema, DistributionSpec({}))
        # Non-dict group
        for bad in (1, "x", True, None, _DictSub({"a": True, "b": 1})):
            with pytest.raises(TypeError):
                Distribution(schema, DistributionSpec({"g": bad}))
        # Non-str group key
        with pytest.raises(TypeError):
            Distribution(schema, DistributionSpec({"g": {1: True, "b": 1}}))
        with pytest.raises(TypeError):
            Distribution(
                schema, DistributionSpec({"g": {_StrSub("a"): True, "b": 1}})
            )

    def test_branch_list_validation_errors(self) -> None:
        schema = Schema({"a": {"type": "bool"}})
        p_schemas = {"p": Schema({"flag": {"type": "bool"}})}

        # Empty list or default-only list (len < 2)
        with pytest.raises(ValueError):
            Distribution(schema, DistributionSpec({"a": []}), p_schemas)
        with pytest.raises(ValueError):
            Distribution(
                schema, DistributionSpec({"a": [{"default": True}]}), p_schemas
            )

        # Non-dict entry in branch list
        with pytest.raises(TypeError):
            Distribution(
                schema,
                DistributionSpec({"a": ["bad", {"default": True}]}),
                p_schemas,
            )
        with pytest.raises(TypeError):
            Distribution(
                schema,
                DistributionSpec(
                    {"a": [_DictSub({"when": {"p.flag": True}, "then": True}), {"default": False}]}
                ),
                p_schemas,
            )

        # Non-str key in branch entry
        with pytest.raises(TypeError):
            Distribution(
                schema,
                DistributionSpec({"a": [{1: True, "then": True}, {"default": False}]}),
                p_schemas,
            )

        # Missing default (all when/then)
        with pytest.raises(ValueError):
            Distribution(
                schema,
                DistributionSpec(
                    {
                        "a": [
                            {"when": {"p.flag": True}, "then": True},
                            {"when": {"p.flag": False}, "then": False},
                        ]
                    }
                ),
                p_schemas,
            )

        # default not last
        with pytest.raises(ValueError):
            Distribution(
                schema,
                DistributionSpec(
                    {
                        "a": [
                            {"default": False},
                            {"when": {"p.flag": True}, "then": True},
                        ]
                    }
                ),
                p_schemas,
            )

        # Extra keys in when/then or default
        with pytest.raises(ValueError):
            Distribution(
                schema,
                DistributionSpec(
                    {
                        "a": [
                            {"when": {"p.flag": True}, "then": True, "extra": 1},
                            {"default": False},
                        ]
                    }
                ),
                p_schemas,
            )
        with pytest.raises(ValueError):
            Distribution(
                schema,
                DistributionSpec(
                    {
                        "a": [
                            {"when": {"p.flag": True}, "then": True},
                            {"default": False, "extra": 1},
                        ]
                    }
                ),
                p_schemas,
            )

        # List subclass rejected as branch list
        with pytest.raises(TypeError):
            Distribution(
                schema,
                DistributionSpec(
                    {
                        "a": _ListSub(
                            [
                                {"when": {"p.flag": True}, "then": True},
                                {"default": False},
                            ]
                        )
                    }
                ),
                p_schemas,
            )


class TestLeafPrimitiveValidationErrors:
    def test_leaf_dict_wrapper_errors(self) -> None:
        schema = Schema({"i": {"type": "int"}})
        with pytest.raises(TypeError):
            Distribution(schema, DistributionSpec({"i": {1: {1: 1}}}))
        with pytest.raises(TypeError):
            Distribution(
                schema, DistributionSpec({"i": {_StrSub("weights"): {1: 1}}})
            )
        with pytest.raises(ValueError):
            Distribution(schema, DistributionSpec({"i": {}}))
        with pytest.raises(ValueError):
            Distribution(
                schema,
                DistributionSpec(
                    {
                        "i": {
                            "weights": {1: 1},
                            "truncnorm": {"mean": 0, "std": 1},
                        }
                    }
                ),
            )
        with pytest.raises(ValueError):
            Distribution(schema, DistributionSpec({"i": {"uniform": {}}}))
        with pytest.raises(TypeError):
            Distribution(
                schema, DistributionSpec({"i": _DictSub({"weights": {1: 1}})})
            )

    def test_incompatible_primitives(self) -> None:
        # weights on float
        with pytest.raises(ValueError):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"weights": {1.0: 1}}}),
            )
        # truncnorm on bool
        with pytest.raises(ValueError):
            Distribution(
                Schema({"x": {"type": "bool"}}),
                DistributionSpec({"x": {"truncnorm": {"mean": 0.0, "std": 1.0}}}),
            )
        # truncnorm on enum
        with pytest.raises(ValueError):
            Distribution(
                Schema({"x": {"type": "enum", "values": [1, 2, 3]}}),
                DistributionSpec({"x": {"truncnorm": {"mean": 2.0, "std": 1.0}}}),
            )

    def test_weights_validation_errors(self) -> None:
        int_schema = Schema({"x": {"type": "int", "min": 1, "max": 5}})

        # Non-dict or empty weights
        for bad in ([], None, 1, _DictSub({1: 1})):
            with pytest.raises(TypeError):
                Distribution(int_schema, DistributionSpec({"x": {"weights": bad}}))
        with pytest.raises(ValueError):
            Distribution(int_schema, DistributionSpec({"x": {"weights": {}}}))

        # Invalid candidate type or domain
        with pytest.raises(TypeError):
            Distribution(
                int_schema, DistributionSpec({"x": {"weights": {True: 1}}})
            )
        with pytest.raises(ValueError):
            Distribution(
                int_schema, DistributionSpec({"x": {"weights": {0: 1}}})
            )

        # Invalid weight type (bool, str, None, int/float subclass)
        for bad_w in (True, False, "1", None, _IntSub(1), _FloatSub(1.0)):
            with pytest.raises(TypeError):
                Distribution(
                    int_schema, DistributionSpec({"x": {"weights": {1: bad_w}}})
                )

        # Invalid weight values (negative, nan, inf, overflow)
        for bad_w in (-1, -0.001, math.nan, math.inf, -math.inf, 10**400):
            with pytest.raises(ValueError):
                Distribution(
                    int_schema, DistributionSpec({"x": {"weights": {1: bad_w}}})
                )

        # All-zero weights
        with pytest.raises(ValueError):
            Distribution(
                int_schema, DistributionSpec({"x": {"weights": {1: 0, 2: 0.0}}})
            )

        # Total weight overflow
        with pytest.raises(ValueError):
            Distribution(
                int_schema,
                DistributionSpec({"x": {"weights": {1: 1e308, 2: 1e308}}}),
            )

    def test_truncnorm_validation_errors(self) -> None:
        int_schema = Schema({"x": {"type": "int", "min": 1, "max": 10}})
        float_schema = Schema({"x": {"type": "float", "min": 1.0, "max": 10.0}})

        # Non-dict config or non-str keys
        for bad in ([], None, 1, _DictSub({"mean": 5, "std": 1})):
            with pytest.raises(TypeError):
                Distribution(
                    int_schema, DistributionSpec({"x": {"truncnorm": bad}})
                )
        with pytest.raises(TypeError):
            Distribution(
                int_schema,
                DistributionSpec({"x": {"truncnorm": {1: 5, "std": 1}}}),
            )

        # Missing required or extra keys
        with pytest.raises(ValueError):
            Distribution(
                int_schema, DistributionSpec({"x": {"truncnorm": {"mean": 5}}})
            )
        with pytest.raises(ValueError):
            Distribution(
                int_schema, DistributionSpec({"x": {"truncnorm": {"std": 1}}})
            )
        with pytest.raises(ValueError):
            Distribution(
                int_schema,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": 5,
                                "std": 1,
                                "min": 1,
                                "max": 10,
                                "extra": 0,
                            }
                        }
                    }
                ),
            )

        # Invalid mean / std types
        for bad_num in (True, "5", None, _IntSub(5), _FloatSub(5.0)):
            with pytest.raises(TypeError):
                Distribution(
                    int_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": bad_num, "std": 1, "min": 1, "max": 10}}}
                    ),
                )
            with pytest.raises(TypeError):
                Distribution(
                    int_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 5, "std": bad_num, "min": 1, "max": 10}}}
                    ),
                )

        # Non-finite or non-positive std / non-finite mean
        for bad_mean in (math.nan, math.inf, -math.inf, 10**400):
            with pytest.raises(ValueError):
                Distribution(
                    int_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": bad_mean, "std": 1, "min": 1, "max": 10}}}
                    ),
                )
        for bad_std in (0, 0.0, -1.0, math.nan, math.inf, -math.inf, 10**400):
            with pytest.raises(ValueError):
                Distribution(
                    int_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 5, "std": bad_std, "min": 1, "max": 10}}}
                    ),
                )

        # Int truncnorm bound types and ordering
        for bad_bound in (1.0, True, "1", None, _IntSub(1)):
            with pytest.raises(TypeError):
                Distribution(
                    int_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 5, "std": 1, "min": bad_bound, "max": 10}}}
                    ),
                )
            with pytest.raises(TypeError):
                Distribution(
                    int_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 5, "std": 1, "min": 1, "max": bad_bound}}}
                    ),
                )
        with pytest.raises(ValueError):
            Distribution(
                int_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5, "std": 1, "min": 6, "max": 5}}}
                ),
            )
        # Int huge bound overflow
        unbounded_int = Schema({"x": {"type": "int"}})
        with pytest.raises(ValueError):
            Distribution(
                unbounded_int,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 0, "std": 1, "min": -(10**400)}}}
                ),
            )
        with pytest.raises(ValueError):
            Distribution(
                unbounded_int,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 0, "std": 1, "max": 10**400}}}
                ),
            )

        # Int schema bound containment (omitted or out-of-range)
        with pytest.raises(ValueError):
            Distribution(
                int_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5, "std": 1, "max": 10}}}
                ),
            )
        with pytest.raises(ValueError):
            Distribution(
                int_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5, "std": 1, "min": 1}}}
                ),
            )
        with pytest.raises(ValueError):
            Distribution(
                int_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5, "std": 1, "min": 0, "max": 10}}}
                ),
            )
        with pytest.raises(ValueError):
            Distribution(
                int_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5, "std": 1, "min": 1, "max": 11}}}
                ),
            )

        # Float truncnorm bound types, strict min < max, and schema containment
        for bad_bound in (True, "1.0", None, _FloatSub(1.0)):
            with pytest.raises(TypeError):
                Distribution(
                    float_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": bad_bound, "max": 10.0}}}
                    ),
                )
            with pytest.raises(TypeError):
                Distribution(
                    float_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 1.0, "max": bad_bound}}}
                    ),
                )
        for bad_f in (math.nan, math.inf, -math.inf, 10**400):
            with pytest.raises(ValueError):
                Distribution(
                    float_schema,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": bad_f, "max": 10.0}}}
                    ),
                )
        # min == max rejected on float
        with pytest.raises(ValueError):
            Distribution(
                float_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 5.0, "max": 5.0}}}
                ),
            )
        # min > max rejected on float
        with pytest.raises(ValueError):
            Distribution(
                float_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 6.0, "max": 5.0}}}
                ),
            )
        # Omitted bounds on bounded float schema
        with pytest.raises(ValueError):
            Distribution(
                float_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "max": 10.0}}}
                ),
            )
        with pytest.raises(ValueError):
            Distribution(
                float_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 1.0}}}
                ),
            )
        # Out-of-schema bounds on float
        with pytest.raises(ValueError):
            Distribution(
                float_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 0.5, "max": 10.0}}}
                ),
            )
        with pytest.raises(ValueError):
            Distribution(
                float_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 1.0, "max": 10.5}}}
                ),
            )

        # Large integer bounds (> 2**53) exact containment and empty float64 interval
        large_float_schema = Schema(
            {"x": {"type": "float", "min": 2**53 + 1, "max": 2**53 + 4}}
        )
        with pytest.raises(ValueError):
            Distribution(
                large_float_schema,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": float(2**53 + 2),
                                "std": 10.0,
                                "min": 2**53,
                                "max": 2**53 + 4,
                            }
                        }
                    }
                ),
            )
        unbounded_float = Schema({"x": {"type": "float"}})
        with pytest.raises(ValueError):
            Distribution(
                unbounded_float,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": float(2**54 + 2),
                                "std": 10.0,
                                "min": 2**54 + 1,
                                "max": 2**54 + 3,
                            }
                        }
                    }
                ),
            )

        # Extreme mean/std float64 overflow rejected on unbounded sides
        for schema_obj in (unbounded_float, unbounded_int):
            with pytest.raises(ValueError):
                Distribution(
                    schema_obj,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 1e308, "std": 1e308}}}
                    ),
                )
        # Bounded interval with finite quantile range still compiles
        bounded_extreme = Distribution(
            unbounded_float,
            DistributionSpec(
                {
                    "x": {
                        "truncnorm": {
                            "mean": 1e308,
                            "std": 1e308,
                            "min": 0.0,
                            "max": 1e308,
                        }
                    }
                }
            ),
        )
        assert isinstance(bounded_extreme._resolve_leaves(None)[0], FloatTruncNormSpec)

    def test_constant_validation_errors(self) -> None:
        int_schema = Schema({"x": {"type": "int", "min": 1, "max": 5}})
        float_schema = Schema({"x": {"type": "float", "min": 0.0, "max": 1.0}})
        bool_schema = Schema({"x": {"type": "bool"}})
        enum_schema = Schema({"x": {"type": "enum", "values": ["a", "b"]}})

        with pytest.raises(TypeError):
            Distribution(int_schema, DistributionSpec({"x": True}))
        with pytest.raises(ValueError):
            Distribution(int_schema, DistributionSpec({"x": 6}))
        with pytest.raises(TypeError):
            Distribution(float_schema, DistributionSpec({"x": 1}))
        with pytest.raises(ValueError):
            Distribution(float_schema, DistributionSpec({"x": 1.5}))
        with pytest.raises(ValueError):
            Distribution(float_schema, DistributionSpec({"x": math.nan}))
        with pytest.raises(TypeError):
            Distribution(bool_schema, DistributionSpec({"x": 1}))
        with pytest.raises(ValueError):
            Distribution(enum_schema, DistributionSpec({"x": "c"}))
