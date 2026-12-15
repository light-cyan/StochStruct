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
    ExpSpec,
    FloatUniformSpec,
    GeometricSpec,
    GroupDistNode,
    IntUniformSpec,
    LogNormSpec,
    MixtureSpec,
    TriangularSpec,
    TruncNormSpec,
    WeightsSpec,
)
from stochstruct.schema import Schema
from stochstruct.struct import Struct
from _helpers import (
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
        assert leaves_b1_tier[0] == TruncNormSpec(
            mean=6.0,
            std=2.0,
            cdf_a=normal_cdf((0.5 - 6.0) / 2.0),
            cdf_b=normal_cdf((12.5 - 6.0) / 2.0),
            min_bound=1,
            max_bound=12,
            is_int=True,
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
        assert leaves_b1_tier[5] == TruncNormSpec(
            mean=5.0,
            std=1.5,
            cdf_a=normal_cdf((0.5 - 5.0) / 1.5),
            cdf_b=normal_cdf((10.0 - 5.0) / 1.5),
            min_bound=0.5,
            max_bound=10.0,
            is_int=False,
        )
        assert leaves_b1_tier[6] == TruncNormSpec(
            mean=0.0,
            std=4.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
            is_int=False,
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
        assert leaves_b2[5] == TruncNormSpec(
            mean=30.0,
            std=5.0,
            cdf_a=normal_cdf((10.0 - 30.0) / 5.0),
            cdf_b=normal_cdf((50.0 - 30.0) / 5.0),
            min_bound=10.0,
            max_bound=50.0,
            is_int=False,
        )

        # Default branch
        leaves_default = dist._resolve_leaves(
            _make_design_params(
                base_params, tier="medium", temperature=20.0, indoor=True
            )
        )
        assert leaves_default[5] == TruncNormSpec(
            mean=15.0,
            std=3.0,
            cdf_a=normal_cdf((0.5 - 15.0) / 3.0),
            cdf_b=normal_cdf((50.0 - 15.0) / 3.0),
            min_bound=0.5,
            max_bound=50.0,
            is_int=False,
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
        ui = IntUniformSpec(min_bound=0, max_bound=1)
        uf = FloatUniformSpec(a=0.0, b=1.0, min_bound=0.0, max_bound=1.0)
        t = TruncNormSpec(
            mean=0.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
            is_int=True,
        )
        ln = LogNormSpec(
            mean=0.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=0.0,
            max_bound=None,
            is_int=False,
        )
        ex = ExpSpec(
            a=0.0,
            rate=1.0,
            trunc_factor=-1.0,
            min_bound=0.0,
            max_bound=None,
            is_int=False,
        )
        tr = TriangularSpec(
            a=0.0,
            b=2.0,
            mode=1.0,
            p_c=0.5,
            min_bound=0.0,
            max_bound=2.0,
            is_int=False,
        )
        geo = GeometricSpec(
            min_bound=0,
            p=0.5,
            log_q=math.log1p(-0.5),
            span=None,
            trunc_factor=-1.0,
        )
        g = GroupDistNode(children=(c,))
        b = BranchDistNode(branches=(), default=c)

        with pytest.raises(FrozenInstanceError):
            c.value = 2  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            w.probs = ()  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            ui.min_bound = 1  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            uf.a = 1.0  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            t.mean = 1.0  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            ln.mean = 1.0  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            ex.rate = 2.0  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            tr.mode = 1.5  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            geo.p = 0.2  # type: ignore[misc]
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
                "f": {"type": "float", "min": -1.0, "max": 2.0},
            }
        )
        spec = DistributionSpec(
            {
                "b": {"weights": {True: 0, False: 2.5}},
                "es": {"weights": {"a": 0.0, "b": 1, "c": 3.0}},
                "ei": {"weights": {1: 2, 2: 0, 3: 6}},
                "ef": {"weights": {0.25: 1.5, 0.5: 0.0, 1.0: 4.5}},
                "i": {"weights": {0: 0, 5: 1, 10: 3}},
                "f": {"weights": {-1.0: 0.0, 0.25: 1, 1.5: 3.0}},
            }
        )
        dist = Distribution(schema, spec)
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == WeightsSpec(candidates=(False,), probs=(1.0,))
        assert leaves[1] == WeightsSpec(candidates=("b", "c"), probs=(0.25, 0.75))
        assert leaves[2] == WeightsSpec(candidates=(1, 3), probs=(0.25, 0.75))
        assert leaves[3] == WeightsSpec(candidates=(0.25, 1.0), probs=(0.25, 0.75))
        assert leaves[4] == WeightsSpec(candidates=(5, 10), probs=(0.25, 0.75))
        assert leaves[5] == WeightsSpec(candidates=(0.25, 1.5), probs=(0.25, 0.75))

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
        assert leaves[0] == TruncNormSpec(
            mean=5.0,
            std=1.0,
            cdf_a=normal_cdf(-0.5),
            cdf_b=normal_cdf(0.5),
            min_bound=5,
            max_bound=5,
            is_int=True,
        )
        assert leaves[1] == TruncNormSpec(
            mean=0.0,
            std=2.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
            is_int=True,
        )
        assert leaves[2] == TruncNormSpec(
            mean=2.0,
            std=1.0,
            cdf_a=normal_cdf((0.5 - 2.0) / 1.0),
            cdf_b=1.0,
            min_bound=1,
            max_bound=None,
            is_int=True,
        )
        assert leaves[3] == TruncNormSpec(
            mean=8.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=normal_cdf((9.5 - 8.0) / 1.0),
            min_bound=None,
            max_bound=9,
            is_int=True,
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
        assert leaves[0] == TruncNormSpec(
            mean=5.0,
            std=2.0,
            cdf_a=normal_cdf((1.0 - 5.0) / 2.0),
            cdf_b=normal_cdf((9.0 - 5.0) / 2.0),
            min_bound=1.0,
            max_bound=9.0,
            is_int=False,
        )
        assert type(leaves[0].min_bound) is float
        assert type(leaves[0].max_bound) is float
        assert leaves[1] == TruncNormSpec(
            mean=0.0,
            std=1.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
            is_int=False,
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

    def test_invalid_param_schemas_keys(self) -> None:
        schema = Schema({"a": {"type": "bool"}})
        spec = DistributionSpec({"a": True})

        with pytest.raises(TypeError):
            Distribution(schema, spec, param_schemas={1: schema})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            Distribution(schema, spec, param_schemas={"type": schema})
        with pytest.raises(ValueError):
            Distribution(schema, spec, param_schemas={"bad-name": schema})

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

        float_schema = Schema({"x": {"type": "float", "min": 0.0, "max": 2.0}})
        for bad_f_key in (1, True, "1.0", _FloatSub(1.0)):
            with pytest.raises(TypeError):
                Distribution(
                    float_schema,
                    DistributionSpec({"x": {"weights": {bad_f_key: 1}}}),
                )
        for bad_f_val in (-0.1, 2.1, math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError):
                Distribution(
                    float_schema,
                    DistributionSpec({"x": {"weights": {bad_f_val: 1}}}),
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
        spec_leaf = bounded_extreme._resolve_leaves(None)[0]
        assert isinstance(spec_leaf, TruncNormSpec) and not spec_leaf.is_int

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


class TestNewPrimitivesCompilation:
    def test_uniform_int_and_float_valid_and_errors(self) -> None:
        schema = Schema(
            {
                "i": {"type": "int", "min": -10, "max": 10},
                "f": {"type": "float", "min": 0.0, "max": 5.0},
            }
        )
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "i": {"uniform": {"min": 3, "max": 3}},
                    "f": {"uniform": {"min": 1, "max": 4.5}},
                }
            ),
        )
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == IntUniformSpec(min_bound=3, max_bound=3)
        assert leaves[1] == FloatUniformSpec(a=1.0, b=4.5, min_bound=1.0, max_bound=4.5)

        # Incompatible leaf types
        for bad_schema in (
            Schema({"x": {"type": "bool"}}),
            Schema({"x": {"type": "enum", "values": [1, 2]}}),
        ):
            with pytest.raises(ValueError, match="not supported"):
                Distribution(
                    bad_schema,
                    DistributionSpec({"x": {"uniform": {"min": 1, "max": 2}}}),
                )

        # Missing keys / ordering / schema bounds / unrepresentable float interval
        int_s = Schema({"x": {"type": "int", "min": 0, "max": 10}})
        float_s = Schema({"x": {"type": "float", "min": 0.0, "max": 10.0}})
        with pytest.raises(ValueError, match="missing keys"):
            Distribution(int_s, DistributionSpec({"x": {"uniform": {"min": 0}}}))
        with pytest.raises(ValueError, match="unexpected keys"):
            Distribution(
                int_s,
                DistributionSpec({"x": {"uniform": {"min": 0, "max": 5, "extra": 1}}}),
            )
        with pytest.raises(ValueError, match="min .* > max"):
            Distribution(int_s, DistributionSpec({"x": {"uniform": {"min": 5, "max": 4}}}))
        with pytest.raises(ValueError, match="requires min .* < max"):
            Distribution(
                float_s, DistributionSpec({"x": {"uniform": {"min": 2.0, "max": 2.0}}})
            )
        with pytest.raises(ValueError, match="violates schema"):
            Distribution(int_s, DistributionSpec({"x": {"uniform": {"min": -1, "max": 5}}}))
        with pytest.raises(ValueError, match="contains no representable float64"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"uniform": {"min": 2**54 + 1, "max": 2**54 + 3}}}),
            )

    def test_lognorm_int_and_float_valid_and_errors(self) -> None:
        schema = Schema(
            {
                "i_open": {"type": "int", "min": 0},
                "i_bounded": {"type": "int", "min": 0, "max": 10},
                "f_open": {"type": "float", "min": 0.0},
                "f_bounded": {"type": "float", "min": 0.5, "max": 20.0},
            }
        )
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "i_open": {"lognorm": {"mean": 1.0, "std": 0.5}},
                    "i_bounded": {"lognorm": {"mean": 1.0, "std": 0.5, "min": 0, "max": 8}},
                    "f_open": {"lognorm": {"mean": 0.0, "std": 1.0}},
                    "f_bounded": {
                        "lognorm": {"mean": 1.0, "std": 0.5, "min": 1.0, "max": 10.0}
                    },
                }
            ),
        )
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == LogNormSpec(
            mean=1.0, std=0.5, cdf_a=0.0, cdf_b=1.0, min_bound=0, max_bound=None, is_int=True
        )
        assert leaves[1] == LogNormSpec(
            mean=1.0,
            std=0.5,
            cdf_a=0.0,
            cdf_b=normal_cdf((math.log(8.5) - 1.0) / 0.5),
            min_bound=0,
            max_bound=8,
            is_int=True,
        )
        assert leaves[2] == LogNormSpec(
            mean=0.0, std=1.0, cdf_a=0.0, cdf_b=1.0, min_bound=0.0, max_bound=None, is_int=False
        )
        assert leaves[3] == LogNormSpec(
            mean=1.0,
            std=0.5,
            cdf_a=normal_cdf((math.log(1.0) - 1.0) / 0.5),
            cdf_b=normal_cdf((math.log(10.0) - 1.0) / 0.5),
            min_bound=1.0,
            max_bound=10.0,
            is_int=False,
        )

        # Incompatible leaf types, negative bounds, omitted min with max=0.0 on float,
        # schema min > 0 when min omitted, unbounded upper overflow
        with pytest.raises(ValueError, match="not supported"):
            Distribution(
                Schema({"x": {"type": "bool"}}),
                DistributionSpec({"x": {"lognorm": {"mean": 0.0, "std": 1.0}}}),
            )
        with pytest.raises(ValueError, match="must be > 0"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"lognorm": {"mean": 0.0, "std": 0.0}}}),
            )
        with pytest.raises(ValueError, match="must be >= 0"):
            Distribution(
                Schema({"x": {"type": "int"}}),
                DistributionSpec({"x": {"lognorm": {"mean": 0.0, "std": 1.0, "min": -1}}}),
            )
        with pytest.raises(ValueError, match="requires effective min"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"lognorm": {"mean": 0.0, "std": 1.0, "max": 0.0}}}),
            )
        with pytest.raises(ValueError, match="violates schema min"):
            Distribution(
                Schema({"x": {"type": "int", "min": 1}}),
                DistributionSpec({"x": {"lognorm": {"mean": 0.0, "std": 1.0}}}),
            )
        with pytest.raises(ValueError, match="overflow float64 on unbounded upper side"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"lognorm": {"mean": 700.0, "std": 100.0}}}),
            )

    def test_exp_int_and_float_valid_and_errors(self) -> None:
        schema = Schema(
            {
                "i_open": {"type": "int", "min": 0},
                "i_bounded": {"type": "int", "min": 0, "max": 10},
                "f_open": {"type": "float", "min": 0.0},
                "f_bounded": {"type": "float", "min": 0.0, "max": 10.0},
            }
        )
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "i_open": {"exp": {"rate": 0.5}},
                    "i_bounded": {"exp": {"rate": 0.5, "min": 2, "max": 6}},
                    "f_open": {"exp": {"rate": 2.0}},
                    "f_bounded": {"exp": {"rate": 1.0, "min": 1.0, "max": 5.0}},
                }
            ),
        )
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == ExpSpec(
            a=0.0, rate=0.5, trunc_factor=-1.0, min_bound=0, max_bound=None, is_int=True
        )
        assert leaves[1] == ExpSpec(
            a=1.5,
            rate=0.5,
            trunc_factor=math.expm1(-0.5 * (6.5 - 1.5)),
            min_bound=2,
            max_bound=6,
            is_int=True,
        )
        assert leaves[2] == ExpSpec(
            a=0.0, rate=2.0, trunc_factor=-1.0, min_bound=0.0, max_bound=None, is_int=False
        )
        assert leaves[3] == ExpSpec(
            a=1.0,
            rate=1.0,
            trunc_factor=math.expm1(-1.0 * 4.0),
            min_bound=1.0,
            max_bound=5.0,
            is_int=False,
        )

        # Errors: rate <= 0, negative min, zero mass in float64, unbounded overflow
        with pytest.raises(ValueError, match="must be > 0"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"exp": {"rate": -1.0}}}),
            )
        with pytest.raises(ValueError, match="must be >= 0"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"exp": {"rate": 1.0, "min": -0.5}}}),
            )
        with pytest.raises(ValueError, match="zero probability mass"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"exp": {"rate": 1e-320, "min": 0.0, "max": 1e-10}}}),
            )
        with pytest.raises(ValueError, match="overflow float64 on unbounded upper side"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"exp": {"rate": 1e-308}}}),
            )

    def test_triangular_int_and_float_valid_and_errors(self) -> None:
        schema = Schema(
            {
                "i": {"type": "int", "min": 0, "max": 10},
                "f": {"type": "float", "min": -1e308, "max": 1e308},
            }
        )
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "i": {"triangular": {"min": 2, "max": 6, "mode": 3.5}},
                    "f": {"triangular": {"min": -1e308, "max": 1e308, "mode": 0.0}},
                }
            ),
        )
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == TriangularSpec(
            a=1.5,
            b=6.5,
            mode=3.5,
            p_c=(3.5 - 1.5) / (6.5 - 1.5),
            min_bound=2,
            max_bound=6,
            is_int=True,
        )
        assert leaves[1] == TriangularSpec(
            a=-1e308,
            b=1e308,
            mode=0.0,
            p_c=0.5,
            min_bound=-1e308,
            max_bound=1e308,
            is_int=False,
        )

        # Errors: mode out of [min, max], missing keys, huge int where a == b in float64
        with pytest.raises(ValueError, match="must satisfy min"):
            Distribution(
                Schema({"x": {"type": "int"}}),
                DistributionSpec({"x": {"triangular": {"min": 1, "max": 5, "mode": 6}}}),
            )
        with pytest.raises(ValueError, match="missing keys"):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"triangular": {"min": 0.0, "max": 1.0}}}),
            )
        with pytest.raises(ValueError, match="must be finite with a < b"):
            Distribution(
                Schema({"x": {"type": "int"}}),
                DistributionSpec(
                    {"x": {"triangular": {"min": 10**18, "max": 10**18, "mode": 10**18}}}
                ),
            )

    def test_geometric_valid_folding_and_errors(self) -> None:
        schema = Schema(
            {
                "unbounded": {"type": "int", "min": 0},
                "bounded": {"type": "int", "min": 0, "max": 20},
                "p_one": {"type": "int", "min": 0},
                "eq_bounds": {"type": "int", "min": 0, "max": 10},
                "huge_span": {"type": "int"},
            }
        )
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "unbounded": {"geometric": {"p": 0.25}},
                    "bounded": {"geometric": {"p": 0.3, "min": 2, "max": 10}},
                    "p_one": {"geometric": {"p": 1.0, "min": 4}},
                    "eq_bounds": {"geometric": {"p": 0.5, "min": 7, "max": 7}},
                    "huge_span": {"geometric": {"p": 0.5, "min": 0, "max": 10**400}},
                }
            ),
        )
        leaves = dist._resolve_leaves(None)
        assert leaves[0] == GeometricSpec(
            min_bound=0, p=0.25, log_q=math.log1p(-0.25), span=None, trunc_factor=-1.0
        )
        assert leaves[1] == GeometricSpec(
            min_bound=2,
            p=0.3,
            log_q=math.log1p(-0.3),
            span=8,
            trunc_factor=math.expm1(9 * math.log1p(-0.3)),
        )
        assert leaves[2] == ConstantSpec(value=4)
        assert leaves[3] == ConstantSpec(value=7)
        assert leaves[4] == GeometricSpec(
            min_bound=0,
            p=0.5,
            log_q=math.log1p(-0.5),
            span=10**400,
            trunc_factor=-1.0,
        )

        # Errors: float/bool/enum leaf, p <= 0, p > 1, negative bounds, tiny p overflow
        for bad_schema in (
            Schema({"x": {"type": "float"}}),
            Schema({"x": {"type": "bool"}}),
            Schema({"x": {"type": "enum", "values": [0, 1]}}),
        ):
            with pytest.raises(ValueError, match="not supported"):
                Distribution(
                    bad_schema, DistributionSpec({"x": {"geometric": {"p": 0.5}}})
                )
        for bad_p in (0.0, -0.1, 1.1):
            with pytest.raises(ValueError, match="must satisfy 0 < p <= 1"):
                Distribution(
                    Schema({"x": {"type": "int"}}),
                    DistributionSpec({"x": {"geometric": {"p": bad_p}}}),
                )
        with pytest.raises(ValueError, match="must be >= 0"):
            Distribution(
                Schema({"x": {"type": "int"}}),
                DistributionSpec({"x": {"geometric": {"p": 0.5, "min": -1}}}),
            )
        with pytest.raises(ValueError, match="overflow float64 quantile offset"):
            Distribution(
                Schema({"x": {"type": "int"}}),
                DistributionSpec({"x": {"geometric": {"p": 1e-308}}}),
            )

    def test_mixture_valid_all_leaf_types_zero_weight_and_branches(self) -> None:
        schema = Schema(
            {
                "b": {"type": "bool"},
                "e": {"type": "enum", "values": ["a", "b", "c"]},
                "i": {"type": "int", "min": 0, "max": 20},
                "f": {"type": "float", "min": 0.0, "max": 100.0},
                "mixture": {"type": "int", "min": 0, "max": 5},
            }
        )
        param_schema = Schema({"high": {"type": "bool"}})
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "b": {
                        "mixture": [
                            {"weight": 0, "dist": False},
                            {"weight": 3, "dist": True},
                            {"weight": 1.0, "dist": {"weights": {True: 1, False: 1}}},
                        ]
                    },
                    "e": {
                        "mixture": [
                            {"weight": 2, "dist": "a"},
                            {"weight": 3, "dist": {"weights": {"b": 1, "c": 2}}},
                        ]
                    },
                    "i": {
                        "mixture": [
                            {"weight": 1, "dist": {"uniform": {"min": 0, "max": 5}}},
                            {"weight": 0.0, "dist": {"geometric": {"p": 0.5, "max": 10}}},
                            {"weight": 3, "dist": {"triangular": {"min": 10, "max": 20, "mode": 15}}},
                        ]
                    },
                    "f": [
                        {
                            "when": {"ctx.high": True},
                            "then": {
                                "mixture": [
                                    {"weight": 1, "dist": 50.0},
                                    {"weight": 1, "dist": {"weights": {10.0: 1, 20.0: 3}}},
                                    {"weight": 2, "dist": {"exp": {"rate": 0.2, "max": 100.0}}},
                                ]
                            },
                        },
                        {
                            "default": {
                                "mixture": [
                                    {"weight": 1, "dist": {"uniform": {"min": 0.0, "max": 10.0}}},
                                    {"weight": 3, "dist": {"lognorm": {"mean": 1.0, "std": 0.5, "max": 100.0}}},
                                ]
                            }
                        },
                    ],
                    "mixture": 2,
                }
            ),
            param_schemas={"ctx": param_schema},
        )

        high_leaves = dist._resolve_leaves({"ctx": Struct(param_schema, {"high": True})})
        assert isinstance(high_leaves[0], MixtureSpec)
        assert high_leaves[0].probs == pytest.approx((0.75, 0.25))
        assert high_leaves[0].components == (
            ConstantSpec(value=True),
            WeightsSpec(candidates=(True, False), probs=(0.5, 0.5)),
        )
        assert isinstance(high_leaves[1], MixtureSpec)
        assert high_leaves[1].probs == pytest.approx((0.4, 0.6))
        assert isinstance(high_leaves[2], MixtureSpec)
        assert high_leaves[2].probs == pytest.approx((0.25, 0.75))
        assert isinstance(high_leaves[2].components[0], IntUniformSpec)
        assert isinstance(high_leaves[2].components[1], TriangularSpec)
        assert isinstance(high_leaves[3], MixtureSpec)
        assert high_leaves[3].probs == pytest.approx((0.25, 0.25, 0.5))
        assert isinstance(high_leaves[3].components[0], ConstantSpec)
        assert high_leaves[3].components[1] == WeightsSpec(
            candidates=(10.0, 20.0), probs=(0.25, 0.75)
        )
        assert isinstance(high_leaves[3].components[2], ExpSpec)
        assert high_leaves[4] == ConstantSpec(value=2)

        low_leaves = dist._resolve_leaves({"ctx": Struct(param_schema, {"high": False})})
        assert isinstance(low_leaves[3], MixtureSpec)
        assert low_leaves[3].probs == pytest.approx((0.25, 0.75))
        assert isinstance(low_leaves[3].components[0], FloatUniformSpec)
        assert isinstance(low_leaves[3].components[1], LogNormSpec)

    def test_mixture_validation_errors(self) -> None:
        int_s = Schema({"x": {"type": "int", "min": 0, "max": 10}})
        float_s = Schema({"x": {"type": "float", "min": 0.0, "max": 10.0}})
        param_s = {"p": Schema({"flag": {"type": "bool"}})}

        # Non-list or list subclass
        for bad in ({}, None, 1, "mix", _ListSub([{"weight": 1, "dist": 1}])):
            with pytest.raises(TypeError):
                Distribution(int_s, DistributionSpec({"x": {"mixture": bad}}))
        # Empty list
        with pytest.raises(ValueError, match="non-empty"):
            Distribution(int_s, DistributionSpec({"x": {"mixture": []}}))

        # Entry non-dict, dict subclass, non-str key, missing/extra keys
        for bad_entry in (1, None, _DictSub({"weight": 1, "dist": 1}), {1: 1, "dist": 1}):
            with pytest.raises(TypeError):
                Distribution(int_s, DistributionSpec({"x": {"mixture": [bad_entry]}}))
        with pytest.raises(ValueError, match="missing keys"):
            Distribution(int_s, DistributionSpec({"x": {"mixture": [{"weight": 1}]}}))
        with pytest.raises(ValueError, match="unexpected keys"):
            Distribution(
                int_s,
                DistributionSpec({"x": {"mixture": [{"weight": 1, "dist": 1, "extra": 0}]}}),
            )

        # Invalid weight types and values
        for bad_w in (True, False, "1", None, _IntSub(1), _FloatSub(1.0)):
            with pytest.raises(TypeError):
                Distribution(
                    int_s, DistributionSpec({"x": {"mixture": [{"weight": bad_w, "dist": 1}]}})
                )
        for bad_w in (-1, -0.1, math.nan, math.inf, -math.inf, 10**400):
            with pytest.raises(ValueError):
                Distribution(
                    int_s, DistributionSpec({"x": {"mixture": [{"weight": bad_w, "dist": 1}]}})
                )
        with pytest.raises(ValueError, match="Total weight"):
            Distribution(
                int_s,
                DistributionSpec(
                    {"x": {"mixture": [{"weight": 0, "dist": 1}, {"weight": 0.0, "dist": 2}]}}
                ),
            )
        with pytest.raises(ValueError, match="overflows float"):
            Distribution(
                int_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [
                                {"weight": 1e308, "dist": 1},
                                {"weight": 1e308, "dist": 2},
                            ]
                        }
                    }
                ),
            )

        # Zero-weight component still statically validated
        with pytest.raises(ValueError):
            Distribution(
                int_s,
                DistributionSpec(
                    {"x": {"mixture": [{"weight": 1, "dist": 5}, {"weight": 0, "dist": 99}]}}
                ),
            )

        # Incompatible base primitive inside dist
        with pytest.raises(ValueError, match="not supported"):
            Distribution(
                float_s,
                DistributionSpec({"x": {"mixture": [{"weight": 1, "dist": {"geometric": {"p": 0.5}}}]}}),
            )

        # Nested mixture and inner conditional branch list rejected
        with pytest.raises(ValueError, match="Unknown leaf primitive"):
            Distribution(
                int_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [
                                {
                                    "weight": 1,
                                    "dist": {"mixture": [{"weight": 1, "dist": 1}]},
                                }
                            ]
                        }
                    }
                ),
            )
        with pytest.raises(TypeError):
            Distribution(
                int_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [
                                {
                                    "weight": 1,
                                    "dist": [
                                        {"when": {"p.flag": True}, "then": 1},
                                        {"default": 2},
                                    ],
                                }
                            ]
                        }
                    }
                ),
                param_schemas=param_s,
            )

        # Multi-key leaf dict containing mixture rejected
        with pytest.raises(ValueError, match="exactly one key"):
            Distribution(
                int_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [{"weight": 1, "dist": 1}],
                            "uniform": {"min": 0, "max": 5},
                        }
                    }
                ),
            )
