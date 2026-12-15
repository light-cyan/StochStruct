"""Acceptance tests for DistributionSpec, Distribution primitives, branches, and predicates.

Traceability:
- design/distribution.md: Node forms (direct distribution vs ordered conditional
  branches ending with default at arbitrary Schema nodes).
- design/distribution.md: Leaf sampling primitives and type compatibility matrix
  (scalar constant, weights, truncnorm).
- design/distribution.md: truncnorm bounds, Schema bound containment (including
  rejecting omitted side when Schema leaf is bounded), double-precision numerical
  validity Phi((b - mu)/sigma) - Phi((a - mu)/sigma) > 0, float vs int semantics.
- design/distribution.md: External parameter conditional branches (when/then/default),
  predicate syntax (all, any, not, <param_name>.<leaf_path>), and leaf conditions
  (literal equality and {min?, max?} closed range on int/float).
- design/distribution.md: Complete reference YAML example.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct


STANDARD_ERRORS = (TypeError, ValueError, KeyError, RuntimeError)


class TestDistributionSpecAndIsomorphism:
    """Traceability: design/Overview.md & design/distribution.md - Isomorphism and node forms."""

    def test_distribution_spec_constructors_and_defensive_copy(
        self, tmp_path: Path
    ) -> None:
        """design/Overview.md: DistributionSpec(data: dict) and from_yaml isolate raw tree."""
        raw: dict[str, Any] = {"group": {"flag": True}}
        spec = DistributionSpec(raw)
        raw["group"]["flag"] = False
        raw["extra"] = 1

        schema = Schema({"group": {"flag": {"type": "bool"}}})
        dist = Distribution(schema, spec)
        assert Sampler(dist).sample_n(1)[0]["group"]["flag"] is True

        for non_dict in (None, [], "flag: true", 123, True):
            with pytest.raises(STANDARD_ERRORS):
                DistributionSpec(non_dict)  # type: ignore[arg-type]

        yaml_list = tmp_path / "list.yaml"
        yaml_list.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(STANDARD_ERRORS):
            DistributionSpec.from_yaml(yaml_list)

    def test_tree_isomorphism_enforced_across_direct_and_all_conditional_branches(
        self,
    ) -> None:
        """design/distribution.md: Distribution is isomorphic to target Schema across all branches."""
        schema = Schema(
            {
                "grp": {
                    "a": {"type": "int", "min": 0, "max": 5},
                    "b": {"type": "bool"},
                }
            }
        )
        p_schemas = {"p": Schema({"flag": {"type": "bool"}})}

        # Missing key in direct group.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(schema, DistributionSpec({"grp": {"a": 1}}))

        # Extra key in direct group.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                schema, DistributionSpec({"grp": {"a": 1, "b": True, "c": 2}})
            )

        # Group node replaced by leaf primitive.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                schema, DistributionSpec({"grp": {"weights": {1: 1}}})
            )

        # Invalid distribution inside an untaken conditional branch is still caught statically.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                schema,
                DistributionSpec(
                    {
                        "grp": [
                            {
                                "when": {"p.flag": True},
                                "then": {"a": 1, "b": True},
                            },
                            {
                                "default": {"a": 999, "b": False},  # 999 > max 5
                            },
                        ]
                    }
                ),
                param_schemas=p_schemas,
            )


class TestTypeCompatibilityMatrixAndPrimitives:
    """Traceability: design/distribution.md - Type compatibility matrix and leaf primitives."""

    def test_supported_type_primitive_combinations(self) -> None:
        """design/distribution.md: All supported cells in the type compatibility table work."""
        schema = Schema(
            {
                "b_const": {"type": "bool"},
                "b_weights": {"type": "bool"},
                "e_str_const": {"type": "enum", "values": ["x", "y"]},
                "e_str_weights": {"type": "enum", "values": ["x", "y"]},
                "e_int_weights": {"type": "enum", "values": [10, 20]},
                "e_flt_weights": {"type": "enum", "values": [0.5, 1.5]},
                "i_const": {"type": "int", "min": 0, "max": 10},
                "i_weights": {"type": "int", "min": 0, "max": 10},
                "i_trunc": {"type": "int", "min": 0, "max": 10},
                "f_const": {"type": "float", "min": -5.0, "max": 5.0},
                "f_weights": {"type": "float", "min": -5.0, "max": 5.0},
                "f_trunc": {"type": "float", "min": -5.0, "max": 5.0},
            }
        )
        spec = DistributionSpec(
            {
                "b_const": False,
                "b_weights": {"weights": {True: 3, False: 1}},
                "e_str_const": "x",
                "e_str_weights": {"weights": {"x": 1, "y": 1}},
                "e_int_weights": {"weights": {10: 2, 20: 0}},
                "e_flt_weights": {"weights": {0.5: 1.5, 1.5: 2.5}},
                "i_const": 7,
                "i_weights": {"weights": {0: 1, 10: 1}},
                "i_trunc": {
                    "truncnorm": {"mean": 5.0, "std": 1.5, "min": 0, "max": 10}
                },
                "f_const": -2.5,
                "f_weights": {"weights": {-1.5: 1, 2.5: 3}},
                "f_trunc": {
                    "truncnorm": {
                        "mean": 0.0,
                        "std": 1.0,
                        "min": -5.0,
                        "max": 5.0,
                    }
                },
            }
        )
        dist = Distribution(schema, spec)
        samples = Sampler(dist, seed=3).sample_n(6)
        assert len(samples) == 6
        for s in samples:
            assert s["b_const"] is False
            assert type(s["b_weights"]) is bool
            assert s["e_str_const"] == "x"
            assert s["e_str_weights"] in ("x", "y")
            assert s["e_int_weights"] == 10
            assert s["e_flt_weights"] in (0.5, 1.5)
            assert s["i_const"] == 7
            assert s["i_weights"] in (0, 10)
            assert type(s["i_trunc"]) is int and 0 <= s["i_trunc"] <= 10
            assert s["f_const"] == -2.5
            assert type(s["f_weights"]) is float and s["f_weights"] in (-1.5, 2.5)
            assert type(s["f_trunc"]) is float and -5.0 <= s["f_trunc"] <= 5.0

    @pytest.mark.parametrize(
        ("leaf_defn", "bad_primitive"),
        [
            # bool + truncnorm -> unsupported
            ({"type": "bool"}, {"truncnorm": {"mean": 0.5, "std": 0.2}}),
            # enum (str/int/float) + truncnorm -> unsupported
            (
                {"type": "enum", "values": ["a", "b"]},
                {"truncnorm": {"mean": 0.0, "std": 1.0}},
            ),
            (
                {"type": "enum", "values": [1, 2, 3]},
                {"truncnorm": {"mean": 2.0, "std": 0.5, "min": 1, "max": 3}},
            ),
            (
                {"type": "enum", "values": [0.5, 1.5]},
                {"truncnorm": {"mean": 1.0, "std": 0.2, "min": 0.5, "max": 1.5}},
            ),
        ],
    )
    def test_unsupported_type_primitive_combinations_rejected(
        self, leaf_defn: dict[str, Any], bad_primitive: dict[str, Any]
    ) -> None:
        """design/distribution.md: Unsupported cells in the type compatibility table fail."""
        schema = Schema({"x": leaf_defn})
        with pytest.raises(STANDARD_ERRORS):
            Distribution(schema, DistributionSpec({"x": bad_primitive}))

    def test_scalar_constant_domain_and_type_validation(self) -> None:
        """design/distribution.md: Scalar constant must belong to leaf Schema domain."""
        int_schema = Schema({"x": {"type": "int", "min": 1, "max": 5}})
        float_schema = Schema({"x": {"type": "float", "min": 0.0, "max": 1.0}})
        enum_schema = Schema({"x": {"type": "enum", "values": [1.0, 2.0]}})

        for bad_int in (0, 6, True, 2.0, "2", None):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(int_schema, DistributionSpec({"x": bad_int}))

        for bad_float in (-0.1, 1.1, 0, 1, True, math.nan, math.inf):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(float_schema, DistributionSpec({"x": bad_float}))

        for bad_enum in (1, 3.0, True, "1.0"):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(enum_schema, DistributionSpec({"x": bad_enum}))

    def test_weights_validation_rules(self) -> None:
        """design/distribution.md: weights requires non-empty mapping, domain keys, w >= 0, W > 0."""
        int_schema = Schema({"x": {"type": "int", "min": 1, "max": 4}})

        # Empty mapping or non-dict rejected.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(int_schema, DistributionSpec({"x": {"weights": {}}}))
        with pytest.raises(STANDARD_ERRORS):
            Distribution(int_schema, DistributionSpec({"x": {"weights": [1, 2]}}))

        # Out-of-domain or wrong-type candidate keys rejected.
        for bad_cand in (0, 5, True, 1.0, "1"):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    int_schema,
                    DistributionSpec({"x": {"weights": {bad_cand: 1}}}),
                )

        # Negative, non-finite, bool, or non-numeric weights rejected.
        for bad_w in (-1, -1e-9, True, False, "1", None, math.nan, math.inf, -math.inf):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    int_schema,
                    DistributionSpec({"x": {"weights": {1: bad_w, 2: 1}}}),
                )

        # Total weight W == 0 rejected.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                int_schema,
                DistributionSpec({"x": {"weights": {1: 0, 2: 0.0}}}),
            )


class TestTruncnormValidationAndBounds:
    """Traceability: design/distribution.md - truncnorm parameters, bounds, and float64 validity."""

    def test_truncnorm_parameter_and_bound_constraints(self) -> None:
        """design/distribution.md: mean finite, std > 0, int min <= max, float min < max."""
        unbounded_int = Schema({"x": {"type": "int"}})
        unbounded_float = Schema({"x": {"type": "float"}})

        # Equal min == max allowed on int (interval [min - 0.5, max + 0.5] has width 1.0),
        # but rejected on float (requires strict min < max).
        dist_eq_int = Distribution(
            unbounded_int,
            DistributionSpec(
                {"x": {"truncnorm": {"mean": 4.0, "std": 1.0, "min": 4, "max": 4}}}
            ),
        )
        assert [s["x"] for s in Sampler(dist_eq_int).sample_n(5)] == [4] * 5

        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                unbounded_float,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": 4.0,
                                "std": 1.0,
                                "min": 4.0,
                                "max": 4.0,
                            }
                        }
                    }
                ),
            )

        # min > max rejected on both int and float.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                unbounded_int,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 4.0, "std": 1.0, "min": 5, "max": 4}}}
                ),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                unbounded_float,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": 4.0,
                                "std": 1.0,
                                "min": 5.0,
                                "max": 4.0,
                            }
                        }
                    }
                ),
            )

        # Non-int bounds rejected on int leaf.
        for bad_int_bound in (1.0, True, "1"):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    unbounded_int,
                    DistributionSpec(
                        {
                            "x": {
                                "truncnorm": {
                                    "mean": 0.0,
                                    "std": 1.0,
                                    "min": bad_int_bound,
                                }
                            }
                        }
                    ),
                )

        # Invalid mean or std rejected.
        for bad_std in (0, 0.0, -2.5, True, math.nan, math.inf, -math.inf):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    unbounded_float,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": 0.0, "std": bad_std}}}
                    ),
                )
        for bad_mean in (True, False, math.nan, math.inf, -math.inf, "0.0"):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    unbounded_float,
                    DistributionSpec(
                        {"x": {"truncnorm": {"mean": bad_mean, "std": 1.0}}}
                    ),
                )

    def test_truncnorm_schema_bound_containment_including_omitted_sides(self) -> None:
        """design/distribution.md: [min, max] (omitted side +-inf) must lie within Schema bounds."""
        bounded_int = Schema({"x": {"type": "int", "min": 1, "max": 10}})
        min_only_float = Schema({"x": {"type": "float", "min": 0.0}})
        max_only_float = Schema({"x": {"type": "float", "max": 5.0}})

        # Omitting min when Schema has min -> rejected (-inf < schema.min).
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                bounded_int,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "max": 10}}}
                ),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                min_only_float,
                DistributionSpec({"x": {"truncnorm": {"mean": 2.0, "std": 1.0}}}),
            )

        # Omitting max when Schema has max -> rejected (+inf > schema.max).
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                bounded_int,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 1}}}
                ),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                max_only_float,
                DistributionSpec({"x": {"truncnorm": {"mean": 2.0, "std": 1.0}}}),
            )

        # One-sided Schema bound allows omitting the OTHER (unbounded) side.
        d_min = Distribution(
            min_only_float,
            DistributionSpec(
                {"x": {"truncnorm": {"mean": 2.0, "std": 1.0, "min": 0.0}}}
            ),
        )
        d_max = Distribution(
            max_only_float,
            DistributionSpec(
                {"x": {"truncnorm": {"mean": 2.0, "std": 1.0, "max": 5.0}}}
            ),
        )
        assert all(s["x"] >= 0.0 for s in Sampler(d_min).sample_n(10))
        assert all(s["x"] <= 5.0 for s in Sampler(d_max).sample_n(10))

        # Specified bound outside Schema bound -> rejected.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                bounded_int,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 0, "max": 10}}}
                ),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                bounded_int,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 1, "max": 11}}}
                ),
            )

    def test_float_truncnorm_containment_against_large_int_schema_bound(self) -> None:
        """design/distribution.md: Float truncnorm [min, max] cannot exceed Schema [min, max].

        When Schema has min = 2**53 + 1 and truncnorm specifies min = 2**53,
        truncnorm.min < schema.min and must be rejected.
        """
        schema = Schema(
            {"x": {"type": "float", "min": 2**53 + 1, "max": 2**53 + 4}}
        )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                schema,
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

    def test_truncnorm_double_precision_positive_mass_requirement(self) -> None:
        """design/distribution.md: Phi((b - mu)/sigma) - Phi((a - mu)/sigma) > 0 in float64."""
        float_schema = Schema({"x": {"type": "float"}})
        int_schema = Schema({"x": {"type": "int"}})

        # 40 standard deviations in the right tail collapses Phi(b) - Phi(a) to 1.0 - 1.0 == 0.0.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                float_schema,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": 0.0,
                                "std": 1.0,
                                "min": 40.0,
                                "max": 45.0,
                            }
                        }
                    }
                ),
            )
        # 40 standard deviations in the left tail collapses Phi(b) - Phi(a) to 0.0 - 0.0 == 0.0.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                int_schema,
                DistributionSpec(
                    {
                        "x": {
                            "truncnorm": {
                                "mean": 0.0,
                                "std": 1.0,
                                "min": -45,
                                "max": -40,
                            }
                        }
                    }
                ),
            )


class TestConditionalBranchesAndPredicates:
    """Traceability: design/distribution.md - when/then/default and Predicate grammar."""

    def _param_schemas(self) -> dict[str, Schema]:
        return {
            "ctx": Schema(
                {
                    "tier": {"type": "enum", "values": ["s", "m", "l"]},
                    "code": {"type": "enum", "values": [1, 2]},
                    "ratio": {"type": "enum", "values": [0.5, 1.5]},
                }
            ),
            "env": Schema(
                {
                    "indoor": {"type": "bool"},
                    "level": {"type": "int", "min": 0, "max": 10},
                    "temp": {"type": "float", "min": -20.0, "max": 50.0},
                }
            ),
        }

    def test_ordered_first_match_and_recursive_branch_nodes(self) -> None:
        """design/distribution.md: First true 'when' wins; falls back to 'default'."""
        target = Schema(
            {
                "grp": {
                    "val": {"type": "int", "min": 0, "max": 100},
                    "tag": {"type": "enum", "values": ["A", "B", "C", "D"]},
                }
            }
        )
        p_schemas = self._param_schemas()
        spec = DistributionSpec(
            {
                "grp": [
                    {
                        "when": {
                            "all": [
                                {"env.indoor": True},
                                {"env.level": {"min": 5, "max": 8}},
                            ]
                        },
                        "then": [
                            {
                                "when": {"ctx.code": 2},
                                "then": {"val": 10, "tag": "A"},
                            },
                            {"default": {"val": 20, "tag": "B"}},
                        ],
                    },
                    {
                        "when": {
                            "any": [
                                {"not": {"env.indoor": False}},
                                {"env.temp": {"max": 0.0}},
                            ]
                        },
                        "then": {"val": 30, "tag": "C"},
                    },
                    {"default": {"val": 40, "tag": "D"}},
                ]
            }
        )
        dist = Distribution(target, spec, param_schemas=p_schemas)
        sampler = Sampler(dist, seed=0)

        def eval_case(
            *,
            tier: str = "m",
            code: int = 1,
            ratio: float = 0.5,
            indoor: bool = False,
            level: int = 0,
            temp: float = 10.0,
        ) -> dict[str, Any]:
            sampler.set_params(
                {
                    "ctx": Struct(
                        p_schemas["ctx"],
                        {"tier": tier, "code": code, "ratio": ratio},
                    ),
                    "env": Struct(
                        p_schemas["env"],
                        {"indoor": indoor, "level": level, "temp": temp},
                    ),
                }
            )
            return sampler.sample_n(1)[0]["grp"].to_dict()

        # Matches both branch 1 and branch 2 -> branch 1 wins (first-match); nested when matches.
        assert eval_case(indoor=True, level=5, code=2) == {"val": 10, "tag": "A"}
        # Matches branch 1 at upper closed boundary level=8 -> nested default.
        assert eval_case(indoor=True, level=8, code=1) == {"val": 20, "tag": "B"}
        # Fails branch 1 (level=9 > 8), matches branch 2 via not(indoor == False).
        assert eval_case(indoor=True, level=9) == {"val": 30, "tag": "C"}
        # Fails branch 1, matches branch 2 via closed max boundary temp=0.0.
        assert eval_case(indoor=False, temp=0.0) == {"val": 30, "tag": "C"}
        # All 'when' false -> default.
        assert eval_case(indoor=False, temp=0.1) == {"val": 40, "tag": "D"}

    @pytest.mark.parametrize(
        "bad_branches",
        [
            [],
            [{"default": 1}],
            [{"when": {"env.indoor": True}, "then": 1}],
            [
                {"default": 1},
                {"when": {"env.indoor": True}, "then": 2},
            ],
            [
                {"when": {"env.indoor": True}},
                {"default": 1},
            ],
            [
                {"when": {"env.indoor": True}, "then": 1, "extra": 2},
                {"default": 1},
            ],
            [
                {"when": {"env.indoor": True}, "then": 1},
                {"default": 1, "extra": 2},
            ],
        ],
    )
    def test_malformed_branch_list_structures_rejected(
        self, bad_branches: list[Any]
    ) -> None:
        """design/distribution.md: Branch list requires k >= 1 {when, then} followed by {default}."""
        target = Schema({"x": {"type": "int"}})
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                target,
                DistributionSpec({"x": bad_branches}),
                param_schemas=self._param_schemas(),
            )

    @pytest.mark.parametrize(
        "bad_predicate",
        [
            {},
            {"env.indoor": True, "ctx.code": 1},
            {"all": []},
            {"any": []},
            {"all": {"env.indoor": True}},
            {"any": {"env.indoor": True}},
            {"not": [{"env.indoor": True}]},
            {"unknown.indoor": True},
            {"env.missing": True},
            {"ctx": "s"},  # parameter root instead of leaf
            {"env.indoor": {"min": 0}},  # range on bool
            {"ctx.tier": {"min": "a"}},  # range on str enum
            {"ctx.code": {"min": 1}},  # range on int enum
            {"ctx.ratio": {"min": 0.5}},  # range on float enum
            {"env.level": {}},  # empty range mapping
            {"env.level": {"min": 5, "max": 4}},  # min > max
            {"env.level": {"min": -1}},  # endpoint below leaf Schema min (0)
            {"env.level": {"max": 11}},  # endpoint above leaf Schema max (10)
            {"env.level": 11},  # exact literal outside leaf Schema domain
            {"env.level": True},  # bool for int leaf
            {"env.level": 5.0},  # float for int leaf
            {"env.temp": 5},  # int for float leaf domain
            {"env.temp": {"min": 5}},  # int endpoint for float leaf domain
            {"env.temp": {"min": -25.0}},  # below float leaf Schema min (-20.0)
            {"ctx.tier": "xl"},  # not in enum values
            {"ctx.code": 1.0},  # float for int enum
            {"ctx.ratio": 1},  # int for float enum
        ],
    )
    def test_invalid_predicates_rejected_statically(
        self, bad_predicate: dict[str, Any]
    ) -> None:
        """design/distribution.md: Invalid predicate syntax, paths, or leaf conditions fail."""
        target = Schema({"x": {"type": "int"}})
        spec = DistributionSpec(
            {"x": [{"when": bad_predicate, "then": 1}, {"default": 0}]}
        )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(target, spec, param_schemas=self._param_schemas())

    def test_conditional_branch_without_declared_param_schemas_rejected(self) -> None:
        """design/distribution.md: Leaf predicates fail when param_schemas is None or empty."""
        target = Schema({"x": {"type": "bool"}})
        spec = DistributionSpec(
            {"x": [{"when": {"p.flag": True}, "then": True}, {"default": False}]}
        )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(target, spec, param_schemas=None)
        with pytest.raises(STANDARD_ERRORS):
            Distribution(target, spec, param_schemas={})


def test_design_distribution_yaml_example(tmp_path: Path) -> None:
    """Traceability: design/distribution.md - Verbatim YAML example paired with design/schema.md."""
    schema_yaml = tmp_path / "schema.yaml"
    schema_yaml.write_text(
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
        "    type: float\n",
        encoding="utf-8",
    )
    dist_yaml = tmp_path / "distribution.yaml"
    dist_yaml.write_text(
        "object_count:\n"
        "  truncnorm:\n"
        "    mean: 6.0\n"
        "    std: 2.0\n"
        "    min: 1\n"
        "    max: 12\n"
        "appearance:\n"
        "  palette:\n"
        "    weights:\n"
        "      warm: 3\n"
        "      cool: 2\n"
        "      neutral: 1\n"
        "  priority:\n"
        "    weights:\n"
        "      1: 5\n"
        "      2: 3\n"
        "      3: 1\n"
        "  scale_factor:\n"
        "    weights:\n"
        "      0.5: 1\n"
        "      1.0: 3\n"
        "      2.0: 1\n"
        "  visible: true\n"
        "geometry:\n"
        "  radius:\n"
        "    - when:\n"
        "        any:\n"
        "          - context.size.tier: small\n"
        "          - all:\n"
        "              - env.temperature: { max: 5.0 }\n"
        "              - env.indoor: false\n"
        "      then:\n"
        "        truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 }\n"
        "    - when:\n"
        "        all:\n"
        "          - context.size.tier: large\n"
        "          - env.temperature: { min: 25.0 }\n"
        "      then:\n"
        "        truncnorm: { mean: 30.0, std: 5.0, min: 10.0, max: 50.0 }\n"
        "    - default:\n"
        "        truncnorm: { mean: 15.0, std: 3.0, min: 0.5, max: 50.0 }\n"
        "  offset_x:\n"
        "    truncnorm:\n"
        "      mean: 0.0\n"
        "      std: 4.0\n",
        encoding="utf-8",
    )

    target_schema = Schema.from_yaml(schema_yaml)
    context_schema = Schema(
        {"size": {"tier": {"type": "enum", "values": ["small", "medium", "large"]}}}
    )
    env_schema = Schema(
        {"temperature": {"type": "float"}, "indoor": {"type": "bool"}}
    )
    spec = DistributionSpec.from_yaml(dist_yaml)
    dist = Distribution(
        target_schema,
        spec,
        param_schemas={"context": context_schema, "env": env_schema},
    )

    sampler = Sampler(dist, seed=101)

    # Branch 1 (tier == small): radius in [0.5, 10.0]
    sampler.set_params(
        {
            "context": Struct(context_schema, {"size": {"tier": "small"}}),
            "env": Struct(env_schema, {"temperature": 22.0, "indoor": True}),
        }
    )
    b1 = sampler.sample_n(20)
    assert all(0.5 <= s["geometry"]["radius"] <= 10.0 for s in b1)

    # Branch 2 (tier == large and temperature >= 25.0): radius in [10.0, 50.0]
    sampler.set_params(
        {
            "context": Struct(context_schema, {"size": {"tier": "large"}}),
            "env": Struct(env_schema, {"temperature": 25.0, "indoor": True}),
        }
    )
    b2 = sampler.sample_n(20)
    assert all(10.0 <= s["geometry"]["radius"] <= 50.0 for s in b2)

    # Default branch: radius mean near 15.0 within [0.5, 50.0]
    sampler.set_params(
        {
            "context": Struct(context_schema, {"size": {"tier": "medium"}}),
            "env": Struct(env_schema, {"temperature": 18.0, "indoor": True}),
        }
    )
    bd = sampler.sample_n(30)
    mean_r = sum(s["geometry"]["radius"] for s in bd) / len(bd)
    assert 13.0 <= mean_r <= 17.0
