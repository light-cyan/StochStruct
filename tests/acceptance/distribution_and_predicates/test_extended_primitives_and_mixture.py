"""Acceptance tests for extended leaf primitives and flat mixture compilation.

Traceability:
- design/Overview.md: Nine leaf sampling primitives compiled statically by Distribution.
- design/distribution.md: Complete 4x9 type compatibility matrix across bool, enum,
  int, and float leaves.
- design/distribution.md: Parameter rules, Schema bound containment (including natural
  lower bound 0 and omitted unbounded sides), and double-precision numerical validity
  for uniform, lognorm, exp, triangular, geometric, and flat mixture.
- design/distribution.md: Flat mixture syntax {mixture: [{weight, dist}, ...]},
  base-primitive-only component constraint, static validation of zero-weight
  components, and integration with outer conditional branches and YAML loading.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct


STANDARD_ERRORS = (TypeError, ValueError, KeyError, RuntimeError)


class _ListSub(list):  # type: ignore[type-arg]
    pass


class _DictSub(dict):  # type: ignore[type-arg]
    pass


class _IntSub(int):
    pass


class _FloatSub(float):
    pass


class TestFullTypeCompatibilityMatrix:
    """Traceability: design/distribution.md - 4x9 leaf type compatibility table."""

    def test_all_supported_type_and_primitive_combinations_compile_and_sample(
        self,
    ) -> None:
        """design/distribution.md: Every 'supported' cell in the 4x9 table works."""
        schema = Schema(
            {
                "b_mix": {"type": "bool"},
                "e_str_mix": {"type": "enum", "values": ["alpha", "beta", "gamma"]},
                "e_int_mix": {"type": "enum", "values": [10, 20, 30]},
                "e_flt_mix": {"type": "enum", "values": [0.25, 0.75]},
                "i_uni": {"type": "int", "min": -5, "max": 5},
                "i_ln": {"type": "int", "min": 0, "max": 20},
                "i_exp": {"type": "int", "min": 0, "max": 20},
                "i_tri": {"type": "int", "min": -4, "max": 8},
                "i_geo": {"type": "int", "min": 0, "max": 15},
                "i_mix": {"type": "int", "min": 0, "max": 30},
                "f_uni": {"type": "float", "min": -2.0, "max": 4.0},
                "f_ln": {"type": "float", "min": 0.0, "max": 25.0},
                "f_exp": {"type": "float", "min": 0.0, "max": 25.0},
                "f_tri": {"type": "float", "min": -3.0, "max": 6.0},
                "f_mix": {"type": "float", "min": -5.0, "max": 20.0},
            }
        )
        spec = DistributionSpec(
            {
                "b_mix": {
                    "mixture": [
                        {"weight": 1, "dist": True},
                        {"weight": 2, "dist": {"weights": {True: 1, False: 3}}},
                    ]
                },
                "e_str_mix": {
                    "mixture": [
                        {"weight": 1, "dist": "alpha"},
                        {"weight": 3, "dist": {"weights": {"beta": 1, "gamma": 2}}},
                    ]
                },
                "e_int_mix": {
                    "mixture": [
                        {"weight": 2, "dist": 10},
                        {"weight": 1, "dist": {"weights": {20: 1, 30: 1}}},
                    ]
                },
                "e_flt_mix": {
                    "mixture": [
                        {"weight": 1, "dist": 0.25},
                        {"weight": 1, "dist": {"weights": {0.25: 1, 0.75: 3}}},
                    ]
                },
                "i_uni": {"uniform": {"min": -5, "max": 5}},
                "i_ln": {"lognorm": {"mean": 1.0, "std": 0.5, "min": 0, "max": 20}},
                "i_exp": {"exp": {"rate": 0.4, "min": 0, "max": 20}},
                "i_tri": {"triangular": {"min": -4, "max": 8, "mode": 1.5}},
                "i_geo": {"geometric": {"p": 0.35, "min": 0, "max": 15}},
                "i_mix": {
                    "mixture": [
                        {"weight": 1, "dist": 0},
                        {"weight": 1, "dist": {"weights": {1: 1, 2: 2}}},
                        {"weight": 1, "dist": {"uniform": {"min": 3, "max": 6}}},
                        {
                            "weight": 1,
                            "dist": {
                                "truncnorm": {
                                    "mean": 10,
                                    "std": 2,
                                    "min": 7,
                                    "max": 13,
                                }
                            },
                        },
                        {
                            "weight": 1,
                            "dist": {
                                "lognorm": {
                                    "mean": 1.0,
                                    "std": 0.4,
                                    "min": 1,
                                    "max": 15,
                                }
                            },
                        },
                        {"weight": 1, "dist": {"exp": {"rate": 0.5, "max": 20}}},
                        {
                            "weight": 1,
                            "dist": {"triangular": {"min": 20, "max": 25, "mode": 22}},
                        },
                        {
                            "weight": 1,
                            "dist": {"geometric": {"p": 0.5, "min": 25, "max": 30}},
                        },
                    ]
                },
                "f_uni": {"uniform": {"min": -2.0, "max": 4.0}},
                "f_ln": {"lognorm": {"mean": 1.0, "std": 0.5, "min": 0.5, "max": 25.0}},
                "f_exp": {"exp": {"rate": 0.5, "min": 0.0, "max": 25.0}},
                "f_tri": {"triangular": {"min": -3.0, "max": 6.0, "mode": 0.0}},
                "f_mix": {
                    "mixture": [
                        {"weight": 1, "dist": -5.0},
                        {"weight": 1, "dist": {"uniform": {"min": -4.0, "max": 0.0}}},
                        {
                            "weight": 1,
                            "dist": {
                                "truncnorm": {
                                    "mean": 2.0,
                                    "std": 1.0,
                                    "min": 0.0,
                                    "max": 5.0,
                                }
                            },
                        },
                        {
                            "weight": 1,
                            "dist": {
                                "lognorm": {
                                    "mean": 1.0,
                                    "std": 0.3,
                                    "min": 1.0,
                                    "max": 15.0,
                                }
                            },
                        },
                        {
                            "weight": 1,
                            "dist": {"exp": {"rate": 0.5, "min": 1.0, "max": 18.0}},
                        },
                        {
                            "weight": 1,
                            "dist": {
                                "triangular": {
                                    "min": 10.0,
                                    "max": 20.0,
                                    "mode": 15.0,
                                }
                            },
                        },
                    ]
                },
            }
        )
        dist = Distribution(schema, spec)
        batch = Sampler(dist, seed=17).sample_n(16)
        assert len(batch) == 16
        for item in batch:
            revalidated = Struct(schema, item.to_dict())
            assert revalidated.to_dict() == item.to_dict()

    @pytest.mark.parametrize(
        ("leaf_defn", "bad_primitive"),
        [
            ({"type": "bool"}, {"uniform": {"min": 0, "max": 1}}),
            ({"type": "bool"}, {"lognorm": {"mean": 0.0, "std": 1.0}}),
            ({"type": "bool"}, {"exp": {"rate": 1.0}}),
            ({"type": "bool"}, {"triangular": {"min": 0, "max": 1, "mode": 0}}),
            ({"type": "bool"}, {"geometric": {"p": 0.5}}),
            (
                {"type": "enum", "values": [0, 1, 2]},
                {"uniform": {"min": 0, "max": 2}},
            ),
            (
                {"type": "enum", "values": [0, 1, 2]},
                {"lognorm": {"mean": 0.0, "std": 1.0, "min": 0, "max": 2}},
            ),
            (
                {"type": "enum", "values": [0, 1, 2]},
                {"exp": {"rate": 1.0, "min": 0, "max": 2}},
            ),
            (
                {"type": "enum", "values": [0, 1, 2]},
                {"triangular": {"min": 0, "max": 2, "mode": 1}},
            ),
            (
                {"type": "enum", "values": [0, 1, 2]},
                {"geometric": {"p": 0.5, "min": 0, "max": 2}},
            ),
            (
                {"type": "enum", "values": ["a", "b"]},
                {"uniform": {"min": 0, "max": 1}},
            ),
            (
                {"type": "enum", "values": [0.5, 1.5]},
                {"uniform": {"min": 0.5, "max": 1.5}},
            ),
            ({"type": "float"}, {"geometric": {"p": 0.5}}),
        ],
    )
    def test_unsupported_extended_primitives_rejected(
        self, leaf_defn: dict[str, Any], bad_primitive: dict[str, Any]
    ) -> None:
        """design/distribution.md: Every '—' cell in the 4x9 table raises an error."""
        schema = Schema({"x": leaf_defn})
        with pytest.raises(STANDARD_ERRORS):
            Distribution(schema, DistributionSpec({"x": bad_primitive}))


class TestUniformSpecification:
    """Traceability: design/distribution.md - uniform parameters, bounds, and float64 validity."""

    def test_uniform_int_and_float_parameter_and_bound_rules(self) -> None:
        """design/distribution.md: uniform requires {min, max}, int min <= max, float min < max."""
        int_s = Schema({"x": {"type": "int", "min": -10, "max": 10}})
        flt_s = Schema({"x": {"type": "float", "min": -10.0, "max": 10.0}})

        # int allows min == max; float requires min < max.
        d_eq = Distribution(
            int_s, DistributionSpec({"x": {"uniform": {"min": 4, "max": 4}}})
        )
        assert [s["x"] for s in Sampler(d_eq).sample_n(4)] == [4, 4, 4, 4]

        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                flt_s, DistributionSpec({"x": {"uniform": {"min": 4.0, "max": 4.0}}})
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                int_s, DistributionSpec({"x": {"uniform": {"min": 5, "max": 4}}})
            )

        # Arbitrary-precision big-int uniform compiles and samples without float overflow.
        big_lo = 10**100
        big_hi = 10**100 + 4
        big_s = Schema({"x": {"type": "int", "min": big_lo, "max": big_hi}})
        d_big = Distribution(
            big_s, DistributionSpec({"x": {"uniform": {"min": big_lo, "max": big_hi}}})
        )
        for s in Sampler(d_big, seed=1).sample_n(10):
            assert type(s["x"]) is int and big_lo <= s["x"] <= big_hi

        # Missing/extra keys, wrong types, Schema violations, unrepresentable float64 interval.
        for bad_cfg in (
            {"min": 0},
            {"max": 5},
            {"min": 0, "max": 5, "mode": 2},
            {"min": -11, "max": 5},
            {"min": 0, "max": 11},
            {"min": 0.0, "max": 5},
            {"min": True, "max": 5},
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(int_s, DistributionSpec({"x": {"uniform": bad_cfg}}))

        for bad_flt_cfg in (
            {"min": -10.5, "max": 5.0},
            {"min": 0.0, "max": 10.5},
            {"min": True, "max": 5.0},
            {"min": math.nan, "max": 5.0},
            {"min": -math.inf, "max": 5.0},
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(flt_s, DistributionSpec({"x": {"uniform": bad_flt_cfg}}))

        # Float interval containing no representable float64 rejected; interval with 1 float64 accepted.
        unbounded_flt = Schema({"x": {"type": "float"}})
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                unbounded_flt,
                DistributionSpec({"x": {"uniform": {"min": 2**54 + 1, "max": 2**54 + 3}}}),
            )
        d_tight = Distribution(
            unbounded_flt,
            DistributionSpec({"x": {"uniform": {"min": 2**53 + 1, "max": 2**53 + 2}}}),
        )
        for s in Sampler(d_tight).sample_n(5):
            assert 2**53 + 1 <= s["x"] <= 2**53 + 2


class TestLognormAndExpSpecification:
    """Traceability: design/distribution.md - lognorm & exp natural lower bound 0 and validity."""

    def test_lognorm_parameters_natural_zero_bound_and_numerical_validity(self) -> None:
        """design/distribution.md: lognorm natural lower bound 0, Schema bounds, Psi(b)-Psi(a)>0."""
        # Omitted min defaults to 0: allowed when Schema min <= 0, rejected when Schema min > 0.
        s_nonneg_int = Schema({"x": {"type": "int", "min": 0}})
        s_pos_int = Schema({"x": {"type": "int", "min": 1}})
        s_bounded_max = Schema({"x": {"type": "float", "min": 0.0, "max": 50.0}})

        d_ok = Distribution(
            s_nonneg_int,
            DistributionSpec({"x": {"lognorm": {"mean": 0.5, "std": 0.5}}}),
        )
        assert all(s["x"] >= 0 for s in Sampler(d_ok).sample_n(8))

        # Int allows single point [0, 0] when min omitted and max=0; float rejects [0.0, 0.0].
        d_zero_int = Distribution(
            s_nonneg_int,
            DistributionSpec({"x": {"lognorm": {"mean": 0.0, "std": 1.0, "max": 0}}}),
        )
        assert [s["x"] for s in Sampler(d_zero_int).sample_n(5)] == [0] * 5

        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                Schema({"x": {"type": "float"}}),
                DistributionSpec({"x": {"lognorm": {"mean": 0.0, "std": 1.0, "max": 0.0}}}),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                s_pos_int,
                DistributionSpec({"x": {"lognorm": {"mean": 0.5, "std": 0.5}}}),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                s_bounded_max,
                DistributionSpec({"x": {"lognorm": {"mean": 0.5, "std": 0.5}}}),
            )

        # Negative bounds, bad std/mean, zero float64 mass, unbounded exp overflow rejected.
        unbounded_flt = Schema({"x": {"type": "float"}})
        for bad_cfg in (
            {"mean": 0.0},
            {"std": 1.0},
            {"mean": 0.0, "std": 0.0},
            {"mean": 0.0, "std": -1.0},
            {"mean": math.nan, "std": 1.0},
            {"mean": 0.0, "std": 1.0, "min": -0.1},
            {"mean": 0.0, "std": 1.0, "min": 5.0, "max": 4.0},
            {"mean": 0.0, "std": 0.01, "min": 100.0, "max": 101.0},
            {"mean": 705.0, "std": 10.0},
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    unbounded_flt, DistributionSpec({"x": {"lognorm": bad_cfg}})
                )

    def test_exp_parameters_natural_zero_bound_and_numerical_validity(self) -> None:
        """design/distribution.md: exp rate > 0, natural lower bound 0, 1 - exp(-rate*(b-a)) > 0."""
        s_neg_allowed = Schema({"x": {"type": "float", "min": -5.0}})
        s_pos_min = Schema({"x": {"type": "float", "min": 0.5}})

        # Omitted min sets effective lower bound 0 >= -5.0 (valid), but 0 < 0.5 (invalid).
        d_ok = Distribution(
            s_neg_allowed, DistributionSpec({"x": {"exp": {"rate": 1.5}}})
        )
        assert all(s["x"] >= 0.0 for s in Sampler(d_ok).sample_n(10))

        with pytest.raises(STANDARD_ERRORS):
            Distribution(s_pos_min, DistributionSpec({"x": {"exp": {"rate": 1.5}}}))

        # Int [0, 0] with omitted min and max=0 yields 0.
        d_int_zero = Distribution(
            Schema({"x": {"type": "int"}}),
            DistributionSpec({"x": {"exp": {"rate": 2.0, "max": 0}}}),
        )
        assert [s["x"] for s in Sampler(d_int_zero).sample_n(4)] == [0, 0, 0, 0]

        unbounded_flt = Schema({"x": {"type": "float"}})
        for bad_cfg in (
            {},
            {"rate": 0},
            {"rate": -0.5},
            {"rate": True},
            {"rate": math.inf},
            {"rate": 1.0, "min": -1.0},
            {"rate": 1.0, "max": 0.0},
            {"rate": 1.0, "min": 3.0, "max": 3.0},
            {"rate": 1e-320, "min": 0.0, "max": 1e-10},
            {"rate": 1e-308},
            {"rate": 1.0, "extra": 1},
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(unbounded_flt, DistributionSpec({"x": {"exp": bad_cfg}}))

        # Int support endpoint overflow in float64 rejected.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                Schema({"x": {"type": "int"}}),
                DistributionSpec({"x": {"exp": {"rate": 1.0, "min": 0, "max": 10**400}}}),
            )


class TestTriangularAndGeometricSpecification:
    """Traceability: design/distribution.md - triangular and geometric specifications."""

    def test_triangular_parameters_bounds_and_wide_float64_support(self) -> None:
        """design/distribution.md: triangular requires {min, max, mode}, min <= mode <= max, a < b."""
        int_s = Schema({"x": {"type": "int", "min": 0, "max": 10}})
        flt_s = Schema({"x": {"type": "float", "min": -1e308, "max": 1e308}})

        # Int allows fractional mode inside [min, max] as well as min == mode == max.
        d_int = Distribution(
            int_s,
            DistributionSpec({"x": {"triangular": {"min": 2, "max": 5, "mode": 2.75}}}),
        )
        assert all(2 <= s["x"] <= 5 for s in Sampler(d_int).sample_n(12))

        d_pt = Distribution(
            int_s,
            DistributionSpec({"x": {"triangular": {"min": 7, "max": 7, "mode": 7}}}),
        )
        assert [s["x"] for s in Sampler(d_pt).sample_n(5)] == [7] * 5

        # Float allows boundary modes (mode == min, mode == max) and span > float64 max.
        for mode_val in (-1e308, 0.0, 1e308):
            d_wide = Distribution(
                flt_s,
                DistributionSpec(
                    {"x": {"triangular": {"min": -1e308, "max": 1e308, "mode": mode_val}}}
                ),
            )
            for s in Sampler(d_wide, seed=5).sample_n(10):
                assert math.isfinite(s["x"]) and -1e308 <= s["x"] <= 1e308

        # Violations: missing mode, mode outside [min, max], float min == max, collapsed float64 [a, b].
        for bad_flt in (
            {"min": 0.0, "max": 1.0},
            {"min": 0.0, "max": 1.0, "mode": -0.01},
            {"min": 0.0, "max": 1.0, "mode": 1.01},
            {"min": 1.0, "max": 1.0, "mode": 1.0},
            {"min": 0.0, "max": 1.0, "mode": True},
            {"min": 2**53, "max": 2**53 + 1, "mode": 2**53},
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    Schema({"x": {"type": "float"}}),
                    DistributionSpec({"x": {"triangular": bad_flt}}),
                )

        # Huge int where min - 0.5 == max + 0.5 in float64 violates a < b.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                Schema({"x": {"type": "int"}}),
                DistributionSpec(
                    {"x": {"triangular": {"min": 10**20, "max": 10**20, "mode": 10**20}}}
                ),
            )

    def test_geometric_parameters_natural_zero_bound_and_validity(self) -> None:
        """design/distribution.md: geometric 0 < p <= 1, natural lower bound 0, non-negative int bounds."""
        s_unbounded = Schema({"x": {"type": "int"}})
        s_bounded = Schema({"x": {"type": "int", "min": 2, "max": 12}})

        # Omitted min defaults to 0 on unbounded Schema; p == 1 yields effective lower bound a.
        d_p1 = Distribution(
            s_unbounded, DistributionSpec({"x": {"geometric": {"p": 1.0}}})
        )
        assert [s["x"] for s in Sampler(d_p1).sample_n(6)] == [0] * 6

        d_p1_shifted = Distribution(
            s_bounded,
            DistributionSpec({"x": {"geometric": {"p": 1.0, "min": 4, "max": 10}}}),
        )
        assert [s["x"] for s in Sampler(d_p1_shifted).sample_n(6)] == [4] * 6

        # Schema bound violations when min or max omitted on bounded Schema.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                s_bounded,
                DistributionSpec({"x": {"geometric": {"p": 0.5, "max": 10}}}),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                s_bounded,
                DistributionSpec({"x": {"geometric": {"p": 0.5, "min": 2}}}),
            )

        # Invalid p, negative bounds, float bounds, tiny p quantile overflow rejected.
        for bad_cfg in (
            {},
            {"p": 0.0},
            {"p": -0.2},
            {"p": 1.0001},
            {"p": True},
            {"p": math.nan},
            {"p": 0.5, "min": -1},
            {"p": 0.5, "min": 5, "max": 4},
            {"p": 0.5, "min": 1.0},
            {"p": 0.5, "max": 5.0},
            {"p": 1e-308},
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    s_unbounded, DistributionSpec({"x": {"geometric": bad_cfg}})
                )


class TestFlatMixtureSpecification:
    """Traceability: design/distribution.md - Flat mixture syntax, static checks, and YAML branches."""

    def test_mixture_structural_weight_and_flat_component_validation(self) -> None:
        """design/distribution.md: Non-empty list of {weight, dist}, W > 0 finite, flat base primitives."""
        int_s = Schema({"x": {"type": "int", "min": 0, "max": 10}})
        flt_s = Schema({"x": {"type": "float", "min": 0.0, "max": 10.0}})
        p_schemas = {"ctx": Schema({"flag": {"type": "bool"}})}

        # Top-level non-list, list subclass, or empty list rejected.
        for bad_mix in (
            [],
            {},
            ({"weight": 1, "dist": 1},),
            None,
            1,
            _ListSub([{"weight": 1, "dist": 1}]),
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(int_s, DistributionSpec({"x": {"mixture": bad_mix}}))

        # Entry non-dict, dict subclass, non-str key, or wrong key set rejected.
        for bad_entry in (
            1,
            None,
            ["weight", "dist"],
            _DictSub({"weight": 1, "dist": 1}),
            {1: 1, "dist": 1},
            {"weight": 1},
            {"dist": 1},
            {"weight": 1, "dist": 1, "extra": 2},
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(int_s, DistributionSpec({"x": {"mixture": [bad_entry]}}))

        # Invalid individual weights or total weight <= 0 / float64 overflow rejected.
        for bad_w in (
            -1,
            -1e-12,
            True,
            False,
            "0.5",
            None,
            math.nan,
            math.inf,
            -math.inf,
            10**400,
            _IntSub(1),
            _FloatSub(1.0),
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    int_s,
                    DistributionSpec({"x": {"mixture": [{"weight": bad_w, "dist": 1}]}}),
                )

        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                int_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [
                                {"weight": 0, "dist": 1},
                                {"weight": 0.0, "dist": 2},
                            ]
                        }
                    }
                ),
            )
        with pytest.raises(STANDARD_ERRORS):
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

        # Zero-weight subcomponents must still pass full static validation!
        for bad_zero_dist in (
            99,  # out of Schema [0, 10]
            {"uniform": {"min": 0, "max": 20}},  # violates Schema max
            {"truncnorm": {"mean": 5, "std": 0, "min": 0, "max": 10}},  # std <= 0
            {"exp": {"rate": -1.0, "min": 0, "max": 10}},  # rate <= 0
            {"geometric": {"p": 0.5, "min": 0}},  # omitted max violates bounded Schema
        ):
            with pytest.raises(STANDARD_ERRORS):
                Distribution(
                    int_s,
                    DistributionSpec(
                        {
                            "x": {
                                "mixture": [
                                    {"weight": 1, "dist": 5},
                                    {"weight": 0, "dist": bad_zero_dist},
                                ]
                            }
                        }
                    ),
                )

        # Incompatible base primitive on target leaf rejected (even with weight 0).
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                flt_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [
                                {"weight": 1.0, "dist": 2.5},
                                {"weight": 0.0, "dist": {"geometric": {"p": 0.5, "max": 5}}},
                            ]
                        }
                    }
                ),
            )

        # Flatness constraint: nested mixture and inner conditional branches rejected.
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                int_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [
                                {
                                    "weight": 1,
                                    "dist": {"mixture": [{"weight": 1, "dist": 2}]},
                                }
                            ]
                        }
                    }
                ),
            )
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                int_s,
                DistributionSpec(
                    {
                        "x": {
                            "mixture": [
                                {
                                    "weight": 1,
                                    "dist": [
                                        {"when": {"ctx.flag": True}, "then": 1},
                                        {"default": 2},
                                    ],
                                }
                            ]
                        }
                    }
                ),
                param_schemas=p_schemas,
            )

    def test_mixture_inside_outer_conditional_branches_and_yaml_pipeline(
        self, tmp_path: Path
    ) -> None:
        """design/Overview.md & design/distribution.md: Outer branches can select distinct mixtures."""
        schema_file = tmp_path / "schema.yaml"
        schema_file.write_text(
            "latency_ms:\n"
            "  type: float\n"
            "  min: 0.0\n"
            "  max: 500.0\n"
            "retries:\n"
            "  type: int\n"
            "  min: 0\n"
            "  max: 10\n",
            encoding="utf-8",
        )
        dist_file = tmp_path / "dist.yaml"
        dist_file.write_text(
            "latency_ms:\n"
            "  - when:\n"
            "      env.degraded: true\n"
            "    then:\n"
            "      mixture:\n"
            "        - weight: 1\n"
            "          dist:\n"
            "            uniform: { min: 100.0, max: 200.0 }\n"
            "        - weight: 1\n"
            "          dist:\n"
            "            triangular: { min: 300.0, max: 500.0, mode: 450.0 }\n"
            "  - default:\n"
            "      mixture:\n"
            "        - weight: 3\n"
            "          dist:\n"
            "            exp: { rate: 0.2, min: 1.0, max: 50.0 }\n"
            "        - weight: 1\n"
            "          dist: 0.0\n"
            "retries:\n"
            "  mixture:\n"
            "    - weight: 0\n"
            "      dist: 10\n"
            "    - weight: 2\n"
            "      dist: 0\n"
            "    - weight: 3\n"
            "      dist:\n"
            "        geometric: { p: 0.5, min: 1, max: 5 }\n",
            encoding="utf-8",
        )

        target_schema = Schema.from_yaml(schema_file)
        env_schema = Schema({"degraded": {"type": "bool"}})
        dist = Distribution(
            target_schema,
            DistributionSpec.from_yaml(dist_file),
            param_schemas={"env": env_schema},
        )
        sampler = Sampler(dist, seed=99)

        sampler.set_params({"env": Struct(env_schema, {"degraded": True})})
        degraded_batch = sampler.sample_n(40)
        assert sum(1 for s in degraded_batch if 100.0 <= s["latency_ms"] <= 200.0) == 20
        assert sum(1 for s in degraded_batch if 300.0 <= s["latency_ms"] <= 500.0) == 20
        assert all(s["retries"] <= 5 for s in degraded_batch)

        sampler.set_params({"env": Struct(env_schema, {"degraded": False})})
        normal_batch = sampler.sample_n(40)
        assert sum(1 for s in normal_batch if s["latency_ms"] == 0.0) == 10
        assert sum(1 for s in normal_batch if 1.0 <= s["latency_ms"] <= 50.0) == 30
