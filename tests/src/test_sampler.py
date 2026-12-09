"""Unit tests for stochstruct.sampler."""

from __future__ import annotations

from collections import Counter
from types import MappingProxyType

import pytest

from stochstruct.distribution import Distribution, DistributionSpec
from stochstruct.sampler import Sampler
from stochstruct.schema import Schema
from stochstruct.struct import Struct


from _helpers import DictSub, IntSub, StrSub


def _make_simple_dist() -> tuple[Schema, Distribution]:
    schema = Schema(
        {
            "flag": {"type": "bool"},
            "tier": {"type": "enum", "values": ["a", "b", "c"]},
            "count": {"type": "int", "min": 0, "max": 10},
            "nested": {
                "score": {"type": "float", "min": 0.0, "max": 1.0},
                "label": {"type": "enum", "values": ["fixed", "other"]},
            },
        }
    )
    spec = DistributionSpec(
        {
            "flag": {"weights": {True: 1, False: 3}},
            "tier": {"weights": {"a": 1, "b": 2, "c": 5}},
            "count": {"truncnorm": {"mean": 5, "std": 2, "min": 0, "max": 10}},
            "nested": {
                "score": {
                    "truncnorm": {"mean": 0.5, "std": 0.2, "min": 0.0, "max": 1.0}
                },
                "label": "fixed",
            },
        }
    )
    return schema, Distribution(schema, spec)


def _make_param_dist() -> tuple[Schema, Schema, Distribution]:
    param_schema = Schema(
        {
            "mode": {"type": "enum", "values": ["low", "high", "fallback"]},
        }
    )
    target_schema = Schema(
        {
            "cfg": {
                "value": {"type": "int", "min": 0, "max": 100},
                "tag": {"type": "enum", "values": ["L", "H", "D"]},
            }
        }
    )
    spec = DistributionSpec(
        {
            "cfg": [
                {
                    "when": {"ctx.mode": "low"},
                    "then": {
                        "value": {
                            "truncnorm": {"mean": 10, "std": 2, "min": 0, "max": 20}
                        },
                        "tag": "L",
                    },
                },
                {
                    "when": {"ctx.mode": "high"},
                    "then": {
                        "value": {
                            "truncnorm": {
                                "mean": 90,
                                "std": 2,
                                "min": 80,
                                "max": 100,
                            }
                        },
                        "tag": "H",
                    },
                },
                {
                    "default": {
                        "value": 50,
                        "tag": "D",
                    }
                },
            ]
        }
    )
    dist = Distribution(target_schema, spec, param_schemas={"ctx": param_schema})
    return param_schema, target_schema, dist


class TestSamplerInitAndSeed:
    def test_default_seed_matches_explicit_zero(self) -> None:
        _, dist = _make_simple_dist()
        s_default = Sampler(dist)
        s_zero = Sampler(dist, seed=0)
        out_default = [s.to_dict() for s in s_default.sample_n(20)]
        out_zero = [s.to_dict() for s in s_zero.sample_n(20)]
        assert out_default == out_zero

    def test_custom_seeds_reproducible_and_distinct(self) -> None:
        _, dist = _make_simple_dist()
        s1 = Sampler(dist, seed=42)
        s2 = Sampler(dist, seed=42)
        s3 = Sampler(dist, seed=99)
        out1 = [s.to_dict() for s in s1.sample_n(25)]
        out2 = [s.to_dict() for s in s2.sample_n(25)]
        out3 = [s.to_dict() for s in s3.sample_n(25)]
        assert out1 == out2
        assert out1 != out3

    @pytest.mark.parametrize("bad_dist", [None, {}, "dist", 123])
    def test_init_rejects_non_distribution(self, bad_dist: object) -> None:
        with pytest.raises(TypeError):
            Sampler(bad_dist)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_seed", [True, False, 1.0, "0", None, IntSub(1)])
    def test_init_rejects_non_strict_int_seed(self, bad_seed: object) -> None:
        _, dist = _make_simple_dist()
        with pytest.raises(TypeError):
            Sampler(dist, seed=bad_seed)  # type: ignore[arg-type]

    def test_set_seed_resets_stream_and_preserves_params(self) -> None:
        param_schema, _, dist = _make_param_dist()
        ctx_high = Struct(param_schema, {"mode": "high"})
        sampler = Sampler(dist, seed=7)
        sampler.set_params({"ctx": ctx_high})

        first_batch = [s.to_dict() for s in sampler.sample_n(15)]
        second_batch = [s.to_dict() for s in sampler.sample_n(15)]
        assert first_batch != second_batch

        sampler.set_seed(7)
        replayed_batch = [s.to_dict() for s in sampler.sample_n(15)]
        assert replayed_batch == first_batch
        assert all(row["cfg"]["tag"] == "H" for row in replayed_batch)

    @pytest.mark.parametrize("bad_seed", [True, False, 3.14, "7", None, IntSub(7)])
    def test_set_seed_rejects_non_strict_int(self, bad_seed: object) -> None:
        _, dist = _make_simple_dist()
        sampler = Sampler(dist, seed=1)
        with pytest.raises(TypeError):
            sampler.set_seed(bad_seed)  # type: ignore[arg-type]


class TestSamplerSetParams:
    def test_parameterless_accepts_empty_dict_and_rejects_non_empty(self) -> None:
        _, dist = _make_simple_dist()
        other_schema = Schema({"x": {"type": "int"}})
        other_struct = Struct(other_schema, {"x": 1})
        sampler = Sampler(dist)

        sampler.set_params({})
        assert len(sampler.sample_n(3)) == 3

        with pytest.raises(ValueError):
            sampler.set_params({"extra": other_struct})

    @pytest.mark.parametrize(
        "bad_params",
        [None, [], (), "ctx", 123, MappingProxyType({}), DictSub()],
    )
    def test_rejects_non_dict_params(self, bad_params: object) -> None:
        _, _, dist = _make_param_dist()
        sampler = Sampler(dist)
        with pytest.raises(TypeError):
            sampler.set_params(bad_params)  # type: ignore[arg-type]

    def test_rejects_non_strict_str_keys_and_non_struct_values(self) -> None:
        param_schema, _, dist = _make_param_dist()
        valid_struct = Struct(param_schema, {"mode": "low"})
        sampler = Sampler(dist)

        with pytest.raises(TypeError):
            sampler.set_params({1: valid_struct})  # type: ignore[dict-item]
        with pytest.raises(TypeError):
            sampler.set_params({StrSub("ctx"): valid_struct})
        with pytest.raises(TypeError):
            sampler.set_params({"ctx": {"mode": "low"}})  # type: ignore[dict-item]
        with pytest.raises(TypeError):
            sampler.set_params({"extra": "not_a_struct"})  # type: ignore[dict-item]

    def test_rejects_missing_extra_and_mismatched_schema(self) -> None:
        param_schema, _, dist = _make_param_dist()
        valid_struct = Struct(param_schema, {"mode": "low"})
        wrong_schema = Schema({"mode": {"type": "enum", "values": ["low"]}})
        wrong_struct = Struct(wrong_schema, {"mode": "low"})
        sampler = Sampler(dist)

        with pytest.raises(ValueError):
            sampler.set_params({})
        with pytest.raises(ValueError):
            sampler.set_params({"ctx": valid_struct, "extra": valid_struct})
        with pytest.raises(ValueError):
            sampler.set_params({"wrong": valid_struct})
        with pytest.raises(ValueError):
            sampler.set_params({"ctx": wrong_struct})

    def test_accepts_structurally_equal_schema_instance(self) -> None:
        _, _, dist = _make_param_dist()
        equal_schema = Schema(
            {"mode": {"type": "enum", "values": ["low", "high", "fallback"]}}
        )
        ctx = Struct(equal_schema, {"mode": "high"})
        sampler = Sampler(dist, seed=0)
        sampler.set_params({"ctx": ctx})
        samples = sampler.sample_n(5)
        assert all(s["cfg"]["tag"] == "H" for s in samples)

    def test_atomic_preservation_on_failed_set_params(self) -> None:
        param_schema, _, dist = _make_param_dist()
        ctx_low = Struct(param_schema, {"mode": "low"})
        wrong_schema = Schema({"other": {"type": "int"}})
        wrong_struct = Struct(wrong_schema, {"other": 1})

        sampler = Sampler(dist, seed=5)
        sampler.set_params({"ctx": ctx_low})

        with pytest.raises(TypeError):
            sampler.set_params("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            sampler.set_params({"ctx": 123})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            sampler.set_params({})
        with pytest.raises(ValueError):
            sampler.set_params({"ctx": wrong_struct})

        samples = sampler.sample_n(6)
        assert all(s["cfg"]["tag"] == "L" for s in samples)

    def test_shallow_copy_isolation(self) -> None:
        param_schema, _, dist = _make_param_dist()
        ctx_low = Struct(param_schema, {"mode": "low"})
        ctx_high = Struct(param_schema, {"mode": "high"})

        params_dict = {"ctx": ctx_low}
        sampler = Sampler(dist, seed=0)
        sampler.set_params(params_dict)

        params_dict["ctx"] = ctx_high
        params_dict["extra"] = ctx_high

        samples = sampler.sample_n(5)
        assert all(s["cfg"]["tag"] == "L" for s in samples)


class TestSamplerSampleN:
    @pytest.mark.parametrize("bad_n", [True, False, 1.0, "5", None, IntSub(5)])
    def test_rejects_non_strict_int_n(self, bad_n: object) -> None:
        _, dist = _make_simple_dist()
        sampler = Sampler(dist)
        with pytest.raises(TypeError):
            sampler.sample_n(bad_n)  # type: ignore[arg-type]

    @pytest.mark.parametrize("neg_n", [-1, -100])
    def test_rejects_negative_n(self, neg_n: int) -> None:
        _, dist = _make_simple_dist()
        sampler = Sampler(dist)
        with pytest.raises(ValueError):
            sampler.sample_n(neg_n)

    def test_sample_n_zero_returns_empty_without_advancing_rng(self) -> None:
        _, dist = _make_simple_dist()
        s_with_zero = Sampler(dist, seed=123)
        s_direct = Sampler(dist, seed=123)

        assert s_with_zero.sample_n(0) == []
        assert [s.to_dict() for s in s_with_zero.sample_n(10)] == [
            s.to_dict() for s in s_direct.sample_n(10)
        ]

    def test_unbound_params_raises_runtime_error(self) -> None:
        _, _, dist = _make_param_dist()
        sampler = Sampler(dist, seed=0)

        assert sampler.sample_n(0) == []
        with pytest.raises(RuntimeError):
            sampler.sample_n(1)
        with pytest.raises(RuntimeError):
            sampler.sample_n(5)

    def test_conditional_branch_switching(self) -> None:
        param_schema, target_schema, dist = _make_param_dist()
        sampler = Sampler(dist, seed=11)

        sampler.set_params({"ctx": Struct(param_schema, {"mode": "low"})})
        low_samples = sampler.sample_n(10)
        assert all(s.schema == target_schema for s in low_samples)
        assert all(
            s["cfg"]["tag"] == "L" and 0 <= s["cfg"]["value"] <= 20
            for s in low_samples
        )

        sampler.set_params({"ctx": Struct(param_schema, {"mode": "high"})})
        high_samples = sampler.sample_n(10)
        assert all(
            s["cfg"]["tag"] == "H" and 80 <= s["cfg"]["value"] <= 100
            for s in high_samples
        )

        sampler.set_params({"ctx": Struct(param_schema, {"mode": "fallback"})})
        default_samples = sampler.sample_n(10)
        assert all(
            s["cfg"]["tag"] == "D" and s["cfg"]["value"] == 50
            for s in default_samples
        )

    def test_cross_field_shuffle_decorrelation(self) -> None:
        schema = Schema(
            {
                "x": {"type": "float", "min": 0.0, "max": 100.0},
                "y": {"type": "float", "min": 0.0, "max": 100.0},
            }
        )
        spec = DistributionSpec(
            {
                "x": {
                    "truncnorm": {"mean": 50.0, "std": 15.0, "min": 0.0, "max": 100.0}
                },
                "y": {
                    "truncnorm": {"mean": 50.0, "std": 15.0, "min": 0.0, "max": 100.0}
                },
            }
        )
        sampler = Sampler(Distribution(schema, spec), seed=2025)
        samples = sampler.sample_n(50)
        xs = [s["x"] for s in samples]
        ys = [s["y"] for s in samples]

        assert xs != sorted(xs)
        assert ys != sorted(ys)
        # Rank orders of two independently shuffled stratified sequences must differ.
        x_ranks = [i for i, _ in sorted(enumerate(xs), key=lambda p: p[1])]
        y_ranks = [i for i, _ in sorted(enumerate(ys), key=lambda p: p[1])]
        assert x_ranks != y_ranks

    def test_exact_batch_quota_and_domain_properties(self) -> None:
        schema, dist = _make_simple_dist()
        sampler = Sampler(dist, seed=31415)
        n = 37
        samples = sampler.sample_n(n)

        assert len(samples) == n
        for s in samples:
            assert isinstance(s, Struct)
            assert s.schema == schema
            assert type(s["flag"]) is bool
            assert s["tier"] in ("a", "b", "c")
            assert type(s["count"]) is int and 0 <= s["count"] <= 10
            assert type(s["nested"]["score"]) is float
            assert 0.0 <= s["nested"]["score"] <= 1.0
            assert s["nested"]["label"] == "fixed"

        flag_counts = Counter(s["flag"] for s in samples)
        assert abs(flag_counts[True] - n * 0.25) < 1.0
        assert abs(flag_counts[False] - n * 0.75) < 1.0

        tier_counts = Counter(s["tier"] for s in samples)
        assert abs(tier_counts["a"] - n * (1 / 8)) < 1.0
        assert abs(tier_counts["b"] - n * (2 / 8)) < 1.0
        assert abs(tier_counts["c"] - n * (5 / 8)) < 1.0

    def test_all_new_primitives_end_to_end_sampling(self) -> None:
        schema = Schema(
            {
                "u_int": {"type": "int", "min": -5, "max": 5},
                "u_float": {"type": "float", "min": 1.0, "max": 5.0},
                "ln_int": {"type": "int", "min": 0, "max": 20},
                "ln_float": {"type": "float", "min": 0.0, "max": 50.0},
                "exp_int": {"type": "int", "min": 0, "max": 15},
                "exp_float": {"type": "float", "min": 1.0},
                "tri_int": {"type": "int", "min": 0, "max": 10},
                "tri_float": {"type": "float", "min": 0.0, "max": 10.0},
                "geo_bounded": {"type": "int", "min": 2, "max": 10},
                "geo_open": {"type": "int", "min": 0},
                "geo_const": {"type": "int", "min": 0, "max": 10},
            }
        )
        spec = DistributionSpec(
            {
                "u_int": {"uniform": {"min": -5, "max": 5}},
                "u_float": {"uniform": {"min": 1.0, "max": 5.0}},
                "ln_int": {"lognorm": {"mean": 1.0, "std": 0.5, "min": 0, "max": 20}},
                "ln_float": {"lognorm": {"mean": 1.0, "std": 0.5, "max": 50.0}},
                "exp_int": {"exp": {"rate": 0.4, "min": 0, "max": 15}},
                "exp_float": {"exp": {"rate": 0.5, "min": 1.0}},
                "tri_int": {"triangular": {"min": 0, "max": 10, "mode": 3}},
                "tri_float": {"triangular": {"min": 0.0, "max": 10.0, "mode": 2.0}},
                "geo_bounded": {"geometric": {"p": 0.3, "min": 2, "max": 10}},
                "geo_open": {"geometric": {"p": 0.4}},
                "geo_const": {"geometric": {"p": 1.0, "min": 3, "max": 10}},
            }
        )
        dist = Distribution(schema, spec)
        s1 = Sampler(dist, seed=2026).sample_n(200)
        s2 = Sampler(dist, seed=2026).sample_n(200)
        assert [x.to_dict() for x in s1] == [x.to_dict() for x in s2]
        assert len(s1) == 200
        for item in s1:
            assert type(item["u_int"]) is int and -5 <= item["u_int"] <= 5
            assert type(item["u_float"]) is float and 1.0 <= item["u_float"] <= 5.0
            assert type(item["ln_int"]) is int and 0 <= item["ln_int"] <= 20
            assert type(item["ln_float"]) is float and 0.0 <= item["ln_float"] <= 50.0
            assert type(item["exp_int"]) is int and 0 <= item["exp_int"] <= 15
            assert type(item["exp_float"]) is float and item["exp_float"] >= 1.0
            assert type(item["tri_int"]) is int and 0 <= item["tri_int"] <= 10
            assert type(item["tri_float"]) is float and 0.0 <= item["tri_float"] <= 10.0
            assert type(item["geo_bounded"]) is int and 2 <= item["geo_bounded"] <= 10
            assert type(item["geo_open"]) is int and item["geo_open"] >= 0
            assert item["geo_const"] == 3

    def test_mixture_end_to_end_quotas_shuffling_and_unbiasedness(self) -> None:
        schema = Schema(
            {
                "b": {"type": "bool"},
                "e": {"type": "enum", "values": ["a", "b", "c"]},
                "i": {"type": "int", "min": 0, "max": 100},
                "f": {"type": "float", "min": 0.0, "max": 100.0},
            }
        )
        spec = DistributionSpec(
            {
                "b": {
                    "mixture": [
                        {"weight": 0, "dist": False},
                        {"weight": 1, "dist": True},
                    ]
                },
                "e": {
                    "mixture": [
                        {"weight": 1, "dist": "a"},
                        {"weight": 3, "dist": {"weights": {"b": 1, "c": 2}}},
                    ]
                },
                "i": {
                    "mixture": [
                        {"weight": 3, "dist": {"uniform": {"min": 0, "max": 10}}},
                        {"weight": 7, "dist": {"uniform": {"min": 90, "max": 100}}},
                    ]
                },
                "f": {
                    "mixture": [
                        {"weight": 0.0, "dist": 50.0},
                        {"weight": 0.3, "dist": {"uniform": {"min": 0.0, "max": 1.0}}},
                        {"weight": 0.7, "dist": {"uniform": {"min": 10.0, "max": 11.0}}},
                    ]
                },
            }
        )
        dist = Distribution(schema, spec)

        # Deterministic reproducibility & domain/zero-weight compliance
        s1 = Sampler(dist, seed=2026).sample_n(100)
        s2 = Sampler(dist, seed=2026).sample_n(100)
        assert [x.to_dict() for x in s1] == [x.to_dict() for x in s2]
        assert all(item["b"] is True for item in s1)
        assert all(item["e"] in ("a", "b", "c") for item in s1)
        assert all(item["f"] != 50.0 for item in s1)

        # Exact quota matching on disjoint components and column-level shuffling
        f_vals = [item["f"] for item in s1]
        low_count = sum(1 for v in f_vals if v <= 1.0)
        high_count = sum(1 for v in f_vals if v >= 10.0)
        assert low_count == 30 and high_count == 70
        # Shuffled column mixes components across row positions
        assert not all(v <= 1.0 for v in f_vals[:30])

        # Unbiased component quota expectation across seeds when n * p is fractional
        n = 11
        trials = 1000
        low_total = 0
        for seed in range(trials):
            batch = Sampler(dist, seed=seed).sample_n(n)
            c_low = sum(1 for item in batch if item["i"] <= 10)
            c_high = sum(1 for item in batch if item["i"] >= 90)
            assert c_low + c_high == n
            assert c_low in (3, 4)
            low_total += c_low
        assert low_total / trials == pytest.approx(n * 0.3, abs=0.05)
