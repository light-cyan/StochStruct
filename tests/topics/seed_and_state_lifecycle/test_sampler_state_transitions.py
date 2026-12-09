"""Sampler seed reproducibility, instance isolation, parameter lifecycle, and immutability tests."""

from __future__ import annotations

import pytest

from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct


def _make_parameterized_bundle() -> tuple[Schema, Schema, Distribution]:
    target_schema = Schema(
        {
            "meta": {
                "tag": {"type": "enum", "values": ["alpha", "beta"]},
                "nested": {
                    "flag": {"type": "bool"},
                    "score": {"type": "float", "min": 0.0, "max": 100.0},
                },
            },
            "count": {"type": "int", "min": 1, "max": 10},
        }
    )
    param_schema = Schema(
        {
            "mode": {"type": "enum", "values": ["low", "high"]},
        }
    )
    spec = DistributionSpec(
        {
            "meta": {
                "tag": {"weights": {"alpha": 1, "beta": 2}},
                "nested": [
                    {
                        "when": {"cfg.mode": "high"},
                        "then": {
                            "flag": True,
                            "score": {"truncnorm": {"mean": 85.0, "std": 5.0, "min": 60.0, "max": 100.0}},
                        },
                    },
                    {
                        "default": {
                            "flag": False,
                            "score": {"truncnorm": {"mean": 15.0, "std": 5.0, "min": 0.0, "max": 40.0}},
                        }
                    },
                ],
            },
            "count": {"truncnorm": {"mean": 5.0, "std": 2.0, "min": 1, "max": 10}},
        }
    )
    dist = Distribution(target_schema, spec, param_schemas={"cfg": param_schema})
    return target_schema, param_schema, dist


def test_seed_default_reproducibility_and_set_seed_reset() -> None:
    """Verify default seed=0, identical multi-batch streams, and set_seed replay."""
    _, param_schema, dist = _make_parameterized_bundle()
    high_cfg = {"cfg": Struct(param_schema, {"mode": "high"})}

    s_default = Sampler(dist)
    s_zero = Sampler(dist, seed=0)
    s_default.set_params(high_cfg)
    s_zero.set_params(high_cfg)

    batch_default = [s.to_dict() for s in s_default.sample_n(15)]
    batch_zero = [s.to_dict() for s in s_zero.sample_n(15)]
    assert batch_default == batch_zero

    # Multi-batch stream reproducibility and replay via set_seed.
    s1 = Sampler(dist, seed=42)
    s2 = Sampler(dist, seed=42)
    s1.set_params(high_cfg)
    s2.set_params(high_cfg)

    b1_first = [s.to_dict() for s in s1.sample_n(8)]
    b1_second = [s.to_dict() for s in s1.sample_n(7)]
    b2_first = [s.to_dict() for s in s2.sample_n(8)]
    b2_second = [s.to_dict() for s in s2.sample_n(7)]
    assert b1_first == b2_first
    assert b1_second == b2_second

    # Resetting s1 to seed=42 replays the exact initial sequence.
    s1.set_seed(42)
    assert [s.to_dict() for s in s1.sample_n(8)] == b1_first
    assert [s.to_dict() for s in s1.sample_n(7)] == b1_second

    # Different seed produces a different batch.
    s1.set_seed(43)
    assert [s.to_dict() for s in s1.sample_n(15)] != b1_first + b1_second


def test_sample_n_zero_preserves_rng_stream() -> None:
    """Verify sample_n(0) returns [] without advancing or corrupting the RNG stream."""
    schema = Schema({"x": {"type": "float", "min": 0.0, "max": 10.0}})
    spec = DistributionSpec({"x": {"truncnorm": {"mean": 5.0, "std": 1.0, "min": 0.0, "max": 10.0}}})
    dist = Distribution(schema, spec)

    s_ref = Sampler(dist, seed=77)
    s_with_zero = Sampler(dist, seed=77)

    assert s_with_zero.sample_n(0) == []
    assert [s.to_dict() for s in s_with_zero.sample_n(10)] == [
        s.to_dict() for s in s_ref.sample_n(10)
    ]


def test_multiple_samplers_sharing_distribution_are_isolated() -> None:
    """Verify multiple Sampler instances sharing one Distribution do not share RNG or param state."""
    _, param_schema, dist = _make_parameterized_bundle()
    high_cfg = {"cfg": Struct(param_schema, {"mode": "high"})}
    low_cfg = {"cfg": Struct(param_schema, {"mode": "low"})}

    s1 = Sampler(dist, seed=101)
    s2 = Sampler(dist, seed=101)
    s_ref = Sampler(dist, seed=101)

    s1.set_params(high_cfg)
    s2.set_params(low_cfg)
    s_ref.set_params(low_cfg)

    # Heavily advance and reseed s1; s2 must remain untouched.
    _ = s1.sample_n(50)
    s1.set_seed(999)
    _ = s1.sample_n(20)

    s2_out = [s.to_dict() for s in s2.sample_n(12)]
    ref_out = [s.to_dict() for s in s_ref.sample_n(12)]
    assert s2_out == ref_out
    assert all(item["meta"]["nested"]["flag"] is False for item in s2_out)


def test_parameter_switching_sequences_and_atomic_validation() -> None:
    """Verify unbound errors, parameter switching, atomic failure preservation, and dict isolation."""
    _, param_schema, dist = _make_parameterized_bundle()
    other_schema = Schema({"mode": {"type": "int", "min": 0, "max": 1}})

    sampler = Sampler(dist, seed=55)

    # Sampling before binding required parameters must raise.
    with pytest.raises((ValueError, RuntimeError, KeyError, TypeError)):
        sampler.sample_n(1)

    # Bind high mode using a mutable dict, then mutate the caller's dict.
    high_params = {"cfg": Struct(param_schema, {"mode": "high"})}
    sampler.set_params(high_params)
    high_params["cfg"] = Struct(param_schema, {"mode": "low"})
    high_params["extra"] = Struct(other_schema, {"mode": 1})

    batch_high = sampler.sample_n(10)
    assert all(s["meta"]["nested"]["flag"] is True for s in batch_high)
    assert all(60.0 <= s["meta"]["nested"]["score"] <= 100.0 for s in batch_high)

    # Invalid set_params calls (missing key, extra key, wrong schema) must fail without
    # corrupting the previously bound valid parameters.
    with pytest.raises((ValueError, KeyError, TypeError)):
        sampler.set_params({})
    with pytest.raises((ValueError, KeyError, TypeError)):
        sampler.set_params(
            {
                "cfg": Struct(param_schema, {"mode": "low"}),
                "extra": Struct(other_schema, {"mode": 0}),
            }
        )
    with pytest.raises((ValueError, TypeError)):
        sampler.set_params({"cfg": Struct(other_schema, {"mode": 0})})

    batch_still_high = sampler.sample_n(5)
    assert all(s["meta"]["nested"]["flag"] is True for s in batch_still_high)

    # Switch to low, then back to high.
    sampler.set_params({"cfg": Struct(param_schema, {"mode": "low"})})
    batch_low = sampler.sample_n(10)
    assert all(s["meta"]["nested"]["flag"] is False for s in batch_low)
    assert all(0.0 <= s["meta"]["nested"]["score"] <= 40.0 for s in batch_low)

    sampler.set_params({"cfg": Struct(param_schema, {"mode": "high"})})
    batch_high_again = sampler.sample_n(10)
    assert all(s["meta"]["nested"]["flag"] is True for s in batch_high_again)

    # Paramless distribution accepts empty set_params({}) and rejects non-empty dicts.
    simple_schema = Schema({"v": {"type": "int", "min": 0, "max": 5}})
    simple_dist = Distribution(simple_schema, DistributionSpec({"v": 3}))
    simple_sampler = Sampler(simple_dist, seed=0)
    simple_sampler.set_params({})
    assert [s["v"] for s in simple_sampler.sample_n(3)] == [3, 3, 3]
    with pytest.raises((ValueError, KeyError, TypeError)):
        simple_sampler.set_params({"cfg": Struct(param_schema, {"mode": "low"})})


def test_child_struct_schema_equality_with_schema_subtrees() -> None:
    """Verify nested child Structs expose .schema equal to corresponding Schema subtrees."""
    meta_def = {
        "tag": {"type": "enum", "values": ["alpha", "beta"]},
        "nested": {
            "flag": {"type": "bool"},
            "score": {"type": "float", "min": 0.0, "max": 100.0},
        },
    }
    nested_def = {
        "flag": {"type": "bool"},
        "score": {"type": "float", "min": 0.0, "max": 100.0},
    }
    target_schema, param_schema, dist = _make_parameterized_bundle()

    sampler = Sampler(dist, seed=11)
    sampler.set_params({"cfg": Struct(param_schema, {"mode": "high"})})
    sample = sampler.sample_n(1)[0]

    assert sample.schema == target_schema
    meta_child = sample["meta"]
    nested_child = meta_child["nested"]

    assert isinstance(meta_child, Struct)
    assert isinstance(nested_child, Struct)
    assert meta_child.schema == Schema(meta_def)
    assert nested_child.schema == Schema(nested_def)
    assert nested_child.to_dict() == sample.to_dict()["meta"]["nested"]


def test_deep_immutability_across_sampling_rounds() -> None:
    """Verify Struct immutability, defensive copying of inputs/to_dict(), and batch stability."""
    raw_schema_dict = {
        "group": {
            "leaf": {"type": "int", "min": 1, "max": 10},
        }
    }
    raw_spec_dict = {
        "group": {
            "leaf": {"weights": {1: 1, 5: 2, 10: 1}},
        }
    }
    schema = Schema(raw_schema_dict)
    spec = DistributionSpec(raw_spec_dict)

    # Mutate original input dicts after construction.
    raw_schema_dict["group"]["leaf"]["min"] = 999
    raw_schema_dict["injected"] = {"type": "bool"}
    raw_spec_dict["group"]["leaf"] = 10

    dist = Distribution(schema, spec)
    sampler = Sampler(dist, seed=314)

    batch_1 = sampler.sample_n(8)
    snapshot_1 = [s.to_dict() for s in batch_1]

    # Mutate exported dict (including nested sub-dict); Structs must not change.
    exported = batch_1[0].to_dict()
    exported["group"]["leaf"] = -999
    exported["extra"] = True
    assert batch_1[0].to_dict() == snapshot_1[0]

    # Direct item assignment, deletion, and attribute assignment on root and child Structs must fail.
    with pytest.raises(TypeError):
        batch_1[0]["group"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        batch_1[0]["group"]["leaf"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        del batch_1[0]["group"]  # type: ignore[attr-defined]
    with pytest.raises((AttributeError, TypeError)):
        batch_1[0].schema = schema  # type: ignore[misc]

    # Subsequent sampling rounds and reseeding must not alter previously returned Structs.
    sampler.set_seed(999)
    _ = sampler.sample_n(16)
    assert [s.to_dict() for s in batch_1] == snapshot_1
