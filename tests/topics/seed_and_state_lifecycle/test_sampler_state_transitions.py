"""Cross-module Sampler stream continuity, multi-instance isolation, and immutability tests."""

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
                            "score": {
                                "truncnorm": {
                                    "mean": 85.0,
                                    "std": 5.0,
                                    "min": 60.0,
                                    "max": 100.0,
                                }
                            },
                        },
                    },
                    {
                        "default": {
                            "flag": False,
                            "score": {
                                "truncnorm": {
                                    "mean": 15.0,
                                    "std": 5.0,
                                    "min": 0.0,
                                    "max": 40.0,
                                }
                            },
                        }
                    },
                ],
            },
            "count": {"truncnorm": {"mean": 5.0, "std": 2.0, "min": 1, "max": 10}},
        }
    )
    dist = Distribution(target_schema, spec, param_schemas={"cfg": param_schema})
    return target_schema, param_schema, dist


def test_multibatch_stream_continuity_and_reseed_across_param_switches() -> None:
    """Verify multi-batch RNG stream continuity across parameter switches and full replay via set_seed."""
    _, param_schema, dist = _make_parameterized_bundle()
    high_cfg = {"cfg": Struct(param_schema, {"mode": "high"})}
    low_cfg = {"cfg": Struct(param_schema, {"mode": "low"})}

    s1 = Sampler(dist, seed=42)
    s2 = Sampler(dist, seed=42)

    s1.set_params(high_cfg)
    s2.set_params(high_cfg)
    b1_high = [s.to_dict() for s in s1.sample_n(8)]
    assert [s.to_dict() for s in s2.sample_n(8)] == b1_high
    assert all(
        row["meta"]["nested"]["flag"] is True
        and 60.0 <= row["meta"]["nested"]["score"] <= 100.0
        for row in b1_high
    )

    s1.set_params(low_cfg)
    s2.set_params(low_cfg)
    b1_low = [s.to_dict() for s in s1.sample_n(7)]
    assert [s.to_dict() for s in s2.sample_n(7)] == b1_low
    assert all(
        row["meta"]["nested"]["flag"] is False
        and 0.0 <= row["meta"]["nested"]["score"] <= 40.0
        for row in b1_low
    )

    # Resetting seed replays the exact multi-batch sequence under the same parameter schedule.
    s1.set_seed(42)
    s1.set_params(high_cfg)
    assert [s.to_dict() for s in s1.sample_n(8)] == b1_high
    s1.set_params(low_cfg)
    assert [s.to_dict() for s in s1.sample_n(7)] == b1_low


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

    _ = s1.sample_n(50)
    s1.set_seed(999)
    _ = s1.sample_n(20)

    s2_out = [s.to_dict() for s in s2.sample_n(12)]
    ref_out = [s.to_dict() for s in s_ref.sample_n(12)]
    assert s2_out == ref_out
    assert all(item["meta"]["nested"]["flag"] is False for item in s2_out)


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

    raw_schema_dict["group"]["leaf"]["min"] = 999
    raw_schema_dict["injected"] = {"type": "bool"}
    raw_spec_dict["group"]["leaf"] = 10

    dist = Distribution(schema, spec)
    sampler = Sampler(dist, seed=314)

    batch_1 = sampler.sample_n(8)
    snapshot_1 = [s.to_dict() for s in batch_1]

    exported = batch_1[0].to_dict()
    exported["group"]["leaf"] = -999
    exported["extra"] = True
    assert batch_1[0].to_dict() == snapshot_1[0]

    with pytest.raises(TypeError):
        batch_1[0]["group"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        batch_1[0]["group"]["leaf"] = 2  # type: ignore[index]
    with pytest.raises(TypeError):
        del batch_1[0]["group"]  # type: ignore[attr-defined]
    with pytest.raises((AttributeError, TypeError)):
        batch_1[0].schema = schema  # type: ignore[misc]

    sampler.set_seed(999)
    _ = sampler.sample_n(16)
    assert [s.to_dict() for s in batch_1] == snapshot_1
