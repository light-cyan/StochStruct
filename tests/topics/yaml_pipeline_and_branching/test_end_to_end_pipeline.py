"""End-to-end YAML pipeline and multi-level conditional branching tests."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import pytest
import yaml

from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct


DESIGN_SCHEMA_YAML = """\
object_count:
  type: int
  min: 1
  max: 12
appearance:
  palette:
    type: enum
    values: [warm, cool, neutral]
  priority:
    type: enum
    values: [1, 2, 3]
  scale_factor:
    type: enum
    values: [0.25, 0.5, 1.0, 2.0]
  visible:
    type: bool
geometry:
  radius:
    type: float
    min: 0.5
    max: 50.0
  offset_x:
    type: float
"""

DESIGN_CONTEXT_SCHEMA_YAML = """\
size:
  tier:
    type: enum
    values: [small, medium, large]
"""

DESIGN_ENV_SCHEMA_YAML = """\
temperature:
  type: float
indoor:
  type: bool
"""

DESIGN_DISTRIBUTION_YAML = """\
object_count:
  truncnorm:
    mean: 6.0
    std: 2.0
    min: 1
    max: 12
appearance:
  palette:
    weights:
      warm: 3
      cool: 2
      neutral: 1
  priority:
    weights:
      1: 5
      2: 3
      3: 1
  scale_factor:
    weights:
      0.5: 1
      1.0: 3
      2.0: 1
  visible: true
geometry:
  radius:
    - when:
        any:
          - context.size.tier: small
          - all:
              - env.temperature: { max: 5.0 }
              - env.indoor: false
      then:
        truncnorm: { mean: 5.0, std: 1.5, min: 0.5, max: 10.0 }
    - when:
        all:
          - context.size.tier: large
          - env.temperature: { min: 25.0 }
      then:
        truncnorm: { mean: 30.0, std: 5.0, min: 10.0, max: 50.0 }
    - default:
        truncnorm: { mean: 15.0, std: 3.0, min: 0.5, max: 50.0 }
  offset_x:
    truncnorm:
      mean: 0.0
      std: 4.0
"""


def _write_text(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def _build_design_example_from_yaml(
    tmp_path: Path,
) -> tuple[Schema, Schema, Schema, Distribution]:
    target_schema = Schema.from_yaml(_write_text(tmp_path / "target_schema.yaml", DESIGN_SCHEMA_YAML))
    context_schema = Schema.from_yaml(
        _write_text(tmp_path / "context_schema.yaml", DESIGN_CONTEXT_SCHEMA_YAML)
    )
    env_schema = Schema.from_yaml(_write_text(tmp_path / "env_schema.yaml", DESIGN_ENV_SCHEMA_YAML))
    spec = DistributionSpec.from_yaml(_write_text(tmp_path / "dist.yaml", DESIGN_DISTRIBUTION_YAML))
    dist = Distribution(
        target_schema,
        spec,
        param_schemas={"context": context_schema, "env": env_schema},
    )
    return target_schema, context_schema, env_schema, dist


def test_full_yaml_file_to_file_roundtrip(tmp_path: Path) -> None:
    """Verify Schema/DistributionSpec/Struct YAML loading, sampling, export, and reload."""
    target_schema, context_schema, env_schema, dist = _build_design_example_from_yaml(tmp_path)

    context_yaml = _write_text(
        tmp_path / "context_param.yaml",
        "size:\n  tier: large\n",
    )
    env_yaml = _write_text(
        tmp_path / "env_param.yaml",
        "temperature: 28.5\nindoor: true\n",
    )
    context_struct = Struct.from_yaml(context_schema, context_yaml)
    env_struct = Struct.from_yaml(env_schema, env_yaml)

    sampler = Sampler(dist, seed=123)
    sampler.set_params({"context": context_struct, "env": env_struct})
    samples = sampler.sample_n(12)

    assert len(samples) == 12

    export_dir = tmp_path / "exported"
    export_dir.mkdir()
    for idx, sample in enumerate(samples):
        assert sample.schema == target_schema
        exported_dict = sample.to_dict()

        out_path = export_dir / f"sample_{idx}.yaml"
        out_path.write_text(yaml.safe_dump(exported_dict, sort_keys=False), encoding="utf-8")

        reloaded = Struct.from_yaml(target_schema, out_path)
        assert reloaded.schema == target_schema
        assert reloaded.to_dict() == exported_dict
        assert type(reloaded["object_count"]) is int
        assert type(reloaded["appearance"]["palette"]) is str
        assert type(reloaded["appearance"]["priority"]) is int
        assert type(reloaded["appearance"]["scale_factor"]) is float
        assert type(reloaded["appearance"]["visible"]) is bool
        assert type(reloaded["geometry"]["radius"]) is float
        assert type(reloaded["geometry"]["offset_x"]) is float


def test_yaml_unicode_enum_roundtrip(tmp_path: Path) -> None:
    """Verify non-ASCII enum strings round-trip cleanly through YAML files."""
    warm = "\u6e29\u6696"
    cool = "\u51b7\u8272"
    schema_path = _write_text(
        tmp_path / "unicode_schema.yaml",
        yaml.safe_dump(
            {"label": {"type": "enum", "values": [warm, cool]}},
            allow_unicode=True,
            sort_keys=False,
        ),
    )
    dist_path = _write_text(
        tmp_path / "unicode_dist.yaml",
        yaml.safe_dump(
            {"label": {"weights": {warm: 3, cool: 1}}},
            allow_unicode=True,
            sort_keys=False,
        ),
    )

    schema = Schema.from_yaml(schema_path)
    spec = DistributionSpec.from_yaml(dist_path)
    sampler = Sampler(Distribution(schema, spec), seed=7)
    samples = sampler.sample_n(8)

    counts = Counter(s["label"] for s in samples)
    assert counts == {warm: 6, cool: 2}

    out_path = tmp_path / "unicode_sample.yaml"
    out_path.write_text(
        yaml.safe_dump(samples[0].to_dict(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    reloaded = Struct.from_yaml(schema, out_path)
    assert reloaded["label"] == samples[0]["label"]


@pytest.mark.parametrize(
    ("tier", "temperature", "indoor", "expected_min", "expected_max", "expected_mean"),
    [
        # Branch 1 via context.size.tier == small
        ("small", 35.0, True, 0.5, 10.0, 5.0),
        # Branch 1 via env.temperature <= 5.0 AND env.indoor == False (inclusive boundary 5.0)
        ("large", 5.0, False, 0.5, 10.0, 5.0),
        # Branch 2 via context.size.tier == large AND env.temperature >= 25.0 (inclusive boundary 25.0)
        ("large", 25.0, True, 10.0, 50.0, 30.0),
        # Default when tier == medium and indoor == True even at low temperature
        ("medium", -5.0, True, 0.5, 50.0, 15.0),
        # Default when tier == large but temperature is strictly below 25.0 and strictly above 5.0
        ("large", 5.001, False, 0.5, 50.0, 15.0),
    ],
)
def test_design_example_all_branches_and_leaf_domains(
    tmp_path: Path,
    tier: str,
    temperature: float,
    indoor: bool,
    expected_min: float,
    expected_max: float,
    expected_mean: float,
) -> None:
    """Verify the combined design/schema.md + design/distribution.md example end-to-end."""
    _, context_schema, env_schema, dist = _build_design_example_from_yaml(tmp_path)

    sampler = Sampler(dist, seed=2025)
    sampler.set_params(
        {
            "context": Struct(context_schema, {"size": {"tier": tier}}),
            "env": Struct(env_schema, {"temperature": temperature, "indoor": indoor}),
        }
    )

    n = 90
    samples = sampler.sample_n(n)
    assert len(samples) == n

    palette_counts: Counter[str] = Counter()
    priority_counts: Counter[int] = Counter()
    scale_counts: Counter[float] = Counter()
    radii: list[float] = []

    for sample in samples:
        obj_count = sample["object_count"]
        assert type(obj_count) is int
        assert 1 <= obj_count <= 12

        palette = sample["appearance"]["palette"]
        assert type(palette) is str
        palette_counts[palette] += 1

        priority = sample["appearance"]["priority"]
        assert type(priority) is int
        priority_counts[priority] += 1

        scale = sample["appearance"]["scale_factor"]
        assert type(scale) is float
        scale_counts[scale] += 1

        assert sample["appearance"]["visible"] is True

        radius = sample["geometry"]["radius"]
        assert type(radius) is float and math.isfinite(radius)
        assert expected_min <= radius <= expected_max
        radii.append(radius)

        offset_x = sample["geometry"]["offset_x"]
        assert type(offset_x) is float and math.isfinite(offset_x)

    # Exact integer quotas for n=90:
    # palette weights 3:2:1 -> 45, 30, 15
    assert palette_counts == {"warm": 45, "cool": 30, "neutral": 15}
    # priority weights 5:3:1 -> 50, 30, 10
    assert priority_counts == {1: 50, 2: 30, 3: 10}
    # scale_factor weights 1:3:1 -> 18, 54, 18 (0.25 omitted -> never sampled)
    assert scale_counts == {0.5: 18, 1.0: 54, 2.0: 18}

    mean_radius = sum(radii) / len(radii)
    assert abs(mean_radius - expected_mean) < 1.0


def test_deep_multilevel_group_and_leaf_branching() -> None:
    """Verify nested group/subgroup/leaf when/then/default with all/any/not/exact/range predicates."""
    target_schema = Schema(
        {
            "scene": {
                "lighting": {
                    "mode": {"type": "enum", "values": ["day", "dusk", "night"]},
                    "intensity": {"type": "float", "min": 0.0, "max": 100.0},
                },
                "props": {
                    "count": {"type": "int", "min": 0, "max": 20},
                    "enabled": {"type": "bool"},
                },
            }
        }
    )

    cfg_schema = Schema(
        {
            "flags": {
                "override": {"type": "bool"},
                "quality": {"type": "enum", "values": ["low", "mid", "high"]},
                "version": {"type": "enum", "values": [1, 2, 3]},
                "ratio": {"type": "enum", "values": [0.5, 1.5]},
            },
            "metrics": {
                "level": {"type": "int", "min": 0, "max": 10},
                "load": {"type": "float", "min": 0.0, "max": 1.0},
            },
        }
    )

    spec = DistributionSpec(
        {
            "scene": [
                # Group-level branch 1: exact bool + not(any(...))
                {
                    "when": {
                        "all": [
                            {"cfg.flags.override": True},
                            {
                                "not": {
                                    "any": [
                                        {"cfg.flags.quality": "low"},
                                        {"cfg.metrics.level": {"max": 2}},
                                    ]
                                }
                            },
                        ]
                    },
                    "then": {
                        "lighting": {
                            "mode": "day",
                            "intensity": 95.0,
                        },
                        "props": [
                            # Nested subgroup branch inside a group-level `then`
                            {
                                "when": {"cfg.flags.version": 3},
                                "then": {"count": 18, "enabled": True},
                            },
                            {
                                "default": {"count": 12, "enabled": False},
                            },
                        ],
                    },
                },
                # Group-level branch 2: closed [min, max] range on int and float + exact float enum
                {
                    "when": {
                        "all": [
                            {"cfg.metrics.level": {"min": 4, "max": 6}},
                            {"cfg.metrics.load": {"min": 0.25, "max": 0.75}},
                            {"cfg.flags.ratio": 1.5},
                        ]
                    },
                    "then": {
                        "lighting": [
                            # Nested subgroup branch with `not` wrapping a range predicate
                            {
                                "when": {"not": {"cfg.metrics.load": {"min": 0.6}}},
                                "then": {"mode": "dusk", "intensity": 40.0},
                            },
                            {
                                "default": {"mode": "dusk", "intensity": 60.0},
                            },
                        ],
                        "props": {
                            # Leaf-level conditional branch with exact int and exact float match
                            "count": [
                                {"when": {"cfg.metrics.level": 5}, "then": 5},
                                {"default": 10},
                            ],
                            "enabled": [
                                {"when": {"cfg.metrics.load": 0.5}, "then": True},
                                {"default": False},
                            ],
                        },
                    },
                },
                # Group-level default
                {
                    "default": {
                        "lighting": {"mode": "night", "intensity": 5.0},
                        "props": {"count": 1, "enabled": False},
                    }
                },
            ]
        }
    )

    dist = Distribution(target_schema, spec, param_schemas={"cfg": cfg_schema})
    sampler = Sampler(dist, seed=0)

    def _run(
        *,
        override: bool = False,
        quality: str = "mid",
        version: int = 1,
        ratio: float = 0.5,
        level: int = 5,
        load: float = 0.5,
    ) -> dict:
        cfg = Struct(
            cfg_schema,
            {
                "flags": {
                    "override": override,
                    "quality": quality,
                    "version": version,
                    "ratio": ratio,
                },
                "metrics": {"level": level, "load": load},
            },
        )
        sampler.set_params({"cfg": cfg})
        return sampler.sample_n(1)[0].to_dict()

    # Branch 1 -> nested props branch (version == 3)
    assert _run(override=True, quality="high", version=3, level=3) == {
        "scene": {
            "lighting": {"mode": "day", "intensity": 95.0},
            "props": {"count": 18, "enabled": True},
        }
    }

    # Branch 1 -> nested props default (version != 3), also first-match-wins even if branch 2 matches
    assert _run(override=True, quality="mid", version=2, ratio=1.5, level=5, load=0.5) == {
        "scene": {
            "lighting": {"mode": "day", "intensity": 95.0},
            "props": {"count": 12, "enabled": False},
        }
    }

    # Branch 1 rejected by `not(any(...))` when level == 2 (inclusive max: 2) -> falls to default
    assert _run(override=True, quality="high", version=3, level=2) == {
        "scene": {
            "lighting": {"mode": "night", "intensity": 5.0},
            "props": {"count": 1, "enabled": False},
        }
    }

    # Branch 2 -> nested lighting `not(load >= 0.6)` true at load=0.5, exact leaf matches on level=5 & load=0.5
    assert _run(override=False, ratio=1.5, level=5, load=0.5) == {
        "scene": {
            "lighting": {"mode": "dusk", "intensity": 40.0},
            "props": {"count": 5, "enabled": True},
        }
    }

    # Branch 2 -> inclusive boundaries level=4, load=0.75 -> nested lighting default (load >= 0.6)
    assert _run(override=False, ratio=1.5, level=4, load=0.75) == {
        "scene": {
            "lighting": {"mode": "dusk", "intensity": 60.0},
            "props": {"count": 10, "enabled": False},
        }
    }

    # Branch 2 -> inclusive upper boundary level=6, lower boundary load=0.25
    assert _run(override=False, ratio=1.5, level=6, load=0.25) == {
        "scene": {
            "lighting": {"mode": "dusk", "intensity": 40.0},
            "props": {"count": 10, "enabled": False},
        }
    }

    # Outside Branch 2 range (level=7) -> group-level default
    assert _run(override=False, ratio=1.5, level=7, load=0.5) == {
        "scene": {
            "lighting": {"mode": "night", "intensity": 5.0},
            "props": {"count": 1, "enabled": False},
        }
    }
