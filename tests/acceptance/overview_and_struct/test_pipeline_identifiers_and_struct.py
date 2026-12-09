"""Acceptance tests for core 5-object pipeline, identifiers, paths, and Struct.

Traceability:
- design/Overview.md: Core objects and unidirectional pipeline (Schema,
  DistributionSpec, Distribution, Struct, Sampler), constructors, from_yaml.
- design/Overview.md: Identifier and path rules (reserved 'type', regex
  ^[A-Za-z_][A-Za-z0-9_]*$, dot-joined paths, <param_name>.<leaf_path>).
- design/schema.md: Tree structure conformance for valid instances.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

import stochstruct
from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct


STANDARD_ERRORS = (TypeError, ValueError, KeyError, RuntimeError)


class TestPublicExportsAndPipeline:
    """Traceability: design/Overview.md - Package name and five core objects."""

    def test_top_level_package_exports_five_core_objects(self) -> None:
        """design/Overview.md: Package 'stochstruct' exposes the 5 core classes."""
        for cls_name in (
            "Schema",
            "DistributionSpec",
            "Distribution",
            "Struct",
            "Sampler",
        ):
            assert hasattr(stochstruct, cls_name), f"Missing export {cls_name}"
            assert isinstance(getattr(stochstruct, cls_name), type)

    def test_unidirectional_five_object_pipeline_dict_and_yaml(
        self, tmp_path: Path
    ) -> None:
        """design/Overview.md: Full dict and YAML pipeline from Schema to Struct."""
        target_schema_dict: dict[str, Any] = {
            "count": {"type": "int", "min": 1, "max": 10},
            "geometry": {
                "radius": {"type": "float", "min": 0.5, "max": 20.0},
                "active": {"type": "bool"},
            },
        }
        param_schema_dict: dict[str, Any] = {
            "size": {
                "tier": {"type": "enum", "values": ["small", "large"]},
            }
        }
        dist_spec_dict: dict[str, Any] = {
            "count": {"weights": {2: 1, 5: 3}},
            "geometry": {
                "radius": [
                    {
                        "when": {"context.size.tier": "small"},
                        "then": {
                            "truncnorm": {
                                "mean": 2.0,
                                "std": 0.5,
                                "min": 0.5,
                                "max": 5.0,
                            }
                        },
                    },
                    {
                        "default": {
                            "truncnorm": {
                                "mean": 12.0,
                                "std": 1.0,
                                "min": 5.0,
                                "max": 20.0,
                            }
                        }
                    },
                ],
                "active": True,
            },
        }
        param_instance_dict: dict[str, Any] = {"size": {"tier": "small"}}

        # Write YAML fixtures and load with both Path and str filenames.
        schema_yaml = tmp_path / "target_schema.yaml"
        param_schema_yaml = tmp_path / "context_schema.yaml"
        spec_yaml = tmp_path / "dist_spec.yaml"
        param_yaml = tmp_path / "context_data.yaml"

        for file_path, payload in (
            (schema_yaml, target_schema_dict),
            (param_schema_yaml, param_schema_dict),
            (spec_yaml, dist_spec_dict),
            (param_yaml, param_instance_dict),
        ):
            file_path.write_text(
                yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
            )

        schema_from_dict = Schema(target_schema_dict)
        schema_from_path = Schema.from_yaml(schema_yaml)
        schema_from_str = Schema.from_yaml(str(schema_yaml))
        assert schema_from_dict == schema_from_path == schema_from_str

        ctx_schema = Schema.from_yaml(param_schema_yaml)
        spec_from_yaml = DistributionSpec.from_yaml(str(spec_yaml))
        dist = Distribution(
            schema_from_path,
            spec_from_yaml,
            param_schemas={"context": ctx_schema},
        )

        ctx_struct = Struct.from_yaml(ctx_schema, param_yaml)
        assert ctx_struct["size"]["tier"] == "small"
        assert ctx_struct.schema == ctx_schema
        assert ctx_struct.to_dict() == param_instance_dict

        sampler = Sampler(dist, seed=17)
        sampler.set_params({"context": ctx_struct})
        outputs = sampler.sample_n(8)

        assert isinstance(outputs, list)
        assert len(outputs) == 8
        for item in outputs:
            assert isinstance(item, Struct)
            assert item.schema == schema_from_path
            assert item["count"] in (2, 5)
            assert 0.5 <= item["geometry"]["radius"] <= 5.0
            assert item["geometry"]["active"] is True

            # Round-trip sampled output through YAML back into Struct.
            out_yaml = tmp_path / "sampled_out.yaml"
            out_yaml.write_text(
                yaml.safe_dump(item.to_dict(), sort_keys=False),
                encoding="utf-8",
            )
            reloaded = Struct.from_yaml(schema_from_path, str(out_yaml))
            assert reloaded.to_dict() == item.to_dict()


class TestIdentifierAndPathRules:
    """Traceability: design/Overview.md - Identifier and path rules."""

    @pytest.mark.parametrize(
        "ident",
        [
            "a",
            "Z",
            "_",
            "_0",
            "field_1",
            "CamelCase_99",
            "Type",
            "TYPE",
            "types",
            "type_1",
            "_type",
        ],
    )
    def test_valid_identifiers_accepted_across_groups_leaves_and_params(
        self, ident: str
    ) -> None:
        """design/Overview.md: Valid identifiers match ^[A-Za-z_][A-Za-z0-9_]*$ != 'type'."""
        # Valid as Schema group name and leaf name.
        target_schema = Schema({ident: {ident: {"type": "bool"}}})
        param_schema = Schema({ident: {"type": "bool"}})
        spec = DistributionSpec(
            {
                ident: {
                    ident: [
                        {"when": {f"{ident}.{ident}": True}, "then": True},
                        {"default": False},
                    ]
                }
            }
        )
        dist = Distribution(
            target_schema, spec, param_schemas={ident: param_schema}
        )
        sampler = Sampler(dist, seed=0)
        sampler.set_params({ident: Struct(param_schema, {ident: True})})
        sample = sampler.sample_n(1)[0]
        assert sample[ident][ident] is True

    @pytest.mark.parametrize(
        "bad_ident",
        [
            "type",
            "",
            "0",
            "9field",
            "a-b",
            "a.b",
            "a b",
            "a/b",
            "a$b",
            "valid\n",
            "\u5b57\u6bb5",
            "caf\u00e9",
            "\u212a",  # Kelvin sign (Unicode, outside ASCII A-Z)
        ],
    )
    def test_invalid_identifiers_rejected_in_schema_and_param_schemas(
        self, bad_ident: str
    ) -> None:
        """design/Overview.md: Reserved 'type' and non-matching identifiers fail."""
        # Rejected as root field name (leaf).
        with pytest.raises(STANDARD_ERRORS):
            Schema({bad_ident: {"type": "bool"}})

        # Rejected as internal group name.
        with pytest.raises(STANDARD_ERRORS):
            Schema({bad_ident: {"inner": {"type": "bool"}}})

        # Rejected as nested leaf name.
        with pytest.raises(STANDARD_ERRORS):
            Schema({"outer": {bad_ident: {"type": "bool"}}})

        # Rejected as param_schemas parameter binding name.
        valid_schema = Schema({"flag": {"type": "bool"}})
        valid_spec = DistributionSpec({"flag": True})
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                valid_schema,
                valid_spec,
                param_schemas={bad_ident: valid_schema},
            )

    @pytest.mark.parametrize("non_str_key", [1, None, True, ("a",), 3.14])
    def test_non_string_identifiers_rejected(self, non_str_key: object) -> None:
        """design/Overview.md: Non-string keys are rejected in Schema and param_schemas."""
        with pytest.raises(STANDARD_ERRORS):
            Schema({non_str_key: {"type": "bool"}})  # type: ignore[dict-item]

        valid_schema = Schema({"flag": {"type": "bool"}})
        valid_spec = DistributionSpec({"flag": True})
        with pytest.raises(STANDARD_ERRORS):
            Distribution(
                valid_schema,
                valid_spec,
                param_schemas={non_str_key: valid_schema},  # type: ignore[dict-item]
            )

    def test_external_parameter_multi_segment_dot_path_addressing(self) -> None:
        """design/Overview.md: External param paths use <param_name>.<leaf_path>."""
        target = Schema({"out": {"type": "int", "min": 0, "max": 10}})
        ctx_schema = Schema(
            {
                "level1": {
                    "level2": {
                        "tier": {"type": "enum", "values": ["low", "high"]}
                    }
                }
            }
        )
        spec = DistributionSpec(
            {
                "out": [
                    {"when": {"context.level1.level2.tier": "high"}, "then": 9},
                    {"default": 1},
                ]
            }
        )
        dist = Distribution(target, spec, param_schemas={"context": ctx_schema})
        sampler = Sampler(dist)

        sampler.set_params(
            {"context": Struct(ctx_schema, {"level1": {"level2": {"tier": "high"}}})}
        )
        assert sampler.sample_n(1)[0]["out"] == 9

        sampler.set_params(
            {"context": Struct(ctx_schema, {"level1": {"level2": {"tier": "low"}}})}
        )
        assert sampler.sample_n(1)[0]["out"] == 1


class TestStructContracts:
    """Traceability: design/Overview.md & design/schema.md - Struct entity rules."""

    def _build_schema(self) -> Schema:
        return Schema(
            {
                "object_count": {"type": "int", "min": 1, "max": 12},
                "appearance": {
                    "palette": {
                        "type": "enum",
                        "values": ["warm", "cool", "\u4e2d\u6027"],
                    },
                    "visible": {"type": "bool"},
                },
                "geometry": {
                    "transform": {
                        "radius": {"type": "float", "min": 0.5, "max": 50.0},
                    }
                },
            }
        )

    def _valid_payload(self) -> dict[str, Any]:
        return {
            "object_count": 6,
            "appearance": {
                "palette": "\u4e2d\u6027",
                "visible": False,
            },
            "geometry": {
                "transform": {
                    "radius": 12.25,
                }
            },
        }

    def test_hierarchical_indexing_child_struct_schema_and_to_dict(self) -> None:
        """design/Overview.md: Read-only hierarchical indexing, .schema, and .to_dict()."""
        schema = self._build_schema()
        payload = self._valid_payload()
        s = Struct(schema, payload)

        assert s.schema == schema
        assert s["object_count"] == 6
        assert type(s["object_count"]) is int

        # Intermediate group indexing returns child Struct bound to child Schema.
        appearance = s["appearance"]
        assert isinstance(appearance, Struct)
        assert appearance.schema == Schema(
            {
                "palette": {
                    "type": "enum",
                    "values": ["warm", "cool", "\u4e2d\u6027"],
                },
                "visible": {"type": "bool"},
            }
        )
        assert appearance["palette"] == "\u4e2d\u6027"
        assert appearance["visible"] is False
        assert appearance.to_dict() == payload["appearance"]

        # Multi-level nested group indexing.
        geometry = s["geometry"]
        transform = geometry["transform"]
        assert isinstance(geometry, Struct)
        assert isinstance(transform, Struct)
        assert transform.schema == Schema(
            {"radius": {"type": "float", "min": 0.5, "max": 50.0}}
        )
        assert s["geometry"]["transform"]["radius"] == 12.25

        exported = s.to_dict()
        assert type(exported) is dict
        assert type(exported["appearance"]) is dict
        assert type(exported["geometry"]) is dict
        assert type(exported["geometry"]["transform"]) is dict
        assert exported == payload

    def test_read_only_immutability_and_defensive_copy_isolation(self) -> None:
        """design/Overview.md: Struct supports read-only access and isolates native dicts."""
        schema = self._build_schema()
        source = self._valid_payload()
        s = Struct(schema, source)

        # Mutating caller dict after construction must not alter Struct.
        source["object_count"] = 1
        source["appearance"]["visible"] = True
        source["geometry"]["transform"]["radius"] = 0.5
        assert s["object_count"] == 6
        assert s["appearance"]["visible"] is False
        assert s["geometry"]["transform"]["radius"] == 12.25

        # Mutating exported dict must not alter Struct.
        out = s.to_dict()
        out["object_count"] = 12
        out["appearance"]["palette"] = "warm"
        out["geometry"]["transform"]["radius"] = 50.0
        assert s.to_dict() == self._valid_payload()

        # Item assignment, item deletion, and attribute mutation must fail.
        with pytest.raises((TypeError, AttributeError)):
            s["object_count"] = 3  # type: ignore[index]
        with pytest.raises((TypeError, AttributeError)):
            del s["object_count"]  # type: ignore[attr-defined]
        with pytest.raises((TypeError, AttributeError)):
            s["appearance"]["visible"] = True  # type: ignore[index]
        with pytest.raises((TypeError, AttributeError)):
            s.schema = schema  # type: ignore[misc]
        with pytest.raises((TypeError, AttributeError)):
            s.new_field = 123  # type: ignore[attr-defined]

    def test_struct_topology_and_lookup_errors(self, tmp_path: Path) -> None:
        """design/schema.md: Valid instance must match Schema topology, keys, and domains."""
        schema = self._build_schema()
        base = self._valid_payload()

        # Unknown key access fails.
        s = Struct(schema, base)
        for missing_key in ("missing", "", "geometry.transform", 0, None):
            with pytest.raises(STANDARD_ERRORS):
                _ = s[missing_key]  # type: ignore[index]

        # Missing root key.
        missing_root = dict(base)
        del missing_root["object_count"]
        with pytest.raises(STANDARD_ERRORS):
            Struct(schema, missing_root)

        # Extra root key.
        extra_root = dict(base, unexpected=1)
        with pytest.raises(STANDARD_ERRORS):
            Struct(schema, extra_root)

        # Missing nested key.
        bad_nested = self._valid_payload()
        del bad_nested["appearance"]["visible"]
        with pytest.raises(STANDARD_ERRORS):
            Struct(schema, bad_nested)

        # Extra nested key.
        extra_nested = self._valid_payload()
        extra_nested["geometry"]["transform"]["extra"] = 1.0
        with pytest.raises(STANDARD_ERRORS):
            Struct(schema, extra_nested)

        # Scalar at group position / dict at leaf position.
        group_as_scalar = self._valid_payload()
        group_as_scalar["appearance"] = "warm"
        with pytest.raises(STANDARD_ERRORS):
            Struct(schema, group_as_scalar)

        leaf_as_dict = self._valid_payload()
        leaf_as_dict["object_count"] = {"nested": 1}
        with pytest.raises(STANDARD_ERRORS):
            Struct(schema, leaf_as_dict)

        # Non-mapping YAML file rejected by Struct.from_yaml.
        bad_yaml = tmp_path / "not_mapping.yaml"
        bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(STANDARD_ERRORS):
            Struct.from_yaml(schema, bad_yaml)
