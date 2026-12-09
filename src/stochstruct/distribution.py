"""Distribution specification wrapper, static compilation, and leaf resolution."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import math
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from stochstruct._common import (
    load_yaml_dict,
    parse_optional_int_bounds,
    validate_exact_keys,
    validate_finite_real,
    validate_str_dict,
)
from stochstruct.algorithms import (
    ceil_to_float,
    floor_to_float,
    normal_cdf,
    normal_inv_cdf,
)
from stochstruct.predicate import Predicate, compile_predicate
from stochstruct.schema import (
    BoolLeaf,
    EnumLeaf,
    FloatLeaf,
    GroupNode,
    IntLeaf,
    LeafNode,
    Schema,
    merge_param_schemas,
)

if TYPE_CHECKING:
    from stochstruct.struct import Struct


@dataclass(frozen=True)
class ConstantSpec:
    """Compiled scalar constant leaf distribution."""

    value: bool | str | int | float


@dataclass(frozen=True)
class WeightsSpec:
    """Compiled discrete weighted leaf distribution with normalized probabilities."""

    candidates: tuple[Any, ...]
    probs: tuple[float, ...]


@dataclass(frozen=True)
class IntTruncNormSpec:
    """Compiled truncated normal leaf distribution for int leaves."""

    mean: float
    std: float
    cdf_a: float
    cdf_b: float
    min_bound: int | None
    max_bound: int | None


@dataclass(frozen=True)
class FloatTruncNormSpec:
    """Compiled truncated normal leaf distribution for float leaves."""

    mean: float
    std: float
    cdf_a: float
    cdf_b: float
    min_bound: float | None
    max_bound: float | None


CompiledLeafSpec = (
    ConstantSpec | WeightsSpec | IntTruncNormSpec | FloatTruncNormSpec
)


@dataclass(frozen=True)
class GroupDistNode:
    """Compiled internal group distribution node ordered to match Schema."""

    children: tuple[tuple[str, DistNode], ...]


@dataclass(frozen=True)
class BranchDistNode:
    """Compiled conditional branch distribution node."""

    branches: tuple[tuple[Predicate, DistNode], ...]
    default: DistNode


DistNode = GroupDistNode | BranchDistNode | CompiledLeafSpec


class DistributionSpec:
    """Encapsulated raw distribution specification tree."""

    __slots__ = ("_data",)

    _data: dict[str, Any]

    def __init__(self, data: dict[str, Any]) -> None:
        if type(data) is not dict:
            raise TypeError(
                f"DistributionSpec data must be dict, got {type(data).__name__}"
            )
        self._data = copy.deepcopy(data)

    @classmethod
    def from_yaml(cls, filename: str | os.PathLike[str]) -> DistributionSpec:
        """Load a DistributionSpec from a UTF-8 YAML file."""
        return cls(load_yaml_dict(filename))


def _standardized_cdf(bound: float, mean_f: float, std_f: float) -> float:
    """Evaluate Phi((bound - mean_f) / std_f) without intermediate subtraction overflow."""
    if math.isinf(bound):
        return 0.0 if bound < 0.0 else 1.0
    diff = bound - mean_f
    z = diff / std_f if math.isfinite(diff) else (bound / std_f - mean_f / std_f)
    return normal_cdf(z)


def _validate_schema_bounds(
    schema_node: IntLeaf | FloatLeaf,
    raw_min: int | float | None,
    raw_max: int | float | None,
    label: str,
    path: str,
) -> None:
    """Verify that truncnorm [min, max] lies within the Schema leaf bounds."""
    if schema_node.min_bound is not None and (
        raw_min is None or raw_min < schema_node.min_bound
    ):
        raise ValueError(
            f"{label} 'min' ({raw_min!r}) at {path!r} violates "
            f"schema min ({schema_node.min_bound})"
        )
    if schema_node.max_bound is not None and (
        raw_max is None or raw_max > schema_node.max_bound
    ):
        raise ValueError(
            f"{label} 'max' ({raw_max!r}) at {path!r} violates "
            f"schema max ({schema_node.max_bound})"
        )


def _compile_truncnorm_cdfs(
    a: float,
    b: float,
    mean_f: float,
    std_f: float,
    has_min: bool,
    has_max: bool,
    path: str,
) -> tuple[float, float]:
    """Compute endpoint CDFs and verify positive float64 mass and finite support."""
    cdf_a = _standardized_cdf(a, mean_f, std_f)
    cdf_b = _standardized_cdf(b, mean_f, std_f)
    if not (cdf_b - cdf_a > 0.0):
        raise ValueError(
            f"truncnorm interval at {path!r} has zero probability mass in float64"
        )
    if not has_min:
        z_lo = mean_f + std_f * normal_inv_cdf(cdf_a)
        if not math.isfinite(z_lo):
            raise ValueError(
                f"truncnorm parameters at {path!r} overflow float64 on unbounded lower side"
            )
    if not has_max:
        p_hi = max(cdf_b, cdf_a + (cdf_b - cdf_a))
        z_hi = mean_f + std_f * normal_inv_cdf(p_hi)
        if not math.isfinite(z_hi):
            raise ValueError(
                f"truncnorm parameters at {path!r} overflow float64 on unbounded upper side"
            )
    return cdf_a, cdf_b


def _compile_weights(
    schema_node: LeafNode, raw_weights: Any, path: str
) -> WeightsSpec:
    """Validate and compile a weights primitive for bool, enum, or int leaves."""
    if not isinstance(schema_node, (BoolLeaf, EnumLeaf, IntLeaf)):
        raise ValueError(
            f"'weights' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    if type(raw_weights) is not dict:
        raise TypeError(
            f"'weights' mapping at {path!r} must be dict, got {type(raw_weights).__name__}"
        )
    if len(raw_weights) == 0:
        raise ValueError(f"'weights' mapping at {path!r} must be non-empty")

    positive_candidates: list[Any] = []
    positive_weights: list[float] = []

    for cand_key, raw_w in raw_weights.items():
        cand = schema_node.validate_value(cand_key)
        w_f = float(validate_finite_real(raw_w, f"weight at {path!r}"))
        if w_f < 0.0:
            raise ValueError(
                f"Weight for candidate {cand!r} at {path!r} must be >= 0, got {raw_w!r}"
            )
        if w_f > 0.0:
            positive_candidates.append(cand)
            positive_weights.append(w_f)

    try:
        total_w = math.fsum(positive_weights)
    except OverflowError as exc:
        raise ValueError(f"Total weight at {path!r} overflows float") from exc

    if not math.isfinite(total_w) or total_w <= 0.0:
        raise ValueError(f"Total weight at {path!r} must be > 0")

    probs = tuple(w_f / total_w for w_f in positive_weights)
    return WeightsSpec(candidates=tuple(positive_candidates), probs=probs)


def _compile_truncnorm(
    schema_node: LeafNode, cfg: Any, path: str
) -> IntTruncNormSpec | FloatTruncNormSpec:
    """Validate and compile a truncnorm primitive for int or float leaves."""
    if not isinstance(schema_node, (IntLeaf, FloatLeaf)):
        raise ValueError(
            f"'truncnorm' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    cfg_dict = validate_str_dict(cfg, f"'truncnorm' config at {path!r}")

    keys = set(cfg_dict.keys())
    if "mean" not in keys or "std" not in keys:
        missing = sorted({"mean", "std"} - keys)
        raise ValueError(
            f"Missing required keys {missing!r} in 'truncnorm' at {path!r}"
        )
    extra = keys - {"mean", "std", "min", "max"}
    if extra:
        raise ValueError(
            f"Unexpected keys {sorted(extra)!r} in 'truncnorm' at {path!r}"
        )

    mean_f = float(
        validate_finite_real(cfg_dict["mean"], f"truncnorm 'mean' at {path!r}")
    )
    std_f = float(
        validate_finite_real(cfg_dict["std"], f"truncnorm 'std' at {path!r}")
    )
    if std_f <= 0.0:
        raise ValueError(
            f"truncnorm 'std' at {path!r} must be > 0, got {cfg_dict['std']!r}"
        )

    if isinstance(schema_node, IntLeaf):
        t_min, t_max = parse_optional_int_bounds(
            cfg_dict, f"Int truncnorm at {path!r}"
        )
        _validate_schema_bounds(schema_node, t_min, t_max, "Int truncnorm", path)

        if t_min is not None:
            try:
                a = t_min - 0.5
            except OverflowError as exc:
                raise ValueError(
                    f"Int truncnorm 'min' at {path!r} overflows float: {t_min!r}"
                ) from exc
        else:
            a = -math.inf

        if t_max is not None:
            try:
                b = t_max + 0.5
            except OverflowError as exc:
                raise ValueError(
                    f"Int truncnorm 'max' at {path!r} overflows float: {t_max!r}"
                ) from exc
        else:
            b = math.inf

        cdf_a, cdf_b = _compile_truncnorm_cdfs(
            a, b, mean_f, std_f, t_min is not None, t_max is not None, path
        )
        return IntTruncNormSpec(
            mean=mean_f,
            std=std_f,
            cdf_a=cdf_a,
            cdf_b=cdf_b,
            min_bound=t_min,
            max_bound=t_max,
        )

    f_min: int | float | None = (
        validate_finite_real(
            cfg_dict["min"], f"float truncnorm 'min' at {path!r}"
        )
        if "min" in cfg_dict
        else None
    )
    f_max: int | float | None = (
        validate_finite_real(
            cfg_dict["max"], f"float truncnorm 'max' at {path!r}"
        )
        if "max" in cfg_dict
        else None
    )

    if f_min is not None and f_max is not None and not (f_min < f_max):
        raise ValueError(
            f"Float truncnorm at {path!r} requires min ({f_min}) < max ({f_max})"
        )
    _validate_schema_bounds(schema_node, f_min, f_max, "Float truncnorm", path)

    clamp_min: float | None = ceil_to_float(f_min) if f_min is not None else None
    clamp_max: float | None = floor_to_float(f_max) if f_max is not None else None
    if clamp_min is not None and not math.isfinite(clamp_min):
        raise ValueError(
            f"Float truncnorm 'min' ({f_min!r}) at {path!r} has no representable finite float >= min"
        )
    if clamp_max is not None and not math.isfinite(clamp_max):
        raise ValueError(
            f"Float truncnorm 'max' ({f_max!r}) at {path!r} has no representable finite float <= max"
        )
    if clamp_min is not None and clamp_max is not None and clamp_min > clamp_max:
        raise ValueError(
            f"Float truncnorm interval [{f_min}, {f_max}] at {path!r} contains no representable float64"
        )

    a = float(f_min) if f_min is not None else -math.inf
    b = float(f_max) if f_max is not None else math.inf
    cdf_a, cdf_b = _compile_truncnorm_cdfs(
        a, b, mean_f, std_f, clamp_min is not None, clamp_max is not None, path
    )
    return FloatTruncNormSpec(
        mean=mean_f,
        std=std_f,
        cdf_a=cdf_a,
        cdf_b=cdf_b,
        min_bound=clamp_min,
        max_bound=clamp_max,
    )


def _compile_node(
    schema_node: GroupNode | LeafNode,
    raw_node: Any,
    merged_param_schema: Schema | None,
    path: str,
) -> DistNode:
    """Recursively compile a raw distribution node against a Schema node."""
    location = path if path else "<root>"

    if type(raw_node) is list:
        if len(raw_node) < 2:
            raise ValueError(
                f"Conditional branch list at {location!r} must have at least one "
                f"when/then entry and one default entry"
            )
        for item in raw_node:
            validate_str_dict(item, f"Conditional branch entry at {location!r}")

        branches: list[tuple[Predicate, DistNode]] = []
        for idx in range(len(raw_node) - 1):
            item = raw_node[idx]
            if set(item.keys()) != {"when", "then"}:
                raise ValueError(
                    f"Conditional branch entry {idx} at {location!r} must have "
                    f"exact keys {{'when', 'then'}}, got {sorted(item.keys())!r}"
                )
            pred = compile_predicate(item["when"], merged_param_schema)
            body = _compile_node(
                schema_node, item["then"], merged_param_schema, path
            )
            branches.append((pred, body))

        last_item = raw_node[-1]
        if set(last_item.keys()) != {"default"}:
            raise ValueError(
                f"Final conditional branch entry at {location!r} must have "
                f"exact key {{'default'}}, got {sorted(last_item.keys())!r}"
            )
        default_node = _compile_node(
            schema_node, last_item["default"], merged_param_schema, path
        )
        return BranchDistNode(branches=tuple(branches), default=default_node)

    if isinstance(schema_node, GroupNode):
        validate_str_dict(raw_node, f"Group distribution at {location!r}")
        validate_exact_keys(
            raw_node.keys(),
            schema_node.children.keys(),
            f"Group distribution keys at {location!r} do not match schema",
        )

        children: list[tuple[str, DistNode]] = []
        for key, child_schema in schema_node.children.items():
            child_path = f"{path}.{key}" if path else key
            child_dist = _compile_node(
                child_schema, raw_node[key], merged_param_schema, child_path
            )
            children.append((key, child_dist))
        return GroupDistNode(children=tuple(children))

    if isinstance(raw_node, dict):
        validate_str_dict(raw_node, f"Leaf primitive at {location!r}")
        if len(raw_node) != 1:
            raise ValueError(
                f"Leaf primitive dict at {location!r} must have exactly one key, "
                f"got {len(raw_node)}"
            )
        prim_key = next(iter(raw_node))
        if prim_key == "weights":
            return _compile_weights(schema_node, raw_node["weights"], location)
        if prim_key == "truncnorm":
            return _compile_truncnorm(
                schema_node, raw_node["truncnorm"], location
            )
        raise ValueError(
            f"Unknown leaf primitive {prim_key!r} at {location!r}"
        )

    val = schema_node.validate_value(raw_node)
    return ConstantSpec(value=val)


def _resolve_node(
    node: DistNode,
    params: Mapping[str, Struct] | None,
    out: list[CompiledLeafSpec],
) -> None:
    """Recursively resolve active leaf specs top-down in Schema order."""
    while isinstance(node, BranchDistNode):
        if params is None:
            raise ValueError(
                "External parameters are required to resolve conditional branches"
            )
        chosen: DistNode | None = None
        for pred, body in node.branches:
            if pred.evaluate(params):
                chosen = body
                break
        node = chosen if chosen is not None else node.default

    if isinstance(node, GroupDistNode):
        for _, child in node.children:
            _resolve_node(child, params, out)
    else:
        out.append(node)


class Distribution:
    """Compiled distribution tree bound to a target Schema and optional parameter Schemas."""

    __slots__ = ("_schema", "_param_schemas", "_root")

    _schema: Schema
    _param_schemas: Mapping[str, Schema]
    _root: DistNode

    def __init__(
        self,
        schema: Schema,
        spec: DistributionSpec,
        param_schemas: dict[str, Schema] | None = None,
    ) -> None:
        if not isinstance(schema, Schema):
            raise TypeError(
                f"schema must be a Schema instance, got {type(schema).__name__}"
            )
        if not isinstance(spec, DistributionSpec):
            raise TypeError(
                f"spec must be a DistributionSpec instance, "
                f"got {type(spec).__name__}"
            )
        if param_schemas is not None and type(param_schemas) is not dict:
            raise TypeError(
                f"param_schemas must be dict or None, "
                f"got {type(param_schemas).__name__}"
            )

        if param_schemas is None or len(param_schemas) == 0:
            merged_param_schema: Schema | None = None
            stored_param_schemas: Mapping[str, Schema] = MappingProxyType({})
        else:
            merged_param_schema = merge_param_schemas(param_schemas)
            stored_param_schemas = MappingProxyType(dict(param_schemas))

        root = _compile_node(
            schema._root, spec._data, merged_param_schema, path=""
        )

        self._schema = schema
        self._param_schemas = stored_param_schemas
        self._root = root

    def _resolve_leaves(
        self, params: Mapping[str, Struct] | None
    ) -> list[CompiledLeafSpec]:
        """Resolve active compiled leaf specs in target Schema leaf order."""
        result: list[CompiledLeafSpec] = []
        _resolve_node(self._root, params, result)
        return result
