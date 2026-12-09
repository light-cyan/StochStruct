"""Distribution specification wrapper, static compilation, and leaf resolution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass
import math
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeVar

from stochstruct._common import (
    load_yaml_dict,
    parse_optional_int_bounds,
    parse_optional_real_bounds,
    validate_allowed_keys,
    validate_exact_keys,
    validate_finite_real,
    validate_str_dict,
)
from stochstruct.algorithms import (
    PROB_MAX,
    ceil_to_float,
    floor_to_float,
    normal_cdf,
    normal_quantile,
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

T = TypeVar("T")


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
class IntUniformSpec:
    """Compiled discrete uniform leaf distribution for int leaves."""

    min_bound: int
    max_bound: int


@dataclass(frozen=True)
class FloatUniformSpec:
    """Compiled continuous uniform leaf distribution for float leaves."""

    a: float
    b: float
    min_bound: float
    max_bound: float


@dataclass(frozen=True)
class TruncNormSpec:
    """Compiled truncated normal leaf distribution for int or float leaves."""

    mean: float
    std: float
    cdf_a: float
    cdf_b: float
    min_bound: int | float | None
    max_bound: int | float | None
    is_int: bool


@dataclass(frozen=True)
class LogNormSpec:
    """Compiled truncated lognormal leaf distribution for int or float leaves."""

    mean: float
    std: float
    cdf_a: float
    cdf_b: float
    min_bound: int | float | None
    max_bound: int | float | None
    is_int: bool


@dataclass(frozen=True)
class ExpSpec:
    """Compiled truncated exponential leaf distribution for int or float leaves."""

    a: float
    rate: float
    trunc_factor: float
    min_bound: int | float | None
    max_bound: int | float | None
    is_int: bool


@dataclass(frozen=True)
class TriangularSpec:
    """Compiled triangular leaf distribution for int or float leaves."""

    a: float
    b: float
    mode: float
    p_c: float
    min_bound: int | float
    max_bound: int | float
    is_int: bool


@dataclass(frozen=True)
class GeometricSpec:
    """Compiled truncated geometric leaf distribution for int leaves."""

    min_bound: int
    p: float
    log_q: float
    span: int | None
    trunc_factor: float


BaseLeafSpec = (
    ConstantSpec
    | WeightsSpec
    | IntUniformSpec
    | FloatUniformSpec
    | TruncNormSpec
    | LogNormSpec
    | ExpSpec
    | TriangularSpec
    | GeometricSpec
)


@dataclass(frozen=True)
class MixtureSpec:
    """Compiled flat mixture leaf distribution with normalized probabilities."""

    probs: tuple[float, ...]
    components: tuple[BaseLeafSpec, ...]


CompiledLeafSpec = BaseLeafSpec | MixtureSpec


@dataclass(frozen=True)
class GroupDistNode:
    """Compiled internal group distribution node ordered to match Schema."""

    children: tuple[DistNode, ...]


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
    """Verify that effective [min, max] lies within the Schema leaf bounds."""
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


def _parse_numeric_bounds(
    schema_node: IntLeaf | FloatLeaf,
    cfg_dict: dict[str, Any],
    label: str,
    path: str,
    *,
    non_negative: bool = False,
) -> tuple[int | float | None, int | float | None]:
    """Parse optional min/max bounds, apply natural lower bound if non-negative, and check Schema."""
    is_int = isinstance(schema_node, IntLeaf)
    raw_min: int | float | None
    raw_max: int | float | None
    if is_int:
        raw_min, raw_max = parse_optional_int_bounds(cfg_dict, f"{label} at {path!r}")
    else:
        raw_min, raw_max = parse_optional_real_bounds(
            cfg_dict, f"{label} at {path!r}", strict=True
        )
    if non_negative:
        if raw_min is not None and raw_min < 0:
            raise ValueError(
                f"{label} 'min' at {path!r} must be >= 0, got {raw_min!r}"
            )
        if raw_max is not None and raw_max < 0:
            raise ValueError(
                f"{label} 'max' at {path!r} must be >= 0, got {raw_max!r}"
            )
        eff_min: int | float | None = (
            (0 if is_int else 0.0) if raw_min is None else raw_min
        )
        if not is_int and raw_max is not None and not (eff_min < raw_max):
            raise ValueError(
                f"{label} at {path!r} requires effective min ({eff_min}) < max ({raw_max})"
            )
    else:
        eff_min = raw_min
    _validate_schema_bounds(schema_node, eff_min, raw_max, label, path)
    return eff_min, raw_max


def _build_continuous_support(
    schema_node: IntLeaf | FloatLeaf,
    eff_min: int | float | None,
    eff_max: int | float | None,
    label: str,
    path: str,
    *,
    non_negative: bool = False,
) -> tuple[float, float, int | float | None, int | float | None]:
    """Build continuous support [a, b] and clamping bounds for int or float leaves."""
    if isinstance(schema_node, IntLeaf):
        if eff_min is not None:
            if non_negative and eff_min == 0:
                a = 0.0
            else:
                try:
                    a = eff_min - 0.5
                except OverflowError as exc:
                    raise ValueError(
                        f"{label} 'min' at {path!r} overflows float: {eff_min!r}"
                    ) from exc
        else:
            a = -math.inf

        if eff_max is not None:
            try:
                b = eff_max + 0.5
            except OverflowError as exc:
                raise ValueError(
                    f"{label} 'max' at {path!r} overflows float: {eff_max!r}"
                ) from exc
        else:
            b = math.inf

        return a, b, eff_min, eff_max

    clamp_min: float | None = ceil_to_float(eff_min) if eff_min is not None else None
    clamp_max: float | None = floor_to_float(eff_max) if eff_max is not None else None
    if clamp_min is not None and not math.isfinite(clamp_min):
        raise ValueError(
            f"{label} 'min' ({eff_min!r}) at {path!r} has no representable finite float >= min"
        )
    if clamp_max is not None and not math.isfinite(clamp_max):
        raise ValueError(
            f"{label} 'max' ({eff_max!r}) at {path!r} has no representable finite float <= max"
        )
    if clamp_min is not None and clamp_max is not None and clamp_min > clamp_max:
        raise ValueError(
            f"{label} interval [{eff_min}, {eff_max}] at {path!r} contains no representable float64"
        )

    a = float(eff_min) if eff_min is not None else -math.inf
    b = float(eff_max) if eff_max is not None else math.inf
    return a, b, clamp_min, clamp_max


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
        z_lo = normal_quantile(mean_f, std_f, cdf_a)
        if not math.isfinite(z_lo):
            raise ValueError(
                f"truncnorm parameters at {path!r} overflow float64 on unbounded lower side"
            )
    if not has_max:
        z_hi = normal_quantile(mean_f, std_f, cdf_b)
        if not math.isfinite(z_hi):
            raise ValueError(
                f"truncnorm parameters at {path!r} overflow float64 on unbounded upper side"
            )
    return cdf_a, cdf_b


def _normalize_weights(
    weighted_items: Sequence[tuple[T, Any]],
    path: str,
) -> tuple[tuple[T, ...], tuple[float, ...]]:
    """Validate finite non-negative weights, filter zero weights, and normalize."""
    positive_items: list[T] = []
    positive_weights: list[float] = []

    for item, raw_w in weighted_items:
        w_f = float(validate_finite_real(raw_w, f"weight at {path!r}"))
        if w_f < 0.0:
            raise ValueError(
                f"Weight at {path!r} must be >= 0, got {raw_w!r}"
            )
        if w_f > 0.0:
            positive_items.append(item)
            positive_weights.append(w_f)

    try:
        total_w = math.fsum(positive_weights)
    except OverflowError as exc:
        raise ValueError(f"Total weight at {path!r} overflows float") from exc

    if not math.isfinite(total_w) or total_w <= 0.0:
        raise ValueError(f"Total weight at {path!r} must be > 0")

    probs = tuple(w_f / total_w for w_f in positive_weights)
    return tuple(positive_items), probs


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

    weighted_candidates = [
        (schema_node.validate_value(cand_key), raw_w)
        for cand_key, raw_w in raw_weights.items()
    ]
    candidates, probs = _normalize_weights(weighted_candidates, path)
    return WeightsSpec(candidates=candidates, probs=probs)


def _compile_uniform(
    schema_node: LeafNode, cfg: Any, path: str
) -> IntUniformSpec | FloatUniformSpec:
    """Validate and compile a uniform primitive for int or float leaves."""
    if not isinstance(schema_node, (IntLeaf, FloatLeaf)):
        raise ValueError(
            f"'uniform' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    cfg_dict = validate_str_dict(cfg, f"'uniform' config at {path!r}")
    validate_exact_keys(
        cfg_dict.keys(),
        {"min", "max"},
        f"'uniform' config at {path!r}",
    )

    is_int = isinstance(schema_node, IntLeaf)
    label = "Int uniform" if is_int else "Float uniform"
    eff_min, eff_max = _parse_numeric_bounds(schema_node, cfg_dict, label, path)
    assert eff_min is not None and eff_max is not None

    if is_int:
        assert type(eff_min) is int and type(eff_max) is int
        return IntUniformSpec(min_bound=eff_min, max_bound=eff_max)

    a, b, clamp_min, clamp_max = _build_continuous_support(
        schema_node, eff_min, eff_max, label, path
    )
    assert type(clamp_min) is float and type(clamp_max) is float
    return FloatUniformSpec(a=a, b=b, min_bound=clamp_min, max_bound=clamp_max)


def _compile_truncnorm(
    schema_node: LeafNode, cfg: Any, path: str
) -> TruncNormSpec:
    """Validate and compile a truncnorm primitive for int or float leaves."""
    if not isinstance(schema_node, (IntLeaf, FloatLeaf)):
        raise ValueError(
            f"'truncnorm' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    cfg_dict = validate_str_dict(cfg, f"'truncnorm' config at {path!r}")
    validate_allowed_keys(
        cfg_dict.keys(),
        {"mean", "std", "min", "max"},
        f"'truncnorm' config at {path!r}",
        required={"mean", "std"},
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

    is_int = isinstance(schema_node, IntLeaf)
    label = "Int truncnorm" if is_int else "Float truncnorm"
    eff_min, eff_max = _parse_numeric_bounds(schema_node, cfg_dict, label, path)
    a, b, clamp_min, clamp_max = _build_continuous_support(
        schema_node, eff_min, eff_max, label, path
    )
    cdf_a, cdf_b = _compile_truncnorm_cdfs(
        a, b, mean_f, std_f, clamp_min is not None, clamp_max is not None, path
    )
    return TruncNormSpec(
        mean=mean_f,
        std=std_f,
        cdf_a=cdf_a,
        cdf_b=cdf_b,
        min_bound=clamp_min,
        max_bound=clamp_max,
        is_int=is_int,
    )


def _compile_lognorm(
    schema_node: LeafNode, cfg: Any, path: str
) -> LogNormSpec:
    """Validate and compile a lognorm primitive for int or float leaves."""
    if not isinstance(schema_node, (IntLeaf, FloatLeaf)):
        raise ValueError(
            f"'lognorm' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    cfg_dict = validate_str_dict(cfg, f"'lognorm' config at {path!r}")
    validate_allowed_keys(
        cfg_dict.keys(),
        {"mean", "std", "min", "max"},
        f"'lognorm' config at {path!r}",
        required={"mean", "std"},
    )

    mean_f = float(
        validate_finite_real(cfg_dict["mean"], f"lognorm 'mean' at {path!r}")
    )
    std_f = float(
        validate_finite_real(cfg_dict["std"], f"lognorm 'std' at {path!r}")
    )
    if std_f <= 0.0:
        raise ValueError(
            f"lognorm 'std' at {path!r} must be > 0, got {cfg_dict['std']!r}"
        )

    is_int = isinstance(schema_node, IntLeaf)
    label = "Int lognorm" if is_int else "Float lognorm"
    eff_min, eff_max = _parse_numeric_bounds(
        schema_node, cfg_dict, label, path, non_negative=True
    )
    a, b, clamp_min, clamp_max = _build_continuous_support(
        schema_node, eff_min, eff_max, label, path, non_negative=True
    )

    cdf_a = 0.0 if a == 0.0 else _standardized_cdf(math.log(a), mean_f, std_f)
    cdf_b = 1.0 if math.isinf(b) else _standardized_cdf(math.log(b), mean_f, std_f)
    if not (cdf_b - cdf_a > 0.0):
        raise ValueError(
            f"lognorm interval at {path!r} has zero probability mass in float64"
        )
    if clamp_max is None:
        try:
            z_hi = math.exp(normal_quantile(mean_f, std_f, cdf_b))
        except OverflowError as exc:
            raise ValueError(
                f"lognorm parameters at {path!r} overflow float64 on unbounded upper side"
            ) from exc
        if not math.isfinite(z_hi):
            raise ValueError(
                f"lognorm parameters at {path!r} overflow float64 on unbounded upper side"
            )

    return LogNormSpec(
        mean=mean_f,
        std=std_f,
        cdf_a=cdf_a,
        cdf_b=cdf_b,
        min_bound=clamp_min,
        max_bound=clamp_max,
        is_int=is_int,
    )


def _compile_exp(
    schema_node: LeafNode, cfg: Any, path: str
) -> ExpSpec:
    """Validate and compile an exp primitive for int or float leaves."""
    if not isinstance(schema_node, (IntLeaf, FloatLeaf)):
        raise ValueError(
            f"'exp' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    cfg_dict = validate_str_dict(cfg, f"'exp' config at {path!r}")
    validate_allowed_keys(
        cfg_dict.keys(),
        {"rate", "min", "max"},
        f"'exp' config at {path!r}",
        required={"rate"},
    )

    rate_f = float(
        validate_finite_real(cfg_dict["rate"], f"exp 'rate' at {path!r}")
    )
    if rate_f <= 0.0:
        raise ValueError(
            f"exp 'rate' at {path!r} must be > 0, got {cfg_dict['rate']!r}"
        )

    is_int = isinstance(schema_node, IntLeaf)
    label = "Int exp" if is_int else "Float exp"
    eff_min, eff_max = _parse_numeric_bounds(
        schema_node, cfg_dict, label, path, non_negative=True
    )
    a, b, clamp_min, clamp_max = _build_continuous_support(
        schema_node, eff_min, eff_max, label, path, non_negative=True
    )

    if clamp_max is None:
        trunc_factor = -1.0
        z_hi = a - math.log1p(-PROB_MAX) / rate_f
        if not math.isfinite(z_hi):
            raise ValueError(
                f"exp parameters at {path!r} overflow float64 on unbounded upper side"
            )
    else:
        trunc_factor = math.expm1(-rate_f * (b - a))
        if not (trunc_factor < 0.0):
            raise ValueError(
                f"exp interval at {path!r} has zero probability mass in float64"
            )

    return ExpSpec(
        a=a,
        rate=rate_f,
        trunc_factor=trunc_factor,
        min_bound=clamp_min,
        max_bound=clamp_max,
        is_int=is_int,
    )


def _compile_triangular(
    schema_node: LeafNode, cfg: Any, path: str
) -> TriangularSpec:
    """Validate and compile a triangular primitive for int or float leaves."""
    if not isinstance(schema_node, (IntLeaf, FloatLeaf)):
        raise ValueError(
            f"'triangular' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    cfg_dict = validate_str_dict(cfg, f"'triangular' config at {path!r}")
    validate_exact_keys(
        cfg_dict.keys(),
        {"min", "max", "mode"},
        f"'triangular' config at {path!r}",
    )

    raw_mode = validate_finite_real(
        cfg_dict["mode"], f"triangular 'mode' at {path!r}"
    )

    is_int = isinstance(schema_node, IntLeaf)
    label = "Int triangular" if is_int else "Float triangular"
    eff_min, eff_max = _parse_numeric_bounds(schema_node, cfg_dict, label, path)
    assert eff_min is not None and eff_max is not None
    if not (eff_min <= raw_mode <= eff_max):
        raise ValueError(
            f"{label} 'mode' ({raw_mode!r}) at {path!r} must satisfy "
            f"min ({eff_min}) <= mode <= max ({eff_max})"
        )

    a, b, clamp_min, clamp_max = _build_continuous_support(
        schema_node, eff_min, eff_max, label, path
    )
    assert clamp_min is not None and clamp_max is not None
    if not (math.isfinite(a) and math.isfinite(b) and a < b):
        raise ValueError(
            f"{label} support [{a}, {b}] at {path!r} must be finite with a < b in float64"
        )

    mode_f = float(raw_mode)
    span = b - a
    if math.isfinite(span):
        p_c = (mode_f - a) / span
    else:
        p_c = (mode_f / 2.0 - a / 2.0) / (b / 2.0 - a / 2.0)
    if p_c < 0.0:
        p_c = 0.0
    elif p_c > 1.0:
        p_c = 1.0

    return TriangularSpec(
        a=a,
        b=b,
        mode=mode_f,
        p_c=p_c,
        min_bound=clamp_min,
        max_bound=clamp_max,
        is_int=is_int,
    )


def _compile_geometric(
    schema_node: LeafNode, cfg: Any, path: str
) -> ConstantSpec | GeometricSpec:
    """Validate and compile a geometric primitive for int leaves."""
    if not isinstance(schema_node, IntLeaf):
        raise ValueError(
            f"'geometric' primitive at {path!r} is not supported for "
            f"{type(schema_node).__name__}"
        )
    cfg_dict = validate_str_dict(cfg, f"'geometric' config at {path!r}")
    validate_allowed_keys(
        cfg_dict.keys(),
        {"p", "min", "max"},
        f"'geometric' config at {path!r}",
        required={"p"},
    )

    p_f = float(validate_finite_real(cfg_dict["p"], f"geometric 'p' at {path!r}"))
    if not (0.0 < p_f <= 1.0):
        raise ValueError(
            f"geometric 'p' at {path!r} must satisfy 0 < p <= 1, got {cfg_dict['p']!r}"
        )

    eff_min, eff_max = _parse_numeric_bounds(
        schema_node, cfg_dict, "Int geometric", path, non_negative=True
    )
    assert type(eff_min) is int
    assert eff_max is None or type(eff_max) is int

    if p_f == 1.0 or (eff_max is not None and eff_min == eff_max):
        return ConstantSpec(value=eff_min)

    log_q = math.log1p(-p_f)
    if eff_max is None:
        span: int | None = None
        trunc_factor = -1.0
    else:
        span = eff_max - eff_min
        try:
            trunc_factor = math.expm1((span + 1) * log_q)
        except OverflowError:
            trunc_factor = -1.0

    max_offset = math.log1p(PROB_MAX * trunc_factor) / log_q
    if not math.isfinite(max_offset):
        raise ValueError(
            f"geometric parameters at {path!r} overflow float64 quantile offset"
        )

    return GeometricSpec(
        min_bound=eff_min,
        p=p_f,
        log_q=log_q,
        span=span,
        trunc_factor=trunc_factor,
    )


def _compile_leaf(
    schema_node: LeafNode,
    raw_node: Any,
    location: str,
    *,
    allow_mixture: bool = True,
) -> CompiledLeafSpec:
    """Validate and compile a leaf distribution primitive."""
    if isinstance(raw_node, dict):
        validate_str_dict(raw_node, f"Leaf primitive at {location!r}")
        if len(raw_node) != 1:
            raise ValueError(
                f"Leaf primitive dict at {location!r} must have exactly one key, "
                f"got {len(raw_node)}"
            )
        prim_key = next(iter(raw_node))
        if prim_key == "mixture" and allow_mixture:
            return _compile_mixture(schema_node, raw_node["mixture"], location)
        if prim_key == "weights":
            return _compile_weights(schema_node, raw_node["weights"], location)
        if prim_key == "uniform":
            return _compile_uniform(schema_node, raw_node["uniform"], location)
        if prim_key == "truncnorm":
            return _compile_truncnorm(
                schema_node, raw_node["truncnorm"], location
            )
        if prim_key == "lognorm":
            return _compile_lognorm(schema_node, raw_node["lognorm"], location)
        if prim_key == "exp":
            return _compile_exp(schema_node, raw_node["exp"], location)
        if prim_key == "triangular":
            return _compile_triangular(
                schema_node, raw_node["triangular"], location
            )
        if prim_key == "geometric":
            return _compile_geometric(
                schema_node, raw_node["geometric"], location
            )
        raise ValueError(
            f"Unknown leaf primitive {prim_key!r} at {location!r}"
        )

    val = schema_node.validate_value(raw_node)
    return ConstantSpec(value=val)


def _compile_mixture(
    schema_node: LeafNode,
    raw_components: Any,
    path: str,
) -> MixtureSpec:
    """Validate and compile a flat mixture primitive for any leaf type."""
    if type(raw_components) is not list:
        raise TypeError(
            f"'mixture' at {path!r} must be list, got {type(raw_components).__name__}"
        )
    if len(raw_components) == 0:
        raise ValueError(f"'mixture' at {path!r} must be non-empty")

    weighted_components: list[tuple[BaseLeafSpec, Any]] = []
    for idx, item in enumerate(raw_components):
        entry = validate_str_dict(item, f"'mixture' entry {idx} at {path!r}")
        validate_exact_keys(
            entry.keys(),
            {"weight", "dist"},
            f"'mixture' entry {idx} at {path!r}",
        )
        comp_spec = _compile_leaf(
            schema_node, entry["dist"], path, allow_mixture=False
        )
        assert not isinstance(comp_spec, MixtureSpec)
        weighted_components.append((comp_spec, entry["weight"]))

    components, probs = _normalize_weights(weighted_components, path)
    return MixtureSpec(probs=probs, components=components)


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
            validate_exact_keys(
                item.keys(),
                {"when", "then"},
                f"Conditional branch entry {idx} at {location!r}",
            )
            pred = compile_predicate(item["when"], merged_param_schema)
            body = _compile_node(
                schema_node, item["then"], merged_param_schema, path
            )
            branches.append((pred, body))

        last_item = raw_node[-1]
        validate_exact_keys(
            last_item.keys(),
            {"default"},
            f"Final conditional branch entry at {location!r}",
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

        children: list[DistNode] = []
        for key, child_schema in schema_node.children.items():
            child_path = f"{path}.{key}" if path else key
            children.append(
                _compile_node(
                    child_schema, raw_node[key], merged_param_schema, child_path
                )
            )
        return GroupDistNode(children=tuple(children))

    return _compile_leaf(schema_node, raw_node, location)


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
        for child in node.children:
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
