"""Stateful sampler for unbiased batch generation from a compiled Distribution."""

from __future__ import annotations

import random
from typing import Any

from stochstruct._common import (
    is_strict_int,
    validate_exact_keys,
    validate_str_dict,
)
from stochstruct.algorithms import (
    sample_constant,
    sample_exp,
    sample_geometric,
    sample_lognorm,
    sample_triangular,
    sample_truncnorm,
    sample_uniform_float,
    sample_uniform_int,
    sample_weights,
    shuffle_sequence,
)
from stochstruct.distribution import (
    ConstantSpec,
    Distribution,
    ExpSpec,
    FloatUniformSpec,
    GeometricSpec,
    IntUniformSpec,
    LogNormSpec,
    TriangularSpec,
    TruncNormSpec,
    WeightsSpec,
)
from stochstruct.struct import Struct


class Sampler:
    """Stateful sampler for unbiased batch generation from a compiled Distribution."""

    __slots__ = ("_distribution", "_rng", "_params")

    _distribution: Distribution
    _rng: random.Random
    _params: dict[str, Struct] | None

    def __init__(self, distribution: Distribution, seed: int = 0) -> None:
        if not isinstance(distribution, Distribution):
            raise TypeError(
                f"distribution must be a Distribution instance, "
                f"got {type(distribution).__name__}"
            )
        if not is_strict_int(seed):
            raise TypeError(f"seed must be int, got {type(seed).__name__}")
        self._distribution = distribution
        self._rng = random.Random(seed)
        self._params = None

    def set_seed(self, seed: int) -> None:
        """Reset the internal random stream to random.Random(seed)."""
        if not is_strict_int(seed):
            raise TypeError(f"seed must be int, got {type(seed).__name__}")
        self._rng = random.Random(seed)

    def set_params(self, params: dict[str, Struct]) -> None:
        """Validate and atomically bind external parameter Struct instances."""
        validate_str_dict(params, "params")
        for key, value in params.items():
            if not isinstance(value, Struct):
                raise TypeError(
                    f"params[{key!r}] must be a Struct instance, "
                    f"got {type(value).__name__}"
                )

        expected_schemas = self._distribution._param_schemas
        validate_exact_keys(
            params.keys(),
            expected_schemas.keys(),
            "params keys do not match param_schemas",
        )

        for key, expected_schema in expected_schemas.items():
            if params[key].schema != expected_schema:
                raise ValueError(
                    f"params[{key!r}] schema does not match param_schemas[{key!r}]"
                )

        self._params = dict(params)

    def sample_n(self, n: int) -> list[Struct]:
        """Generate n Struct samples using unbiased batch distribution matching."""
        if not is_strict_int(n):
            raise TypeError(f"n must be int, got {type(n).__name__}")
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        if n == 0:
            return []
        if self._distribution._param_schemas and self._params is None:
            raise RuntimeError(
                "External parameters must be bound via set_params before sampling"
            )

        leaf_specs = self._distribution._resolve_leaves(self._params)

        columns: list[list[Any]] = []
        for spec in leaf_specs:
            if isinstance(spec, ConstantSpec):
                col: list[Any] = sample_constant(spec.value, n)
            elif isinstance(spec, WeightsSpec):
                col = sample_weights(spec.candidates, spec.probs, n, self._rng)
            elif isinstance(spec, IntUniformSpec):
                col = sample_uniform_int(
                    spec.min_bound, spec.max_bound, n, self._rng
                )
            elif isinstance(spec, FloatUniformSpec):
                col = sample_uniform_float(
                    spec.a,
                    spec.b,
                    spec.min_bound,
                    spec.max_bound,
                    n,
                    self._rng,
                )
            elif isinstance(spec, TruncNormSpec):
                col = sample_truncnorm(
                    spec.mean,
                    spec.std,
                    spec.cdf_a,
                    spec.cdf_b,
                    spec.min_bound,
                    spec.max_bound,
                    spec.is_int,
                    n,
                    self._rng,
                )
            elif isinstance(spec, LogNormSpec):
                col = sample_lognorm(
                    spec.mean,
                    spec.std,
                    spec.cdf_a,
                    spec.cdf_b,
                    spec.min_bound,
                    spec.max_bound,
                    spec.is_int,
                    n,
                    self._rng,
                )
            elif isinstance(spec, ExpSpec):
                col = sample_exp(
                    spec.a,
                    spec.rate,
                    spec.trunc_factor,
                    spec.min_bound,
                    spec.max_bound,
                    spec.is_int,
                    n,
                    self._rng,
                )
            elif isinstance(spec, TriangularSpec):
                col = sample_triangular(
                    spec.a,
                    spec.b,
                    spec.mode,
                    spec.p_c,
                    spec.min_bound,
                    spec.max_bound,
                    spec.is_int,
                    n,
                    self._rng,
                )
            elif isinstance(spec, GeometricSpec):
                col = sample_geometric(
                    spec.min_bound,
                    spec.p,
                    spec.log_q,
                    spec.span,
                    spec.trunc_factor,
                    n,
                    self._rng,
                )
            else:
                raise TypeError(
                    f"Unsupported compiled leaf spec: {type(spec).__name__}"
                )
            columns.append(col)

        for col in columns:
            shuffle_sequence(col, self._rng)

        return Struct._from_columns(self._distribution._schema, columns, n)
