"""Stateful sampler for unbiased batch generation from a compiled Distribution."""

from __future__ import annotations

import random
from typing import Any

from stochstruct._common import is_strict_int
from stochstruct.algorithms import (
    sample_constant,
    sample_truncnorm_float,
    sample_truncnorm_int,
    sample_weights,
    shuffle_sequence,
)
from stochstruct.distribution import (
    ConstantSpec,
    Distribution,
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
        if type(params) is not dict:
            raise TypeError(
                f"params must be dict, got {type(params).__name__}"
            )
        for key, value in params.items():
            if type(key) is not str:
                raise TypeError(
                    f"params keys must be str, got {type(key).__name__}"
                )
            if not isinstance(value, Struct):
                raise TypeError(
                    f"params[{key!r}] must be a Struct instance, "
                    f"got {type(value).__name__}"
                )

        expected_schemas = self._distribution.param_schemas
        expected_keys = expected_schemas.keys()
        actual_keys = params.keys()
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            parts: list[str] = []
            if missing:
                parts.append(f"missing keys {missing!r}")
            if extra:
                parts.append(f"unexpected keys {extra!r}")
            raise ValueError(
                f"params keys do not match param_schemas: {', '.join(parts)}"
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
        if self._distribution.param_schemas and self._params is None:
            raise RuntimeError(
                "External parameters must be bound via set_params before sampling"
            )

        leaf_specs = self._distribution.resolve_leaves(self._params)

        columns: list[list[Any]] = []
        for spec in leaf_specs:
            if isinstance(spec, ConstantSpec):
                col: list[Any] = sample_constant(spec.value, n)
            elif isinstance(spec, WeightsSpec):
                col = sample_weights(spec.candidates, spec.probs, n, self._rng)
            elif isinstance(spec, TruncNormSpec):
                if spec.is_int:
                    min_i = (
                        spec.min_bound
                        if spec.min_bound is None
                        else int(spec.min_bound)
                    )
                    max_i = (
                        spec.max_bound
                        if spec.max_bound is None
                        else int(spec.max_bound)
                    )
                    col = sample_truncnorm_int(
                        spec.mean,
                        spec.std,
                        spec.cdf_a,
                        spec.cdf_b,
                        min_i,
                        max_i,
                        n,
                        self._rng,
                    )
                else:
                    col = sample_truncnorm_float(
                        spec.mean,
                        spec.std,
                        spec.cdf_a,
                        spec.cdf_b,
                        spec.min_bound,
                        spec.max_bound,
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

        return Struct._from_columns(self._distribution.schema, columns, n)
