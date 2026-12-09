"""Stateless univariate distribution numerics and unbiased batch sampling algorithms."""

from collections.abc import Sequence
import math
import random
import statistics
from typing import Any, TypeVar

T = TypeVar("T")

_STD_NORMAL: statistics.NormalDist = statistics.NormalDist(0.0, 1.0)
_PROB_MIN: float = math.nextafter(0.0, 1.0)
_PROB_MAX: float = math.nextafter(1.0, 0.0)


def normal_cdf(x: float) -> float:
    """Evaluate the standard normal CDF, supporting +/-inf endpoints."""
    if math.isinf(x):
        return 0.0 if x < 0.0 else 1.0
    return float(_STD_NORMAL.cdf(x))


def normal_inv_cdf(p: float) -> float:
    """Evaluate the standard normal inverse CDF with open-interval clamping."""
    if p < _PROB_MIN:
        p = _PROB_MIN
    elif p > _PROB_MAX:
        p = _PROB_MAX
    return float(_STD_NORMAL.inv_cdf(p))


def sample_constant(value: T, n: int) -> list[T]:
    """Expand a scalar constant value to a sequence of length n."""
    return [value] * n


def sample_weights(
    candidates: Sequence[T],
    probs: Sequence[float],
    n: int,
    rng: random.Random,
) -> list[T]:
    """Sample a length-n sequence via unbiased randomized quota matching."""
    quotas: list[int] = []
    remainders: list[float] = []
    positive_indices: list[int] = []
    quota_sum = 0

    for idx, prob in enumerate(probs):
        expected = n * prob
        base = math.floor(expected)
        rem = expected - base
        quotas.append(base)
        remainders.append(rem)
        quota_sum += base
        if rem > 0.0:
            positive_indices.append(idx)

    remaining = n - quota_sum
    if remaining > 0 and positive_indices:
        rng.shuffle(positive_indices)
        prefix_sums: list[float] = []
        running = 0.0
        for idx in positive_indices:
            running += remainders[idx]
            prefix_sums.append(running)

        u = rng.random()
        k = 0
        last_k = len(positive_indices) - 1
        for t in range(remaining):
            target = u + t
            max_k = last_k - (remaining - 1 - t)
            while k < max_k and prefix_sums[k] <= target:
                k += 1
            quotas[positive_indices[k]] += 1
            k += 1

    result: list[T] = []
    for candidate, count in zip(candidates, quotas):
        if count > 0:
            result.extend([candidate] * count)
    return result


def ceil_to_float(bound: int | float) -> float:
    """Return the smallest IEEE-754 float64 >= bound."""
    f = float(bound)
    if f < bound:
        f = math.nextafter(f, math.inf)
    return f


def floor_to_float(bound: int | float) -> float:
    """Return the largest IEEE-754 float64 <= bound."""
    f = float(bound)
    if f > bound:
        f = math.nextafter(f, -math.inf)
    return f


def sample_truncnorm_float(
    mean: float,
    std: float,
    cdf_a: float,
    cdf_b: float,
    min_bound: int | float | None,
    max_bound: int | float | None,
    n: int,
    rng: random.Random,
) -> list[float]:
    """Sample n floats from a truncated normal via equal-probability stratified jittering."""
    cdf_span = cdf_b - cdf_a
    min_f = ceil_to_float(min_bound) if min_bound is not None else None
    max_f = floor_to_float(max_bound) if max_bound is not None else None
    result: list[float] = []

    for k in range(n):
        u_k = (k + rng.random()) / n
        p_k = cdf_a + u_k * cdf_span
        z_k = float(mean + std * normal_inv_cdf(p_k))
        if min_f is not None and z_k < min_f:
            z_k = min_f
        if max_f is not None and z_k > max_f:
            z_k = max_f
        result.append(z_k)

    return result


def sample_truncnorm_int(
    mean: float,
    std: float,
    cdf_a: float,
    cdf_b: float,
    min_bound: int | None,
    max_bound: int | None,
    n: int,
    rng: random.Random,
) -> list[int]:
    """Sample n ints from a rounded truncated normal via equal-probability stratified jittering."""
    cdf_span = cdf_b - cdf_a
    result: list[int] = []

    for k in range(n):
        u_k = (k + rng.random()) / n
        p_k = cdf_a + u_k * cdf_span
        z_k = mean + std * normal_inv_cdf(p_k)
        if math.isinf(z_k):
            if z_k < 0.0 and min_bound is not None:
                val = min_bound
            elif z_k > 0.0 and max_bound is not None:
                val = max_bound
            else:
                raise OverflowError(
                    "Truncated normal sample overflowed float64 on unbounded side"
                )
        else:
            val = int(round(z_k))
            if min_bound is not None and val < min_bound:
                val = min_bound
            if max_bound is not None and val > max_bound:
                val = max_bound
        result.append(val)

    return result


def shuffle_sequence(seq: list[Any], rng: random.Random) -> None:
    """Perform an in-place Fisher-Yates shuffle using the given RNG."""
    rng.shuffle(seq)
