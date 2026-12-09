"""Stateless univariate distribution numerics and unbiased batch sampling algorithms."""

from collections.abc import Callable, Sequence
import math
import random
import statistics
from typing import Any, TypeVar

T = TypeVar("T")

_STD_NORMAL: statistics.NormalDist = statistics.NormalDist(0.0, 1.0)
_PROB_MIN: float = math.nextafter(0.0, 1.0)
PROB_MAX: float = math.nextafter(1.0, 0.0)


def normal_cdf(x: float) -> float:
    """Evaluate the standard normal CDF, supporting +/-inf endpoints."""
    if math.isinf(x):
        return 0.0 if x < 0.0 else 1.0
    return _STD_NORMAL.cdf(x)


def normal_inv_cdf(p: float) -> float:
    """Evaluate the standard normal inverse CDF with open-interval clamping."""
    if p < _PROB_MIN:
        p = _PROB_MIN
    elif p > PROB_MAX:
        p = PROB_MAX
    return _STD_NORMAL.inv_cdf(p)


def normal_quantile(mean: float, std: float, p: float) -> float:
    """Evaluate mean + std * Phi^{-1}(p) without intermediate product overflow."""
    z = normal_inv_cdf(p)
    offset = std * z
    if math.isfinite(offset):
        return mean + offset
    quarter = std * (0.25 * z)
    return (((mean + quarter) + quarter) + quarter) + quarter


def sample_constant(value: T, n: int) -> list[T]:
    """Expand a scalar constant value to a sequence of length n."""
    return [value] * n


def allocate_quotas(
    probs: Sequence[float],
    n: int,
    rng: random.Random,
) -> list[int]:
    """Allocate unbiased integer quotas summing to n for normalized probabilities."""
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

    return quotas


def sample_weights(
    candidates: Sequence[T],
    probs: Sequence[float],
    n: int,
    rng: random.Random,
) -> list[T]:
    """Sample a length-n sequence via unbiased randomized quota matching."""
    quotas = allocate_quotas(probs, n, rng)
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


def sample_uniform_int(
    min_bound: int,
    max_bound: int,
    n: int,
    rng: random.Random,
) -> list[int]:
    """Sample n ints from discrete uniform [min_bound, max_bound] via exact stratification."""
    span = max_bound - min_bound + 1
    return [min_bound + (k * span + rng.randrange(span)) // n for k in range(n)]


def _sample_stratified_float(
    quantile: Callable[[float], float],
    min_bound: float | None,
    max_bound: float | None,
    n: int,
    rng: random.Random,
) -> list[float]:
    """Generate n floats by equal-probability stratified inverse transform with clamping."""
    result: list[float] = []
    for k in range(n):
        u_k = (k + rng.random()) / n
        if u_k > PROB_MAX:
            u_k = PROB_MAX
        z_k = quantile(u_k)
        if min_bound is not None and z_k < min_bound:
            z_k = min_bound
        if max_bound is not None and z_k > max_bound:
            z_k = max_bound
        result.append(z_k)
    return result


def _sample_stratified_int(
    quantile: Callable[[float], float],
    min_bound: int | None,
    max_bound: int | None,
    n: int,
    rng: random.Random,
) -> list[int]:
    """Generate n ints by equal-probability stratified inverse transform with rounding."""
    result: list[int] = []
    for k in range(n):
        u_k = (k + rng.random()) / n
        if u_k > PROB_MAX:
            u_k = PROB_MAX
        z_k = quantile(u_k)
        if z_k == -math.inf and min_bound is not None:
            val = min_bound
        elif z_k == math.inf and max_bound is not None:
            val = max_bound
        else:
            val = round(z_k)
            if min_bound is not None and val < min_bound:
                val = min_bound
            if max_bound is not None and val > max_bound:
                val = max_bound
        result.append(val)
    return result


def _sample_stratified(
    quantile: Callable[[float], float],
    min_bound: int | float | None,
    max_bound: int | float | None,
    is_int: bool,
    n: int,
    rng: random.Random,
) -> list[Any]:
    """Dispatch stratified inverse-transform sampling to int or float path."""
    if is_int:
        return _sample_stratified_int(
            quantile,
            min_bound,  # type: ignore[arg-type]
            max_bound,  # type: ignore[arg-type]
            n,
            rng,
        )
    return _sample_stratified_float(
        quantile,
        min_bound,
        max_bound,
        n,
        rng,
    )


def sample_uniform_float(
    a: float,
    b: float,
    min_bound: float,
    max_bound: float,
    n: int,
    rng: random.Random,
) -> list[float]:
    """Sample n floats from continuous uniform [a, b] via stratified convex combination."""
    return _sample_stratified_float(
        lambda u_k: (1.0 - u_k) * a + u_k * b,
        min_bound,
        max_bound,
        n,
        rng,
    )


def sample_truncnorm(
    mean: float,
    std: float,
    cdf_a: float,
    cdf_b: float,
    min_bound: int | float | None,
    max_bound: int | float | None,
    is_int: bool,
    n: int,
    rng: random.Random,
) -> list[Any]:
    """Sample n values from a truncated normal via equal-probability stratified jittering."""
    cdf_span = cdf_b - cdf_a

    def _quantile(u_k: float) -> float:
        return normal_quantile(mean, std, cdf_a + u_k * cdf_span)

    return _sample_stratified(_quantile, min_bound, max_bound, is_int, n, rng)


def sample_lognorm(
    mean: float,
    std: float,
    cdf_a: float,
    cdf_b: float,
    min_bound: int | float | None,
    max_bound: int | float | None,
    is_int: bool,
    n: int,
    rng: random.Random,
) -> list[Any]:
    """Sample n values from a truncated lognormal via log-domain stratified jittering."""
    cdf_span = cdf_b - cdf_a

    def _quantile(u_k: float) -> float:
        try:
            return math.exp(normal_quantile(mean, std, cdf_a + u_k * cdf_span))
        except OverflowError:
            return math.inf

    return _sample_stratified(_quantile, min_bound, max_bound, is_int, n, rng)


def sample_exp(
    a: float,
    rate: float,
    trunc_factor: float,
    min_bound: int | float | None,
    max_bound: int | float | None,
    is_int: bool,
    n: int,
    rng: random.Random,
) -> list[Any]:
    """Sample n values from a truncated exponential via memoryless shifted stratification."""

    def _quantile(u_k: float) -> float:
        return a - math.log1p(u_k * trunc_factor) / rate

    return _sample_stratified(_quantile, min_bound, max_bound, is_int, n, rng)


def sample_triangular(
    a: float,
    b: float,
    mode: float,
    p_c: float,
    min_bound: int | float,
    max_bound: int | float,
    is_int: bool,
    n: int,
    rng: random.Random,
) -> list[Any]:
    """Sample n values from a triangular distribution via piecewise convex stratification."""

    def _quantile(u_k: float) -> float:
        if u_k <= p_c:
            if p_c == 0.0:
                return a
            t = math.sqrt(u_k / p_c)
            return (1.0 - t) * a + t * mode
        s = math.sqrt((1.0 - u_k) / (1.0 - p_c))
        return (1.0 - s) * b + s * mode

    return _sample_stratified(_quantile, min_bound, max_bound, is_int, n, rng)


def sample_geometric(
    min_bound: int,
    p: float,
    log_q: float,
    span: int | None,
    trunc_factor: float,
    n: int,
    rng: random.Random,
) -> list[int]:
    """Sample n ints from a truncated geometric distribution via discrete stratified inverse."""

    def _cdf(m: int) -> float:
        if m < 0:
            return 0.0
        if span is not None and m >= span:
            return 1.0
        if m == 0 and trunc_factor == -1.0:
            return p
        return math.expm1((m + 1) * log_q) / trunc_factor

    result: list[int] = []
    for k in range(n):
        u_k = (k + rng.random()) / n
        if u_k > PROB_MAX:
            u_k = PROB_MAX
        j = math.floor(math.log1p(u_k * trunc_factor) / log_q)
        if j < 0:
            j = 0
        elif span is not None and j > span:
            j = span

        c_j = _cdf(j)
        if c_j > u_k:
            while j > 0:
                c_prev = _cdf(j - 1)
                if not (u_k < c_prev < c_j):
                    break
                j -= 1
                c_j = c_prev
        else:
            while span is None or j < span:
                c_next = _cdf(j + 1)
                if not (c_next > c_j):
                    break
                j += 1
                c_j = c_next
                if c_j > u_k:
                    break

        result.append(min_bound + j)
    return result


def shuffle_sequence(seq: list[Any], rng: random.Random) -> None:
    """Perform an in-place Fisher-Yates shuffle using the given RNG."""
    rng.shuffle(seq)
