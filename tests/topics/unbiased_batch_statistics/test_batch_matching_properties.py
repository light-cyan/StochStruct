"""Statistical and structural invariants of unbiased batch distribution matching."""

from __future__ import annotations

import math
import statistics
from collections import Counter

import pytest

from stochstruct import Distribution, DistributionSpec, Sampler, Schema


_STD_NORMAL = statistics.NormalDist(0.0, 1.0)


def _clamp_optional(value: float, lo: float | None, hi: float | None) -> float:
    if lo is not None and value < lo:
        return lo
    if hi is not None and value > hi:
        return hi
    return value


def _stratum_bounds(
    *,
    mu: float,
    sigma: float,
    a: float | None,
    b: float | None,
    n: int,
    k: int,
) -> tuple[float, float]:
    f_a = 0.0 if a is None else _STD_NORMAL.cdf((a - mu) / sigma)
    f_b = 1.0 if b is None else _STD_NORMAL.cdf((b - mu) / sigma)
    span = f_b - f_a

    p_lo = f_a + (k / n) * span
    p_hi = f_a + ((k + 1) / n) * span

    if p_lo <= 0.0:
        z_lo = -math.inf if a is None else a
    elif p_lo >= 1.0:
        z_lo = math.inf if b is None else b
    else:
        z_lo = _clamp_optional(mu + sigma * _STD_NORMAL.inv_cdf(p_lo), a, b)

    if p_hi <= 0.0:
        z_hi = -math.inf if a is None else a
    elif p_hi >= 1.0:
        z_hi = math.inf if b is None else b
    else:
        z_hi = _clamp_optional(mu + sigma * _STD_NORMAL.inv_cdf(p_hi), a, b)

    return z_lo, z_hi


def _int_truncnorm_pmf(
    *,
    mu: float,
    sigma: float,
    min_val: int,
    max_val: int,
) -> dict[int, float]:
    a = min_val - 0.5
    b = max_val + 0.5
    denom = _STD_NORMAL.cdf((b - mu) / sigma) - _STD_NORMAL.cdf((a - mu) / sigma)
    return {
        k: (
            _STD_NORMAL.cdf((k + 0.5 - mu) / sigma)
            - _STD_NORMAL.cdf((k - 0.5 - mu) / sigma)
        )
        / denom
        for k in range(min_val, max_val + 1)
    }


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (den_x * den_y)


def _ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    result = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            result[indexed[pos][0]] = avg_rank
        i = j + 1
    return result


def _spearman(xs: list[float], ys: list[float]) -> float:
    return _pearson(_ranks(xs), _ranks(ys))


@pytest.mark.parametrize(
    ("leaf_schema", "weights"),
    [
        ({"type": "bool"}, {True: 2, False: 5}),
        ({"type": "enum", "values": ["a", "b", "c", "d"]}, {"a": 1, "b": 2, "c": 4, "d": 0}),
        ({"type": "enum", "values": [10, 20, 30]}, {10: 3, 20: 5, 30: 1}),
        ({"type": "enum", "values": [0.25, 0.5, 1.25]}, {0.25: 1.5, 0.5: 2.5, 1.25: 3.0}),
        ({"type": "int", "min": -2, "max": 5}, {-2: 1, 0: 3, 3: 2, 5: 0}),
        ({"type": "float", "min": -1.5, "max": 3.5}, {-1.5: 1, 0.5: 3, 2.25: 2, 3.5: 0}),
    ],
)
@pytest.mark.parametrize("n", [1, 2, 3, 7, 13, 17, 29, 37, 97])
def test_weights_single_batch_quota_invariant(
    leaf_schema: dict,
    weights: dict,
    n: int,
) -> None:
    """Verify |count(v) - n * p(v)| < 1 and zero-weight exclusion across batch sizes."""
    schema = Schema({"x": leaf_schema})
    spec = DistributionSpec({"x": {"weights": weights}})
    dist = Distribution(schema, spec)

    total_w = sum(weights.values())
    sampler = Sampler(dist, seed=100 + n)
    samples = sampler.sample_n(n)
    counts = Counter(s["x"] for s in samples)

    assert sum(counts.values()) == n
    for val, w in weights.items():
        if w == 0:
            assert counts[val] == 0
        else:
            expected = n * (w / total_w)
            assert abs(counts[val] - expected) < 1.0


@pytest.mark.parametrize(
    ("leaf_schema", "weights", "n"),
    [
        ({"type": "bool"}, {True: 2, False: 5}, 11),
        ({"type": "enum", "values": ["r", "g", "b"]}, {"r": 1, "g": 2, "b": 4}, 17),
        ({"type": "enum", "values": [1, 2, 3]}, {1: 2, 2: 3, 3: 6}, 13),
        ({"type": "enum", "values": [0.5, 1.5, 2.5]}, {0.5: 1.0, 1.5: 2.0, 2.5: 5.0}, 19),
        ({"type": "int", "min": 0, "max": 4}, {0: 1, 1: 3, 2: 2, 4: 5}, 23),
        ({"type": "float", "min": 0.0, "max": 5.0}, {0.25: 1, 1.5: 3, 4.75: 2}, 17),
    ],
)
def test_weights_multiseed_unbiased_expectation(
    leaf_schema: dict,
    weights: dict,
    n: int,
) -> None:
    """Verify E[count(v)] == n * p(v) across independent seeds for all weight-compatible types."""
    schema = Schema({"x": leaf_schema})
    spec = DistributionSpec({"x": {"weights": weights}})
    dist = Distribution(schema, spec)

    total_w = sum(weights.values())
    num_trials = 400
    totals: Counter = Counter()

    for seed in range(num_trials):
        sampler = Sampler(dist, seed=seed)
        batch = sampler.sample_n(n)
        for sample in batch:
            totals[sample["x"]] += 1

    # Each trial's count is floor(e) + Bernoulli(f), so Var <= 0.25 and SE <= 0.5 / sqrt(400) = 0.025.
    for val, w in weights.items():
        expected = n * (w / total_w)
        mean_count = totals[val] / num_trials
        assert abs(mean_count - expected) < 0.1


@pytest.mark.parametrize(
    ("leaf_schema", "params"),
    [
        # Symmetric two-sided bounded
        ({"type": "float", "min": -2.0, "max": 2.0}, {"mean": 0.0, "std": 1.0, "min": -2.0, "max": 2.0}),
        # Asymmetric tail-truncated where mean is outside [min, max]
        ({"type": "float", "min": 1.5, "max": 3.5}, {"mean": 0.0, "std": 1.0, "min": 1.5, "max": 3.5}),
        # Lower-bounded only
        ({"type": "float", "min": 0.0}, {"mean": 1.0, "std": 2.0, "min": 0.0}),
        # Upper-bounded only
        ({"type": "float", "max": 5.0}, {"mean": 3.0, "std": 1.5, "max": 5.0}),
        # Unbounded
        ({"type": "float"}, {"mean": -10.0, "std": 3.5}),
    ],
)
@pytest.mark.parametrize("n", [1, 7, 37, 200])
def test_truncnorm_float_stratified_quantile_invariant(
    leaf_schema: dict,
    params: dict,
    n: int,
) -> None:
    """Verify the k-th sorted float sample lies in the k-th equal-probability quantile stratum."""
    schema = Schema({"z": leaf_schema})
    spec = DistributionSpec({"z": {"truncnorm": params}})
    dist = Distribution(schema, spec)

    sampler = Sampler(dist, seed=500 + n)
    samples = sampler.sample_n(n)
    sorted_vals = sorted(s["z"] for s in samples)

    mu = float(params["mean"])
    sigma = float(params["std"])
    a = float(params["min"]) if "min" in params else None
    b = float(params["max"]) if "max" in params else None

    eps = 1e-12
    for k, val in enumerate(sorted_vals):
        lo, hi = _stratum_bounds(mu=mu, sigma=sigma, a=a, b=b, n=n, k=k)
        assert val >= lo - eps, f"k={k}, n={n}: {val} < {lo}"
        assert val <= hi + eps, f"k={k}, n={n}: {val} > {hi}"


@pytest.mark.parametrize(
    ("mu", "sigma", "min_val", "max_val"),
    [
        (6.0, 2.0, 1, 12),
        (0.0, 1.2, 1, 5),
        (-2.5, 3.0, -6, 2),
        (4.0, 1.0, 4, 4),
    ],
)
def test_truncnorm_int_exact_rounded_pmf_alignment(
    mu: float,
    sigma: float,
    min_val: int,
    max_val: int,
) -> None:
    """Verify int truncnorm matches the exact rounded normal PMF equation in design/distribution.md."""
    schema = Schema({"k": {"type": "int", "min": min_val, "max": max_val}})
    spec = DistributionSpec(
        {
            "k": {
                "truncnorm": {
                    "mean": mu,
                    "std": sigma,
                    "min": min_val,
                    "max": max_val,
                }
            }
        }
    )
    dist = Distribution(schema, spec)
    pmf = _int_truncnorm_pmf(mu=mu, sigma=sigma, min_val=min_val, max_val=max_val)

    # Single large batch: each integer bin is a contiguous probability interval of width P(X=k),
    # so stratified sampling places within +-2 of n * P(X=k) samples in every bin.
    n_single = 2000
    single_batch = Sampler(dist, seed=99).sample_n(n_single)
    single_counts = Counter(s["k"] for s in single_batch)
    assert set(single_counts.keys()).issubset(set(pmf.keys()))
    for k, prob in pmf.items():
        assert abs(single_counts[k] - n_single * prob) <= 2.0

    # Multi-seed expectation: average empirical PMF matches theoretical PMF closely.
    num_trials = 50
    n_trial = 200
    agg_counts: Counter[int] = Counter()
    for seed in range(num_trials):
        for sample in Sampler(dist, seed=1000 + seed).sample_n(n_trial):
            agg_counts[sample["k"]] += 1

    total = num_trials * n_trial
    for k, prob in pmf.items():
        empirical = agg_counts[k] / total
        assert abs(empirical - prob) < 0.005


def test_cross_leaf_shuffle_independence() -> None:
    """Verify per-leaf Fisher-Yates shuffling eliminates cross-leaf stratified correlation."""
    schema = Schema(
        {
            "f1": {"type": "float", "min": -5.0, "max": 5.0},
            "f2": {"type": "float", "min": -5.0, "max": 5.0},
            "f3": {"type": "float", "min": -5.0, "max": 5.0},
            "f4": {"type": "float", "min": -5.0, "max": 5.0},
        }
    )
    tn = {"truncnorm": {"mean": 0.0, "std": 1.5, "min": -5.0, "max": 5.0}}
    spec = DistributionSpec({"f1": tn, "f2": tn, "f3": tn, "f4": tn})
    dist = Distribution(schema, spec)

    samples = Sampler(dist, seed=2026).sample_n(2000)
    names = ["f1", "f2", "f3", "f4"]
    cols = {name: [s[name] for s in samples] for name in names}

    # Each individual leaf sequence must be shuffled (not monotonically ordered).
    for name in names:
        seq = cols[name]
        inversions = sum(1 for i in range(len(seq) - 1) if seq[i] > seq[i + 1])
        assert inversions > 500

    # Every pair of distinct leaves must exhibit near-zero Pearson and Spearman correlation.
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            xs = cols[names[i]]
            ys = cols[names[j]]
            assert abs(_pearson(xs, ys)) < 0.08
            assert abs(_spearman(xs, ys)) < 0.08
