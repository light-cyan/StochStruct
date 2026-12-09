"""Acceptance tests for extended batch sampling algorithms and two-stage mixture matching.

Traceability:
- design/sampling.md: uniform float stratified convex combination and exact big-int
  stratification x_k = min + floor((k * M + r_k) / n).
- design/sampling.md: lognorm log-domain stratified jittering (continuous CDF and
  int rounded PMF with lower cutoff max(0, k - 0.5)).
- design/sampling.md: exp memoryless shifted stratification z_k = a - log1p(u_k * D) / rate
  (continuous CDF and int rounded PMF).
- design/sampling.md: triangular piecewise overflow-safe convex stratification
  (continuous CDF across interior/boundary modes & wide float64 spans, and int rounded PMF).
- design/sampling.md: geometric discrete stratified inverse transform with local
  quantile calibration (degenerate p=1 / a=b, unbounded, and bounded PMFs).
- design/sampling.md: mixture two-stage unbiased quota allocation (|n_j - n * p_j| < 1,
  E[n_j] = n * p_j, zero-weight quota 0), base-primitive subsequence concatenation,
  and column-level Fisher-Yates shuffle eliminating ordering artifacts and cross-field
  correlation.
"""

from __future__ import annotations

from collections import Counter
import math
import statistics

import pytest

from stochstruct import Distribution, DistributionSpec, Sampler, Schema


_NORMAL = statistics.NormalDist(0.0, 1.0)


def _psi(x: float, mu: float, sigma: float) -> float:
    if x <= 0.0:
        return 0.0
    if math.isinf(x):
        return 1.0
    return _NORMAL.cdf((math.log(x) - mu) / sigma)


def _tri_cdf(x: float, a: float, b: float, c: float) -> float:
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    if x <= c:
        return ((x - a) ** 2) / ((b - a) * (c - a))
    return 1.0 - ((b - x) ** 2) / ((b - a) * (b - c))


class TestUniformBatchAlgorithms:
    """Traceability: design/sampling.md - uniform float and int batch algorithms."""

    def test_uniform_float_stratified_occupancy_and_extreme_span_safety(self) -> None:
        """design/sampling.md: u_k in [k/n, (k+1)/n) places sorted z_k one per equal stratum."""
        a, b = -3.0, 9.0
        n = 64
        schema = Schema({"x": {"type": "float", "min": a, "max": b}})
        dist = Distribution(
            schema, DistributionSpec({"x": {"uniform": {"min": a, "max": b}}})
        )

        for seed in range(10):
            vals = sorted(s["x"] for s in Sampler(dist, seed=seed).sample_n(n))
            for k, val in enumerate(vals):
                lo = a + (k / n) * (b - a)
                hi = a + ((k + 1) / n) * (b - a)
                assert lo - 1e-12 <= val <= hi + 1e-12

        # Convex combination (1 - u_k)*a + u_k*b never overflows when b - a > float64 max.
        wide_s = Schema({"x": {"type": "float", "min": -1e308, "max": 1e308}})
        wide_d = Distribution(
            wide_s,
            DistributionSpec({"x": {"uniform": {"min": -1e308, "max": 1e308}}}),
        )
        wide_vals = sorted(s["x"] for s in Sampler(wide_d, seed=7).sample_n(40))
        assert all(math.isfinite(v) and -1e308 <= v <= 1e308 for v in wide_vals)
        assert wide_vals[:20][-1] < 0.0 < wide_vals[20:][0]

    def test_uniform_int_exact_arbitrary_precision_stratification_and_unbiasedness(
        self,
    ) -> None:
        """design/sampling.md: x_k = min + floor((k*M + r_k)/n) has marginal 1/M and exact big-int math."""
        # Arbitrary-precision 100-digit integer interval where float64 cannot distinguish values.
        base = 10**100
        lo, hi = base, base + 3  # M = 4
        big_s = Schema({"x": {"type": "int", "min": lo, "max": hi}})
        big_d = Distribution(
            big_s, DistributionSpec({"x": {"uniform": {"min": lo, "max": hi}}})
        )

        # When n is a multiple of M (n = 40, M = 4), floor((k*4 + r_k)/40) hits each integer exactly 10 times!
        batch_exact = Sampler(big_d, seed=11).sample_n(40)
        counts_exact = Counter(s["x"] for s in batch_exact)
        for cand in range(lo, hi + 1):
            assert counts_exact[cand] == 10

        # When n / M is fractional (n = 6, M = 4 -> expected 1.5 each), unbiased across seeds.
        n = 6
        trials = 2400
        totals: Counter[int] = Counter()
        for seed in range(trials):
            for s in Sampler(big_d, seed=seed).sample_n(n):
                totals[s["x"]] += 1
        for cand in range(lo, hi + 1):
            assert totals[cand] / trials == pytest.approx(n / 4, abs=0.04)


class TestLognormExpAndTriangularBatchAlgorithms:
    """Traceability: design/sampling.md - lognorm, exp, and triangular CDF/PMF matching."""

    def test_lognorm_float_cdf_and_int_rounded_pmf_alignment(self) -> None:
        """design/distribution.md & design/sampling.md: lognorm continuous CDF and rounded int PMF."""
        mu, sigma = 0.8, 0.7
        a_f, b_f = 0.5, 12.0
        n = 2000

        flt_s = Schema({"x": {"type": "float", "min": a_f, "max": b_f}})
        flt_d = Distribution(
            flt_s,
            DistributionSpec(
                {"x": {"lognorm": {"mean": mu, "std": sigma, "min": a_f, "max": b_f}}}
            ),
        )
        flt_vals = [s["x"] for s in Sampler(flt_d, seed=21).sample_n(n)]
        denom_f = _psi(b_f, mu, sigma) - _psi(a_f, mu, sigma)
        for thresh in (1.0, 2.0, 3.5, 6.0, 9.0):
            emp_cdf = sum(1 for v in flt_vals if v <= thresh) / n
            theo_cdf = (_psi(thresh, mu, sigma) - _psi(a_f, mu, sigma)) / denom_f
            assert abs(emp_cdf - theo_cdf) < 0.002

        # Int lognorm with min=0, max=8 tests half-bin [0, 0.5] at k=0 and [k-0.5, k+0.5] for k >= 1.
        int_s = Schema({"k": {"type": "int", "min": 0, "max": 8}})
        int_d = Distribution(
            int_s,
            DistributionSpec(
                {"k": {"lognorm": {"mean": 0.4, "std": 0.8, "min": 0, "max": 8}}}
            ),
        )
        int_counts = Counter(s["k"] for s in Sampler(int_d, seed=22).sample_n(n))
        denom_i = _psi(8.5, 0.4, 0.8) - _psi(0.0, 0.4, 0.8)
        for k in range(0, 9):
            p_k = (
                _psi(k + 0.5, 0.4, 0.8) - _psi(max(0.0, k - 0.5), 0.4, 0.8)
            ) / denom_i
            assert abs(int_counts[k] / n - p_k) < 0.002

    def test_exp_float_cdf_and_int_rounded_pmf_alignment(self) -> None:
        """design/distribution.md & design/sampling.md: exp continuous CDF and rounded int PMF."""
        rate = 0.6
        a_f, b_f = 1.0, 6.0
        n = 2000

        flt_s = Schema({"x": {"type": "float", "min": a_f, "max": b_f}})
        flt_d = Distribution(
            flt_s,
            DistributionSpec({"x": {"exp": {"rate": rate, "min": a_f, "max": b_f}}}),
        )
        flt_vals = [s["x"] for s in Sampler(flt_d, seed=31).sample_n(n)]
        denom_f = 1.0 - math.exp(-rate * (b_f - a_f))
        for thresh in (1.5, 2.5, 3.5, 5.0):
            emp_cdf = sum(1 for v in flt_vals if v <= thresh) / n
            theo_cdf = (1.0 - math.exp(-rate * (thresh - a_f))) / denom_f
            assert abs(emp_cdf - theo_cdf) < 0.002

        # Int exp with omitted min (a = 0) and max = 6.
        int_s = Schema({"k": {"type": "int", "min": 0, "max": 6}})
        int_d = Distribution(
            int_s,
            DistributionSpec({"k": {"exp": {"rate": rate, "max": 6}}}),
        )
        int_counts = Counter(s["k"] for s in Sampler(int_d, seed=32).sample_n(n))
        denom_i = 1.0 - math.exp(-rate * 6.5)
        for k in range(0, 7):
            l_k = max(0.0, k - 0.5)
            r_k = k + 0.5
            p_k = (math.exp(-rate * l_k) - math.exp(-rate * r_k)) / denom_i
            assert abs(int_counts[k] / n - p_k) < 0.002

    def test_triangular_float_cdf_boundary_modes_and_int_rounded_pmf(self) -> None:
        """design/distribution.md & design/sampling.md: triangular interior/boundary modes and int PMF."""
        n = 2000
        for a_f, b_f, mode_f in (
            (0.0, 10.0, 3.0),
            (0.0, 10.0, 0.0),
            (0.0, 10.0, 10.0),
        ):
            flt_s = Schema({"x": {"type": "float", "min": a_f, "max": b_f}})
            flt_d = Distribution(
                flt_s,
                DistributionSpec(
                    {"x": {"triangular": {"min": a_f, "max": b_f, "mode": mode_f}}}
                ),
            )
            vals = [s["x"] for s in Sampler(flt_d, seed=41).sample_n(n)]
            for thresh in (2.0, 5.0, 8.0):
                emp_cdf = sum(1 for v in vals if v <= thresh) / n
                theo_cdf = _tri_cdf(thresh, a_f, b_f, mode_f)
                assert abs(emp_cdf - theo_cdf) < 0.002

        # Int triangular on [1, 6] with mode=2.5 -> continuous support [0.5, 6.5].
        int_s = Schema({"k": {"type": "int", "min": 1, "max": 6}})
        int_d = Distribution(
            int_s,
            DistributionSpec(
                {"k": {"triangular": {"min": 1, "max": 6, "mode": 2.5}}}
            ),
        )
        counts = Counter(s["k"] for s in Sampler(int_d, seed=42).sample_n(n))
        for k in range(1, 7):
            p_k = _tri_cdf(k + 0.5, 0.5, 6.5, 2.5) - _tri_cdf(k - 0.5, 0.5, 6.5, 2.5)
            assert abs(counts[k] / n - p_k) < 0.002


class TestGeometricBatchAlgorithm:
    """Traceability: design/sampling.md - geometric discrete stratified inverse transform."""

    def test_geometric_unbounded_bounded_and_degenerate_pmf(self) -> None:
        """design/distribution.md & design/sampling.md: geometric matches exact truncated PMF."""
        p = 0.35
        n = 2500

        # Unbounded on {0, 1, 2, ...}
        s_open = Schema({"k": {"type": "int", "min": 0}})
        d_open = Distribution(
            s_open, DistributionSpec({"k": {"geometric": {"p": p}}})
        )
        counts_open = Counter(s["k"] for s in Sampler(d_open, seed=51).sample_n(n))
        for k in range(8):
            p_k = ((1.0 - p) ** k) * p
            assert abs(counts_open[k] / n - p_k) < 0.002

        # Bounded on [3, 8] (N = 5)
        a, b = 3, 8
        span = b - a
        s_bnd = Schema({"k": {"type": "int", "min": a, "max": b}})
        d_bnd = Distribution(
            s_bnd,
            DistributionSpec({"k": {"geometric": {"p": p, "min": a, "max": b}}}),
        )
        counts_bnd = Counter(s["k"] for s in Sampler(d_bnd, seed=52).sample_n(n))
        denom = 1.0 - (1.0 - p) ** (span + 1)
        for k in range(a, b + 1):
            p_k = (((1.0 - p) ** (k - a)) * p) / denom
            assert abs(counts_bnd[k] / n - p_k) < 0.002

        # Degenerate a == b with 0 < p < 1 produces constant a.
        d_eq = Distribution(
            s_bnd,
            DistributionSpec({"k": {"geometric": {"p": 0.4, "min": 5, "max": 5}}}),
        )
        assert [s["k"] for s in Sampler(d_eq, seed=53).sample_n(15)] == [5] * 15


class TestMixtureBatchAlgorithmAndUnbiasedness:
    """Traceability: design/sampling.md - mixture two-stage unbiased quota and shuffling."""

    def test_mixture_component_quota_bounds_zero_weight_and_unbiased_expectation(
        self,
    ) -> None:
        """design/sampling.md: |n_j - n*p_j| < 1 in every batch, E[n_j] = n*p_j, w_j=0 gets 0."""
        # Disjoint intervals identify exact component origin for every sampled value.
        schema = Schema({"x": {"type": "float", "min": -50.0, "max": 250.0}})
        # Positive weights: 2, 5, 3 -> p = (0.2, 0.5, 0.3); zero weight component at -25.0.
        spec = DistributionSpec(
            {
                "x": {
                    "mixture": [
                        {"weight": 0.0, "dist": -25.0},
                        {"weight": 2, "dist": {"uniform": {"min": 0.0, "max": 10.0}}},
                        {
                            "weight": 5,
                            "dist": {
                                "triangular": {
                                    "min": 50.0,
                                    "max": 60.0,
                                    "mode": 55.0,
                                }
                            },
                        },
                        {
                            "weight": 3,
                            "dist": {"exp": {"rate": 0.5, "min": 100.0, "max": 120.0}},
                        },
                        {"weight": 0, "dist": 200.0},
                    ]
                }
            }
        )
        dist = Distribution(schema, spec)
        probs = (0.2, 0.5, 0.3)

        def _classify(v: float) -> int:
            if 0.0 <= v <= 10.0:
                return 0
            if 50.0 <= v <= 60.0:
                return 1
            if 100.0 <= v <= 120.0:
                return 2
            raise AssertionError(f"Unexpected value from zero-weight component: {v}")

        # Across arbitrary batch sizes n and seeds, |n_j - n * p_j| < 1 holds deterministically.
        for n in (1, 2, 3, 7, 10, 13, 29, 50):
            for seed in range(25):
                batch = Sampler(dist, seed=seed).sample_n(n)
                comp_counts = Counter(_classify(s["x"]) for s in batch)
                assert sum(comp_counts.values()) == n
                for j, p_j in enumerate(probs):
                    expected = n * p_j
                    q_j = math.floor(expected)
                    assert comp_counts[j] in (q_j, q_j + 1)
                    assert abs(comp_counts[j] - expected) < 1.0 + 1e-12

        # Unbiased expectation E[n_j] = n * p_j when n * p_j are all fractional (n = 7: 1.4, 3.5, 2.1).
        n = 7
        trials = 3000
        totals = [0, 0, 0]
        for seed in range(trials):
            for s in Sampler(dist, seed=seed).sample_n(n):
                totals[_classify(s["x"])] += 1
        for j, p_j in enumerate(probs):
            assert totals[j] / trials == pytest.approx(n * p_j, abs=0.04)

    def test_mixture_overlapping_continuous_cdf_and_discrete_pmf_alignment(
        self,
    ) -> None:
        """design/distribution.md & design/sampling.md: P(X in A) = sum_j p_j P_j(X in A)."""
        schema = Schema(
            {
                "cont": {"type": "float", "min": 0.0, "max": 10.0},
                "disc": {"type": "int", "min": 0, "max": 4},
            }
        )
        # Overlapping continuous mixture on [0, 10]:
        # 0.25 * Uniform(0, 10) + 0.45 * Triangular(0, 10, mode=2) + 0.30 * Exp(rate=0.5, [0, 10])
        # Overlapping discrete mixture on {0..4}:
        # 0.20 * Constant(2) + 0.50 * Weights({0:1, 1:1, 2:2}) + 0.30 * UniformInt(1, 4)
        spec = DistributionSpec(
            {
                "cont": {
                    "mixture": [
                        {
                            "weight": 25,
                            "dist": {"uniform": {"min": 0.0, "max": 10.0}},
                        },
                        {
                            "weight": 45,
                            "dist": {
                                "triangular": {"min": 0.0, "max": 10.0, "mode": 2.0}
                            },
                        },
                        {
                            "weight": 30,
                            "dist": {"exp": {"rate": 0.5, "min": 0.0, "max": 10.0}},
                        },
                    ]
                },
                "disc": {
                    "mixture": [
                        {"weight": 2, "dist": 2},
                        {"weight": 5, "dist": {"weights": {0: 1, 1: 1, 2: 2}}},
                        {"weight": 3, "dist": {"uniform": {"min": 1, "max": 4}}},
                    ]
                },
            }
        )
        dist = Distribution(schema, spec)
        n = 4000
        batch = Sampler(dist, seed=77).sample_n(n)

        cont_vals = [s["cont"] for s in batch]
        exp_denom = 1.0 - math.exp(-0.5 * 10.0)
        for thresh in (1.0, 2.0, 4.0, 7.0):
            f_uni = thresh / 10.0
            f_tri = _tri_cdf(thresh, 0.0, 10.0, 2.0)
            f_exp = (1.0 - math.exp(-0.5 * thresh)) / exp_denom
            theo_cdf = 0.25 * f_uni + 0.45 * f_tri + 0.30 * f_exp
            emp_cdf = sum(1 for v in cont_vals if v <= thresh) / n
            assert abs(emp_cdf - theo_cdf) < 0.003

        disc_counts = Counter(s["disc"] for s in batch)
        expected_pmf = {
            0: 0.50 * 0.25,
            1: 0.50 * 0.25 + 0.30 * 0.25,
            2: 0.20 * 1.0 + 0.50 * 0.50 + 0.30 * 0.25,
            3: 0.30 * 0.25,
            4: 0.30 * 0.25,
        }
        for k, p_k in expected_pmf.items():
            assert abs(disc_counts[k] / n - p_k) < 0.002

    def test_mixture_column_shuffle_eliminates_concatenation_order_and_cross_correlation(
        self,
    ) -> None:
        """design/sampling.md: Top-level step 2 rng.shuffle mixes concatenated subcomponents independently."""
        schema = Schema(
            {
                "m1": {"type": "float", "min": 0.0, "max": 100.0},
                "m2": {"type": "float", "min": 0.0, "max": 100.0},
            }
        )
        mix_cfg = {
            "mixture": [
                {"weight": 1, "dist": {"uniform": {"min": 0.0, "max": 1.0}}},
                {"weight": 1, "dist": {"uniform": {"min": 99.0, "max": 100.0}}},
            ]
        }
        dist = Distribution(schema, DistributionSpec({"m1": mix_cfg, "m2": mix_cfg}))
        n = 400
        batch = Sampler(dist, seed=88).sample_n(n)
        xs = [s["m1"] for s in batch]
        ys = [s["m2"] for s in batch]

        # Before shuffling, first 200 elements would all be <= 1.0; after shuffling, roughly half (~100) are <= 1.0.
        first_half_low_x = sum(1 for v in xs[:200] if v <= 1.0)
        first_half_low_y = sum(1 for v in ys[:200] if v <= 1.0)
        assert 70 <= first_half_low_x <= 130
        assert 70 <= first_half_low_y <= 130

        # Independent column shuffles avoid cross-field component lockstep (~0.25 joint low-low probability).
        both_low = sum(1 for x, y in zip(xs, ys) if x <= 1.0 and y <= 1.0) / n
        assert abs(both_low - 0.25) < 0.06
