"""Unit tests for stochstruct.algorithms."""

from collections import Counter
import math
import random

import pytest

from stochstruct.algorithms import (
    ceil_to_float,
    floor_to_float,
    normal_cdf,
    normal_inv_cdf,
    sample_constant,
    sample_truncnorm_float,
    sample_truncnorm_int,
    sample_weights,
    shuffle_sequence,
)


class TestNormalCdfAndInvCdf:
    def test_normal_cdf_infinities_and_known_values(self) -> None:
        assert normal_cdf(-math.inf) == 0.0
        assert normal_cdf(math.inf) == 1.0
        assert normal_cdf(0.0) == pytest.approx(0.5, abs=1e-15)
        assert normal_cdf(1.0) == pytest.approx(0.8413447460685429, abs=1e-12)
        assert normal_cdf(-1.0) == pytest.approx(1.0 - normal_cdf(1.0), abs=1e-12)
        assert type(normal_cdf(0.0)) is float
        assert type(normal_cdf(-math.inf)) is float
        assert type(normal_cdf(math.inf)) is float

    def test_normal_inv_cdf_interior_round_trip(self) -> None:
        assert normal_inv_cdf(0.5) == pytest.approx(0.0, abs=1e-15)
        for p in (1e-6, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1e-6):
            z = normal_inv_cdf(p)
            assert type(z) is float
            assert math.isfinite(z)
            assert normal_cdf(z) == pytest.approx(p, abs=1e-10)

    def test_normal_inv_cdf_clamps_extreme_probabilities(self) -> None:
        p_min = math.nextafter(0.0, 1.0)
        p_max = math.nextafter(1.0, 0.0)

        z_min = normal_inv_cdf(p_min)
        z_max = normal_inv_cdf(p_max)

        assert type(z_min) is float and math.isfinite(z_min) and z_min < 0.0
        assert type(z_max) is float and math.isfinite(z_max) and z_max > 0.0

        assert normal_inv_cdf(0.0) == z_min
        assert normal_inv_cdf(-1.0) == z_min
        assert normal_inv_cdf(1.0) == z_max
        assert normal_inv_cdf(2.0) == z_max


class TestSampleConstant:
    def test_sample_constant_basic_and_types(self) -> None:
        assert sample_constant("warm", 1) == ["warm"]
        assert sample_constant(42, 5) == [42, 42, 42, 42, 42]

        bool_seq = sample_constant(True, 3)
        assert bool_seq == [True, True, True]
        assert all(type(x) is bool for x in bool_seq)

        float_seq = sample_constant(1.5, 2)
        assert float_seq == [1.5, 1.5]
        assert all(type(x) is float for x in float_seq)


class TestSampleWeights:
    def test_single_candidate(self) -> None:
        rng = random.Random(123)
        assert sample_weights(["only"], [1.0], 1, rng) == ["only"]
        assert sample_weights(["only"], [1.0], 7, rng) == ["only"] * 7

    def test_exact_integer_expectations_zero_remainder(self) -> None:
        candidates = ["a", "b", "c"]
        probs = [0.25, 0.5, 0.25]
        for seed in range(20):
            seq = sample_weights(candidates, probs, 12, random.Random(seed))
            assert len(seq) == 12
            assert seq == ["a"] * 3 + ["b"] * 6 + ["c"] * 3

    def test_quota_bound_and_length_across_seeds(self) -> None:
        candidates = ["warm", "cool", "neutral"]
        probs = [3 / 6, 2 / 6, 1 / 6]
        for n in (1, 2, 5, 10, 17, 100):
            for seed in range(30):
                seq = sample_weights(candidates, probs, n, random.Random(seed))
                assert len(seq) == n
                counts = Counter(seq)
                for cand, p in zip(candidates, probs):
                    expected = n * p
                    q = math.floor(expected)
                    c = counts[cand]
                    assert c in (q, q + 1)
                    assert abs(c - expected) < 1.0 + 1e-12

    def test_unbiasedness_across_many_seeds(self) -> None:
        candidates = ["a", "b", "c", "d"]
        probs = [0.13, 0.27, 0.41, 0.19]
        n = 11
        trials = 4000
        totals = Counter[str]()
        for seed in range(trials):
            totals.update(sample_weights(candidates, probs, n, random.Random(seed)))

        for cand, p in zip(candidates, probs):
            empirical_mean = totals[cand] / trials
            expected = n * p
            assert empirical_mean == pytest.approx(expected, abs=0.04)

    def test_many_tiny_remainders_and_floating_point_sum(self) -> None:
        m = 100
        candidates = list(range(m))
        probs = [1.0 / m] * m

        for n in (1, 7, 53, 100, 137):
            seq = sample_weights(candidates, probs, n, random.Random(n))
            assert len(seq) == n
            counts = Counter(seq)
            for cand, p in zip(candidates, probs):
                q = math.floor(n * p)
                assert counts[cand] in (q, q + 1)

        # Repeated 1/7 probabilities where float sum can slightly differ from 1.0
        seven_cands = list(range(7))
        seven_probs = [1.0 / 7.0] * 7
        for seed in range(50):
            seq = sample_weights(seven_cands, seven_probs, 10, random.Random(seed))
            assert len(seq) == 10
            counts = Counter(seq)
            assert all(counts[c] in (1, 2) for c in seven_cands)

    def test_deterministic_and_preserves_candidate_order(self) -> None:
        candidates = ["first", "second", "third"]
        probs = [0.2, 0.5, 0.3]
        seq1 = sample_weights(candidates, probs, 9, random.Random(99))
        seq2 = sample_weights(candidates, probs, 9, random.Random(99))
        assert seq1 == seq2
        order_index = {c: i for i, c in enumerate(candidates)}
        indices = [order_index[x] for x in seq1]
        assert indices == sorted(indices)


class TestSampleTruncnormFloat:
    def test_unbounded_empirical_alignment(self) -> None:
        mean, std = 10.0, 2.5
        n = 2000
        seq = sample_truncnorm_float(
            mean=mean,
            std=std,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
            n=n,
            rng=random.Random(42),
        )
        assert len(seq) == n
        assert all(type(x) is float and math.isfinite(x) for x in seq)
        # Stratified sampling yields monotonically non-decreasing values before shuffle.
        assert seq == sorted(seq)

        emp_mean = sum(seq) / n
        emp_var = sum((x - emp_mean) ** 2 for x in seq) / n
        assert emp_mean == pytest.approx(mean, abs=0.05)
        assert math.sqrt(emp_var) == pytest.approx(std, abs=0.05)

    def test_one_sided_and_two_sided_bounds(self) -> None:
        mean, std = 0.0, 1.0

        # Lower-bounded only
        cdf_a = normal_cdf((1.0 - mean) / std)
        lower_seq = sample_truncnorm_float(
            mean, std, cdf_a, 1.0, 1.0, None, 200, random.Random(1)
        )
        assert len(lower_seq) == 200
        assert all(type(x) is float and math.isfinite(x) and x >= 1.0 for x in lower_seq)

        # Upper-bounded only
        cdf_b = normal_cdf((-1.0 - mean) / std)
        upper_seq = sample_truncnorm_float(
            mean, std, 0.0, cdf_b, None, -1.0, 200, random.Random(2)
        )
        assert len(upper_seq) == 200
        assert all(type(x) is float and math.isfinite(x) and x <= -1.0 for x in upper_seq)

        # Two-sided bounded
        lo, hi = -0.5, 1.5
        cdf_lo = normal_cdf((lo - mean) / std)
        cdf_hi = normal_cdf((hi - mean) / std)
        bounded_seq = sample_truncnorm_float(
            mean, std, cdf_lo, cdf_hi, lo, hi, 300, random.Random(3)
        )
        assert len(bounded_seq) == 300
        assert all(
            type(x) is float and math.isfinite(x) and lo <= x <= hi
            for x in bounded_seq
        )

    def test_narrow_bounds_and_extreme_tails(self) -> None:
        # Very narrow interval around mean
        lo, hi = 5.0 - 1e-6, 5.0 + 1e-6
        cdf_lo = normal_cdf((lo - 5.0) / 1.0)
        cdf_hi = normal_cdf((hi - 5.0) / 1.0)
        narrow = sample_truncnorm_float(
            5.0, 1.0, cdf_lo, cdf_hi, lo, hi, 50, random.Random(7)
        )
        assert len(narrow) == 50
        assert all(type(x) is float and math.isfinite(x) and lo <= x <= hi for x in narrow)

        # Extreme right tail: cdf_a very close to 1.0
        lo_r, hi_r = 7.0, 8.0
        cdf_a_r = normal_cdf(lo_r)
        cdf_b_r = normal_cdf(hi_r)
        assert cdf_b_r - cdf_a_r > 0.0
        right_tail = sample_truncnorm_float(
            0.0, 1.0, cdf_a_r, cdf_b_r, lo_r, hi_r, 50, random.Random(8)
        )
        assert len(right_tail) == 50
        assert all(
            type(x) is float and math.isfinite(x) and lo_r <= x <= hi_r
            for x in right_tail
        )

        # Extreme left tail: cdf_b very close to 0.0
        lo_l, hi_l = -8.0, -7.0
        cdf_a_l = normal_cdf(lo_l)
        cdf_b_l = normal_cdf(hi_l)
        assert cdf_b_l - cdf_a_l > 0.0
        left_tail = sample_truncnorm_float(
            0.0, 1.0, cdf_a_l, cdf_b_l, lo_l, hi_l, 50, random.Random(9)
        )
        assert len(left_tail) == 50
        assert all(
            type(x) is float and math.isfinite(x) and lo_l <= x <= hi_l
            for x in left_tail
        )

    def test_clamping_with_int_bounds_still_returns_float(self) -> None:
        # Force clamping by giving extreme cdf values outside [0, 1] bounds.
        seq = sample_truncnorm_float(
            mean=0.0,
            std=100.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=0,
            max_bound=1,
            n=20,
            rng=random.Random(11),
        )
        assert all(type(x) is float and 0.0 <= x <= 1.0 for x in seq)


class TestSampleTruncnormInt:
    def test_unbounded_and_one_sided(self) -> None:
        mean, std = 10.0, 2.0
        n = 1000
        seq = sample_truncnorm_int(
            mean, std, 0.0, 1.0, None, None, n, random.Random(42)
        )
        assert len(seq) == n
        assert all(type(x) is int for x in seq)
        assert sum(seq) / n == pytest.approx(mean, abs=0.1)

        # Lower-bounded only
        min_b = 12
        cdf_a = normal_cdf((min_b - 0.5 - mean) / std)
        lower_seq = sample_truncnorm_int(
            mean, std, cdf_a, 1.0, min_b, None, 200, random.Random(43)
        )
        assert all(type(x) is int and x >= min_b for x in lower_seq)

        # Upper-bounded only
        max_b = 8
        cdf_b = normal_cdf((max_b + 0.5 - mean) / std)
        upper_seq = sample_truncnorm_int(
            mean, std, 0.0, cdf_b, None, max_b, 200, random.Random(44)
        )
        assert all(type(x) is int and x <= max_b for x in upper_seq)

    def test_two_sided_empirical_pmf_alignment(self) -> None:
        mean, std = 6.0, 2.0
        min_b, max_b = 1, 12
        cdf_a = normal_cdf((min_b - 0.5 - mean) / std)
        cdf_b = normal_cdf((max_b + 0.5 - mean) / std)
        n = 2000

        seq = sample_truncnorm_int(
            mean, std, cdf_a, cdf_b, min_b, max_b, n, random.Random(101)
        )
        assert len(seq) == n
        assert all(type(x) is int and min_b <= x <= max_b for x in seq)

        counts = Counter(seq)
        denom = cdf_b - cdf_a
        for k in range(min_b, max_b + 1):
            expected_p = (
                normal_cdf((k + 0.5 - mean) / std)
                - normal_cdf((k - 0.5 - mean) / std)
            ) / denom
            assert counts[k] / n == pytest.approx(expected_p, abs=0.01)

    def test_single_value_narrow_bound_and_extreme_tails(self) -> None:
        # min_bound == max_bound
        cdf_a = normal_cdf((5 - 0.5 - 5.0) / 2.0)
        cdf_b = normal_cdf((5 + 0.5 - 5.0) / 2.0)
        single = sample_truncnorm_int(
            5.0, 2.0, cdf_a, cdf_b, 5, 5, 30, random.Random(5)
        )
        assert single == [5] * 30
        assert all(type(x) is int for x in single)

        # Extreme right tail
        min_r, max_r = 6, 7
        cdf_a_r = normal_cdf(min_r - 0.5)
        cdf_b_r = normal_cdf(max_r + 0.5)
        right = sample_truncnorm_int(
            0.0, 1.0, cdf_a_r, cdf_b_r, min_r, max_r, 50, random.Random(6)
        )
        assert all(type(x) is int and min_r <= x <= max_r for x in right)

        # Extreme left tail
        min_l, max_l = -7, -6
        cdf_a_l = normal_cdf(min_l - 0.5)
        cdf_b_l = normal_cdf(max_l + 0.5)
        left = sample_truncnorm_int(
            0.0, 1.0, cdf_a_l, cdf_b_l, min_l, max_l, 50, random.Random(7)
        )
        assert all(type(x) is int and min_l <= x <= max_l for x in left)

    def test_float_bound_rounding_helpers_and_large_int_clamping(self) -> None:
        low = 2**53 + 1
        high = 2**53 + 4
        assert ceil_to_float(low) == float(2**53 + 2)
        assert floor_to_float(low) == float(2**53)
        assert ceil_to_float(high) == float(2**53 + 4)
        assert floor_to_float(high) == float(2**53 + 4)

        seq = sample_truncnorm_float(
            mean=float(2**53 + 2),
            std=10.0,
            cdf_a=normal_cdf((float(low) - float(2**53 + 2)) / 10.0),
            cdf_b=normal_cdf((float(high) - float(2**53 + 2)) / 10.0),
            min_bound=low,
            max_bound=high,
            n=30,
            rng=random.Random(12),
        )
        assert all(type(x) is float and low <= x <= high for x in seq)

    def test_int_truncnorm_bounded_clamping_handles_inf_z(self) -> None:
        # Force overflow in mean + std * inv_cdf(p) while bounded on both sides.
        seq = sample_truncnorm_int(
            mean=1e308,
            std=1e308,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=-10,
            max_bound=10,
            n=20,
            rng=random.Random(13),
        )
        assert all(type(x) is int and -10 <= x <= 10 for x in seq)


class TestShuffleSequence:
    def test_in_place_deterministic_permutation(self) -> None:
        seq1 = list(range(20))
        seq2 = list(range(20))
        ret = shuffle_sequence(seq1, random.Random(2026))
        assert ret is None
        shuffle_sequence(seq2, random.Random(2026))

        assert seq1 == seq2
        assert sorted(seq1) == list(range(20))
        assert seq1 != list(range(20))
