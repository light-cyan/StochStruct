"""Unit tests for stochstruct.algorithms."""

from collections import Counter
import math
import random

import pytest

from stochstruct.algorithms import (
    PROB_MAX,
    allocate_quotas,
    ceil_to_float,
    floor_to_float,
    normal_cdf,
    normal_inv_cdf,
    normal_quantile,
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


class TestAllocateQuotas:
    def test_single_prob_and_zero_remainder(self) -> None:
        assert allocate_quotas([1.0], 1, random.Random(1)) == [1]
        assert allocate_quotas([1.0], 7, random.Random(1)) == [7]
        for seed in range(10):
            assert allocate_quotas([0.25, 0.5, 0.25], 12, random.Random(seed)) == [
                3,
                6,
                3,
            ]

    def test_quota_bounds_sum_and_unbiasedness(self) -> None:
        probs = [0.13, 0.27, 0.41, 0.19]
        for n in (1, 2, 5, 11, 37):
            for seed in range(25):
                quotas = allocate_quotas(probs, n, random.Random(seed))
                assert len(quotas) == len(probs)
                assert sum(quotas) == n
                for q, p in zip(quotas, probs):
                    base = math.floor(n * p)
                    assert q in (base, base + 1)

        n = 11
        trials = 4000
        totals = [0] * len(probs)
        for seed in range(trials):
            for idx, q in enumerate(allocate_quotas(probs, n, random.Random(seed))):
                totals[idx] += q
        for total, p in zip(totals, probs):
            assert total / trials == pytest.approx(n * p, abs=0.04)

    def test_many_tiny_remainders_and_floating_point_sum(self) -> None:
        m = 100
        probs = [1.0 / m] * m

        for n in (1, 7, 53, 100, 137):
            quotas = allocate_quotas(probs, n, random.Random(n))
            assert sum(quotas) == n
            for q, p in zip(quotas, probs):
                base = math.floor(n * p)
                assert q in (base, base + 1)

        # Repeated 1/7 probabilities where float sum can slightly differ from 1.0
        seven_probs = [1.0 / 7.0] * 7
        for seed in range(50):
            quotas = allocate_quotas(seven_probs, 10, random.Random(seed))
            assert sum(quotas) == 10
            assert all(q in (1, 2) for q in quotas)


class TestSampleWeights:
    def test_candidate_expansion_order_and_zero_quota_omission(self) -> None:
        candidates = ["a", "b", "c"]
        probs = [0.25, 0.5, 0.25]
        seq = sample_weights(candidates, probs, 12, random.Random(0))
        assert seq == ["a"] * 3 + ["b"] * 6 + ["c"] * 3

        # Matches allocate_quotas on the same RNG stream and omits zero-quota entries
        probs_frac = [0.13, 0.27, 0.41, 0.19]
        cands = ["w", "x", "y", "z"]
        for n in (1, 2, 11):
            quotas = allocate_quotas(probs_frac, n, random.Random(42))
            expected = [c for c, q in zip(cands, quotas) for _ in range(q)]
            assert sample_weights(cands, probs_frac, n, random.Random(42)) == expected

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
        seq = sample_truncnorm(
            mean=mean,
            std=std,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=None,
            max_bound=None,
            is_int=False,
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
        lower_seq = sample_truncnorm(
            mean, std, cdf_a, 1.0, 1.0, None, False, 200, random.Random(1)
        )
        assert len(lower_seq) == 200
        assert all(type(x) is float and math.isfinite(x) and x >= 1.0 for x in lower_seq)

        # Upper-bounded only
        cdf_b = normal_cdf((-1.0 - mean) / std)
        upper_seq = sample_truncnorm(
            mean, std, 0.0, cdf_b, None, -1.0, False, 200, random.Random(2)
        )
        assert len(upper_seq) == 200
        assert all(type(x) is float and math.isfinite(x) and x <= -1.0 for x in upper_seq)

        # Two-sided bounded
        lo, hi = -0.5, 1.5
        cdf_lo = normal_cdf((lo - mean) / std)
        cdf_hi = normal_cdf((hi - mean) / std)
        bounded_seq = sample_truncnorm(
            mean, std, cdf_lo, cdf_hi, lo, hi, False, 300, random.Random(3)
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
        narrow = sample_truncnorm(
            5.0, 1.0, cdf_lo, cdf_hi, lo, hi, False, 50, random.Random(7)
        )
        assert len(narrow) == 50
        assert all(type(x) is float and math.isfinite(x) and lo <= x <= hi for x in narrow)

        # Extreme right tail: cdf_a very close to 1.0
        lo_r, hi_r = 7.0, 8.0
        cdf_a_r = normal_cdf(lo_r)
        cdf_b_r = normal_cdf(hi_r)
        assert cdf_b_r - cdf_a_r > 0.0
        right_tail = sample_truncnorm(
            0.0, 1.0, cdf_a_r, cdf_b_r, lo_r, hi_r, False, 50, random.Random(8)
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
        left_tail = sample_truncnorm(
            0.0, 1.0, cdf_a_l, cdf_b_l, lo_l, hi_l, False, 50, random.Random(9)
        )
        assert len(left_tail) == 50
        assert all(
            type(x) is float and math.isfinite(x) and lo_l <= x <= hi_l
            for x in left_tail
        )

    def test_clamping_with_precompiled_float_bounds(self) -> None:
        # Force clamping by giving extreme cdf values outside [0.0, 1.0] bounds.
        seq = sample_truncnorm(
            mean=0.0,
            std=100.0,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=0.0,
            max_bound=1.0,
            is_int=False,
            n=20,
            rng=random.Random(11),
        )
        assert all(type(x) is float and 0.0 <= x <= 1.0 for x in seq)

    def test_opposite_sign_extreme_mean_and_std_avoids_intermediate_overflow(
        self,
    ) -> None:
        mean, std = -1e308, 1e308
        lo, hi = 1.0e308, 1.5e308
        cdf_a = normal_cdf(2.0)
        cdf_b = normal_cdf(2.5)
        q_mid = normal_quantile(mean, std, 0.5 * (cdf_a + cdf_b))
        assert lo < q_mid < hi

        seq = sample_truncnorm(
            mean=mean,
            std=std,
            cdf_a=cdf_a,
            cdf_b=cdf_b,
            min_bound=lo,
            max_bound=hi,
            is_int=False,
            n=100,
            rng=random.Random(17),
        )
        assert all(type(x) is float and lo <= x <= hi for x in seq)
        assert min(seq) < 1.05e308
        assert max(seq) < hi


class TestSampleTruncnormInt:
    def test_unbounded_and_one_sided(self) -> None:
        mean, std = 10.0, 2.0
        n = 1000
        seq = sample_truncnorm(
            mean, std, 0.0, 1.0, None, None, True, n, random.Random(42)
        )
        assert len(seq) == n
        assert all(type(x) is int for x in seq)
        assert sum(seq) / n == pytest.approx(mean, abs=0.1)

        # Lower-bounded only
        min_b = 12
        cdf_a = normal_cdf((min_b - 0.5 - mean) / std)
        lower_seq = sample_truncnorm(
            mean, std, cdf_a, 1.0, min_b, None, True, 200, random.Random(43)
        )
        assert all(type(x) is int and x >= min_b for x in lower_seq)

        # Upper-bounded only
        max_b = 8
        cdf_b = normal_cdf((max_b + 0.5 - mean) / std)
        upper_seq = sample_truncnorm(
            mean, std, 0.0, cdf_b, None, max_b, True, 200, random.Random(44)
        )
        assert all(type(x) is int and x <= max_b for x in upper_seq)

    def test_two_sided_empirical_pmf_alignment(self) -> None:
        mean, std = 6.0, 2.0
        min_b, max_b = 1, 12
        cdf_a = normal_cdf((min_b - 0.5 - mean) / std)
        cdf_b = normal_cdf((max_b + 0.5 - mean) / std)
        n = 2000

        seq = sample_truncnorm(
            mean, std, cdf_a, cdf_b, min_b, max_b, True, n, random.Random(101)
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
        single = sample_truncnorm(
            5.0, 2.0, cdf_a, cdf_b, 5, 5, True, 30, random.Random(5)
        )
        assert single == [5] * 30
        assert all(type(x) is int for x in single)

        # Extreme right tail
        min_r, max_r = 6, 7
        cdf_a_r = normal_cdf(min_r - 0.5)
        cdf_b_r = normal_cdf(max_r + 0.5)
        right = sample_truncnorm(
            0.0, 1.0, cdf_a_r, cdf_b_r, min_r, max_r, True, 50, random.Random(6)
        )
        assert all(type(x) is int and min_r <= x <= max_r for x in right)

        # Extreme left tail
        min_l, max_l = -7, -6
        cdf_a_l = normal_cdf(min_l - 0.5)
        cdf_b_l = normal_cdf(max_l + 0.5)
        left = sample_truncnorm(
            0.0, 1.0, cdf_a_l, cdf_b_l, min_l, max_l, True, 50, random.Random(7)
        )
        assert all(type(x) is int and min_l <= x <= max_l for x in left)

    def test_float_bound_rounding_helpers_and_large_int_clamping(self) -> None:
        low = 2**53 + 1
        high = 2**53 + 4
        assert ceil_to_float(low) == float(2**53 + 2)
        assert floor_to_float(low) == float(2**53)
        assert ceil_to_float(high) == float(2**53 + 4)
        assert floor_to_float(high) == float(2**53 + 4)

        seq = sample_truncnorm(
            mean=float(2**53 + 2),
            std=10.0,
            cdf_a=normal_cdf((float(low) - float(2**53 + 2)) / 10.0),
            cdf_b=normal_cdf((float(high) - float(2**53 + 2)) / 10.0),
            min_bound=ceil_to_float(low),
            max_bound=floor_to_float(high),
            is_int=False,
            n=30,
            rng=random.Random(12),
        )
        assert all(type(x) is float and low <= x <= high for x in seq)

    def test_int_truncnorm_bounded_clamping_handles_inf_z(self) -> None:
        # Force overflow in mean + std * inv_cdf(p) while bounded on both sides.
        seq = sample_truncnorm(
            mean=1e308,
            std=1e308,
            cdf_a=0.0,
            cdf_b=1.0,
            min_bound=-10,
            max_bound=10,
            is_int=True,
            n=20,
            rng=random.Random(13),
        )
        assert all(type(x) is int and -10 <= x <= 10 for x in seq)


class TestSampleUniform:
    def test_uniform_int_single_and_exact_stratification(self) -> None:
        assert sample_uniform_int(7, 7, 10, random.Random(1)) == [7] * 10

        n = 1000
        seq = sample_uniform_int(1, 5, n, random.Random(42))
        assert len(seq) == n
        assert all(type(x) is int and 1 <= x <= 5 for x in seq)
        counts = Counter(seq)
        for v in range(1, 6):
            assert counts[v] == 200

    def test_uniform_int_unbiasedness_and_large_integers(self) -> None:
        trials = 3000
        n = 7
        totals = Counter[int]()
        for seed in range(trials):
            totals.update(sample_uniform_int(0, 4, n, random.Random(seed)))
        for v in range(5):
            assert totals[v] / trials == pytest.approx(n / 5, abs=0.04)

        big_min = 10**100
        big_max = 10**100 + 3
        big_seq = sample_uniform_int(big_min, big_max, 8, random.Random(99))
        assert all(type(x) is int and big_min <= x <= big_max for x in big_seq)
        assert Counter(big_seq) == {big_min + i: 2 for i in range(4)}

    def test_uniform_float_alignment_and_extreme_range(self) -> None:
        n = 2000
        seq = sample_uniform_float(-2.0, 6.0, -2.0, 6.0, n, random.Random(42))
        assert len(seq) == n
        assert all(type(x) is float and -2.0 <= x <= 6.0 for x in seq)
        assert seq == sorted(seq)
        emp_mean = sum(seq) / n
        emp_var = sum((x - emp_mean) ** 2 for x in seq) / n
        assert emp_mean == pytest.approx(2.0, abs=0.02)
        assert emp_var == pytest.approx(64.0 / 12.0, abs=0.05)

        extreme = sample_uniform_float(-1e308, 1e308, -1e308, 1e308, 50, random.Random(7))
        assert all(type(x) is float and math.isfinite(x) and -1e308 <= x <= 1e308 for x in extreme)


class TestSampleLognorm:
    def test_float_unbounded_and_bounded(self) -> None:
        mean, std = 0.5, 0.4
        n = 2000
        seq = sample_lognorm(mean, std, 0.0, 1.0, 0.0, None, False, n, random.Random(42))
        assert len(seq) == n
        assert all(type(x) is float and math.isfinite(x) and x >= 0.0 for x in seq)
        expected_mean = math.exp(mean + 0.5 * std * std)
        assert sum(seq) / n == pytest.approx(expected_mean, rel=0.02)

        lo, hi = 1.0, 3.0
        cdf_a = normal_cdf((math.log(lo) - mean) / std)
        cdf_b = normal_cdf((math.log(hi) - mean) / std)
        bounded = sample_lognorm(mean, std, cdf_a, cdf_b, lo, hi, False, 500, random.Random(7))
        assert all(type(x) is float and lo <= x <= hi for x in bounded)

    def test_int_pmf_and_overflow_clamping(self) -> None:
        mean, std = 1.0, 0.5
        min_b, max_b = 0, 8
        cdf_a = 0.0
        cdf_b = normal_cdf((math.log(max_b + 0.5) - mean) / std)
        n = 2000
        seq = sample_lognorm(mean, std, cdf_a, cdf_b, min_b, max_b, True, n, random.Random(101))
        assert all(type(x) is int and min_b <= x <= max_b for x in seq)

        counts = Counter(seq)
        for k in range(min_b, max_b + 1):
            hi_c = normal_cdf((math.log(k + 0.5) - mean) / std)
            lo_c = 0.0 if k == 0 else normal_cdf((math.log(k - 0.5) - mean) / std)
            expected_p = (hi_c - lo_c) / (cdf_b - cdf_a)
            assert counts[k] / n == pytest.approx(expected_p, abs=0.01)

        # Force math.exp overflow while upper-bounded.
        clamped = sample_lognorm(
            1000.0, 100.0, 0.0, 1.0, 0, 50, True, 30, random.Random(13)
        )
        assert all(type(x) is int and 0 <= x <= 50 for x in clamped)


class TestSampleExp:
    def test_float_unbounded_and_truncated(self) -> None:
        rate = 0.5
        n = 2000
        seq = sample_exp(0.0, rate, -1.0, 0.0, None, False, n, random.Random(42))
        assert len(seq) == n
        assert all(type(x) is float and math.isfinite(x) and x >= 0.0 for x in seq)
        assert sum(seq) / n == pytest.approx(1.0 / rate, rel=0.02)

        a, b = 2.0, 5.0
        trunc_factor = math.expm1(-rate * (b - a))
        bounded = sample_exp(a, rate, trunc_factor, a, b, False, 1000, random.Random(7))
        assert all(type(x) is float and a <= x <= b for x in bounded)
        # Expected mean of Exp(rate) truncated to [a, b]: a + 1/rate - (b - a) / (exp(rate*(b-a)) - 1)
        expected_mean = a + 1.0 / rate - (b - a) / math.expm1(rate * (b - a))
        assert sum(bounded) / len(bounded) == pytest.approx(expected_mean, abs=0.02)

    def test_int_pmf_alignment(self) -> None:
        rate = 0.4
        min_b, max_b = 1, 6
        a = min_b - 0.5
        b = max_b + 0.5
        trunc_factor = math.expm1(-rate * (b - a))
        n = 2000
        seq = sample_exp(a, rate, trunc_factor, min_b, max_b, True, n, random.Random(19))
        assert all(type(x) is int and min_b <= x <= max_b for x in seq)

        counts = Counter(seq)
        denom = -trunc_factor
        for k in range(min_b, max_b + 1):
            l_k = max(0.0, k - 0.5)
            r_k = k + 0.5
            expected_p = (math.exp(-rate * (l_k - a)) - math.exp(-rate * (r_k - a))) / denom
            assert counts[k] / n == pytest.approx(expected_p, abs=0.01)


class TestSampleTriangular:
    def test_float_interior_and_endpoint_modes(self) -> None:
        n = 2000
        a, b, mode = 1.0, 7.0, 2.5
        p_c = (mode - a) / (b - a)
        seq = sample_triangular(a, b, mode, p_c, a, b, False, n, random.Random(42))
        assert all(type(x) is float and a <= x <= b for x in seq)
        assert sum(seq) / n == pytest.approx((a + b + mode) / 3.0, abs=0.02)

        left_mode = sample_triangular(0.0, 4.0, 0.0, 0.0, 0.0, 4.0, False, 1000, random.Random(1))
        assert all(type(x) is float and 0.0 <= x <= 4.0 for x in left_mode)
        assert sum(left_mode) / 1000 == pytest.approx(4.0 / 3.0, abs=0.02)

        right_mode = sample_triangular(0.0, 4.0, 4.0, 1.0, 0.0, 4.0, False, 1000, random.Random(2))
        assert all(type(x) is float and 0.0 <= x <= 4.0 for x in right_mode)
        assert sum(right_mode) / 1000 == pytest.approx(8.0 / 3.0, abs=0.02)

    def test_int_pmf_alignment(self) -> None:
        min_b, max_b, mode = 1, 5, 2.0
        a, b = min_b - 0.5, max_b + 0.5
        p_c = (mode - a) / (b - a)
        n = 2000
        seq = sample_triangular(a, b, mode, p_c, min_b, max_b, True, n, random.Random(31))
        assert all(type(x) is int and min_b <= x <= max_b for x in seq)

        def _tri_cdf(x: float) -> float:
            if x <= a:
                return 0.0
            if x >= b:
                return 1.0
            if x <= mode:
                return ((x - a) ** 2) / ((b - a) * (mode - a))
            return 1.0 - ((b - x) ** 2) / ((b - a) * (b - mode))

        counts = Counter(seq)
        for k in range(min_b, max_b + 1):
            expected_p = _tri_cdf(k + 0.5) - _tri_cdf(k - 0.5)
            assert counts[k] / n == pytest.approx(expected_p, abs=0.01)


class TestSampleGeometric:
    def test_unbounded_and_bounded_pmf_alignment(self) -> None:
        p = 0.35
        log_q = math.log1p(-p)
        n = 3000

        seq_unbounded = sample_geometric(0, p, log_q, None, -1.0, n, random.Random(42))
        assert all(type(x) is int and x >= 0 for x in seq_unbounded)
        counts_u = Counter(seq_unbounded)
        for k in range(8):
            expected_p = ((1.0 - p) ** k) * p
            assert counts_u[k] / n == pytest.approx(expected_p, abs=0.01)

        min_b, max_b = 2, 6
        span = max_b - min_b
        trunc_factor = math.expm1((span + 1) * log_q)
        seq_bounded = sample_geometric(min_b, p, log_q, span, trunc_factor, n, random.Random(43))
        assert all(type(x) is int and min_b <= x <= max_b for x in seq_bounded)
        counts_b = Counter(seq_bounded)
        denom = 1.0 - (1.0 - p) ** (span + 1)
        for k in range(min_b, max_b + 1):
            expected_p = (((1.0 - p) ** (k - min_b)) * p) / denom
            assert counts_b[k] / n == pytest.approx(expected_p, abs=0.01)

    def test_prob_max_and_extreme_p_near_one(self) -> None:
        assert PROB_MAX == math.nextafter(1.0, 0.0)
        p = PROB_MAX
        log_q = math.log1p(-p)
        seq = sample_geometric(3, p, log_q, 1, -1.0, 50, random.Random(9))
        assert all(type(x) is int and x in (3, 4) for x in seq)

    def test_tiny_p_multistep_calibration_and_plateau_termination(self) -> None:
        # Near 2**52 (integers still distinct in float64; ULP drift > 1 integer)
        p_mid = 2e-16
        log_q_mid = math.log1p(-p_mid)
        seq_mid = sample_geometric(
            0, p_mid, log_q_mid, None, -1.0, 64, random.Random(23)
        )
        assert len(seq_mid) == 64
        assert seq_mid == sorted(seq_mid)
        for k, x in enumerate(seq_mid):
            # Verify no step stops prematurely when float64 CDF can still advance
            c_x = math.expm1((x + 1) * log_q_mid) / -1.0
            c_next = math.expm1((x + 2) * log_q_mid) / -1.0
            if c_next > c_x:
                assert c_x >= k / 64

        # Above 2**53 (float64 CDF plateaus across consecutive integers; must terminate O(1))
        p_tiny = 1e-20
        log_q_tiny = math.log1p(-p_tiny)
        seq_tiny = sample_geometric(
            5, p_tiny, log_q_tiny, None, -1.0, 32, random.Random(29)
        )
        assert len(seq_tiny) == 32
        assert all(type(x) is int and x >= 5 for x in seq_tiny)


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
