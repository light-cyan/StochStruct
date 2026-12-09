"""Acceptance tests for Sampler state lifecycle and unbiased batch matching algorithms.

Traceability:
- design/sampling.md: Sampler(distribution, seed=0), set_seed(seed),
  set_params(params), sample_n(n) state transitions and precondition checks.
- design/sampling.md: Unbiased batch distribution matching algorithm:
  1. Scalar constant replication.
  2. Discrete relative weights unbiased randomized quota (|c_j - n*p_j| < 1 and
     E[c_j] = n*p_j).
  3. Truncated normal equal-probability stratified jittering (clamped to open
     double-precision (0, 1) and specified [min, max], rounded for int).
  4. Independent per-leaf Fisher-Yates shuffle (rng.shuffle) eliminating
     spurious cross-field correlation.
"""

from __future__ import annotations

from collections import Counter
import math
import random
import statistics

import pytest

from stochstruct import Distribution, DistributionSpec, Sampler, Schema, Struct


STANDARD_ERRORS = (TypeError, ValueError, KeyError, RuntimeError)
_NORMAL = statistics.NormalDist(0.0, 1.0)
_OPEN_MIN = math.nextafter(0.0, 1.0)
_OPEN_MAX = math.nextafter(1.0, 0.0)


class _IntSub(int):
    pass


class TestSamplerInterfaceAndStateLifecycle:
    """Traceability: design/sampling.md - Sampler interface and state rules."""

    def _build_parameterized_dist(self) -> tuple[Schema, Schema, Distribution]:
        target = Schema(
            {
                "val": {"type": "int", "min": 0, "max": 20},
                "flag": {"type": "bool"},
            }
        )
        p_schema = Schema({"mode": {"type": "enum", "values": ["a", "b"]}})
        spec = DistributionSpec(
            {
                "val": [
                    {"when": {"p.mode": "a"}, "then": 5},
                    {"default": 15},
                ],
                "flag": {"weights": {True: 1, False: 1}},
            }
        )
        dist = Distribution(target, spec, param_schemas={"p": p_schema})
        return target, p_schema, dist

    def test_default_seed_zero_and_set_seed_reset(self) -> None:
        """design/sampling.md: Default seed is 0; set_seed resets random.Random(seed)."""
        schema = Schema(
            {
                "a": {"type": "float", "min": 0.0, "max": 10.0},
                "b": {"type": "enum", "values": ["x", "y", "z"]},
            }
        )
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "a": {
                        "truncnorm": {
                            "mean": 5.0,
                            "std": 2.0,
                            "min": 0.0,
                            "max": 10.0,
                        }
                    },
                    "b": {"weights": {"x": 2, "y": 3, "z": 4}},
                }
            ),
        )

        s_default = Sampler(dist)
        s_explicit = Sampler(dist, seed=0)
        b_default = [r.to_dict() for r in s_default.sample_n(15)]
        b_explicit = [r.to_dict() for r in s_explicit.sample_n(15)]
        assert b_default == b_explicit

        # Next batch advances internal RNG stream, then set_seed(0) replays initial stream.
        b_next = [r.to_dict() for r in s_default.sample_n(15)]
        assert b_next != b_default
        s_default.set_seed(0)
        assert [r.to_dict() for r in s_default.sample_n(15)] == b_default

        for bad_seed in (True, False, 0.0, "0", None, _IntSub(0)):
            with pytest.raises(STANDARD_ERRORS):
                Sampler(dist, seed=bad_seed)  # type: ignore[arg-type]
            with pytest.raises(STANDARD_ERRORS):
                s_default.set_seed(bad_seed)  # type: ignore[arg-type]

    def test_set_params_strict_key_set_and_schema_conformance(self) -> None:
        """design/sampling.md: set_params enforces exact key set and Schema match."""
        _, p_schema, dist = self._build_parameterized_dist()
        sampler = Sampler(dist, seed=1)

        # Unbound non-empty param_schemas -> sample_n(n >= 1) must fail.
        with pytest.raises(STANDARD_ERRORS):
            sampler.sample_n(1)

        valid_p = Struct(p_schema, {"mode": "a"})
        wrong_schema = Schema({"mode": {"type": "enum", "values": ["a", "b", "c"]}})
        wrong_p = Struct(wrong_schema, {"mode": "a"})

        # Missing key, extra key, wrong Schema, or non-Struct value rejected.
        with pytest.raises(STANDARD_ERRORS):
            sampler.set_params({})
        with pytest.raises(STANDARD_ERRORS):
            sampler.set_params({"p": valid_p, "extra": valid_p})
        with pytest.raises(STANDARD_ERRORS):
            sampler.set_params({"other": valid_p})
        with pytest.raises(STANDARD_ERRORS):
            sampler.set_params({"p": wrong_p})
        with pytest.raises(STANDARD_ERRORS):
            sampler.set_params({"p": {"mode": "a"}})  # type: ignore[dict-item]

        # Valid binding succeeds and updates state.
        sampler.set_params({"p": valid_p})
        assert all(s["val"] == 5 for s in sampler.sample_n(4))

        # Rebinding switches active branch.
        sampler.set_params({"p": Struct(p_schema, {"mode": "b"})})
        assert all(s["val"] == 15 for s in sampler.sample_n(4))

    def test_undeclared_or_empty_param_schemas_requires_empty_set_params(self) -> None:
        """design/sampling.md: Undeclared external parameters require empty params dict."""
        schema = Schema({"k": {"type": "int", "min": 0, "max": 5}})
        spec = DistributionSpec({"k": 3})
        extra_struct = Struct(schema, {"k": 1})

        for dist in (
            Distribution(schema, spec),
            Distribution(schema, spec, param_schemas={}),
        ):
            sampler = Sampler(dist)
            # Can sample immediately without calling set_params.
            assert [s["k"] for s in sampler.sample_n(2)] == [3, 3]
            # Empty dict allowed.
            sampler.set_params({})
            assert [s["k"] for s in sampler.sample_n(2)] == [3, 3]
            # Non-empty params rejected.
            with pytest.raises(STANDARD_ERRORS):
                sampler.set_params({"extra": extra_struct})

    def test_sample_n_argument_validation_and_zero_batch(self) -> None:
        """design/sampling.md: sample_n requires strict int n >= 0 and returns [] for n == 0."""
        schema = Schema({"k": {"type": "int"}})
        sampler = Sampler(Distribution(schema, DistributionSpec({"k": 1})))

        assert sampler.sample_n(0) == []

        for bad_n in (-1, -50, True, False, 1.0, "1", None, _IntSub(1)):
            with pytest.raises(STANDARD_ERRORS):
                sampler.sample_n(bad_n)  # type: ignore[arg-type]


class TestUnbiasedBatchMatchingAlgorithms:
    """Traceability: design/sampling.md - Unbiased batch distribution matching."""

    def test_exact_reference_rng_alignment_across_all_primitives(self) -> None:
        """design/sampling.md: Verify exact random.Random(seed) sequence and per-leaf shuffle."""
        schema = Schema(
            {
                "c": {"type": "enum", "values": ["const_val", "other"]},
                "w": {"type": "enum", "values": ["a", "b", "c"]},
                "tf": {"type": "float", "min": -2.0, "max": 4.0},
                "ti": {"type": "int", "min": 1, "max": 6},
            }
        )
        spec = DistributionSpec(
            {
                "c": "const_val",
                "w": {"weights": {"a": 2, "b": 3, "c": 4}},
                "tf": {
                    "truncnorm": {
                        "mean": 1.0,
                        "std": 0.8,
                        "min": -2.0,
                        "max": 4.0,
                    }
                },
                "ti": {
                    "truncnorm": {"mean": 3.5, "std": 1.2, "min": 1, "max": 6}
                },
            }
        )
        seed = 20261209
        n = 11
        samples = Sampler(Distribution(schema, spec), seed=seed).sample_n(n)

        # Independently execute the exact algorithm from design/sampling.md on random.Random(seed).
        ref_rng = random.Random(seed)

        # Leaf 1: constant
        col_c = ["const_val"] * n

        # Leaf 2: weights {"a": 2/9, "b": 3/9, "c": 4/9}, n = 11
        cands = ["a", "b", "c"]
        probs = [2.0 / 9.0, 3.0 / 9.0, 4.0 / 9.0]
        quotas = [math.floor(n * p) for p in probs]
        rems = [n * p - q for p, q in zip(probs, quotas)]
        rem_slots = n - sum(quotas)
        pos_idx = [idx for idx, f in enumerate(rems) if f > 0.0]
        ref_rng.shuffle(pos_idx)
        prefix: list[float] = []
        acc = 0.0
        for idx in pos_idx:
            acc += rems[idx]
            prefix.append(acc)
        u = ref_rng.random()
        for t in range(rem_slots):
            target_pt = u + t
            chosen_pos = len(pos_idx) - 1
            for k_idx, s_k in enumerate(prefix):
                if target_pt < s_k:
                    chosen_pos = k_idx
                    break
            quotas[pos_idx[chosen_pos]] += 1
        col_w: list[str] = []
        for cand, q in zip(cands, quotas):
            col_w.extend([cand] * q)

        # Leaf 3: float truncnorm
        fa_f = _NORMAL.cdf((-2.0 - 1.0) / 0.8)
        fb_f = _NORMAL.cdf((4.0 - 1.0) / 0.8)
        col_tf: list[float] = []
        for k in range(n):
            u_k = (k + ref_rng.random()) / n
            p_k = min(_OPEN_MAX, max(_OPEN_MIN, fa_f + u_k * (fb_f - fa_f)))
            z_k = min(4.0, max(-2.0, 1.0 + 0.8 * _NORMAL.inv_cdf(p_k)))
            col_tf.append(z_k)

        # Leaf 4: int truncnorm
        fa_i = _NORMAL.cdf((0.5 - 3.5) / 1.2)
        fb_i = _NORMAL.cdf((6.5 - 3.5) / 1.2)
        col_ti: list[int] = []
        for k in range(n):
            u_k = (k + ref_rng.random()) / n
            p_k = min(_OPEN_MAX, max(_OPEN_MIN, fa_i + u_k * (fb_i - fa_i)))
            z_k = 3.5 + 1.2 * _NORMAL.inv_cdf(p_k)
            col_ti.append(min(6, max(1, int(round(z_k)))))

        # Independent Fisher-Yates shuffle per leaf in Schema order.
        for col in (col_c, col_w, col_tf, col_ti):
            ref_rng.shuffle(col)

        for t in range(n):
            assert samples[t]["c"] == col_c[t]
            assert samples[t]["w"] == col_w[t]
            assert samples[t]["tf"] == pytest.approx(col_tf[t], rel=0.0, abs=1e-15)
            assert samples[t]["ti"] == col_ti[t]

    def test_weights_quota_bound_and_unbiased_expectation(self) -> None:
        """design/sampling.md: weights satisfies |c_j - n*p_j| < 1 and E[c_j] = n*p_j."""
        weights = {"w1": 3, "w2": 5, "w3": 7, "w_zero": 0}
        total_w = 15.0
        schema = Schema(
            {"x": {"type": "enum", "values": ["w1", "w2", "w3", "w_zero"]}}
        )
        dist = Distribution(
            schema, DistributionSpec({"x": {"weights": weights}})
        )

        n = 19
        trials = 600
        aggregate: Counter[str] = Counter()

        for seed in range(trials):
            batch = Sampler(dist, seed=seed).sample_n(n)
            counts = Counter(s["x"] for s in batch)
            assert counts["w_zero"] == 0
            for key, w in weights.items():
                if w > 0:
                    e_j = n * (w / total_w)
                    assert abs(counts[key] - e_j) < 1.0
            aggregate.update(counts)

        for key, w in weights.items():
            expected = n * (w / total_w)
            assert aggregate[key] / trials == pytest.approx(expected, abs=0.06)

    def test_truncnorm_float_quantile_strata_and_extreme_tail_clamping(self) -> None:
        """design/sampling.md: Stratified u_k in [k/n, (k+1)/n), open-(0, 1) and [min, max] clamping."""
        # Extreme right tail [7.5, 8.2] on N(0, 1): F_a and F_b are ~1 - 3e-14, testing precision & clamping.
        schema = Schema(
            {
                "mid": {"type": "float", "min": -1.5, "max": 2.5},
                "tail": {"type": "float", "min": 7.5, "max": 8.2},
            }
        )
        spec = DistributionSpec(
            {
                "mid": {
                    "truncnorm": {
                        "mean": 0.5,
                        "std": 1.0,
                        "min": -1.5,
                        "max": 2.5,
                    }
                },
                "tail": {
                    "truncnorm": {
                        "mean": 0.0,
                        "std": 1.0,
                        "min": 7.5,
                        "max": 8.2,
                    }
                },
            }
        )
        n = 50
        samples = Sampler(Distribution(schema, spec), seed=88).sample_n(n)

        tail_vals = [s["tail"] for s in samples]
        assert all(
            type(v) is float and math.isfinite(v) and 7.5 <= v <= 8.2
            for v in tail_vals
        )

        # Verify each sorted 'mid' value falls into its exact k-th equal-probability stratum.
        mid_sorted = sorted(s["mid"] for s in samples)
        f_a = _NORMAL.cdf((-1.5 - 0.5) / 1.0)
        f_b = _NORMAL.cdf((2.5 - 0.5) / 1.0)
        for k, val in enumerate(mid_sorted):
            p_lo = f_a + (k / n) * (f_b - f_a)
            p_hi = f_a + ((k + 1) / n) * (f_b - f_a)
            z_lo = max(-1.5, 0.5 + _NORMAL.inv_cdf(max(_OPEN_MIN, p_lo)))
            z_hi = min(2.5, 0.5 + _NORMAL.inv_cdf(min(_OPEN_MAX, p_hi)))
            assert z_lo - 1e-12 <= val <= z_hi + 1e-12

    def test_truncnorm_float_clamping_respects_large_integer_min_max(self) -> None:
        """design/sampling.md: Float truncnorm clamps z_k within specified [min, max].

        When min = 2**53 + 1 and max = 2**53 + 4, every sampled float must satisfy
        min <= x <= max (9007199254740992.0 < 2**53 + 1 must not be emitted).
        """
        t_min = 2**53 + 1
        t_max = 2**53 + 4
        schema = Schema({"x": {"type": "float"}})
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "x": {
                        "truncnorm": {
                            "mean": float(2**53 + 2),
                            "std": 10.0,
                            "min": t_min,
                            "max": t_max,
                        }
                    }
                }
            ),
        )
        samples = Sampler(dist, seed=0).sample_n(25)
        for s in samples:
            assert t_min <= s["x"] <= t_max

    def test_truncnorm_unbounded_float_extreme_params_preserve_finite_struct_domain(
        self,
    ) -> None:
        """design/Overview.md & design/schema.md: Sampled Struct outputs always satisfy Schema domains.

        Float leaves have domain type(x) is float and math.isfinite(x). If Distribution
        accepts extreme finite mean/std (1e308) during static compilation, sample_n must
        never emit corrupt Struct instances containing non-finite floats (inf/nan).
        """
        float_schema = Schema({"x": {"type": "float"}})
        try:
            dist = Distribution(
                float_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 1e308, "std": 1e308}}}
                ),
            )
        except (TypeError, ValueError, OverflowError):
            return

        samples = Sampler(dist, seed=0).sample_n(10)
        for s in samples:
            assert type(s["x"]) is float
            assert math.isfinite(s["x"]), (
                f"Sampled Struct contains non-finite float: {s['x']!r}"
            )
            revalidated = Struct(float_schema, s.to_dict())
            assert revalidated["x"] == s["x"]

    def test_truncnorm_unbounded_int_extreme_params_do_not_crash_after_compilation(
        self,
    ) -> None:
        """design/Overview.md & design/sampling.md: Static compilation validates numeric validity.

        If Distribution accepts extreme finite mean/std (1e308) on an unbounded int leaf
        during static validation, sample_n must return valid int Structs rather than
        crashing mid-batch with OverflowError on float-to-int conversion.
        """
        int_schema = Schema({"x": {"type": "int"}})
        try:
            dist = Distribution(
                int_schema,
                DistributionSpec(
                    {"x": {"truncnorm": {"mean": 1e308, "std": 1e308}}}
                ),
            )
        except (TypeError, ValueError, OverflowError):
            return

        samples = Sampler(dist, seed=0).sample_n(10)
        for s in samples:
            assert type(s["x"]) is int
            revalidated = Struct(int_schema, s.to_dict())
            assert revalidated["x"] == s["x"]

    def test_truncnorm_int_rounded_pmf_alignment(self) -> None:
        """design/distribution.md & design/sampling.md: Int truncnorm matches rounded normal PMF."""
        mu, sigma, lo, hi = 4.2, 1.6, 1, 8
        schema = Schema({"k": {"type": "int", "min": lo, "max": hi}})
        dist = Distribution(
            schema,
            DistributionSpec(
                {
                    "k": {
                        "truncnorm": {
                            "mean": mu,
                            "std": sigma,
                            "min": lo,
                            "max": hi,
                        }
                    }
                }
            ),
        )
        n = 2500
        batch = Sampler(dist, seed=42).sample_n(n)
        counts = Counter(s["k"] for s in batch)

        denom = _NORMAL.cdf((hi + 0.5 - mu) / sigma) - _NORMAL.cdf(
            (lo - 0.5 - mu) / sigma
        )
        for k in range(lo, hi + 1):
            p_k = (
                _NORMAL.cdf((k + 0.5 - mu) / sigma)
                - _NORMAL.cdf((k - 0.5 - mu) / sigma)
            ) / denom
            assert abs(counts[k] / n - p_k) < 0.002

    def test_per_leaf_fisher_yates_shuffle_eliminates_cross_field_correlation(
        self,
    ) -> None:
        """design/sampling.md: Independent per-leaf rng.shuffle removes stratified rank correlation."""
        schema = Schema(
            {
                "x": {"type": "float", "min": -10.0, "max": 10.0},
                "y": {"type": "float", "min": -10.0, "max": 10.0},
            }
        )
        tn = {"truncnorm": {"mean": 0.0, "std": 2.0, "min": -10.0, "max": 10.0}}
        dist = Distribution(schema, DistributionSpec({"x": tn, "y": tn}))

        n = 1000
        samples = Sampler(dist, seed=12345).sample_n(n)
        xs = [s["x"] for s in samples]
        ys = [s["y"] for s in samples]

        # Neither sequence remains sorted, and Pearson correlation is near 0 (vs ~1.0 unshuffled).
        assert xs != sorted(xs)
        assert ys != sorted(ys)

        mx = sum(xs) / n
        my = sum(ys) / n
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
        sy = math.sqrt(sum((y - my) ** 2 for y in ys))
        pearson_r = cov / (sx * sy)
        assert abs(pearson_r) < 0.08
