"""Sample size and power of the tests (#1558): the sources' numbers, and the fraction of studies that rejects."""

from __future__ import annotations

import doctest
import itertools
from collections.abc import Callable

import numpy as np
import pytest
from scipy import integrate, special, stats

from process_improve.univariate import (
    equivalence_test_power,
    mean_test_power,
    one_way_power,
    sample_size,
    variance_test_power,
)
from process_improve.univariate.classical import ALTERNATIVES

SAMPLES = sample_size.SAMPLES
VARIANCE_SAMPLES = sample_size.VARIANCE_SAMPLES
#: How closely two routes through scipy's distributions agree. The oldest scipy that is allowed gives the
#: quantile of t on one degree of freedom to 2 parts in 10^11; the newest gives it to 16 digits.
AGREE = 1e-10


def _powers(solve: Callable[..., dict], sizes: np.ndarray, kwargs: dict) -> np.ndarray:
    """Return the power of the test of ``kwargs`` at each of ``sizes``, which no search has touched.

    The powers come from the test's own record, all sample sizes at once; the public function gives the
    same number at the sample size in the middle.
    """
    n_samples = 2 if kwargs["samples"] == "two" else 1
    if solve is mean_test_power:
        powers = sample_size._TTest(kwargs["alternative"], kwargs["alpha"], n_samples, 1.0).power(
            sizes, kwargs["difference"]
        )
    else:
        powers = sample_size._VarianceTest(kwargs["alternative"], kwargs["alpha"], n_samples).power(
            sizes, kwargs["variance_ratio"]
        )
    middle = len(sizes) // 2
    assert solve(n=int(sizes[middle]), **kwargs)["power"] == powers[middle]
    return powers


def _integrated_power(found: dict) -> float:
    """Return the power of ``found``'s test from the normal and chi-square distributions alone.

    The statistic is ``(Z + noncentrality) / sqrt(V / df)``, with ``Z`` standard normal and ``V``
    chi-square on ``df``: given ``V``, each tail is a normal probability, which is then averaged over ``V``.
    """
    df, shift, critical = found["df"], found["noncentrality"], found["critical_t"]
    tails = {"two-sided": (1, -1), "greater": (1,), "less": (-1,)}[found["alternative"]]

    def beyond(v: float) -> float:
        reach = critical * np.sqrt(v / df)
        return sum(stats.norm.cdf(sign * shift - reach) for sign in tails) * stats.chi2.pdf(v, df)

    low, high = stats.chi2.ppf([1e-13, 1 - 1e-13], df)
    return integrate.quad(beyond, low, high, limit=500, epsabs=1e-10, epsrel=1e-10)[0]


class TestTheSources:
    def test_montgomery_two_mortars(self) -> None:
        """Montgomery, section 2.4.2: a difference of 0.5, sigma 0.25, power 0.95: 8 of each, power 0.960221."""
        found = mean_test_power(power=0.95, difference=0.5, sigma=0.25)
        assert (found["n"], found["n_total"], found["df"], found["solved_for"]) == (8, 16, 14, "n")
        assert found["power"] == pytest.approx(0.960221, abs=5e-7)
        assert found["noncentrality"] == pytest.approx(4.0)
        assert mean_test_power(n=7, difference=0.5, sigma=0.25)["power"] == pytest.approx(0.929, abs=5e-4)

    def test_montgomery_power_of_ten_of_each(self) -> None:
        """The same section: ten of each, a difference of 0.25: power 0.562007."""
        assert mean_test_power(n=10, difference=0.25, sigma=0.25)["power"] == pytest.approx(0.562007, abs=5e-7)

    def test_montgomery_a_smaller_difference(self) -> None:
        """A difference of 0.25 at power 0.9: 23 of each (0.9125), since 22 give 0.8997."""
        found = mean_test_power(power=0.90, difference=0.25, sigma=0.25)
        assert (found["n"], round(found["power"], 4)) == (23, 0.9125)
        assert round(mean_test_power(n=22, difference=0.25, sigma=0.25)["power"], 4) == 0.8997

    def test_nist_one_sided_shift_of_one_standard_deviation(self) -> None:
        """NIST e-Handbook 7.2.2.2: alpha 0.05, beta 0.10, one mean, one-sided, a shift of one sigma.

        With sigma known the page finds 9; iterating on the t distribution it finds 10.6, so 11.
        The t-test needs those 11: 10 leave the power just below 0.90.
        """
        found = mean_test_power(power=0.90, difference=1.0, samples="one", alternative="greater")
        assert (found["n"], found["df"]) == (11, 10)
        assert found["power"] == pytest.approx(0.9245, abs=5e-5)
        below = mean_test_power(n=10, difference=1.0, samples="one", alternative="greater")["power"]
        assert below == pytest.approx(0.8975, abs=5e-5)

    @pytest.mark.parametrize(
        ("n", "difference", "alpha"), [(2, 3.0, 0.05), (5, 1.2, 0.01), (8, 0.5, 0.05), (30, 0.3, 0.10)]
    )
    def test_two_samples_two_sided_is_the_one_way_f_test_of_two_groups(
        self, n: int, difference: float, alpha: float
    ) -> None:
        """F on 1 and 2n - 2 degrees of freedom is the square of t, and both tails of t are counted."""
        f_test = one_way_power(n, 1.0, [0.0, difference], alpha=alpha)
        found = mean_test_power(n=n, difference=difference, alpha=alpha)
        assert found["power"] == pytest.approx(f_test["power"], abs=AGREE)
        assert found["noncentrality"] ** 2 == pytest.approx(f_test["noncentrality"])
        assert found["critical_t"] ** 2 == pytest.approx(f_test["critical_f"])


class TestThePower:
    @pytest.mark.parametrize("samples", SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    @pytest.mark.parametrize(("n", "size"), [(2, 4.0), (3, 0.0), (6, 1.5), (25, 0.4), (400, 0.2), (2_000_000, 0.003)])
    def test_it_is_the_integral_over_the_normal_and_chi_square_distributions(
        self, samples: str, alternative: str, n: int, size: float
    ) -> None:
        """A check that does not use the noncentral t distribution, from two observations to millions."""
        difference = -size if alternative == "less" else size
        found = mean_test_power(n=n, difference=difference, samples=samples, alternative=alternative, sigma=2.0)
        assert found["power"] == pytest.approx(_integrated_power(found), abs=2e-8)

    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_no_difference_is_rejected_at_the_level(self, alternative: str) -> None:
        for n, alpha in itertools.product((2, 9, 200), (0.01, 0.05, 0.20)):
            found = mean_test_power(n=n, difference=0.0, alternative=alternative, alpha=alpha)
            assert found["power"] == pytest.approx(alpha, abs=AGREE)

    def test_a_difference_on_the_other_side_is_found_less_often_than_the_level(self) -> None:
        assert mean_test_power(n=10, difference=-0.5, alternative="greater")["power"] < 0.05
        assert mean_test_power(n=10, difference=0.5, alternative="less")["power"] < 0.05

    def test_the_two_one_sided_tests_mirror_each_other_and_add_up_to_the_two_sided_test(self) -> None:
        def power(difference: float, alternative: str, alpha: float) -> float:
            found = mean_test_power(n=12, difference=difference, samples="one", alternative=alternative, alpha=alpha)
            return found["power"]

        greater, other_tail = power(0.7, "greater", 0.10), power(-0.7, "greater", 0.10)
        assert power(-0.7, "less", 0.10) == pytest.approx(greater, abs=1e-14)
        assert power(0.7, "two-sided", 0.20) == pytest.approx(greater + other_tail, abs=1e-14)
        assert other_tail < 0.001 < greater

    def test_pairs_are_one_sample_of_differences(self) -> None:
        one = mean_test_power(n=14, difference=0.8, sigma=1.3, samples="one")
        paired = mean_test_power(n=14, difference=0.8, sigma=1.3, samples="paired")
        assert {**paired, "samples": "one"} == one
        assert (paired["n_total"], paired["df"]) == (14, 13)

    def test_the_standard_deviation_only_scales_the_difference(self) -> None:
        in_units = mean_test_power(n=9, difference=3.0, sigma=4.0)
        standardized = mean_test_power(n=9, difference=0.75)
        assert in_units["power"] == pytest.approx(standardized["power"], abs=1e-15)

    def test_far_out_values_are_numbers(self) -> None:
        """The far tails are where a noncentral distribution's routines give out."""
        assert mean_test_power(n=3, difference=500.0, samples="one")["power"] == 1.0
        assert mean_test_power(n=1_000_000, difference=1.0)["power"] == 1.0
        far = mean_test_power(n=2, difference=8.0, samples="one")  # its lower tail is one that gives out
        assert far["power"] == pytest.approx(_integrated_power(far), abs=2e-8)
        assert far["power"] == pytest.approx(0.625278, abs=5e-7)
        for found in (mean_test_power(n=2, power=0.99, samples="one"), mean_test_power(n=5_000_000, power=0.90)):
            assert found["power"] == pytest.approx(found["power"], nan_ok=False)
            assert np.isfinite(found["difference"])


class TestTheSampleSize:
    @pytest.mark.parametrize("samples", SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_it_is_the_smallest_that_reaches_the_power(self, samples: str, alternative: str) -> None:
        side = -1 if alternative == "less" else 1
        for size, power, alpha in itertools.product((0.5, 0.8, 1.5, 4.0), (0.5, 0.8, 0.95, 0.999), (0.01, 0.05)):
            kwargs = {"difference": side * size, "samples": samples, "alternative": alternative, "alpha": alpha}
            found = mean_test_power(power=power, **kwargs)
            sizes = np.arange(2, found["n"] + 2)  # every sample size up to the one found, and one more
            powers = _powers(mean_test_power, sizes, kwargs)
            assert found["n"] == sizes[powers >= power][0]
            assert found["power"] == powers[found["n"] - 2] >= power

    def test_the_power_rises_with_the_sample_size(self) -> None:
        """The search halves an interval, which is right only if more observations never lose power."""
        for samples, alternative, size in itertools.product(SAMPLES, ALTERNATIVES, (0.05, 0.5, 2.0)):
            difference = -size if alternative == "less" else size
            curve = mean_test_power(n=150, difference=difference, samples=samples, alternative=alternative)["curve"]
            assert len(curve) > 30
            assert np.all(np.diff([point["power"] for point in curve]) >= 0)

    @pytest.mark.parametrize(("difference", "n"), [(0.002, 3_924_432), (0.0012855, 9_499_320)])
    def test_a_large_sample_is_found(self, difference: float, n: int) -> None:
        """The second is past the last doubling of the search, and short of the most it tries."""
        found = mean_test_power(power=0.80, difference=difference)
        assert found["n"] == n
        assert mean_test_power(n=n - 1, difference=difference)["power"] < 0.80 <= found["power"]

    def test_the_search_stops_at_the_most_observations(self) -> None:
        assert sample_size._smallest_n(lambda n: n >= sample_size.MOST_OBSERVATIONS, 2, "it") == 10_000_000
        with pytest.raises(ValueError, match="No sample size up to 10,000,000 reaches it"):
            sample_size._smallest_n(lambda n: n > sample_size.MOST_OBSERVATIONS, 2, "it")

    def test_a_power_just_above_the_level_needs_the_fewest_observations(self) -> None:
        assert mean_test_power(power=0.0504, difference=0.1)["n"] == 2


class TestTheDifference:
    @pytest.mark.parametrize("samples", SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    @pytest.mark.parametrize(("n", "power"), [(2, 0.90), (5, 0.50), (16, 0.80), (300, 0.999)])
    def test_the_test_has_the_power_asked_for_at_the_difference_found(
        self, samples: str, alternative: str, n: int, power: float
    ) -> None:
        found = mean_test_power(n=n, power=power, samples=samples, alternative=alternative, sigma=3.0)
        assert found["solved_for"] == "difference"
        assert found["power"] == pytest.approx(power, abs=1e-10)
        assert (found["difference"] < 0) == (alternative == "less")
        again = mean_test_power(
            n=n, difference=found["difference"], samples=samples, alternative=alternative, sigma=3.0
        )
        assert again["power"] == found["power"]

    def test_the_three_solutions_agree(self) -> None:
        """Eleven observations, a power of 0.90: the difference found needs those eleven, and ten fall short."""
        found = mean_test_power(n=11, power=0.90, samples="one", alternative="greater")
        assert found["difference"] == pytest.approx(0.9496, abs=5e-5)
        assert (
            mean_test_power(power=0.90, difference=found["difference"] + 1e-9, samples="one", alternative="greater")[
                "n"
            ]
            == 11
        )
        assert (
            mean_test_power(power=0.90, difference=found["difference"] - 1e-6, samples="one", alternative="greater")[
                "n"
            ]
            == 12
        )


class TestTheCurve:
    def test_it_runs_from_two_observations_to_twice_the_sample_size_and_holds_it(self) -> None:
        found = mean_test_power(power=0.90, difference=0.25, sigma=0.25)
        sizes = [point["n"] for point in found["curve"]]
        assert sizes == sorted(set(sizes))
        assert (sizes[0], sizes[-1]) == (2, 46)
        assert found["n"] in sizes
        assert all(isinstance(size, int) for size in sizes)
        at = {point["n"]: point["power"] for point in found["curve"]}
        assert at[found["n"]] == found["power"]
        assert at[10] == pytest.approx(0.562007, abs=5e-7)

    def test_a_small_sample_still_has_a_curve(self) -> None:
        sizes = [point["n"] for point in mean_test_power(n=2, difference=1.0)["curve"]]
        assert sizes == list(range(2, 11))


@pytest.mark.parametrize("samples", SAMPLES)
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_the_fraction_of_studies_that_reject_is_the_power(samples: str, alternative: str) -> None:
    """Studies of the size found, drawn with the difference planned for and with none, and tested by t."""
    alpha, sigma, n_studies = 0.05, 2.0, 40_000
    difference = -1.5 if alternative == "less" else 1.5
    found = mean_test_power(
        power=0.80, difference=difference, sigma=sigma, samples=samples, alternative=alternative, alpha=alpha
    )
    n = found["n"]
    rng = np.random.default_rng([1558, SAMPLES.index(samples), ALTERNATIVES.index(alternative)])

    def fraction_rejecting(shift: float) -> float:
        first = rng.normal(shift, sigma, (n_studies, n))
        if samples == "two":
            p_values = stats.ttest_ind(first, rng.normal(0.0, sigma, (n_studies, n)), axis=1, alternative=alternative)
        else:  # for pairs, ``first`` holds the differences
            p_values = stats.ttest_1samp(first, 0.0, axis=1, alternative=alternative)
        return float(np.mean(p_values.pvalue <= alpha))

    def within(fraction: float, probability: float) -> bool:
        return abs(fraction - probability) <= 3.5 * np.sqrt(probability * (1 - probability) / n_studies)

    assert 0.80 <= found["power"] < 0.90
    assert within(fraction_rejecting(difference), found["power"])
    assert within(fraction_rejecting(0.0), alpha)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Leave exactly one of n, power and difference as None"),
        ({"n": 5}, "Leave exactly one"),
        ({"n": 5, "power": 0.8, "difference": 1.0}, "Leave exactly one"),
        ({"n": 1, "difference": 1.0}, "n must be a whole number of at least 2; got 1"),
        ({"n": 8.5, "difference": 1.0}, "n must be a whole number of at least 2; got 8.5"),
        ({"n": True, "difference": 1.0}, "n must be a whole number"),
        ({"n": 5, "power": 1.0}, r"power must lie in \(0, 1\)"),
        ({"power": 0.0, "difference": 1.0}, r"power must lie in \(0, 1\)"),
        ({"n": 5, "difference": float("nan")}, "difference must be a finite number"),
        ({"n": 5, "difference": float("inf")}, "difference must be a finite number"),
        ({"n": 5, "difference": 1.0, "sigma": 0.0}, "sigma must be positive"),
        ({"n": 5, "difference": 1.0, "sigma": float("nan")}, "sigma must be positive"),
        ({"n": 5, "difference": 1.0, "samples": "three"}, "samples must be one of"),
        ({"n": 5, "difference": 1.0, "alternative": "both"}, "alternative must be one of"),
        ({"n": 5, "difference": 1.0, "alpha": 0.0}, r"alpha must lie in \(0, 1\)"),
        ({"n": 5, "power": 0.05}, r"power must be above alpha \(0.05\)"),
        ({"n": 5, "power": 0.04}, "power must be above alpha"),
        ({"power": 0.05, "difference": 1.0}, r"power must be above alpha \(0.05\), which the test reaches with no"),
        ({"power": 0.01, "difference": 0.1, "alpha": 0.01}, r"power must be above alpha \(0.01\)"),
        ({"power": 0.8, "difference": 0.0}, "No sample size detects difference=0.0 .* it must differ from 0,"),
        ({"power": 0.8, "difference": -1.0, "alternative": "greater"}, "on the side the test looks at"),
        ({"power": 0.8, "difference": 1.0, "alternative": "less"}, "on the side the test looks at"),
        ({"power": 0.999, "difference": 0.001}, "No sample size up to 10,000,000 reaches a power of 0.999"),
    ],
)
def test_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mean_test_power(**kwargs)


def test_numpy_whole_numbers_are_sample_sizes() -> None:
    assert mean_test_power(n=np.int64(8), difference=2.0)["n"] == 8


class TestVarianceSources:
    def test_nist_resistivity_of_wafers(self) -> None:
        """NIST e-Handbook 7.2.3.2: a variance of 100, an increase of 55, alpha 0.05, beta 0.01, one-sided.

        The page's table of the risk of missing the increase, at 165 to 175 degrees of freedom, reproduces.
        The page takes 169, whose risk is the closest to 0.01, so 170 wafers. That risk is 0.0101; the
        first at or under 0.01 is at 170 degrees of freedom, so the sample that holds the risk is 171.
        """
        risks = [0.0114, 0.0110, 0.0107, 0.0104, 0.0101, 0.0098, 0.0095, 0.0092, 0.0090, 0.0087, 0.0085]
        for df, risk in zip(range(165, 176), risks, strict=True):
            found = variance_test_power(n=df + 1, variance_ratio=1.55, samples="one", alternative="greater")
            assert found["df"] == df
            assert round(1 - found["power"], 4) == risk
        found = variance_test_power(power=0.99, variance_ratio=1.55, samples="one", alternative="greater")
        assert (found["n"], found["df"], found["n_total"], found["solved_for"]) == (171, 170, 171, "n")
        assert found["power"] == pytest.approx(0.9902, abs=5e-5)


class TestVariancePower:
    @pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_equal_variances_are_rejected_at_the_level(self, samples: str, alternative: str) -> None:
        for n, alpha in itertools.product((2, 9, 200), (0.01, 0.05, 0.20)):
            found = variance_test_power(n=n, variance_ratio=1.0, samples=samples, alternative=alternative, alpha=alpha)
            assert found["power"] == pytest.approx(alpha, abs=1e-12)
            assert (found["df"], found["n_total"]) == (n - 1, n * (2 if samples == "two" else 1))

    def test_two_samples_treat_a_ratio_and_its_reciprocal_alike(self) -> None:
        """Which sample is called the first does not matter to the F-test of two samples of one size."""
        for n, ratio in itertools.product((3, 12, 80), (1.3, 2.0, 7.0)):
            power = {
                (alternative, r): variance_test_power(n=n, variance_ratio=r, alternative=alternative)["power"]
                for alternative in ALTERNATIVES
                for r in (ratio, 1 / ratio)
            }
            assert power["two-sided", ratio] == pytest.approx(power["two-sided", 1 / ratio], abs=1e-13)
            assert power["greater", ratio] == pytest.approx(power["less", 1 / ratio], abs=1e-13)
            assert power["greater", 1 / ratio] < 0.05 < power["greater", ratio]

    def test_one_variance_is_not_treated_alike_above_and_below_its_stated_value(self) -> None:
        """Chi-square is not symmetric, and with half of alpha in each tail the test is biased just below one."""
        kwargs = {"samples": "one", "alternative": "two-sided"}
        assert variance_test_power(n=10, variance_ratio=0.95, **kwargs)["power"] < 0.05
        assert variance_test_power(n=10, variance_ratio=1 / 0.95, **kwargs)["power"] > 0.05
        doubled = variance_test_power(n=10, variance_ratio=2.0, **kwargs)["power"]
        halved = variance_test_power(n=10, variance_ratio=0.5, **kwargs)["power"]
        assert abs(doubled - halved) > 0.05

    def test_a_ratio_of_standard_deviations_is_squared(self) -> None:
        found = variance_test_power(n=20, power=0.80)
        assert found["variance_ratio"] ** 0.5 == pytest.approx(1.934, abs=5e-4)


class TestVarianceSampleSize:
    @pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_it_is_the_smallest_that_reaches_the_power(self, samples: str, alternative: str) -> None:
        for above, power, alpha in itertools.product((1.6, 2.0, 5.0, 30.0), (0.5, 0.8, 0.95, 0.999), (0.01, 0.05)):
            ratio = 1 / above if alternative == "less" else above
            kwargs = {"variance_ratio": ratio, "samples": samples, "alternative": alternative, "alpha": alpha}
            found = variance_test_power(power=power, **kwargs)
            sizes = np.arange(2, found["n"] + 2)
            powers = _powers(variance_test_power, sizes, kwargs)
            assert found["n"] == sizes[powers >= power][0]
            assert found["power"] == powers[found["n"] - 2] >= power

    def test_it_is_found_past_the_sample_sizes_where_the_power_falls(self) -> None:
        """One variance, two-sided, a ratio just below one: the power falls for the first few sample sizes.

        It is then below alpha, so below any power that can be asked of a ratio, and the search is not misled.
        """
        kwargs = {"variance_ratio": 0.9, "samples": "one", "alternative": "two-sided", "alpha": 0.05}
        sizes = np.arange(2, 400)
        powers = _powers(variance_test_power, sizes, kwargs)
        assert powers[1] < powers[0] < 0.05
        found = variance_test_power(power=0.06, **kwargs)
        assert found["n"] == sizes[powers >= 0.06][0] > 20

    @pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.20])
    def test_the_power_falls_only_from_below_the_level(self, samples: str, alpha: float) -> None:
        """What the search relies on: above the level, a sample that has the power keeps it as it grows.

        The two-sided test of one variance falls from nearly the level itself; that of two samples never falls.
        """
        sizes = np.arange(2, 600)
        from_which_it_falls: list[float] = []
        for ratio in np.exp(np.concatenate([-np.geomspace(0.002, 3.0, 40), np.geomspace(0.002, 3.0, 40)])):
            kwargs = {"variance_ratio": float(ratio), "samples": samples, "alternative": "two-sided", "alpha": alpha}
            powers = _powers(variance_test_power, sizes, kwargs)
            from_which_it_falls.extend(powers[:-1][np.diff(powers) < 0])
        highest = max(from_which_it_falls, default=0.0)
        assert highest < alpha
        assert (highest > 0.99 * alpha) if samples == "one" else (highest == 0.0)

    def test_the_ratios_nearest_to_one_need_more_than_the_most_observations(self) -> None:
        with pytest.raises(ValueError, match=r"No sample size up to 10,000,000 reaches a power of 0\.9"):
            variance_test_power(power=0.9, variance_ratio=1.001, samples="one")


class TestVarianceRatio:
    @pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    @pytest.mark.parametrize(("n", "power"), [(2, 0.999), (5, 0.50), (16, 0.80), (300, 0.999)])
    def test_the_test_has_the_power_asked_for_at_the_ratio_found(
        self, samples: str, alternative: str, n: int, power: float
    ) -> None:
        found = variance_test_power(n=n, power=power, samples=samples, alternative=alternative)
        assert found["solved_for"] == "variance_ratio"
        assert found["power"] == pytest.approx(power, abs=1e-10)
        assert (found["variance_ratio"] < 1) == (alternative == "less")
        again = variance_test_power(
            n=n, variance_ratio=found["variance_ratio"], samples=samples, alternative=alternative
        )
        assert again["power"] == found["power"]

    def test_two_samples_one_sided_find_reciprocal_ratios(self) -> None:
        greater = variance_test_power(n=20, power=0.80, alternative="greater")["variance_ratio"]
        less = variance_test_power(n=20, power=0.80, alternative="less")["variance_ratio"]
        assert greater == pytest.approx(3.2105, abs=5e-5)
        assert less == pytest.approx(1 / greater, rel=1e-12)


@pytest.mark.parametrize("samples", VARIANCE_SAMPLES)
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_the_fraction_of_studies_that_reject_equal_variances_is_the_power(samples: str, alternative: str) -> None:
    """Studies of the size found, drawn with the ratio planned for and with equal variances.

    The stated variance, and the second sample's, is 9. A two-sided test puts half of alpha in each tail.
    """
    alpha, n_studies = 0.05, 40_000
    ratio = 0.4 if alternative == "less" else 2.5
    found = variance_test_power(power=0.80, variance_ratio=ratio, samples=samples, alternative=alternative, alpha=alpha)
    n = found["n"]
    null = stats.chi2(n - 1) if samples == "one" else stats.f(n - 1, n - 1)
    rng = np.random.default_rng([15582, VARIANCE_SAMPLES.index(samples), ALTERNATIVES.index(alternative)])

    def fraction_rejecting(true_ratio: float) -> float:
        variance = rng.normal(0.0, 3.0 * np.sqrt(true_ratio), (n_studies, n)).var(axis=1, ddof=1)
        if samples == "one":
            statistic = (n - 1) * variance / 9.0
        else:
            statistic = variance / rng.normal(0.0, 3.0, (n_studies, n)).var(axis=1, ddof=1)
        upper, lower = null.sf(statistic), null.cdf(statistic)
        p_values = {"two-sided": 2 * np.minimum(upper, lower), "greater": upper, "less": lower}[alternative]
        return float(np.mean(p_values <= alpha))

    def within(fraction: float, probability: float) -> bool:
        return abs(fraction - probability) <= 3.5 * np.sqrt(probability * (1 - probability) / n_studies)

    assert 0.80 <= found["power"] < 0.90
    assert within(fraction_rejecting(ratio), found["power"])
    assert within(fraction_rejecting(1.0), alpha)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Leave exactly one of n, power and variance_ratio as None"),
        ({"n": 5, "power": 0.8, "variance_ratio": 2.0}, "Leave exactly one"),
        ({"n": 1, "variance_ratio": 2.0}, "n must be a whole number of at least 2; got 1"),
        ({"n": 5, "power": 1.5}, r"power must lie in \(0, 1\)"),
        ({"n": 5, "variance_ratio": 0.0}, "variance_ratio must be positive; got 0.0"),
        ({"n": 5, "variance_ratio": -2.0}, "variance_ratio must be positive"),
        ({"n": 5, "variance_ratio": float("nan")}, "variance_ratio must be positive"),
        ({"n": 5, "variance_ratio": float("inf")}, "variance_ratio must be positive"),
        ({"n": 5, "variance_ratio": 2.0, "samples": "paired"}, r"samples must be one of \('one', 'two'\)"),
        ({"n": 5, "variance_ratio": 2.0, "alternative": "both"}, "alternative must be one of"),
        ({"n": 5, "variance_ratio": 2.0, "alpha": 1.0}, r"alpha must lie in \(0, 1\)"),
        ({"n": 5, "power": 0.05}, r"power must be above alpha \(0.05\)"),
        ({"power": 0.05, "variance_ratio": 2.0}, r"power must be above alpha \(0.05\)"),
        ({"power": 0.8, "variance_ratio": 1.0}, "No sample size detects variance_ratio=1.0 .* it must differ from 1,"),
        ({"power": 0.8, "variance_ratio": 0.5, "alternative": "greater"}, "on the side the test looks at"),
        ({"power": 0.8, "variance_ratio": 2.0, "alternative": "less"}, "on the side the test looks at"),
    ],
)
def test_variance_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        variance_test_power(**kwargs)


#: Shieh (2016), table 1: the true difference, the standard deviation, the size of each sample for a power
#: of 0.80, and the power it reaches. The margin is 0.2231 and each one-sided test is at 0.05.
SHIEH = [
    (0.0, 0.10, 5, 0.8823),
    (0.0, 0.12, 6, 0.8220),
    (0.0, 0.14, 8, 0.8333),
    (0.0, 0.16, 10, 0.8238),
    (0.0, 0.18, 12, 0.8049),
    (0.0, 0.20, 15, 0.8181),
    (0.1, 0.10, 9, 0.8033),
    (0.1, 0.12, 13, 0.8148),
    (0.1, 0.14, 17, 0.8062),
    (0.1, 0.16, 22, 0.8066),
    (0.1, 0.18, 28, 0.8110),
    (0.1, 0.20, 34, 0.8070),
]


def _equivalence(samples: str = "two", difference: float = 0.0, alpha: float = 0.05) -> sample_size._Equivalence:
    """Return the record of the two one-sided tests, of observations with a standard deviation of 1."""
    return sample_size._Equivalence("greater", alpha, 2 if samples == "two" else 1, 1.0, difference)


def _integrated_equivalence_power(found: dict) -> float:
    """Return the power of ``found``'s tests by the integral the function does not take.

    Given the estimate of the variance, the tests both reject when the estimate of the difference falls
    in an interval, with a normal probability; that is averaged over the chi-square ``V`` of the
    estimate, up to the one at which the interval is empty.
    """
    df, standard_error, critical = found["df"], found["standard_error"], found["critical_t"]
    low = (-found["margin"] - found["difference"]) / standard_error
    high = (found["margin"] - found["difference"]) / standard_error

    def inside(v: float) -> float:
        reach = critical * np.sqrt(v / df)
        return (special.ndtr(high - reach) - special.ndtr(low + reach)) * stats.chi2.pdf(v, df)

    least, most = stats.chi2.ppf([1e-13, 1 - 1e-13], df)
    most = min(most, df * (found["margin"] / (critical * standard_error)) ** 2)
    return integrate.quad(inside, least, most, limit=500, epsabs=1e-10, epsrel=1e-10)[0] if most > least else 0.0


class TestEquivalenceSources:
    @pytest.mark.parametrize(("difference", "sigma", "n", "power"), SHIEH)
    def test_shieh_table_1(self, difference: float, sigma: float, n: int, power: float) -> None:
        """The sample size of each row is the smallest with a power of 0.80, and reaches the power printed."""
        kwargs = {"margin": 0.2231, "difference": difference, "sigma": sigma}
        found = equivalence_test_power(power=0.80, **kwargs)
        assert (found["n"], found["n_total"], found["df"], found["solved_for"]) == (n, 2 * n, 2 * n - 2, "n")
        assert round(found["power"], 4) == power
        assert equivalence_test_power(n=n - 1, **kwargs)["power"] < 0.80

    def test_the_sum_of_the_two_powers_less_one_is_a_lower_bound(self) -> None:
        """Each one-sided test alone is a t-test of a shifted mean; the two together reject no less than that."""
        for difference, sigma, n, _ in SHIEH:
            exact = equivalence_test_power(n=n, margin=0.2231, difference=difference, sigma=sigma)["power"]
            one_sided = [
                mean_test_power(n=n, difference=0.2231 + sign * difference, sigma=sigma, alternative="greater")["power"]
                for sign in (1, -1)
            ]
            # The bound is the power itself, to the last digit, when one of the two tests always rejects.
            assert -AGREE <= exact - (sum(one_sided) - 1) < 0.02


class TestEquivalencePower:
    @pytest.mark.parametrize("samples", SAMPLES)
    @pytest.mark.parametrize(("n", "margin", "difference", "alpha"), [
        (2, 3.0, 0.0, 0.05),
        (3, 0.5, 0.1, 0.05),
        (9, 1.0, -0.4, 0.01),
        (9, 1.0, 1.3, 0.10),
        (40, 0.6, 0.2, 0.05),
        (400, 0.2, 0.0, 0.25),
        (5_000, 0.05, 0.01, 0.05),
        (7, 2.0, 0.5, 0.0001),
        (538, 0.1145, 0.1205, 0.49),  # the reaches of the tests span a hundredth of the margin
        (20_000, 0.03, 0.02, 0.4999),
    ])  # fmt: skip
    def test_it_is_the_integral_over_the_estimate_of_the_variance(
        self, samples: str, n: int, margin: float, difference: float, alpha: float
    ) -> None:
        found = equivalence_test_power(n=n, margin=margin, difference=difference, samples=samples, alpha=alpha)
        assert found["solved_for"] == "power"
        assert found["power"] == pytest.approx(_integrated_equivalence_power(found), abs=2e-9)

    def test_the_two_integrals_agree_wherever_the_level_the_margin_and_the_sample_size_fall(self) -> None:
        """Random tests, from margins of a twentieth of a standard error to forty, and from two observations."""
        rng = np.random.default_rng(1558)
        for _ in range(25):
            samples = SAMPLES[rng.integers(3)]
            n = int(np.exp(rng.uniform(np.log(2), np.log(2_000))))
            alpha = float(rng.choice([0.001, 0.01, 0.05, 0.3, 0.49]))
            margin = np.sqrt((2 if samples == "two" else 1) / n) * np.exp(rng.uniform(np.log(0.05), np.log(40)))
            difference = rng.uniform(-1.3, 1.3) * margin
            found = equivalence_test_power(n=n, margin=margin, difference=difference, samples=samples, alpha=alpha)
            assert found["power"] == pytest.approx(_integrated_equivalence_power(found), abs=2e-9), found

    @pytest.mark.parametrize("samples", SAMPLES)
    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.20])
    def test_a_difference_on_a_margin_is_called_equivalent_at_the_level_at_most(
        self, samples: str, alpha: float
    ) -> None:
        on_a_margin = [
            equivalence_test_power(n=n, margin=0.8, difference=0.8, samples=samples, alpha=alpha)["power"]
            for n in (2, 3, 5, 10, 30, 100, 1_000, 100_000)
        ]
        assert max(on_a_margin) <= alpha + AGREE
        assert on_a_margin[0] < 0.8 * alpha
        assert on_a_margin[-1] == pytest.approx(alpha, abs=1e-5)  # the other margin is then out of reach
        beyond = equivalence_test_power(n=30, margin=0.8, difference=1.0, samples=samples, alpha=alpha)["power"]
        assert beyond < on_a_margin[4]

    def test_the_sign_of_the_difference_does_not_matter(self) -> None:
        powers = [equivalence_test_power(n=12, margin=1.0, difference=sign * 0.3)["power"] for sign in (1, -1)]
        assert powers[0] == pytest.approx(powers[1], abs=1e-13)

    def test_pairs_are_one_sample_of_differences(self) -> None:
        one, pairs = (equivalence_test_power(n=14, margin=0.9, samples=samples) for samples in ("one", "paired"))
        assert {**one, "samples": "paired"} == pairs
        assert (one["n_total"], one["df"]) == (14, 13)

    def test_the_standard_deviation_only_scales_the_margin_and_the_difference(self) -> None:
        unit = equivalence_test_power(n=12, margin=1.2, difference=0.3)
        scaled = equivalence_test_power(n=12, margin=6.0, difference=1.5, sigma=5.0)
        assert scaled["power"] == pytest.approx(unit["power"], abs=1e-13)
        assert scaled["standard_error"] == pytest.approx(5 * unit["standard_error"])
        assert unit["standard_error"] == pytest.approx(np.sqrt(2 / 12))
        assert unit["critical_t"] == pytest.approx(stats.t.ppf(0.95, 22))

    def test_it_rises_with_the_margin_and_falls_with_the_size_of_the_difference(self) -> None:
        record = _equivalence(difference=0.2)
        by_margin = [record.power(15, margin) for margin in np.linspace(0.05, 3.0, 60)]
        assert by_margin == sorted(by_margin)
        assert by_margin[0] < 1e-6
        assert by_margin[-1] == pytest.approx(1.0, abs=1e-6)
        by_difference = [_equivalence(difference=d).power(15, 1.0) for d in np.linspace(0.0, 2.0, 41)]
        assert by_difference == sorted(by_difference, reverse=True)

    @pytest.mark.parametrize(("n", "margin", "difference", "samples", "alpha"), [
        (4_282_140, 0.003, 0.001, "two", 0.05),
        (1_000_000, 0.004, 0.001, "one", 0.01),
        (200_000, 0.01, -0.004, "paired", 0.10),
        (9_000_000, 0.002, 0.0005, "two", 0.20),
    ])  # fmt: skip
    def test_a_large_sample_has_the_normal_power_less_what_estimating_the_standard_deviation_costs(
        self, n: int, margin: float, difference: float, samples: str, alpha: float
    ) -> None:
        """No integral: each test alone, with the estimate of the standard deviation expanded about the truth.

        The estimate over the truth has a mean of ``1 - 1/(4 df)`` and a variance of ``1/(2 df)``, to the
        order kept; a test with ``x`` standard errors of room past its critical value ``c`` then rejects
        with the probability below. The two tests cannot fail together in samples this large.
        """
        found = equivalence_test_power(n=n, margin=margin, difference=difference, samples=samples, alpha=alpha)
        standard_error, c, df = found["standard_error"], found["critical_t"], found["df"]
        expanded = -1.0
        for room in ((margin - difference) / standard_error, (margin + difference) / standard_error):
            x = room - c
            expanded += stats.norm.cdf(x) + stats.norm.pdf(x) * (c - x * c**2) / (4 * df)
        assert 0.7 < found["power"] < 0.995
        assert found["power"] == pytest.approx(expanded, abs=2e-12)

    def test_far_out_values_are_numbers(self) -> None:
        assert equivalence_test_power(n=2, margin=1e6)["power"] == pytest.approx(1.0, abs=1e-9)
        assert equivalence_test_power(n=2, margin=1e-9)["power"] == pytest.approx(0.0, abs=1e-9)
        assert equivalence_test_power(n=10_000_000, margin=1e-9)["power"] == 0.0
        assert equivalence_test_power(n=10_000_000, margin=5.0, difference=4.99)["power"] == pytest.approx(
            1.0, abs=1e-12
        )
        assert equivalence_test_power(n=50, margin=1.0, difference=40.0)["power"] == 0.0


class TestEquivalenceSampleSize:
    @pytest.mark.parametrize("samples", SAMPLES)
    def test_it_is_the_smallest_that_reaches_the_power(self, samples: str) -> None:
        """No smaller sample has the power: every one of them is tried, since the power can fall before it rises."""
        for margin, inside, power, alpha in itertools.product((0.75, 1.5, 4.0), (0.0, 0.5), (0.5, 0.9), (0.01, 0.05)):
            kwargs = {"margin": margin, "difference": inside * margin, "samples": samples, "alpha": alpha}
            found = equivalence_test_power(power=power, **kwargs)
            powers = _equivalence(samples, inside * margin, alpha).power(np.arange(2, found["n"] + 1), margin)
            assert found["power"] == powers[-1] >= power
            assert (powers[:-1] < power).all()

    def test_the_power_falls_before_it_rises_where_it_is_below_the_level(self) -> None:
        """A narrow margin: two observations underestimate the standard deviation enough more often than ten."""
        sizes = np.arange(2, 150)
        powers = _equivalence(difference=0.1).power(sizes, 0.5)
        turn = int(np.argmin(powers))
        assert 2 < sizes[turn] < 30
        assert (np.diff(powers[: turn + 1]) < 0).all()
        assert (np.diff(powers[turn:]) > 0).all()
        assert powers[0] < 0.05
        found = equivalence_test_power(power=0.06, margin=0.5, difference=0.1)
        assert found["n"] == sizes[powers >= 0.06][0] > sizes[turn]

    @pytest.mark.parametrize("alpha", [0.05, 0.20])
    def test_the_power_falls_only_from_below_the_level(self, alpha: float) -> None:
        """What the search relies on: above the level, a sample that has the power keeps it as it grows."""
        sizes = np.arange(2, 31)
        from_which_it_falls: list[float] = []
        for samples, margin, inside in itertools.product(("one", "two"), np.geomspace(0.05, 3.0, 8), (0.0, 0.6, 0.95)):
            powers = _equivalence(samples, inside * margin, alpha).power(sizes, margin)
            from_which_it_falls.extend(powers[:-1][np.diff(powers) < 0])
        assert 0.1 * alpha < max(from_which_it_falls) < alpha

    def test_a_large_sample_is_found(self) -> None:
        kwargs = {"margin": 0.003, "difference": 0.001}
        found = equivalence_test_power(power=0.90, **kwargs)
        assert found["n"] == 4_282_140
        assert equivalence_test_power(n=4_282_139, **kwargs)["power"] < 0.90 <= found["power"]

    def test_the_search_stops_at_the_most_observations(self) -> None:
        with pytest.raises(ValueError, match=r"No sample size up to 10,000,000 reaches a power of 0\.9"):
            equivalence_test_power(power=0.90, margin=0.002, difference=0.001)


class TestEquivalenceMargin:
    @pytest.mark.parametrize("samples", SAMPLES)
    @pytest.mark.parametrize("n", [2, 5, 30, 400])
    def test_the_tests_have_the_power_asked_for_at_the_margin_found(self, samples: str, n: int) -> None:
        for power, difference, alpha in itertools.product((0.06, 0.5, 0.9, 0.999), (0.0, -0.7), (0.05, 0.01)):
            found = equivalence_test_power(n=n, power=power, difference=difference, samples=samples, alpha=alpha)
            assert found["solved_for"] == "margin"
            assert found["margin"] > abs(difference)
            assert found["power"] == pytest.approx(power, abs=1e-9)

    def test_the_three_solutions_agree(self) -> None:
        kwargs = {"difference": 0.25, "sigma": 1.7, "samples": "paired", "alpha": 0.10}
        sized = equivalence_test_power(power=0.85, margin=1.0, **kwargs)
        again = equivalence_test_power(n=sized["n"], margin=1.0, **kwargs)
        margin = equivalence_test_power(n=sized["n"], power=sized["power"], **kwargs)
        assert again["power"] == sized["power"]
        assert margin["margin"] == pytest.approx(1.0, abs=1e-9)
        assert {**again, "solved_for": "n"} == sized
        narrower = equivalence_test_power(n=sized["n"], power=0.85, **kwargs)["margin"]
        assert narrower <= 1.0

    def test_the_curve_holds_the_sample_size(self) -> None:
        found = equivalence_test_power(power=0.80, margin=0.2231, difference=0.1, sigma=0.20)
        sizes = [point["n"] for point in found["curve"]]
        assert (sizes[0], sizes[-1]) == (2, 68)
        assert {point["n"]: point["power"] for point in found["curve"]}[34] == found["power"]


@pytest.mark.parametrize("samples", SAMPLES)
def test_the_fraction_of_studies_that_show_equivalence_is_the_power(samples: str) -> None:
    """Studies of the size found, each tested by two one-sided t-tests: at the planned difference, and on a margin."""
    alpha, sigma, margin, difference, n_studies = 0.05, 2.0, 1.5, 0.4, 40_000
    kwargs = {"margin": margin, "sigma": sigma, "samples": samples, "alpha": alpha}
    found = equivalence_test_power(power=0.80, difference=difference, **kwargs)
    n = found["n"]
    rng = np.random.default_rng([15583, SAMPLES.index(samples)])

    def fraction_equivalent(shift: float) -> float:
        first = rng.normal(shift, sigma, (n_studies, n))
        if samples == "two":
            second = rng.normal(0.0, sigma, (n_studies, n))
            above = stats.ttest_ind(first + margin, second, axis=1, alternative="greater")
            below = stats.ttest_ind(first - margin, second, axis=1, alternative="less")
        else:  # for pairs, ``first`` holds the differences
            above = stats.ttest_1samp(first, -margin, axis=1, alternative="greater")
            below = stats.ttest_1samp(first, margin, axis=1, alternative="less")
        return float(np.mean(np.maximum(above.pvalue, below.pvalue) <= alpha))

    def within(fraction: float, probability: float) -> bool:
        return abs(fraction - probability) <= 3.5 * np.sqrt(probability * (1 - probability) / n_studies)

    on_a_margin = equivalence_test_power(n=n, difference=-margin, **kwargs)["power"]
    assert 0.80 <= found["power"] < 0.90
    assert 0.04 < on_a_margin < alpha
    assert within(fraction_equivalent(difference), found["power"])
    assert within(fraction_equivalent(-difference), found["power"])
    assert within(fraction_equivalent(-margin), on_a_margin)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "Leave exactly one of n, power and margin as None"),
        ({"n": 5}, "Leave exactly one"),
        ({"n": 5, "power": 0.8, "margin": 1.0}, "Leave exactly one"),
        ({"n": 1, "margin": 1.0}, "n must be a whole number of at least 2; got 1"),
        ({"n": 5, "power": 1.0}, r"power must lie in \(0, 1\)"),
        ({"n": 5, "margin": 0.0}, "margin must be positive; got 0.0"),
        ({"n": 5, "margin": -1.0}, "margin must be positive"),
        ({"n": 5, "margin": float("inf")}, "margin must be positive"),
        ({"n": 5, "margin": float("nan")}, "margin must be positive"),
        ({"n": 5, "margin": 1.0, "difference": float("nan")}, "difference must be a finite number"),
        ({"n": 5, "margin": 1.0, "sigma": 0.0}, "sigma must be positive"),
        ({"n": 5, "margin": 1.0, "samples": "three"}, "samples must be one of"),
        ({"n": 5, "margin": 1.0, "alpha": 0.0}, r"alpha must lie in \(0, 1\)"),
        ({"n": 5, "margin": 1.0, "alpha": 0.5}, r"alpha must be below 0\.5 for a test of equivalence; got 0\.5"),
        ({"n": 5, "margin": 1.0, "alpha": 0.7}, "alpha must be below 0.5"),
        ({"n": 5, "power": 0.05}, r"power must be above alpha \(0\.05\), the most the tests reach"),
        ({"power": 0.04, "margin": 1.0}, r"power must be above alpha \(0\.05\), the most the tests reach"),
        ({"power": 0.8, "margin": 1.0, "difference": 1.0}, "the difference must be inside the margins"),
        ({"power": 0.8, "margin": 1.0, "difference": -1.5}, r"within margin=1\.0 when difference=-1\.5"),
    ],
)
def test_equivalence_refusals(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        equivalence_test_power(**kwargs)


def test_the_examples_in_the_documentation() -> None:
    """No CI step runs doctests, so an example whose output drifted would go unnoticed."""
    result = doctest.testmod(sample_size, report=False)
    assert result.attempted >= 25
    assert result.failed == 0
