"""Sample size and power of the tests of means (#1558): the sources' numbers, and the fraction that rejects."""

from __future__ import annotations

import doctest
import itertools

import numpy as np
import pytest
from scipy import integrate, stats

from process_improve.univariate import mean_test_power, one_way_power, sample_size
from process_improve.univariate.classical import ALTERNATIVES

SAMPLES = sample_size.SAMPLES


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
        assert found["power"] == pytest.approx(f_test["power"], abs=1e-12)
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
            assert found["power"] == pytest.approx(alpha, abs=1e-12)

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
            n = 2  # the plain search: one more observation until the power is reached
            while mean_test_power(n=n, **kwargs)["power"] < power:
                n += 1
            assert found["n"] == n
            assert found["power"] >= power
            assert found["power"] == mean_test_power(n=n, **kwargs)["power"]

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

    def test_a_power_below_the_level_needs_the_fewest_observations(self) -> None:
        assert mean_test_power(power=0.01, difference=0.1)["n"] == 2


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
        ({"power": 0.8, "difference": 0.0}, "No sample size detects a difference of 0.0"),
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


def test_the_examples_in_the_documentation() -> None:
    """No CI step runs doctests, so an example whose output drifted would go unnoticed."""
    result = doctest.testmod(sample_size, report=False)
    assert result.attempted >= 8
    assert result.failed == 0
