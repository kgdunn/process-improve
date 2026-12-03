"""The sample size of an exact test of the rate of a count (#1558).

Each number is checked by a route that shares no code with the function: the p-value of every
total a sample can give, the exact interval of a rate from chi-square quantiles, scipy's own
binomial test of every pair of counts, the power of every sample size up to and past the one
found, and counts drawn at random.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from process_improve.univariate import rate_test_power, sample_size
from process_improve.univariate.classical import ALTERNATIVES
from process_improve.univariate.sample_size import (
    _binomial_divergence,
    _kept_by,
    _poisson_divergence,
    _RateTest,
    _reject_from,
    _reject_to,
)

#: How closely two sums of the same probabilities agree.
AGREE = 1e-11

ONE_SAMPLE = [
    # n, reference_rate, rate, alpha
    (1, 1.0, 5.0, 0.05),
    (4, 2.0, 3.0, 0.05),
    (22, 2.0, 3.0, 0.05),
    (40, 0.5, 0.25, 0.10),
    (300, 0.01, 0.03, 0.01),
    (7, 12.0, 9.0, 0.05),
    (3, 0.2, 0.2, 0.05),
]
TWO_SAMPLES = [
    # n, reference_rate, rate, alpha
    (1, 4.0, 9.0, 0.05),
    (5, 2.0, 3.0, 0.05),
    (12, 0.5, 1.5, 0.01),
    (30, 0.3, 0.1, 0.10),
    (8, 1.0, 1.0, 0.05),
]


def _within(fraction: float, probability: float, n: int) -> bool:
    """Say whether a fraction of ``n`` studies is within 3.5 standard errors of ``probability``."""
    return abs(fraction - probability) <= 3.5 * math.sqrt(probability * (1 - probability) / n)


def _significant(upper_p: np.ndarray, lower_p: np.ndarray, alternative: str, alpha: float) -> np.ndarray:
    """Say which counts are significant, from the probability in each tail at the null value."""
    if alternative == "two-sided":
        return (upper_p <= alpha / 2) | (lower_p <= alpha / 2)
    return (upper_p if alternative == "greater" else lower_p) <= alpha


def _totals(*means: float) -> np.ndarray:
    """Return every total that has a probability worth counting, at any of the means."""
    return np.arange(int(max(means) + 12 * math.sqrt(max(means)) + 60))


def _one_sample(n: int, reference_rate: float, rate: float, alternative: str, alpha: float) -> float:
    """Return the power of the test of one sample, summed over the totals whose p-value is small enough."""
    totals = _totals(n * reference_rate, n * rate)
    upper_p = stats.poisson.sf(totals - 1, n * reference_rate)
    lower_p = stats.poisson.cdf(totals, n * reference_rate)
    reject = _significant(upper_p, lower_p, alternative, alpha)
    return float(stats.poisson.pmf(totals, n * rate)[reject].sum())


def _tails_of_a_half(second: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the probability of ``second`` or more, and of ``second`` or fewer, of ``events`` at one half."""
    return stats.binom.sf(second - 1, events, 0.5), stats.binom.cdf(second, events, 0.5)


def _two_samples(n: int, reference_rate: float, rate: float, alternative: str, alpha: float) -> float:
    """Return the power of the test of two samples, summed over the pairs of counts that are significant."""
    first, second = np.meshgrid(_totals(n * reference_rate), _totals(n * rate), indexing="ij")
    reject = _significant(*_tails_of_a_half(second, first + second), alternative, alpha)
    weight = stats.poisson.pmf(first, n * reference_rate) * stats.poisson.pmf(second, n * rate)
    return float(weight[reject].sum())


class TestOneSample:
    """One sample, tested against a stated rate by its total."""

    def test_a_case_worked_by_hand(self) -> None:
        """One unit at a rate of 1: four events or more are significant at 0.05, and three are not."""
        at_one = [math.exp(-1) / math.factorial(k) for k in range(4)]
        assert 1 - sum(at_one) < 0.05 < 1 - sum(at_one[:3])
        at_five = sum(math.exp(-5) * 5**k / math.factorial(k) for k in range(4))
        found = rate_test_power(n=1, rate=5, reference_rate=1, samples="one", alternative="greater")
        assert found["reject_at_least"] == 4
        assert found["reject_at_most"] is None
        assert found["power"] == pytest.approx(1 - at_five, abs=1e-14)
        assert found["alpha_reached"] == pytest.approx(1 - sum(at_one), abs=1e-14)
        assert found["power"] == pytest.approx(0.734974, abs=5e-7)
        assert found["alpha_reached"] == pytest.approx(0.018988, abs=5e-7)

    @pytest.mark.parametrize(("n", "reference_rate", "rate", "alpha"), ONE_SAMPLE)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_the_power_is_the_probability_of_the_significant_totals(
        self, n: int, reference_rate: float, rate: float, alpha: float, alternative: str
    ) -> None:
        """The power, and the level reached, are sums over the totals whose p-value is ``alpha`` at most."""
        found = rate_test_power(
            n=n, rate=rate, reference_rate=reference_rate, samples="one", alternative=alternative, alpha=alpha
        )
        assert found["power"] == pytest.approx(_one_sample(n, reference_rate, rate, alternative, alpha), abs=AGREE)
        reached = _one_sample(n, reference_rate, reference_rate, alternative, alpha)
        assert found["alpha_reached"] == pytest.approx(reached, abs=AGREE)
        assert found["alpha_reached"] <= alpha
        assert (found["solved_for"], found["n"], found["n_total"]) == ("power", n, n)

    @pytest.mark.parametrize(("n", "reference_rate", "rate", "alpha"), ONE_SAMPLE)
    def test_a_two_sided_test_rejects_when_the_exact_interval_leaves_the_stated_rate_out(
        self, n: int, reference_rate: float, rate: float, alpha: float
    ) -> None:
        """The exact limits of a mean count are chi-square quantiles; the test is that interval, turned around."""
        totals = _totals(n * reference_rate, n * rate)
        lower = np.where(totals > 0, stats.chi2.ppf(alpha / 2, 2 * np.maximum(totals, 1)) / 2, 0.0)
        upper = stats.chi2.isf(alpha / 2, 2 * totals + 2) / 2
        outside = (n * reference_rate < lower) | (n * reference_rate > upper)
        by_interval = float(stats.poisson.pmf(totals, n * rate)[outside].sum())
        found = rate_test_power(n=n, rate=rate, reference_rate=reference_rate, samples="one", alpha=alpha)
        assert found["power"] == pytest.approx(by_interval, abs=AGREE)

    @pytest.mark.parametrize(("n", "reference_rate", "rate", "alpha"), ONE_SAMPLE)
    def test_the_totals_that_reject_are_the_first_with_a_small_enough_tail(
        self, n: int, reference_rate: float, rate: float, alpha: float
    ) -> None:
        """One event nearer to the mean, and the tail is above its half of ``alpha``."""
        found = rate_test_power(n=n, rate=rate, reference_rate=reference_rate, samples="one", alpha=alpha)
        mean, most, least = n * reference_rate, found["reject_at_least"], found["reject_at_most"]
        assert stats.poisson.sf(most - 1, mean) <= alpha / 2 < stats.poisson.sf(most - 2, mean)
        if least is None:
            assert stats.poisson.cdf(0, mean) > alpha / 2
        else:
            assert stats.poisson.cdf(least, mean) <= alpha / 2 < stats.poisson.cdf(least + 1, mean)

    def test_a_side_that_is_not_looked_at_has_no_total(self) -> None:
        """A one-sided test rejects on its own side only."""
        kwargs = {"n": 30, "rate": 3.0, "reference_rate": 2.0, "samples": "one"}
        above = rate_test_power(**kwargs, alternative="greater")
        below = rate_test_power(**kwargs, alternative="less")
        assert (above["reject_at_most"], below["reject_at_least"]) == (None, None)
        assert above["reject_at_least"] > 60 > below["reject_at_most"]

    @pytest.mark.parametrize(
        ("reference_rate", "rate", "alternative", "alpha", "power"),
        [
            (2.0, 3.0, "greater", 0.05, 0.90),
            (2.0, 3.0, "two-sided", 0.05, 0.90),
            (0.5, 0.25, "less", 0.05, 0.80),
            (0.01, 0.02, "greater", 0.05, 0.90),
            (3.0, 3.6, "two-sided", 0.01, 0.95),
            (0.2, 0.9, "two-sided", 0.10, 0.60),
            (5.0, 2.0, "two-sided", 0.05, 0.99),
        ],
    )
    def test_the_sample_size_is_the_first_from_which_every_one_has_the_power(
        self, reference_rate: float, rate: float, alternative: str, alpha: float, power: float
    ) -> None:
        """One unit fewer lacks the power; every number from the one found to three times it has it."""
        found = rate_test_power(
            power=power, rate=rate, reference_rate=reference_rate, samples="one", alternative=alternative, alpha=alpha
        )
        n = found["n"]
        assert found["solved_for"] == "n"
        assert found["power"] >= power
        sizes = range(1, 3 * n + 50)
        reached = np.array([_one_sample(size, reference_rate, rate, alternative, alpha) for size in sizes])
        assert np.all(reached[n - 1 :] >= power)
        assert n == 1 or reached[n - 2] < power
        assert found["power"] == pytest.approx(reached[n - 1], abs=AGREE)

    def test_a_smaller_sample_can_have_the_power_and_a_larger_one_lose_it(self) -> None:
        """Which is why the sample size found is not the first that reaches the power."""
        kwargs = {"rate": 0.02, "reference_rate": 0.01, "samples": "one", "alternative": "greater"}
        n = rate_test_power(power=0.90, **kwargs)["n"]
        reached = np.array([rate_test_power(n=size, **kwargs)["power"] for size in range(1200, n)])
        first = 1200 + int(np.flatnonzero(reached >= 0.90)[0])
        assert first < n - 100
        assert reached[first - 1200 :].min() < 0.87
        assert n == 1410

    def test_the_power_depends_on_the_units_only_through_the_events_expected(self) -> None:
        """Twenty units at 0.5 and 1.0 are ten units at 1 and 2."""
        kwargs = {"samples": "one", "alternative": "greater"}
        fine = rate_test_power(n=20, rate=1.0, reference_rate=0.5, **kwargs)
        coarse = rate_test_power(n=10, rate=2.0, reference_rate=1.0, **kwargs)
        for key in ("power", "alpha_reached", "reject_at_least"):
            assert fine[key] == pytest.approx(coarse[key], abs=1e-14)

    @pytest.mark.parametrize("alpha", [0.5, 0.8, 0.95])
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_a_level_so_high_that_counts_short_of_the_mean_reject(self, alpha: float, alternative: str) -> None:
        """The search for the first significant count then starts past it, and comes back."""
        for n in (1, 6, 40):
            found = rate_test_power(
                n=n, rate=2.5, reference_rate=2.0, samples="one", alternative=alternative, alpha=alpha
            )
            assert found["power"] == pytest.approx(_one_sample(n, 2.0, 2.5, alternative, alpha), abs=AGREE)
            assert found["alpha_reached"] <= alpha

    def test_one_unit_is_enough_for_a_large_rise(self) -> None:
        """Every sample size has the power, so the search runs down to the least there is."""
        for samples in ("one", "two"):
            found = rate_test_power(power=0.9, rate=40.0, reference_rate=1.0, samples=samples)
            assert (found["n"], found["solved_for"]) == (1, "n")
            assert found["power"] > 0.999

    def test_a_very_small_level_is_worked_from_the_tail_itself(self) -> None:
        """A quantile from one less the tail would have lost a tail of 1e-18."""
        found = rate_test_power(power=0.9, rate=3, reference_rate=2, samples="one", alpha=1e-18)
        mean, most = found["n"] * 2, found["reject_at_least"]
        assert stats.poisson.sf(most - 1, mean) <= 5e-19 < stats.poisson.sf(most - 2, mean)
        assert 0.9 <= found["power"] < 0.91
        assert 0 < found["alpha_reached"] <= 1e-18


class TestTwoSamples:
    """Two samples, compared by the events of the second among those of both."""

    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_the_tails_of_one_half_are_the_p_values_of_the_exact_binomial_test(self, alternative: str) -> None:
        """A two-sided p-value of scipy's test is twice the smaller tail, as the null distribution is symmetric."""
        for events in range(1, 41):
            for second in range(events + 1):
                upper_p, lower_p = _tails_of_a_half(np.array(second), np.array(events))
                ours = {"greater": upper_p, "less": lower_p, "two-sided": min(1.0, 2 * min(upper_p, lower_p))}
                theirs = stats.binomtest(second, events, 0.5, alternative=alternative).pvalue
                assert ours[alternative] == pytest.approx(theirs, rel=1e-9)

    @pytest.mark.parametrize(("n", "reference_rate", "rate", "alpha"), TWO_SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_the_power_is_the_probability_of_the_significant_pairs_of_counts(
        self, n: int, reference_rate: float, rate: float, alpha: float, alternative: str
    ) -> None:
        """The power, and the level reached, are sums over the pairs whose p-value is ``alpha`` at most."""
        found = rate_test_power(n=n, rate=rate, reference_rate=reference_rate, alternative=alternative, alpha=alpha)
        assert found["power"] == pytest.approx(_two_samples(n, reference_rate, rate, alternative, alpha), abs=AGREE)
        reached = _two_samples(n, reference_rate, reference_rate, alternative, alpha)
        assert found["alpha_reached"] == pytest.approx(reached, abs=AGREE)
        assert found["alpha_reached"] <= alpha
        assert (found["n_total"], found["reject_at_least"], found["reject_at_most"]) == (2 * n, None, None)

    @pytest.mark.parametrize("common", [0.01, 0.3, 2.0, 40.0])
    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.20])
    def test_the_level_holds_whatever_the_common_rate(self, common: float, alpha: float) -> None:
        """The test conditions on the events of both, so no common rate makes it reject more often than ``alpha``."""
        for n in (1, 3, 10, 60):
            reached = rate_test_power(n=n, rate=common, reference_rate=common, alpha=alpha)["alpha_reached"]
            assert reached <= alpha

    def test_which_sample_is_which_does_not_matter(self) -> None:
        """A rise from 2 to 3 in the second is a fall from 3 to 2 in the second."""
        rise = rate_test_power(n=25, rate=3.0, reference_rate=2.0, alternative="greater")
        fall = rate_test_power(n=25, rate=2.0, reference_rate=3.0, alternative="less")
        assert rise["power"] == pytest.approx(fall["power"], abs=1e-13)
        both = rate_test_power(n=25, rate=3.0, reference_rate=2.0)
        assert both["power"] == pytest.approx(rate_test_power(n=25, rate=2.0, reference_rate=3.0)["power"], abs=1e-13)

    @pytest.mark.parametrize(
        ("reference_rate", "rate", "alternative", "alpha", "power"),
        [
            (2.0, 3.0, "greater", 0.05, 0.90),
            (2.0, 3.0, "two-sided", 0.05, 0.90),
            (0.5, 0.25, "less", 0.05, 0.80),
            (0.3, 0.9, "two-sided", 0.05, 0.95),
            (4.0, 1.0, "two-sided", 0.01, 0.99),
            (0.2, 0.9, "two-sided", 0.10, 0.60),
        ],
    )
    def test_the_sample_size_is_the_first_from_which_every_one_has_the_power(
        self, reference_rate: float, rate: float, alternative: str, alpha: float, power: float
    ) -> None:
        """One unit fewer lacks the power; every number from the one found to three times it has it.

        The pairs of counts are summed at the sample size found, one fewer and a few larger ones;
        the rest are worked by the function's own sum over the events, which another test checks
        against the pairs.
        """
        found = rate_test_power(
            power=power, rate=rate, reference_rate=reference_rate, alternative=alternative, alpha=alpha
        )
        n = found["n"]
        assert found["solved_for"] == "n"
        by_pairs = {size: _two_samples(size, reference_rate, rate, alternative, alpha) for size in range(n - 1, n + 6)}
        assert by_pairs[n - 1] < power <= min(by_pairs[size] for size in range(n, n + 6))
        assert found["power"] == pytest.approx(by_pairs[n], abs=AGREE)
        test = _RateTest(alternative, alpha, 2, reference_rate)
        reached = np.array([test.power(size, rate) for size in range(n, 3 * n + 50)])
        assert np.all(reached >= power)

    def test_sizes_worked_together_agree_with_each_worked_alone(self) -> None:
        """The search works a run of sample sizes at once, over the events that any of them is likely to give."""
        test = _RateTest("two-sided", 0.05, 2, 0.01)
        sizes = np.arange(2600.0, 2720.0)
        together = test.of_two(sizes, 0.02)
        alone = np.array([test.power(size, 0.02) for size in sizes])
        np.testing.assert_allclose(together, alone, rtol=0, atol=1e-13)

    def test_many_units_with_few_events_in_each(self) -> None:
        """The sample size is large because the rates are small; the events needed are as for any other rates."""
        rare = rate_test_power(power=0.9, rate=0.0002, reference_rate=0.0001)
        usual = rate_test_power(power=0.9, rate=2.0, reference_rate=1.0)
        assert rare["n"] == 326_465
        assert (rare["n"] - 1) // 10_000 == usual["n"] - 1  # the events expected differ by less than one unit's
        assert rate_test_power(n=rare["n"] - 1, rate=0.0002, reference_rate=0.0001)["power"] < 0.9 <= rare["power"]


@pytest.mark.parametrize("samples", ["one", "two"])
@pytest.mark.parametrize(
    ("reference_rate", "rate", "tail", "power"),
    [(2.0, 3.0, 0.05, 0.9), (2.0, 1.2, 0.025, 0.8), (0.01, 0.012, 0.05, 0.5), (7.0, 7.7, 0.005, 0.99)],
)
def test_past_the_bound_every_sample_size_has_the_power(
    samples: str, reference_rate: float, rate: float, tail: float, power: float
) -> None:
    """The bound on the two error rates is on the safe side: the power is worked for 400 sample sizes from it."""
    alternative = "greater" if rate > reference_rate else "less"
    if samples == "one":
        bound = _kept_by(_poisson_divergence, reference_rate, rate, tail, power)
        reached = _RateTest(alternative, tail, 1, reference_rate).power(np.arange(bound, bound + 400), rate)
    else:  # of the events in both samples: the count of the second is tested against one half
        bound = _kept_by(_binomial_divergence, 0.5, rate / (rate + reference_rate), tail, power)
        reached = _RateTest(alternative, tail, 2, reference_rate).at_events(np.arange(bound, bound + 400.0), rate)
    assert np.all(reached >= power)
    assert reached.min() < 1 - (1 - power) / 1000  # and not by so much that the bound is of no use


@pytest.mark.parametrize("proportion", [0.03, 0.1, 0.5, 0.9, 0.97])
@pytest.mark.parametrize("tail", [0.4, 0.05, 0.001, 1e-9])
def test_the_first_significant_counts_whatever_the_skewness(proportion: float, tail: float) -> None:
    """The search starts from the normal quantile: short of the count for one skewness, past it for the other."""
    null, counts = stats.binom(100, proportion), np.arange(-1, 102)
    from_count = counts[null.sf(counts - 1) <= tail][0]  # 101, which no sample gives, when no count is significant
    to_count = counts[null.cdf(counts) <= tail][-1]  # -1 likewise
    assert float(_reject_from(null, tail)) == from_count
    assert float(_reject_to(null, tail)) == to_count


@pytest.mark.parametrize("divergence", [_poisson_divergence, _binomial_divergence])
def test_a_divergence_is_the_logarithm_of_the_bound_on_a_tail(divergence: object) -> None:
    """Chernoff: a count as far from its mean as the cut has a probability of exp(-n divergence) at most."""
    n, null = 50, 0.3
    for cut in (0.05, 0.2, 0.31, 0.5, 0.9):
        count = round(cut * n)
        family = stats.poisson(n * null) if divergence is _poisson_divergence else stats.binom(n, null)
        tail = family.sf(count - 1) if cut > null else family.cdf(count)
        assert tail <= math.exp(-n * float(divergence(cut, null)))
    assert float(divergence(null, null)) == 0.0
    assert float(divergence(null * (1 + 1e-9), null)) > 0  # no cancellation near the null value


@pytest.mark.parametrize("samples", ["one", "two"])
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_the_fraction_of_studies_that_reject_is_the_power_and_the_level(samples: str, alternative: str) -> None:
    """Counts are drawn, each study is tested by its p-value, and the rejections are counted."""
    n, reference_rate, alpha, n_studies = 9, 1.5, 0.05, 200_000
    rate = 0.8 if alternative == "less" else 2.4
    rng = np.random.default_rng([15588, ["one", "two"].index(samples), ALTERNATIVES.index(alternative)])
    for true, key in ((rate, "power"), (reference_rate, "alpha_reached")):
        second = rng.poisson(n * true, n_studies)
        if samples == "one":
            upper_p = stats.poisson.sf(second - 1, n * reference_rate)
            lower_p = stats.poisson.cdf(second, n * reference_rate)
        else:
            upper_p, lower_p = _tails_of_a_half(second, second + rng.poisson(n * reference_rate, n_studies))
        fraction = float(np.mean(_significant(upper_p, lower_p, alternative, alpha)))
        found = rate_test_power(
            n=n, rate=true, reference_rate=reference_rate, samples=samples, alternative=alternative, alpha=alpha
        )
        assert _within(fraction, found[key], n_studies)
        assert key == "power" or fraction <= alpha


class TestSolving:
    """The three ways to solve, and what a solved rate is."""

    @pytest.mark.parametrize("samples", ["one", "two"])
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_a_solved_rate_is_the_nearest_with_the_power(self, samples: str, alternative: str) -> None:
        """At the rate found the power is the one asked for; a little nearer to the reference rate, it is less."""
        kwargs = {"n": 30, "reference_rate": 2.0, "samples": samples, "alternative": alternative}
        found = rate_test_power(power=0.9, **kwargs)
        assert found["solved_for"] == "rate"
        assert found["power"] == pytest.approx(0.9, abs=1e-9)
        assert (found["rate"] < 2.0) == (alternative == "less")
        nearer = found["rate"] + (2.0 - found["rate"]) * 1e-4
        assert rate_test_power(rate=nearer, **kwargs)["power"] < 0.9

    @pytest.mark.parametrize("samples", ["one", "two"])
    def test_between_the_reference_rate_and_the_rate_found_the_power_is_lower(self, samples: str) -> None:
        """A two-sided test: no rate nearer to the reference rate, above it, has the power."""
        kwargs = {"n": 12, "reference_rate": 1.0, "samples": samples}
        found = rate_test_power(power=0.7, **kwargs)["rate"]
        for nearer in np.linspace(1.0, found, 25)[1:-1]:
            assert rate_test_power(rate=float(nearer), **kwargs)["power"] < 0.7

    @pytest.mark.parametrize("samples", ["one", "two"])
    def test_the_three_solutions_agree(self, samples: str) -> None:
        """The sample size found, with the power it reaches, gives back the rate."""
        kwargs = {"reference_rate": 0.4, "samples": samples, "alternative": "greater", "alpha": 0.01}
        sized = rate_test_power(power=0.85, rate=0.7, **kwargs)
        again = rate_test_power(n=sized["n"], power=sized["power"], **kwargs)
        assert again["rate"] == pytest.approx(0.7, rel=1e-9)
        assert rate_test_power(n=sized["n"], rate=0.7, **kwargs)["power"] == pytest.approx(sized["power"], abs=1e-14)

    @pytest.mark.parametrize(("samples", "n"), [("one", 1), ("two", 1), ("one", 2)])
    def test_too_few_units_to_show_a_lower_rate(self, samples: str, n: int) -> None:
        """Even no events at all are not significant often enough."""
        with pytest.raises(ValueError, match=r"No rate below reference_rate=1\.0 is detected"):
            rate_test_power(n=n, power=0.9, reference_rate=1.0, samples=samples, alternative="less")

    def test_a_count_of_zero_that_is_significant_shows_a_lower_rate(self) -> None:
        """Four units at a rate of 1 give no events 1.8% of the time."""
        found = rate_test_power(n=4, power=0.9, reference_rate=1.0, samples="one", alternative="less")
        assert found["reject_at_most"] == 0
        assert found["rate"] == pytest.approx(-math.log(0.9) / 4, rel=1e-9)  # no events, nine times in ten

    def test_the_result(self) -> None:
        """The keys, and a curve with the sample size on it."""
        found = rate_test_power(power=0.8, rate=np.float64(1.5), reference_rate=np.float64(1.0), alpha=0.05)
        assert list(found) == [
            "n",
            "n_total",
            "power",
            "rate",
            "solved_for",
            "alpha_reached",
            "reject_at_least",
            "reject_at_most",
            "reference_rate",
            "samples",
            "alternative",
            "alpha",
            "curve",
        ]
        assert isinstance(found["n"], int)
        assert isinstance(found["rate"], float)
        sizes = [point["n"] for point in found["curve"]]
        assert sizes == sorted(set(sizes))
        assert sizes[0] == 1
        assert found["n"] in sizes
        at_n = next(point["power"] for point in found["curve"] if point["n"] == found["n"])
        assert at_n == pytest.approx(found["power"], abs=1e-14)
        assert rate_test_power(n=np.int64(found["n"]), rate=1.5, reference_rate=1.0)["power"] == found["power"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 5, "power": 0.9, "rate": 2.0}, "Leave exactly one of n, power and rate as None"),
        ({"n": 5}, "Leave exactly one of n, power and rate as None"),
        ({"n": 0, "rate": 2.0}, "n must be a whole number of at least 1"),
        ({"n": 2.5, "rate": 2.0}, "n must be a whole number of at least 1"),
        ({"n": 5, "power": 1.0}, "power"),
        ({"n": 5, "rate": 0.0}, "rate must be positive"),
        ({"n": 5, "rate": math.inf}, "rate must be positive"),
        ({"n": 5, "rate": 2.0, "reference_rate": -1.0}, "reference_rate must be positive"),
        ({"n": 5, "rate": 2.0, "samples": "paired"}, "samples must be one of"),
        ({"n": 5, "rate": 2.0, "alternative": "more"}, "alternative must be one of"),
        ({"n": 5, "rate": 2.0, "alpha": 0.0}, "alpha"),
        ({"power": 0.9, "rate": 1.0}, "No sample size detects rate=1.0"),
        ({"power": 0.9, "rate": 0.5, "alternative": "greater"}, "No sample size detects rate=0.5"),
        ({"power": 0.9, "rate": 2.0, "alternative": "less"}, "No sample size detects rate=2.0"),
        ({"power": 0.05, "rate": 2.0}, "power must be above alpha"),
        ({"n": 5, "power": 0.04}, "power must be above alpha"),
        ({"power": 0.9, "rate": 1.0001, "samples": "one"}, "No sample size up to 10,000,000 was found to keep"),
        ({"power": 0.9, "rate": 1.001}, "the search works with 2,000,000 events at most"),
        ({"power": 0.9, "rate": 1.01e-9, "reference_rate": 1e-9, "samples": "one"}, "No sample size up to 10,000,000"),
        ({"power": 0.9, "rate": 3e-9, "reference_rate": 1e-9}, "No sample size up to 10,000,000 reaches"),
    ],
)
def test_refusals(kwargs: dict[str, object], message: str) -> None:
    """Arguments that are out of range, or that no sample size can meet, are refused with the reason."""
    with pytest.raises(ValueError, match=message):
        rate_test_power(**{"reference_rate": 1.0, **kwargs})


def test_a_sample_size_past_the_most_that_is_searched_for(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bound is near enough for the search to be made, and the search ends past the most."""
    kwargs = {"power": 0.9, "rate": 3.0, "reference_rate": 2.0, "samples": "one", "alternative": "greater"}
    assert rate_test_power(**kwargs)["n"] == 22
    monkeypatch.setattr(sample_size, "MOST_OBSERVATIONS", 20)
    with pytest.raises(ValueError, match=r"No sample size up to 20 was found to keep a power of 0\.9"):
        rate_test_power(**kwargs)
    monkeypatch.setattr(sample_size, "MOST_OBSERVATIONS", 22)
    assert rate_test_power(**kwargs)["n"] == 22


def test_the_reference_rate_has_no_default() -> None:
    """A test of a rate against nothing is no test."""
    with pytest.raises(TypeError, match="reference_rate"):
        rate_test_power(n=5, rate=2.0)  # type: ignore[call-arg]
