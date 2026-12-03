"""The sample size of an exact test of a proportion (#1558).

Each number is checked by a route that shares no code with the function: the p-value of every
count a sample can give, the exact interval of a proportion from beta quantiles, scipy's
hypergeometric tail of every pair of counts and its own exact test of two samples, the power of
every sample size up to and past the one found, and counts drawn at random.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from process_improve.univariate import proportion_test_power, sample_size
from process_improve.univariate.classical import ALTERNATIVES
from process_improve.univariate.sample_size import (
    _binomial_divergence,
    _fisher_kept_by,
    _fisher_most_first,
    _ProportionTest,
)

#: How closely two sums of the same probabilities agree.
AGREE = 1e-11
#: A tail this near to the level, as a fraction of it, is at the level: a tail of 1/20 is not above 0.05.
TIE = 1e-9

ONE_SAMPLE = [
    # n, reference_proportion, proportion, alpha
    (5, 0.5, 0.9, 0.05),
    (20, 0.1, 0.3, 0.05),
    (121, 0.1, 0.2, 0.10),
    (60, 0.7, 0.5, 0.01),
    (300, 0.02, 0.05, 0.05),
    (35, 0.95, 0.80, 0.05),
    (12, 0.3, 0.3, 0.05),
]
TWO_SAMPLES = [
    # n, reference_proportion, proportion, alpha
    (3, 0.1, 0.9, 0.05),
    (10, 0.2, 0.7, 0.05),
    (30, 0.1, 0.3, 0.05),
    (45, 0.6, 0.3, 0.01),
    (80, 0.02, 0.10, 0.10),
    (25, 0.5, 0.5, 0.05),
]


def _within(fraction: float, probability: float, n: int) -> bool:
    """Say whether a fraction of ``n`` studies is within 3.5 standard errors of ``probability``."""
    return abs(fraction - probability) <= 3.5 * math.sqrt(probability * (1 - probability) / n)


def _significant(upper_p: np.ndarray, lower_p: np.ndarray, alternative: str, alpha: float) -> np.ndarray:
    """Say which counts are significant, from the probability in each tail at the null value."""
    level = (alpha / 2 if alternative == "two-sided" else alpha) * (1 + TIE)
    if alternative == "two-sided":
        return (upper_p <= level) | (lower_p <= level)
    return (upper_p if alternative == "greater" else lower_p) <= level


def _one_sample(n: int, reference: float, proportion: float, alternative: str, alpha: float) -> float:
    """Return the power of the test of one sample, summed over the counts whose p-value is small enough."""
    counts = np.arange(n + 1)
    upper_p = stats.binom.sf(counts - 1, n, reference)
    lower_p = stats.binom.cdf(counts, n, reference)
    reject = _significant(upper_p, lower_p, alternative, alpha)
    return float(stats.binom.pmf(counts, n, proportion)[reject].sum())


def _fisher_tails(first: np.ndarray, second: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the probability of ``second`` or more in the second sample, and of ``second`` or fewer.

    Given the total of both samples of ``n``, the units that count are drawn from all ``2 n``
    without replacement, and the second sample holds ``n`` of those.
    """
    total = first + second
    return stats.hypergeom.sf(second - 1, 2 * n, total, n), stats.hypergeom.cdf(second, 2 * n, total, n)


def _pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return every pair of counts that two samples of ``n`` can give."""
    first, second = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    return first, second


def _two_samples(n: int, reference: float, proportion: float, alternative: str, alpha: float) -> float:
    """Return the power of the test of two samples, summed over the pairs of counts that are significant.

    A count with a probability under 1e-18 is left out: scipy's tail of each pair is the slow step.
    """
    counts = np.arange(n + 1)
    likely = [counts[stats.binom.pmf(counts, n, true) > 1e-18] for true in (reference, proportion)]
    first, second = np.meshgrid(*likely, indexing="ij")
    reject = _significant(*_fisher_tails(first, second, n), alternative, alpha)
    weight = stats.binom.pmf(first, n, reference) * stats.binom.pmf(second, n, proportion)
    return float(weight[reject].sum())


def _most_first(tail_of: object, totals: np.ndarray, tail: float) -> np.ndarray:
    """Return, for each total, the most of the first sample with which the pair of counts is significant.

    ``tail_of(second, total)`` is the probability of that count or more in the second sample. A
    second count of one more than the total has no probability, so the least returned is -1.
    """
    most = []
    for total in totals:
        firsts = np.arange(-1, total + 1)
        most.append(int(firsts[tail_of(total - firsts, total) <= tail * (1 + TIE)].max()))  # type: ignore[operator]
    return np.array(most)


class TestOneSample:
    """One sample, tested against a stated proportion by its count."""

    def test_a_case_worked_by_hand(self) -> None:
        """Five units at a proportion of one half: only five of five are significant at 0.05."""
        assert 1 / 32 < 0.05 < 6 / 32  # five of five, and four or more of five
        found = proportion_test_power(
            n=5, proportion=0.9, reference_proportion=0.5, samples="one", alternative="greater"
        )
        assert (found["reject_at_least"], found["reject_at_most"]) == (5, None)
        assert found["power"] == pytest.approx(0.9**5, abs=1e-14)
        assert found["alpha_reached"] == pytest.approx(1 / 32, abs=1e-14)
        assert (found["solved_for"], found["n"], found["n_total"]) == ("power", 5, 5)

    @pytest.mark.parametrize(("n", "reference", "proportion", "alpha"), ONE_SAMPLE)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_the_power_is_the_probability_of_the_significant_counts(
        self, n: int, reference: float, proportion: float, alpha: float, alternative: str
    ) -> None:
        """The power, and the level reached, are sums over the counts whose p-value is ``alpha`` at most."""
        found = proportion_test_power(
            n=n,
            proportion=proportion,
            reference_proportion=reference,
            samples="one",
            alternative=alternative,
            alpha=alpha,
        )
        assert found["power"] == pytest.approx(_one_sample(n, reference, proportion, alternative, alpha), abs=AGREE)
        reached = _one_sample(n, reference, reference, alternative, alpha)
        assert found["alpha_reached"] == pytest.approx(reached, abs=AGREE)
        assert found["alpha_reached"] <= alpha

    @pytest.mark.parametrize(("n", "reference", "proportion", "alpha"), ONE_SAMPLE)
    def test_a_two_sided_test_rejects_when_the_exact_interval_leaves_the_stated_proportion_out(
        self, n: int, reference: float, proportion: float, alpha: float
    ) -> None:
        """The exact limits of a proportion are beta quantiles; the test is that interval, turned around."""
        counts = np.arange(n + 1)
        lower = np.where(counts > 0, stats.beta.ppf(alpha / 2, np.maximum(counts, 1), n - counts + 1), 0.0)
        upper = np.where(counts < n, stats.beta.isf(alpha / 2, counts + 1, np.maximum(n - counts, 1)), 1.0)
        outside = (reference < lower) | (reference > upper)
        by_interval = float(stats.binom.pmf(counts, n, proportion)[outside].sum())
        found = proportion_test_power(
            n=n, proportion=proportion, reference_proportion=reference, samples="one", alpha=alpha
        )
        assert found["power"] == pytest.approx(by_interval, abs=AGREE)

    @pytest.mark.parametrize(("n", "reference", "proportion", "alpha"), ONE_SAMPLE)
    def test_the_counts_that_reject_are_the_first_with_a_small_enough_tail(
        self, n: int, reference: float, proportion: float, alpha: float
    ) -> None:
        """One unit nearer to the mean, and the tail is above its half of ``alpha``."""
        found = proportion_test_power(
            n=n, proportion=proportion, reference_proportion=reference, samples="one", alpha=alpha
        )
        null, most, least = stats.binom(n, reference), found["reject_at_least"], found["reject_at_most"]
        if most is None:
            assert null.sf(n - 1) > alpha / 2  # every unit counting is not significant
        else:
            assert null.sf(most - 1) <= alpha / 2 < null.sf(most - 2)
        if least is None:
            assert null.cdf(0) > alpha / 2
        else:
            assert null.cdf(least) <= alpha / 2 < null.cdf(least + 1)

    def test_a_side_that_is_not_looked_at_has_no_count(self) -> None:
        """A one-sided test rejects on its own side only."""
        kwargs = {"n": 80, "proportion": 0.5, "reference_proportion": 0.4, "samples": "one"}
        above = proportion_test_power(**kwargs, alternative="greater")
        below = proportion_test_power(**kwargs, alternative="less")
        assert (above["reject_at_most"], below["reject_at_least"]) == (None, None)
        assert above["reject_at_least"] > 32 > below["reject_at_most"]

    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_a_sample_too_small_for_any_count_to_be_significant(self, alternative: str) -> None:
        """Three of three have a probability of one in eight at one half: the test never rejects."""
        found = proportion_test_power(
            n=3, proportion=0.99, reference_proportion=0.5, samples="one", alternative=alternative
        )
        assert (found["reject_at_least"], found["reject_at_most"]) == (None, None)
        assert (found["power"], found["alpha_reached"]) == (0.0, 0.0)

    @pytest.mark.parametrize(("reference", "alternative", "rejects"), [(0.1, "greater", 2), (0.9, "less", 0)])
    def test_a_tail_that_is_the_level_is_significant(self, reference: float, alternative: str, rejects: int) -> None:
        """Two of two at one in ten have a probability of 0.01, which rounding puts a hair to either side."""
        found = proportion_test_power(
            n=2, proportion=0.5, reference_proportion=reference, samples="one", alternative=alternative, alpha=0.01
        )
        key = "reject_at_least" if alternative == "greater" else "reject_at_most"
        assert found[key] == rejects
        assert found["power"] == pytest.approx(0.25, abs=1e-15)
        assert found["alpha_reached"] == pytest.approx(0.01, rel=1e-12)

    @pytest.mark.parametrize(
        ("reference", "proportion", "alternative", "alpha", "power"),
        [
            (0.10, 0.20, "greater", 0.05, 0.90),
            (0.10, 0.20, "two-sided", 0.05, 0.90),
            (0.50, 0.35, "less", 0.05, 0.80),
            (0.02, 0.08, "greater", 0.05, 0.90),
            (0.30, 0.45, "two-sided", 0.01, 0.95),
            (0.90, 0.60, "two-sided", 0.10, 0.60),
            (0.50, 0.75, "two-sided", 0.05, 0.99),
        ],
    )
    def test_the_sample_size_is_the_first_from_which_every_one_has_the_power(
        self, reference: float, proportion: float, alternative: str, alpha: float, power: float
    ) -> None:
        """One unit fewer lacks the power; every number from the one found to three times it has it."""
        found = proportion_test_power(
            power=power,
            proportion=proportion,
            reference_proportion=reference,
            samples="one",
            alternative=alternative,
            alpha=alpha,
        )
        n = found["n"]
        assert found["solved_for"] == "n"
        assert found["power"] >= power
        sizes = range(1, 3 * n + 50)
        reached = np.array([_one_sample(size, reference, proportion, alternative, alpha) for size in sizes])
        assert np.all(reached[n - 1 :] >= power)
        assert n == 1 or reached[n - 2] < power
        assert found["power"] == pytest.approx(reached[n - 1], abs=AGREE)

    def test_a_smaller_sample_can_have_the_power_and_a_larger_one_lose_it(self) -> None:
        """Which is why the sample size found is not the first that reaches the power."""
        kwargs = {"proportion": 0.20, "reference_proportion": 0.10, "samples": "one", "alternative": "greater"}
        found = proportion_test_power(power=0.90, **kwargs)
        reached = {size: proportion_test_power(n=size, **kwargs)["power"] for size in range(100, 122)}
        assert min(size for size, power in reached.items() if power >= 0.90) == 109
        assert reached[109] == pytest.approx(0.9009, abs=5e-5)
        assert reached[111] == pytest.approx(0.8692, abs=5e-5)
        assert reached[120] == pytest.approx(0.8981, abs=5e-5)
        assert (found["n"], found["reject_at_least"]) == (121, 19)
        assert found["power"] == pytest.approx(0.9056, abs=5e-5)
        assert found["alpha_reached"] == pytest.approx(0.0321, abs=5e-5)
        # The sample size of the normal approximation falls short.
        z_alpha, z_power = stats.norm.isf(0.05), stats.norm.isf(0.10)
        by_formula = math.ceil(((z_alpha * math.sqrt(0.1 * 0.9) + z_power * math.sqrt(0.2 * 0.8)) / 0.1) ** 2)
        assert by_formula == 102
        assert reached[102] == pytest.approx(0.8901, abs=5e-5)

    @pytest.mark.parametrize("alpha", [0.5, 0.8, 0.95])
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_a_level_so_high_that_counts_short_of_the_mean_reject(self, alpha: float, alternative: str) -> None:
        """The search for the first significant count then starts past it, and comes back."""
        for n in (1, 6, 40):
            found = proportion_test_power(
                n=n, proportion=0.4, reference_proportion=0.3, samples="one", alternative=alternative, alpha=alpha
            )
            assert found["power"] == pytest.approx(_one_sample(n, 0.3, 0.4, alternative, alpha), abs=AGREE)
            assert found["alpha_reached"] <= alpha

    def test_one_unit_is_enough_for_a_large_rise(self) -> None:
        """Every sample size has the power, so the search runs down to the least there is."""
        found = proportion_test_power(
            power=0.9, proportion=0.99, reference_proportion=0.01, samples="one", alternative="greater"
        )
        assert (found["n"], found["solved_for"], found["reject_at_least"]) == (1, "n", 1)
        assert found["power"] == pytest.approx(0.99, abs=1e-15)

    def test_a_very_small_level_is_worked_from_the_tail_itself(self) -> None:
        """A quantile from one less the tail would have lost a tail of 1e-18."""
        found = proportion_test_power(power=0.9, proportion=0.5, reference_proportion=0.2, samples="one", alpha=1e-18)
        null, most = stats.binom(found["n"], 0.2), found["reject_at_least"]
        assert null.sf(most - 1) <= 5e-19 < null.sf(most - 2)
        assert 0.9 <= found["power"] < 0.92
        assert 0 < found["alpha_reached"] <= 1e-18


class TestTwoSamples:
    """Two samples, compared by Fisher's exact test: the count of the second, given the total of both."""

    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_the_hypergeometric_tails_are_the_p_values_of_scipys_exact_test(self, alternative: str) -> None:
        """A two-sided p-value of scipy's test is twice the smaller tail, as the null distribution is symmetric."""
        for n in (1, 2, 3, 5, 8, 13):
            first, second = _pairs(n)
            upper_p, lower_p = _fisher_tails(first, second, n)
            ours = {"greater": upper_p, "less": lower_p, "two-sided": np.minimum(1.0, 2 * np.minimum(upper_p, lower_p))}
            for a, b in zip(first.ravel(), second.ravel(), strict=True):
                theirs = stats.fisher_exact([[b, n - b], [a, n - a]], alternative=alternative).pvalue
                assert ours[alternative][a, b] == pytest.approx(theirs, rel=1e-9)

    @pytest.mark.parametrize(("n", "reference", "proportion", "alpha"), TWO_SAMPLES)
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_the_power_is_the_probability_of_the_significant_pairs_of_counts(
        self, n: int, reference: float, proportion: float, alpha: float, alternative: str
    ) -> None:
        """The power, and the level reached, are sums over the pairs whose p-value is ``alpha`` at most."""
        found = proportion_test_power(
            n=n, proportion=proportion, reference_proportion=reference, alternative=alternative, alpha=alpha
        )
        assert found["power"] == pytest.approx(_two_samples(n, reference, proportion, alternative, alpha), abs=AGREE)
        reached = _two_samples(n, reference, reference, alternative, alpha)
        assert found["alpha_reached"] == pytest.approx(reached, abs=AGREE)
        assert found["alpha_reached"] <= alpha
        assert (found["n_total"], found["reject_at_least"], found["reject_at_most"]) == (2 * n, None, None)

    def test_a_tail_that_is_the_level_is_significant(self) -> None:
        """None of three against three of three is one table of twenty: a p-value of 0.05, and no more."""
        found = proportion_test_power(n=3, proportion=0.9, reference_proportion=0.1, alternative="greater")
        assert found["power"] == pytest.approx(0.9**6, abs=1e-14)  # no other pair of counts is significant
        assert found["alpha_reached"] == pytest.approx(0.1**3 * 0.9**3, abs=1e-16)

    @pytest.mark.parametrize("common", [0.01, 0.2, 0.5, 0.85])
    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.20])
    def test_the_level_holds_whatever_the_common_proportion(self, common: float, alpha: float) -> None:
        """The test conditions on the total, so no common proportion makes it reject more often than ``alpha``."""
        for n in (2, 5, 12, 40, 150):
            found = proportion_test_power(n=n, proportion=common, reference_proportion=common, alpha=alpha)
            assert found["alpha_reached"] <= alpha * (1 + TIE)
            one_sided = proportion_test_power(
                n=n, proportion=common, reference_proportion=common, alpha=alpha, alternative="less"
            )
            assert one_sided["alpha_reached"] <= alpha * (1 + TIE)

    def test_which_sample_is_which_and_what_is_counted_do_not_matter(self) -> None:
        """A rise in the second is a fall in the first; a rise in what counts is a fall in what does not."""
        rise = proportion_test_power(n=40, proportion=0.4, reference_proportion=0.2, alternative="greater")["power"]
        fall = proportion_test_power(n=40, proportion=0.2, reference_proportion=0.4, alternative="less")["power"]
        other = proportion_test_power(n=40, proportion=0.6, reference_proportion=0.8, alternative="less")["power"]
        assert rise == pytest.approx(fall, abs=1e-13)
        assert rise == pytest.approx(other, abs=1e-13)
        both = proportion_test_power(n=40, proportion=0.4, reference_proportion=0.2)["power"]
        assert both == pytest.approx(proportion_test_power(n=40, proportion=0.2, reference_proportion=0.4)["power"])
        assert both == pytest.approx(proportion_test_power(n=40, proportion=0.6, reference_proportion=0.8)["power"])

    @pytest.mark.parametrize(
        ("reference", "proportion", "alternative", "alpha", "power"),
        [
            (0.20, 0.90, "two-sided", 0.05, 0.90),
            (0.50, 0.70, "two-sided", 0.05, 0.90),
            (0.05, 0.20, "two-sided", 0.01, 0.80),
            (0.30, 0.10, "less", 0.05, 0.80),
            (0.10, 0.40, "greater", 0.10, 0.95),
            (0.60, 0.20, "two-sided", 0.05, 0.60),
            (0.97, 0.80, "two-sided", 0.05, 0.85),
        ],
    )
    def test_the_sample_size_is_the_first_from_which_every_one_has_the_power(
        self, reference: float, proportion: float, alternative: str, alpha: float, power: float
    ) -> None:
        """One unit fewer in each lacks the power; every size from the one found to three times it has it.

        The pairs of counts are summed, with scipy's tails, at the size found, one fewer and a
        few larger ones. The rest are worked by the function's own sum, which another test
        checks against the pairs.
        """
        found = proportion_test_power(
            power=power, proportion=proportion, reference_proportion=reference, alternative=alternative, alpha=alpha
        )
        n = found["n"]
        assert found["solved_for"] == "n"
        sizes = range(max(1, n - 1), n + 6)
        by_pairs = {size: _two_samples(size, reference, proportion, alternative, alpha) for size in sizes}
        assert by_pairs[n - 1] < power <= min(by_pairs[size] for size in range(n, n + 6))
        assert found["power"] == pytest.approx(by_pairs[n], abs=AGREE)
        test = _ProportionTest(alternative, alpha, 2, reference)
        reached = np.array([test.power(size, proportion) for size in range(n, 3 * n + 50)])
        assert np.all(reached >= power)

    def test_a_smaller_size_can_have_the_power_and_a_larger_one_lose_it(self) -> None:
        """Proportions of 0.45 and 0.55: samples of 404 have a power of 0.80, and samples of 415 do not."""
        kwargs = {"proportion": 0.55, "reference_proportion": 0.45}
        test = _ProportionTest("two-sided", 0.05, 2, 0.45)
        reached = {size: test.power(size, 0.55) for size in range(380, 440)}
        assert min(size for size, power in reached.items() if power >= 0.80) == 404
        assert reached[415] < 0.80
        assert all(power >= 0.80 for size, power in reached.items() if size >= 416)
        assert proportion_test_power(power=0.80, **kwargs)["n"] == 416
        for size in (415, 416):
            assert reached[size] == pytest.approx(_two_samples(size, 0.45, 0.55, "two-sided", 0.05), abs=AGREE)

    def test_neither_normal_formula_gives_the_sample_size_of_the_exact_test(self) -> None:
        """Proportions of 0.10 and 0.20: 266 by the formula and 286 with its correction; the exact test needs 281."""
        low, high, z_alpha, z_power = 0.10, 0.20, stats.norm.isf(0.025), stats.norm.isf(0.10)
        mean = (low + high) / 2
        spread = z_alpha * math.sqrt(2 * mean * (1 - mean)) + z_power * math.sqrt(low * (1 - low) + high * (1 - high))
        plain = (spread / (high - low)) ** 2
        corrected = plain / 4 * (1 + math.sqrt(1 + 4 / (plain * (high - low)))) ** 2
        assert (math.ceil(plain), math.ceil(corrected)) == (266, 286)
        found = proportion_test_power(power=0.90, proportion=high, reference_proportion=low)
        assert found["n"] == 281
        assert found["power"] == pytest.approx(0.9005, abs=5e-5)
        kwargs = {"proportion": high, "reference_proportion": low}
        assert proportion_test_power(n=266, **kwargs)["power"] == pytest.approx(0.8824, abs=5e-5)
        assert proportion_test_power(n=280, **kwargs)["power"] == pytest.approx(0.8994, abs=5e-5)
        assert proportion_test_power(n=286, **kwargs)["power"] == pytest.approx(0.9062, abs=5e-5)

    @pytest.mark.parametrize(
        ("reference", "proportion", "alpha", "power", "n"),
        [
            (0.02, 0.04, 0.01, 0.9, 2212),
            (0.45, 0.55, 0.01, 0.9, 765),
            (0.001, 0.01, 0.05, 0.9, 1362),
            (0.01, 0.99, 0.05, 0.9, 4),
            (0.02, 0.025, 0.05, 0.8, 14173),
        ],
    )
    def test_sample_sizes_worked_before(
        self, reference: float, proportion: float, alpha: float, power: float, n: int
    ) -> None:
        """Each was found by working the power of every size in turn, with one table of probabilities for each."""
        test = _ProportionTest("two-sided", alpha, 2, reference)
        assert test.smallest_n(proportion, power) == n
        assert test.power(n - 1, proportion) < power <= test.power(n, proportion)

    def test_a_sample_of_one_unit_is_never_significant(self) -> None:
        """One unit that counts, of two: it is as likely to be in either sample."""
        for alternative in ALTERNATIVES:
            found = proportion_test_power(n=1, proportion=0.99, reference_proportion=0.01, alternative=alternative)
            assert (found["power"], found["alpha_reached"]) == (0.0, 0.0)
        # Two of two against none of two is one table of six, which a one-sided level of 0.4 takes.
        found = proportion_test_power(
            power=0.5, proportion=0.99, reference_proportion=0.01, alternative="greater", alpha=0.4
        )
        assert found["n"] == 2
        assert found["power"] == pytest.approx(0.99**4, abs=1e-14)


@pytest.mark.parametrize("total", [1, 2, 5, 12, 23, 40])
def test_larger_samples_put_more_in_the_tail_of_a_total(total: int) -> None:
    """Given the total, a count above half of it in the second sample is the likelier, the larger the samples.

    So a pair of counts that is significant in two samples of one size is significant in smaller
    samples. The limit is the tail of a binomial count with a proportion of one half.
    """
    sizes = np.arange(total, 400)
    for second in range(total // 2 + 1, total + 1):
        tails = stats.hypergeom.sf(second - 1, 2 * sizes, total, sizes)
        assert np.all(np.diff(tails) >= -1e-13 * tails[1:])
        assert tails[-1] <= stats.binom.sf(second - 1, total, 0.5) * (1 + 1e-12)
    # Smaller samples than the total: a count the second sample cannot hold has no probability.
    for size in range(math.ceil(total / 2), total):
        seconds = np.arange(total // 2 + 1, total + 1)
        small = stats.hypergeom.sf(seconds - 1, 2 * size, total, size)
        assert np.all(small <= stats.hypergeom.sf(seconds - 1, 2 * (size + 1), total, size + 1) * (1 + 1e-12) + 1e-300)


@pytest.mark.parametrize("n", [6, 15, 40])
@pytest.mark.parametrize("tail", [0.2, 0.05, 0.025, 0.001])
def test_a_pair_stays_significant_with_more_in_the_second_or_fewer_in_the_first(n: int, tail: float) -> None:
    """One more unit in the total adds one to the second count or nothing, so its tail cannot grow."""
    first, second = _pairs(n)
    significant = _fisher_tails(first, second, n)[0] <= tail * (1 + TIE)
    assert significant.any() == (1 / math.comb(2 * n, n) <= tail)  # none of the first, all of the second
    assert np.all(significant[:, :-1] <= significant[:, 1:])  # one more in the second
    assert np.all(significant[1:, :] <= significant[:-1, :])  # one fewer in the first


@pytest.mark.parametrize(("n", "low", "high"), [(4, 0, 8), (9, 0, 18), (30, 0, 60), (30, 17, 41), (200, 150, 260)])
@pytest.mark.parametrize("tail", [0.2, 0.05, 0.025, 0.001])
def test_the_counts_that_are_significant_for_each_total(n: int, low: int, high: int, tail: float) -> None:
    """The table that the power is summed with, against scipy's tail of each pair of counts."""
    totals = np.arange(low, high + 1)
    by_scipy = _most_first(lambda second, total: stats.hypergeom.sf(second - 1, 2 * n, total, n), totals, tail)
    np.testing.assert_array_equal(_fisher_most_first(n, tail, low, high), by_scipy)
    assert np.all(np.diff(by_scipy) >= 0)  # it does not fall as the total grows
    # In samples of any size: the binomial tail at one half, which no pair of counts that passes it exceeds.
    of_any = _fisher_most_first(math.inf, tail, low, high)
    np.testing.assert_array_equal(
        of_any, _most_first(lambda second, total: stats.binom.sf(second - 1, total, 0.5), totals, tail)
    )
    assert np.all(of_any <= by_scipy)


def test_a_table_worked_in_parts_is_the_same_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """A long table is cut into parts that fit in memory."""
    whole = _fisher_most_first(300, 0.025, 20, 400)
    kwargs = {"power": 0.9, "proportion": 0.2, "reference_proportion": 0.1}
    n = proportion_test_power(**kwargs)["n"]
    monkeypatch.setattr(sample_size, "_MOST_CELLS", 500)
    np.testing.assert_array_equal(_fisher_most_first(300, 0.025, 20, 400), whole)
    assert proportion_test_power(**kwargs)["n"] == n == 281


@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_the_counts_of_one_size_give_a_floor_under_the_power_of_smaller_sizes(alternative: str) -> None:
    """Each floor holds for every size up to the next one worked, and the last is the power itself."""
    reference, proportion = (0.3, 0.1) if alternative == "less" else (0.1, 0.3)
    test = _ProportionTest(alternative, 0.05, 2, reference)
    sizes = np.array([20, 31, 40, 52, 58, 60])
    floors = test.of_two(sizes, proportion)
    assert floors[-1] == pytest.approx(_two_samples(60, reference, proportion, alternative, 0.05), abs=AGREE)
    for floor, start, stop in zip(floors, sizes, np.append(sizes[1:], sizes[-1] + 1), strict=True):
        exact = [_two_samples(size, reference, proportion, alternative, 0.05) for size in range(start, stop)]
        assert floor <= min(exact) + 1e-13
    assert floors[-2] > 0.9 * floors[-1]  # and a floor near the size worked is near its power
    # With the counts that are significant in samples of any size, the floors are lower still.
    of_any = test.of_two(sizes, proportion, test.significant(sizes, proportion, math.inf))
    assert np.all(of_any <= floors + 1e-13)
    assert of_any[-1] > 0.5 * floors[-1]


@pytest.mark.parametrize(
    ("low", "high", "tail", "power"),
    [(0.1, 0.2, 0.025, 0.9), (0.45, 0.55, 0.05, 0.8), (0.02, 0.3, 0.005, 0.99), (0.7, 0.95, 0.025, 0.5)],
)
def test_past_the_bound_every_size_of_two_samples_has_the_power(
    low: float, high: float, tail: float, power: float
) -> None:
    """The bound on the two error rates is on the safe side, with the units that count or with those that do not."""
    test = _ProportionTest("greater", tail, 2, low)
    for bound in (_fisher_kept_by(low, high, tail, power), _fisher_kept_by(1 - high, 1 - low, tail, power)):
        for size in [*range(bound, bound + 12), 2 * bound, 5 * bound]:
            assert test.power(size, high) >= power
    assert test.smallest_n(high, power) <= min(
        _fisher_kept_by(low, high, tail, power), _fisher_kept_by(1 - high, 1 - low, tail, power)
    )


@pytest.mark.parametrize(("first_cut", "second_cut"), [(0.1, 0.2), (0.15, 0.17), (0.3, 0.9), (0.02, 0.05), (0.5, 0.6)])
@pytest.mark.parametrize("tail", [0.05, 0.025, 1e-4])
def test_counts_beyond_two_cuts_are_significant_from_the_size_the_bound_takes(
    first_cut: float, second_cut: float, tail: float
) -> None:
    """Hoeffding's bound, for a sample drawn without replacement: the step of the bound that is about the test."""
    fraction = second_cut / (first_cut + second_cut)
    from_size = math.ceil(-math.log(tail) / (second_cut * float(_binomial_divergence(fraction, 0.5))))
    sizes = np.arange(from_size, from_size + 300)
    first, second = np.floor(sizes * first_cut), np.ceil(sizes * second_cut)
    assert np.all(stats.hypergeom.sf(second - 1, 2 * sizes, first + second, sizes) <= tail)


@pytest.mark.parametrize("samples", ["one", "two"])
@pytest.mark.parametrize("alternative", ALTERNATIVES)
def test_the_fraction_of_studies_that_reject_is_the_power_and_the_level(samples: str, alternative: str) -> None:
    """Counts are drawn, each study is tested by its p-value, and the rejections are counted."""
    n, reference, alpha, n_studies = 30, 0.3, 0.05, 200_000
    proportion = 0.1 if alternative == "less" else 0.6
    rng = np.random.default_rng([15589, ["one", "two"].index(samples), ALTERNATIVES.index(alternative)])
    counts = np.arange(n + 1)
    for true, key in ((proportion, "power"), (reference, "alpha_reached")):
        second = rng.binomial(n, true, n_studies)
        if samples == "one":
            upper_p = stats.binom.sf(counts - 1, n, reference)[second]
            lower_p = stats.binom.cdf(counts, n, reference)[second]
        else:
            first = rng.binomial(n, reference, n_studies)
            upper_p, lower_p = (tails[first, second] for tails in _fisher_tails(*_pairs(n), n))
        fraction = float(np.mean(_significant(upper_p, lower_p, alternative, alpha)))
        found = proportion_test_power(
            n=n, proportion=true, reference_proportion=reference, samples=samples, alternative=alternative, alpha=alpha
        )
        assert _within(fraction, found[key], n_studies)
        assert key == "power" or fraction <= alpha


class TestSolving:
    """The three ways to solve, and what a solved proportion is."""

    @pytest.mark.parametrize("samples", ["one", "two"])
    @pytest.mark.parametrize("alternative", ALTERNATIVES)
    def test_a_solved_proportion_is_the_nearest_with_the_power(self, samples: str, alternative: str) -> None:
        """At the proportion found the power is the one asked for; a little nearer to the reference, it is less."""
        kwargs = {"n": 50, "reference_proportion": 0.4, "samples": samples, "alternative": alternative}
        found = proportion_test_power(power=0.9, **kwargs)
        assert found["solved_for"] == "proportion"
        assert found["power"] == pytest.approx(0.9, abs=1e-9)
        assert (found["proportion"] < 0.4) == (alternative == "less")
        nearer = found["proportion"] + (0.4 - found["proportion"]) * 1e-4
        assert proportion_test_power(proportion=nearer, **kwargs)["power"] < 0.9

    @pytest.mark.parametrize("samples", ["one", "two"])
    def test_between_the_reference_and_the_proportion_found_the_power_is_lower(self, samples: str) -> None:
        """A two-sided test: no proportion nearer to the reference, above it, has the power."""
        kwargs = {"n": 25, "reference_proportion": 0.3, "samples": samples}
        found = proportion_test_power(power=0.7, **kwargs)["proportion"]
        for nearer in np.linspace(0.3, found, 25)[1:-1]:
            assert proportion_test_power(proportion=float(nearer), **kwargs)["power"] < 0.7

    @pytest.mark.parametrize("samples", ["one", "two"])
    def test_the_three_solutions_agree(self, samples: str) -> None:
        """The sample size found, with the power it reaches, gives back the proportion."""
        kwargs = {"reference_proportion": 0.15, "samples": samples, "alternative": "greater", "alpha": 0.01}
        sized = proportion_test_power(power=0.85, proportion=0.4, **kwargs)
        again = proportion_test_power(n=sized["n"], power=sized["power"], **kwargs)
        assert again["proportion"] == pytest.approx(0.4, rel=1e-9)
        at_n = proportion_test_power(n=sized["n"], proportion=0.4, **kwargs)["power"]
        assert at_n == pytest.approx(sized["power"], abs=1e-14)

    @pytest.mark.parametrize(
        ("samples", "n", "alternative", "side"),
        [
            ("one", 3, "greater", "above"),
            ("one", 3, "less", "below"),
            ("two", 1, "two-sided", "above"),
            ("two", 2, "less", "below"),
        ],
    )
    def test_too_few_units_to_show_any_proportion(self, samples: str, n: int, alternative: str, side: str) -> None:
        """Even every unit counting, or none, is not significant often enough."""
        with pytest.raises(ValueError, match=rf"No proportion {side} reference_proportion=0\.5 is detected"):
            proportion_test_power(n=n, power=0.9, reference_proportion=0.5, samples=samples, alternative=alternative)

    def test_every_unit_counting_shows_a_higher_proportion(self) -> None:
        """Five of five are significant at one half, and come nine times in ten at a proportion of 0.979."""
        found = proportion_test_power(n=5, power=0.9, reference_proportion=0.5, samples="one", alternative="greater")
        assert found["reject_at_least"] == 5
        assert found["proportion"] == pytest.approx(0.9 ** (1 / 5), rel=1e-9)

    def test_the_result(self) -> None:
        """The keys, and a curve with the sample size on it."""
        found = proportion_test_power(power=0.8, proportion=np.float64(0.5), reference_proportion=np.float64(0.2))
        assert list(found) == [
            "n",
            "n_total",
            "power",
            "proportion",
            "solved_for",
            "alpha_reached",
            "reject_at_least",
            "reject_at_most",
            "reference_proportion",
            "samples",
            "alternative",
            "alpha",
            "curve",
        ]
        assert isinstance(found["n"], int)
        assert isinstance(found["proportion"], float)
        sizes = [point["n"] for point in found["curve"]]
        assert sizes == sorted(set(sizes))
        assert sizes[0] == 1
        assert found["n"] in sizes
        at_n = next(point["power"] for point in found["curve"] if point["n"] == found["n"])
        assert at_n == pytest.approx(found["power"], abs=1e-14)
        again = proportion_test_power(n=np.int64(found["n"]), proportion=0.5, reference_proportion=0.2)
        assert again["power"] == found["power"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 5, "power": 0.9, "proportion": 0.5}, "Leave exactly one of n, power and proportion as None"),
        ({"n": 5}, "Leave exactly one of n, power and proportion as None"),
        ({"n": 0, "proportion": 0.5}, "n must be a whole number of at least 1"),
        ({"n": 2.5, "proportion": 0.5}, "n must be a whole number of at least 1"),
        ({"n": 5, "power": 1.0}, "power"),
        ({"n": 5, "proportion": 0.0}, "proportion"),
        ({"n": 5, "proportion": 1.0}, "proportion"),
        ({"n": 5, "proportion": math.nan}, "proportion"),
        ({"n": 5, "proportion": 0.5, "reference_proportion": 1.5}, "reference_proportion"),
        ({"n": 5, "proportion": 0.5, "samples": "paired"}, "samples must be one of"),
        ({"n": 5, "proportion": 0.5, "alternative": "more"}, "alternative must be one of"),
        ({"n": 5, "proportion": 0.5, "alpha": 0.0}, "alpha"),
        ({"power": 0.9, "proportion": 0.3}, "No sample size detects proportion=0.3"),
        ({"power": 0.9, "proportion": 0.2, "alternative": "greater"}, "No sample size detects proportion=0.2"),
        ({"power": 0.9, "proportion": 0.5, "alternative": "less"}, "No sample size detects proportion=0.5"),
        ({"power": 0.05, "proportion": 0.5}, "power must be above alpha"),
        ({"n": 5, "power": 0.04}, "power must be above alpha"),
        (
            {"n": 5, "proportion": 0.5, "alternative": "greater", "alpha": 0.5},
            "alpha must be below 0.5 for a one-sided",
        ),
        ({"power": 0.9, "proportion": 0.3001, "samples": "one"}, "No sample size up to 10,000,000 was found to keep"),
        ({"power": 0.9, "proportion": 0.3003}, "the search works with a count of 2,000,000 at most"),
        ({"power": 0.9, "proportion": 3e-7, "reference_proportion": 1e-7}, "No sample size up to 10,000,000 was found"),
    ],
)
def test_refusals(kwargs: dict[str, object], message: str) -> None:
    """Arguments that are out of range, or that no sample size can meet, are refused with the reason."""
    with pytest.raises(ValueError, match=message):
        proportion_test_power(**{"reference_proportion": 0.3, **kwargs})


def test_a_one_sided_level_of_one_half_is_a_test_of_one_sample() -> None:
    """One sample has no symmetry to lean on, so any level under one is tested."""
    found = proportion_test_power(
        n=9, proportion=0.5, reference_proportion=0.3, samples="one", alternative="greater", alpha=0.5
    )
    assert found["power"] == pytest.approx(_one_sample(9, 0.3, 0.5, "greater", 0.5), abs=AGREE)
    assert proportion_test_power(n=9, proportion=0.5, reference_proportion=0.3, alpha=0.9)["alpha_reached"] <= 0.9


@pytest.mark.parametrize(("samples", "n"), [("one", 121), ("two", 133)])
def test_a_sample_size_past_the_most_that_is_searched_for(
    monkeypatch: pytest.MonkeyPatch, samples: str, n: int
) -> None:
    """The bound is near enough for the search to be made, and the search ends past the most."""
    kwargs = {"power": 0.9, "proportion": 0.2, "reference_proportion": 0.1, "samples": "one", "alternative": "greater"}
    if samples == "two":
        kwargs = {"power": 0.9, "proportion": 0.7, "reference_proportion": 0.5}
    assert proportion_test_power(**kwargs)["n"] == n
    monkeypatch.setattr(sample_size, "MOST_OBSERVATIONS", n - 1)
    with pytest.raises(ValueError, match=rf"No sample size up to {n - 1} was found to keep a power of 0\.9"):
        proportion_test_power(**kwargs)
    monkeypatch.setattr(sample_size, "MOST_OBSERVATIONS", n)
    assert proportion_test_power(**kwargs)["n"] == n


def test_the_reference_proportion_has_no_default() -> None:
    """A test of a proportion against nothing is no test."""
    with pytest.raises(TypeError, match="reference_proportion"):
        proportion_test_power(n=5, proportion=0.5)  # type: ignore[call-arg]
