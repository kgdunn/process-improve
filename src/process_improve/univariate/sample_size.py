# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Sample size and power: how many observations a test needs, worked before the data exist.

A function here describes one family of tests: :func:`mean_test_power` the t-tests of means,
:func:`variance_test_power` the chi-square and F tests of variances, and
:func:`equivalence_test_power` the two one-sided t-tests that show means to be equivalent. It takes
the sample size, the power and the size of the effect, and solves for the one left as ``None``. The power is that of the
test itself, from the distribution of its statistic when the effect is there, not from a normal
approximation, so it is the fraction of studies of that size in which the test will reject. Each
result carries the power against the sample size as well, for a plot.

Unless ``samples`` says otherwise, a function compares two samples of ``n`` observations each.

Two more plan a test that demonstrates a reliability, and solve in the same way:
:func:`reliability_demonstration` the number of units that must come through a test with few
failures or none, and :func:`mtbf_demonstration` the time on test for a mean time between failures.
Each carries the probability of passing against the true reliability.

Exact tests of counts are planned by :func:`rate_test_power`, for the rate of events, and by
:func:`proportion_test_power`, for the proportion of units that count: one sample against a stated
value, or two samples against each other. Their power does not rise steadily with the sample size,
so the sample size found is the one from which every larger one has the power.

Four plan a confidence interval instead of a test: :func:`mean_interval_precision` the sample size
at which the interval of a mean is as narrow as asked, with a stated probability;
:func:`variance_interval_precision` the sample size at which the limits of a variance are within a
stated ratio of each other; and :func:`proportion_interval_precision` and
:func:`rate_interval_precision` the sample size from which the exact interval of a proportion, or of
a rate, is as narrow as asked with a stated probability.

The power of the one-way analysis of variance is :func:`~process_improve.univariate.classical.one_way_power`.

Examples
--------
>>> from process_improve.univariate.sample_size import mean_test_power
>>> found = mean_test_power(power=0.95, difference=0.5, sigma=0.25)  # Montgomery, section 2.4.2
>>> found["n"], found["n_total"], round(found["power"], 6)
(8, 16, 0.960221)
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from scipy import integrate, optimize, special, stats

from process_improve.univariate.classical import ALTERNATIVES
from process_improve.univariate.metrics import _check_probability

#: What a test of variances compares: one sample with a stated value, or two independent samples.
VARIANCE_SAMPLES = ("one", "two")
#: What a test of means compares: those, or pairs.
SAMPLES = (*VARIANCE_SAMPLES, "paired")
#: The largest sample size the search for one tries.
MOST_OBSERVATIONS = 10_000_000
#: Sample sizes in the curve of power against sample size.
_CURVE_POINTS = 40
#: The standard errors beyond which a normal peak is left out of an integral: its density there is under 1e-22.
_FAR = 10.0
#: A probability too small to count: a chi-square variable is taken to lie between its two quantiles of it.
_NEGLIGIBLE = 1e-16
#: The least assurance a sample size is solved for: from it up, an interval's assurance rises with the sample size.
_LEAST_ASSURANCE = 0.5
#: The sample sizes whose power is worked at once, in the search for the last one that lacks it.
_AT_ONCE = 100_000
#: The products of a count's probability and a power that are held at once.
_MOST_CELLS = 2_000_000
#: The most events, in two samples of counts, that the search for a sample size works with.
_MOST_EVENTS = 2_000_000
#: A margin for rounding, on a bound that has to be on the safe side of a power.
_ROUNDING = 1e-12
#: A tail this near to the level, as a fraction of it, is at the level: a sum of a tail is good to about 1e-13.
_TIE = 1e-9
#: The sizes below a stop, in the search for a size of two samples of a proportion, whose power is bounded there.
_AT_A_STOP = 64
#: The curve of a demonstration test runs to the reliability at which the test is passed this often.
_NEARLY_ALWAYS = 0.99
_ROOT_2_PI = math.sqrt(2 * math.pi)


def _smallest_n(reaches: Callable[[int], bool], least: int, wanted: str) -> int:
    """Return the smallest sample size from ``least`` for which ``reaches`` holds; it holds from there on."""
    low = high = least
    while not reaches(high):
        if high >= MOST_OBSERVATIONS:
            raise ValueError(f"No sample size up to {MOST_OBSERVATIONS:,} reaches {wanted}.")
        low, high = high, min(2 * high, MOST_OBSERVATIONS)
    while high - low > 1:  # ``reaches`` fails at ``low`` and holds at ``high``
        middle = (low + high) // 2
        low, high = (low, middle) if reaches(middle) else (middle, high)
    return high


def _curve_sizes(n: int, least: int) -> np.ndarray:
    """Return the sample sizes of a curve: from the least a test can use to about twice ``n``, with ``n``."""
    spread = np.linspace(least, max(2 * n, n + 8), _CURVE_POINTS).round().astype(int)
    return np.unique(np.append(spread, n))


@dataclass(frozen=True)
class _Test:
    """What the tests here share: the three ways to solve one, the search for a sample size, and the curve.

    A test has an alternative, a level and one or two samples. A subclass names its effect, gives the
    power at a sample size and an effect, and finds the smallest effect that a sample size detects.
    """

    alternative: str
    alpha: float
    n_samples: int

    #: The name of the effect, in the arguments and in the result.
    effect: ClassVar[str]
    #: The fewest observations a sample can have.
    least_n: ClassVar[int] = 2
    #: Why nothing is solved for at a power of ``alpha`` or less.
    at_alpha: ClassVar[str] = "which the test reaches with no effect"

    @property
    def tail(self) -> float:
        """The probability beyond each critical value when there is no effect."""
        return self.alpha / 2 if self.alternative == "two-sided" else self.alpha

    @property
    def side(self) -> float:
        """Minus one for a test that looks below the null value, and one for the others."""
        return -1.0 if self.alternative == "less" else 1.0

    @property
    def no_effect(self) -> float:
        """The effect at which the null hypothesis holds."""
        raise NotImplementedError

    def power(self, n: Any, effect: float) -> Any:  # noqa: ANN401 - a size, or an array of them
        """Return the probability that the test rejects, with ``n`` observations in each sample."""
        raise NotImplementedError

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the effect, nearest to none, that ``n`` observations in each sample detect with ``power``."""
        raise NotImplementedError

    def smallest_n(self, effect: float, power: float) -> int:
        """Return the smallest sample size that has ``power``; every larger one has it too."""
        return _smallest_n(lambda size: bool(self.power(size, effect) >= power), self.least_n, f"a power of {power}")

    def check_reachable(self, effect: float) -> None:
        """Refuse an effect that no sample size detects: none at all, or one on the side the test does not look at."""
        beyond = (effect - self.no_effect) * self.side
        if beyond == 0 or (self.alternative != "two-sided" and beyond < 0):
            raise ValueError(
                f"No sample size detects {self.effect}={effect!r} with alternative={self.alternative!r}: "
                f"it must differ from {self.no_effect:g}, on the side the test looks at."
            )

    def solve(self, n: int | None, power: float | None, effect: float | None) -> tuple[int, float, str]:
        """Return the sample size and the effect, one of them found if it was ``None``, and what was solved for."""
        if n is not None and effect is not None and power is None:
            return n, effect, "power"
        if power is not None and not power > self.alpha and (n is None) != (effect is None):
            # Above ``alpha`` a sample that has the power keeps it as it grows; below, the power can fall.
            raise ValueError(f"power must be above alpha ({self.alpha}), {self.at_alpha}.")
        if n is not None and power is not None and effect is None:
            return n, self.smallest_effect(n, power), self.effect
        if power is not None and effect is not None and n is None:
            self.check_reachable(effect)
            return self.smallest_n(effect, power), effect, "n"
        raise ValueError(
            f"Leave exactly one of n, power and {self.effect} as None, to be solved for; "
            f"got n={n!r}, power={power!r}, {self.effect}={effect!r}."
        )

    def curve(self, n: int, effect: float) -> list[dict[str, float]]:
        """Return the power at a range of sample sizes, ``n`` among them."""
        sizes = _curve_sizes(n, self.least_n)
        return [{"n": int(size), "power": float(p)} for size, p in zip(sizes, self.power(sizes, effect), strict=True)]


@dataclass(frozen=True)
class _TTest(_Test):
    """A t-test of means, of observations with standard deviation ``sigma``; its effect is a difference."""

    sigma: float
    effect: ClassVar[str] = "difference"

    @property
    def no_effect(self) -> float:
        """No difference."""
        return 0.0

    def parts(self, n: Any, difference: float) -> tuple[Any, Any, Any]:  # noqa: ANN401 - a size, or an array of them
        """Return the degrees of freedom, the noncentrality and the critical value at ``n`` in each sample."""
        df = self.n_samples * (n - 1)
        return df, difference / self.sigma * np.sqrt(n / self.n_samples), stats.t.ppf(1 - self.tail, df)

    def power(self, n: Any, effect: float) -> Any:  # noqa: ANN401 - as ``parts``
        """Return the probability that the statistic falls beyond the critical value."""
        df, noncentrality, critical = self.parts(np.asarray(n, dtype=float), effect)
        upper = stats.nct.sf(critical, df, noncentrality)
        # The lower tail by symmetry: scipy's own is NaN far below the noncentrality.
        lower = stats.nct.sf(critical, df, -noncentrality)
        return {"two-sided": upper + lower, "greater": upper, "less": lower}[self.alternative]

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the difference, smallest in size, that ``n`` observations in each sample detect with ``power``."""
        high = self.sigma
        while self.power(n, self.side * high) < power:
            high *= 2
        size = optimize.brentq(lambda d: self.power(n, self.side * d) - power, 0.0, high, xtol=1e-13 * self.sigma)
        return self.side * float(size)


@dataclass(frozen=True)
class _VarianceTest(_Test):
    """A chi-square test of one variance, or an F-test of two; its effect is a ratio of variances."""

    effect: ClassVar[str] = "variance_ratio"

    @property
    def no_effect(self) -> float:
        """Equal variances."""
        return 1.0

    def power(self, n: Any, effect: float) -> Any:  # noqa: ANN401 - a size, or an array of them
        """Return the probability that the null distribution, times the ratio, is beyond a critical value."""
        df = np.asarray(n, dtype=float) - 1
        null = stats.chi2(df) if self.n_samples == 1 else stats.f(df, df)
        upper = null.sf(null.ppf(1 - self.tail) / effect)
        lower = null.cdf(null.ppf(self.tail) / effect)
        return {"two-sided": upper + lower, "greater": upper, "less": lower}[self.alternative]

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the ratio, nearest to one, that ``n`` observations in each sample detect with ``power``."""
        high = 1.0  # of the logarithm of the ratio, away from zero
        while self.power(n, math.exp(self.side * high)) < power:
            high *= 2
        log_ratio = optimize.brentq(lambda x: self.power(n, math.exp(self.side * x)) - power, 0.0, high, xtol=1e-13)
        return math.exp(self.side * float(log_ratio))


@dataclass(frozen=True)
class _Equivalence(_Test):
    """Two one-sided t-tests that a difference lies inside plus and minus a margin; its effect is the margin.

    Each test is one-sided at ``alpha``, so its ``alternative`` is ``"greater"``.
    """

    sigma: float
    difference: float
    effect: ClassVar[str] = "margin"
    at_alpha: ClassVar[str] = "the most the tests reach with the difference on a margin"

    def parts(self, n: float) -> tuple[float, float, float]:
        """Return the degrees of freedom, the standard error of the difference and the critical value."""
        df = self.n_samples * (n - 1)
        return df, self.sigma * math.sqrt(self.n_samples / n), float(stats.t.ppf(1 - self.tail, df))

    def power(self, n: Any, effect: float) -> Any:  # noqa: ANN401 - a size, or an array of them
        r"""Return the probability that both tests reject.

        They do when the estimate is further inside its nearer margin than the reach of a test:
        the critical value times the estimated standard error. In units of the true standard
        error, the room to the nearer margin has the density of two normal peaks, and the reach is
        below :math:`r` with the chi-square probability of :math:`\nu r^2 / t^2`; the power is the
        integral of their product over the reaches from 0 to the margin.

        That probability goes from 0 to 1 between two reaches, at times in a far smaller span than
        the margin. The integral is taken between them, where the integrand has no narrower
        feature than its own span; beyond the upper one the probability is 1, and what is left of
        a peak is a normal probability.
        """
        if np.ndim(n):
            return np.array([self.power(size, effect) for size in n])
        df, standard_error, critical = self.parts(float(n))
        margin, centre = effect / standard_error, self.difference / standard_error
        least, most = critical * np.sqrt(
            np.array([stats.chi2.ppf(_NEGLIGIBLE, df), stats.chi2.isf(_NEGLIGIBLE, df)]) / df
        )
        total = 0.0
        for peak in (margin - centre, margin + centre):
            low, high = max(least, peak - _FAR), min(most, margin, peak + _FAR)
            if low < high:
                total += integrate.quad(
                    lambda r, peak=peak: (
                        math.exp(-0.5 * (r - peak) ** 2) / _ROOT_2_PI * special.chdtr(df, df * (r / critical) ** 2)
                    ),
                    low,
                    high,
                    points=[point for point in (peak, critical) if low < point < high] or None,
                    limit=200,
                    epsabs=1e-14,
                    epsrel=1e-13,
                )[0]
            if most < margin:
                total += special.ndtr(margin - peak) - special.ndtr(most - peak)
        return float(min(total, 1.0))

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the narrowest margin inside which samples of ``n`` show equivalence with ``power``."""
        low = abs(self.difference)  # where the power is ``alpha`` at most
        high = low + self.sigma
        while self.power(n, high) < power:
            high = low + 2 * (high - low)
        return float(optimize.brentq(lambda margin: self.power(n, margin) - power, low, high, xtol=1e-13 * self.sigma))

    def check_reachable(self, effect: float) -> None:
        """Refuse a margin that the difference is not inside: no sample size then shows equivalence."""
        if not abs(self.difference) < effect:
            raise ValueError(
                f"No sample size shows equivalence within margin={effect!r} when difference={self.difference!r}: "
                "the difference must be inside the margins."
            )


def _reject_from(null: Any, tail: float) -> Any:  # noqa: ANN401 - a frozen distribution of counts, and counts
    """Return the smallest count that is significant in the upper tail: ``tail`` at most lies at it or above."""
    # From the normal quantile, a count or two away: scipy's own quantile is slower, and loses a very small tail.
    count = np.ceil(null.mean() + stats.norm.isf(tail) * null.std())
    while np.any(short := null.sf(count - 1) > tail):
        count = np.where(short, count + 1, count)
    while np.any(spare := null.sf(count - 2) <= tail):
        count = np.where(spare, count - 1, count)
    return count


def _reject_to(null: Any, tail: float) -> Any:  # noqa: ANN401 - as ``_reject_from``
    """Return the largest count that is significant in the lower tail, or -1: ``tail`` at most lies at it or below."""
    count = np.maximum(np.floor(null.mean() - stats.norm.isf(tail) * null.std()), -1)
    while np.any(over := null.cdf(count) > tail):
        count = np.where(over, count - 1, count)
    while np.any(spare := null.cdf(count + 1) <= tail):
        count = np.where(spare, count + 1, count)
    return count


def _poisson_divergence(cut: Any, rate: float) -> Any:  # noqa: ANN401 - cuts, and a divergence for each
    """Return the divergence of a Poisson count at the rate ``cut`` from one at ``rate``, for each unit."""
    excess = (cut - rate) / rate
    return rate * (special.xlog1py(1 + excess, excess) - excess)


def _binomial_divergence(cut: Any, proportion: float) -> Any:  # noqa: ANN401 - as ``_poisson_divergence``
    """Return the divergence of a trial at the proportion ``cut`` from one at ``proportion``."""
    excess = cut - proportion
    return special.xlog1py(cut, excess / proportion) + special.xlog1py(1 - cut, -excess / (1 - proportion))


def _kept_by(divergence: Callable[[Any, float], Any], null: float, true: float, tail: float, power: float) -> int:
    r"""Return a sample size from which every exact test of counts has ``power``.

    Take a cut :math:`a` between the null value and the true one. A count as far from the null
    value as :math:`a n` has a probability of :math:`e^{-n D(a, \text{null})}` at most (the
    Chernoff bound), so from :math:`n = \log(1 / \text{tail}) / D(a, \text{null})` the test rejects
    at it; and the count falls short of it with :math:`e^{-n D(a, \text{true})}` at most, which is
    :math:`1 - \text{power}` from :math:`n = \log(1 / (1 - \text{power})) / D(a, \text{true})`. Each
    divergence grows as the count moves away, so the rounding of :math:`a n` to a whole count is on
    the safe side. The larger of the two sample sizes serves, at the cut where it is smallest.
    """
    cuts = null + (true - null) * np.linspace(0, 1, 101)[1:-1]
    need = np.maximum(-math.log(tail) / divergence(cuts, null), -math.log1p(-power) / divergence(cuts, true))
    return math.ceil(float(need.min()))


def _kept_from(has_power: Callable[[np.ndarray], np.ndarray], top: int, least: int, at_once: int) -> int:
    """Return the smallest sample size from which every one up to ``top`` has the power; ``top`` has it."""
    while top > least:
        sizes = np.arange(max(least, top - at_once), top)
        short = np.flatnonzero(~has_power(sizes))
        if short.size:
            return int(sizes[short[-1]]) + 1
        top = int(sizes[0])
    return least


def _likely_counts(low: float, high: float) -> np.ndarray:
    """Return the counts a Poisson variable takes, with a mean from ``low`` to ``high``, but for 1e-17 of the time."""
    return np.arange(max(0, math.floor(low - 9 * math.sqrt(low) - 9)), math.ceil(high + 9 * math.sqrt(high) + 30) + 1.0)


@dataclass(frozen=True)
class _CountTest(_Test):
    """An exact test of a count; the null hypothesis puts its effect, a rate or a proportion, at ``reference``.

    The test of one sample, by its total, is here, with the two ways to a sample size. A subclass
    gives the distribution of that total, the divergence that bounds a sample size, and the test
    of two samples.
    """

    reference: float
    least_n: ClassVar[int] = 1

    @property
    def no_effect(self) -> float:
        """The value the null hypothesis gives the effect."""
        return self.reference

    def total(self, sizes: Any, value: float) -> Any:  # noqa: ANN401 - sizes, and a frozen distribution
        """Return the distribution of the total of one sample of each of ``sizes``, at ``value`` of the effect."""
        raise NotImplementedError

    def divergence(self, cut: Any, value: float) -> Any:  # noqa: ANN401 - cuts, and a divergence for each
        """Return the divergence of one unit at the value ``cut`` of the effect from one at ``value``."""
        raise NotImplementedError

    def of_two(self, sizes: np.ndarray, effect: float) -> np.ndarray:
        """Return the power with two samples of each of ``sizes``, which are near each other."""
        raise NotImplementedError

    def kept_two(self, effect: float, power: float) -> int:
        """Return the smallest size of two samples from which every larger one has ``power``."""
        raise NotImplementedError

    def critical(self, sizes: Any) -> tuple[Any, Any]:  # noqa: ANN401 - a size, or an array of them
        """Return the least total of one sample that is significant above, and the most that is below.

        Each is ``None`` on a side the test does not look at.
        """
        null, tail = self.total(sizes, self.reference), self.tail * (1 + _TIE)
        return (
            _reject_from(null, tail) if self.alternative != "less" else None,
            _reject_to(null, tail) if self.alternative != "greater" else None,
        )

    def rejected(self, true: Any, from_count: Any, to_count: Any) -> Any:  # noqa: ANN401 - a distribution, counts
        """Return the probability, under ``true``, of ``from_count`` or more, or of ``to_count`` or fewer."""
        above = true.sf(from_count - 1) if self.alternative != "less" else 0.0
        return above + (true.cdf(to_count) if self.alternative != "greater" else 0.0)

    def power(self, n: Any, effect: float) -> Any:  # noqa: ANN401 - a size, or an array of them
        """Return the probability that the count, or the pair of counts, is significant."""
        sizes = np.asarray(n, dtype=float)
        if self.n_samples == 1:
            return self.rejected(self.total(sizes, effect), *self.critical(sizes))
        if sizes.ndim:
            return np.array([self.power(size, effect) for size in sizes])
        return float(self.of_two(sizes.reshape(1), effect)[0])

    def smallest_n(self, effect: float, power: float) -> int:
        """Return the smallest sample size from which every larger one has ``power``.

        The power of a test of counts falls each time the count it takes to reject moves up by
        one, so a size that has the power can be followed by one that lacks it. A size from
        which all have it is found first, by a bound; the search then runs down from it to the
        last size that lacks the power.
        """
        if self.n_samples == 1:
            top = _kept_by(self.divergence, self.reference, effect, self.tail, power)
            if top > 3 * MOST_OBSERVATIONS:  # the search would be longer than it is worth
                raise ValueError(f"No sample size up to {MOST_OBSERVATIONS:,} was found to keep a power of {power}.")
            n = _kept_from(lambda sizes: self.power(sizes.astype(float), effect) >= power, top, 1, _AT_ONCE)
        else:
            n = self.kept_two(effect, power)
        if n > MOST_OBSERVATIONS:
            raise ValueError(f"No sample size up to {MOST_OBSERVATIONS:,} was found to keep a power of {power}.")
        return n


@dataclass(frozen=True)
class _RateTest(_CountTest):
    """An exact test of the rate of a Poisson count; its effect is the rate, which the null hypothesis puts at another.

    One sample is tested by its count, which is Poisson. Two are tested by the count of the second
    among the events of both, which is binomial with a proportion of one half when the rates are equal.
    """

    effect: ClassVar[str] = "rate"
    at_alpha: ClassVar[str] = "the most the test reaches when the rate is the reference rate"

    def total(self, sizes: Any, value: float) -> Any:  # noqa: ANN401 - sizes, and a frozen distribution
        """Return the Poisson distribution of the events in ``sizes`` units, at the rate ``value``."""
        return stats.poisson(sizes * value)

    def divergence(self, cut: Any, value: float) -> Any:  # noqa: ANN401 - cuts, and a divergence for each
        """Return the divergence of a unit at the rate ``cut`` from one at the rate ``value``."""
        return _poisson_divergence(cut, value)

    def at_events(self, events: Any, effect: float) -> Any:  # noqa: ANN401 - counts, and a power for each
        """Return the power of the test of two samples, given the number of events in both.

        The null distribution is symmetric, so the counts that are significant below mirror those above.
        """
        from_count = _reject_from(stats.binom(events, 0.5), self.tail)
        true = stats.binom(events, effect / (self.reference + effect))
        return self.rejected(true, from_count, events - from_count)

    def of_two(self, sizes: np.ndarray, effect: float) -> np.ndarray:
        """Return the power with two samples of each of ``sizes``, which are near each other.

        The events in both are Poisson, so the power is the mean of :meth:`at_events` over their number.
        """
        means = sizes * (self.reference + effect)
        events = _likely_counts(float(means.min()), float(means.max()))
        return stats.poisson.pmf(events, means[:, None]) @ self.at_events(events, effect)

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the rate, nearest to the reference rate, that ``n`` units in each sample detect with ``power``."""
        low, high = (0.0, self.reference) if self.side < 0 else (self.reference, 2 * self.reference)
        if self.side < 0 and self.power(n, 0.0) < power:
            raise ValueError(
                f"No rate below reference_rate={self.reference!r} is detected with a power of {power} "
                f"by n={n!r}: a count of zero is significant too seldom, or never."
            )
        while self.side > 0 and self.power(n, high) < power:
            high *= 2
        return float(optimize.brentq(lambda rate: self.power(n, rate) - power, low, high, xtol=1e-13 * self.reference))

    def kept_two(self, effect: float, power: float) -> int:
        """Return the smallest number of units in two samples from which every larger number has ``power``.

        Given the events in both samples the test is one of a binomial count, whatever the number
        of units. So a floor under the power that does not fall as the samples grow comes from the
        least power given that number of events or more.
        """
        wanted = f"a power of {power}"
        # A power above the one asked for, which the test has given any number of events from a bound on.
        surely = 1 - (1 - power) / 2
        proportion, both = effect / (self.reference + effect), self.reference + effect
        bound = _kept_by(_binomial_divergence, 0.5, proportion, self.tail, surely)
        if bound > _MOST_EVENTS:
            raise ValueError(
                f"No sample size was found to keep {wanted}: the search works with {_MOST_EVENTS:,} events "
                f"at most, and a bound on those needed is {bound:,}."
            )
        # The least power given that number of events or more: it does not fall as the events grow.
        least = np.minimum(np.minimum.accumulate(self.at_events(np.arange(bound), effect)[::-1])[::-1], surely)

        def at_least(size: int) -> float:
            """Return a lower bound of the power, which does not fall as the samples grow."""
            events = _likely_counts(size * both, size * both)
            events = events[events < bound].astype(int)
            seldom = stats.poisson.sf(bound - 1, size * both)
            return float(stats.poisson.pmf(events, size * both) @ least[events] + surely * seldom)

        top = _smallest_n(lambda size: at_least(size) >= power + _ROUNDING, 1, wanted)
        at_once = max(1, _MOST_CELLS // _likely_counts(top * both, top * both).size)
        return _kept_from(lambda sizes: self.of_two(sizes.astype(float), effect) >= power, top, 1, at_once)


def _binomial_counts(n: int, proportion: float) -> tuple[int, int]:
    """Return the least and the most that a binomial count of ``n`` takes, but for 1e-17 of the time."""
    reach = 9 * math.sqrt(n * proportion * (1 - proportion)) + 9
    return max(0, math.floor(n * proportion - reach)), min(n, math.ceil(n * proportion + reach))


def _fisher_most_first(n: float, tail: float, low: int, high: int) -> np.ndarray:
    r"""Return the most of the first of two samples of ``n`` that is significant, for each total of the two counts.

    The totals run from ``low`` to ``high``, and the test is Fisher's exact test of a second
    proportion above the first. Given the total :math:`t` of the two counts, the second is
    hypergeometric when the proportions are equal, and symmetric about :math:`t / 2`. A pair of
    counts is significant when ``tail`` at most, which is under one half, lies at its second count
    or above. So the pairs of a total that are significant are those with a first count up to the
    one returned, which is negative when none is.

    One more unit drawn into the total adds one to the second count or nothing. So a pair stays
    significant with one more in the second count, and with one fewer in the first; and what is
    returned does not fall as the total grows.

    ``n`` may be infinite: the second count is then binomial with a proportion of one half, which
    is what the hypergeometric distribution tends to as the samples grow.
    """
    totals = np.arange(low, high + 1)
    if math.isinf(n):
        return np.minimum.accumulate((totals - _reject_from(stats.binom(totals, 0.5), tail).astype(int))[::-1])[::-1]
    # A count this far above half of the total has a probability under 1e-22 of ``tail`` (Serfling's bound).
    widest = min(max(low, n), high)
    columns = math.ceil((stats.norm.isf(tail) + _FAR) * math.sqrt(widest / 4 * (1 - (widest - 1) / (2 * n))) + _FAR) + 1
    critical = []
    for part in np.array_split(totals, math.ceil(totals.size * columns / _MOST_CELLS)):
        total = part[:, None]
        second = (total + 1) // 2 + np.arange(columns)  # from half of the total, up
        # Each probability over the one before it, as the second count goes up by one and the first down by one.
        ratio = (total - second) / (n - total + second + 1.0) * (n - second) / (second + 1.0)
        terms = np.cumprod(np.column_stack([np.ones(part.size), np.clip(ratio[:, :-1], 0, None)]), axis=1)
        whole = 2 * terms.sum(axis=1) - (part % 2 == 0)  # by the symmetry; an even total has a middle count
        tails = np.cumsum(terms[:, ::-1], axis=1)[:, ::-1]
        critical.append((part + 1) // 2 + np.sum(tails > tail * (1 + _TIE) * whole[:, None], axis=1))
    return np.minimum.accumulate((totals - np.concatenate(critical))[::-1])[::-1]


def _fisher_kept_by(low: float, high: float, tail: float, power: float) -> int:
    r"""Return a size of two samples from which Fisher's exact test has ``power`` to tell ``low`` from ``high``.

    ``high`` is the proportion of the second sample, and the test looks for it above the first.

    Take cuts :math:`b_1 < b_2` between the proportions. With :math:`n b_1` at most in the first
    sample and :math:`n b_2` at least in the second, the second count is a fraction
    :math:`f = b_2 / (b_1 + b_2)` or more of a total :math:`t` of :math:`n b_2` or more. Given the
    total, a second count that large has a probability of :math:`e^{-t D(f, 1/2)}` at most
    (Hoeffding's bound, which holds for a sample drawn without replacement), so the pair is
    significant from :math:`n = \log(1 / \text{tail}) / (b_2 D(f, 1/2))`. And a sample misses its
    cut with :math:`e^{-n D(b, p)}` at most, so one of the two does with :math:`1 - \text{power}`
    at most from :math:`n = \log(2 / (1 - \text{power})) / \min(D(b_1, p_1), D(b_2, p_2))`. The
    larger of the two sample sizes serves, at the cuts where it is smallest.
    """
    cuts = low + (high - low) * np.linspace(0, 1, 42)[1:-1]
    first, second = cuts[:, None], cuts[None, :]
    apart = second > first
    fraction = np.where(apart, second / (first + second), 0.75)
    significant = -math.log(tail) / (second * _binomial_divergence(fraction, 0.5))
    seen = -math.log((1 - power) / 2) / np.minimum(_binomial_divergence(first, low), _binomial_divergence(second, high))
    return math.ceil(float(np.where(apart, np.maximum(significant, seen), np.inf).min()))


#: One side of a test of two proportions: the true proportions of the sample it looks for less in and of the other,
#: the likely counts of the first, the least count of the other that is significant with each, and the least and the
#: most of the other's likely counts.
_Side = tuple[float, float, np.ndarray, np.ndarray, tuple[int, int]]


@dataclass(frozen=True)
class _ProportionTest(_CountTest):
    """An exact test of a proportion; its effect is the proportion, which the null hypothesis puts at another.

    One sample is tested by its count, which is binomial. Two are tested by Fisher's exact test:
    by the count of the second given the total of both, which is hypergeometric when the
    proportions are equal.
    """

    effect: ClassVar[str] = "proportion"
    at_alpha: ClassVar[str] = "the most the test reaches when the proportion is the reference proportion"

    def total(self, sizes: Any, value: float) -> Any:  # noqa: ANN401 - sizes, and a frozen distribution
        """Return the binomial distribution of the count in a sample of ``sizes``, at the proportion ``value``."""
        return stats.binom(sizes, value)

    def divergence(self, cut: Any, value: float) -> Any:  # noqa: ANN401 - cuts, and a divergence for each
        """Return the divergence of a unit at the proportion ``cut`` from one at the proportion ``value``."""
        return _binomial_divergence(cut, value)

    def significant(self, sizes: np.ndarray, effect: float, of: float) -> list[_Side]:
        """Return the counts that are significant in two samples of ``of``, for each side the test looks at.

        ``of`` is the largest of ``sizes``, or infinite. The likely counts are those of all of
        ``sizes``, which rise to the largest.
        """
        top, true = int(sizes[-1]), (self.reference, effect)
        spans = [(_binomial_counts(int(sizes[0]), p)[0], _binomial_counts(top, p)[1]) for p in true]
        low = spans[0][0] + spans[1][0]
        most_first = _fisher_most_first(of, self.tail, low, spans[0][1] + spans[1][1])
        sides = []
        for less, more in {"greater": [(0, 1)], "less": [(1, 0)], "two-sided": [(0, 1), (1, 0)]}[self.alternative]:
            firsts = np.arange(spans[less][0], spans[less][1] + 1)
            # The first total from which every one is significant, as a count of the sample looked for more in.
            least = low + np.searchsorted(most_first, firsts) - firsts
            sides.append((true[less], true[more], firsts, least, spans[more]))
        return sides

    def of_two(self, sizes: np.ndarray, effect: float) -> np.ndarray:
        """Return the power of two samples of the largest of ``sizes``, and a floor under the power of smaller ones.

        The floors are those of the counts that are significant in the largest samples (:meth:`floors`).
        """
        sizes = sizes.astype(int)
        return self.floors(sizes, self.significant(sizes, effect, int(sizes[-1])))

    def floors(self, sizes: np.ndarray, sides: list[_Side]) -> np.ndarray:
        """Return a floor under the probability of the counts of ``sides``, in two samples of each of ``sizes``.

        The floor at one of ``sizes`` holds for every size from it up to the next of ``sizes``,
        and at the largest it is the probability itself. The counts are ones that are significant
        in the largest samples, and so in smaller ones too (:meth:`kept_two`). The first count is
        taken as in samples of the last of those sizes and the second as in samples of the first
        of them. A sample of a size between has no more in its first count, and no fewer in its
        second; and fewer in the first, or more in the second, keeps a pair of counts significant.
        """
        sizes = sizes.astype(int)
        last = np.append(sizes[1:] - 1, sizes[-1])  # the last size that each of ``sizes`` stands for
        reached = np.zeros(sizes.size)
        for p_less, p_more, firsts, least, (low, high) in sides:
            above = np.zeros((sizes.size, high - low + 2))  # the probability of a count or more: none past the last
            likely = stats.binom.pmf(np.arange(low, high + 1), sizes[:, None], p_more)
            above[:, :-1] = np.cumsum(likely[:, ::-1], axis=1)[:, ::-1]
            at = np.clip(least, low, high + 1) - low
            reached += np.sum(stats.binom.pmf(firsts, last[:, None], p_less) * above[:, at], axis=1)
        return reached

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the proportion, nearest to the reference, that ``n`` in each sample detect with ``power``."""
        low, high = (0.0, self.reference) if self.side < 0 else (self.reference, 1.0)
        end = low if self.side < 0 else high
        if self.power(n, end) < power:
            raise ValueError(
                f"No proportion {'below' if self.side < 0 else 'above'} reference_proportion={self.reference!r} is "
                f"detected with a power of {power} by n={n!r}: even a proportion of {end:g} is significant too seldom."
            )
        return float(optimize.brentq(lambda proportion: self.power(n, proportion) - power, low, high, xtol=1e-13))

    def kept_two(self, effect: float, power: float) -> int:
        r"""Return the smallest size of two samples from which every larger one has ``power``.

        A bound gives a size from which all have it (:func:`_fisher_kept_by`), and the search runs
        down from there in stops. What makes a stop cheap is that **a pair of counts that is
        significant in two samples of** :math:`n` **is significant in smaller samples too**. So
        the counts that are significant at a stop give a floor under the power of each smaller
        size, which is the power itself at the stop: where the floor has the power the size has
        it, and the highest size where it does not is the next stop. The search ends at a stop
        that lacks the power.

        Why the counts stay significant: given the total :math:`t`, the probability of a second
        count :math:`k` is :math:`h_n(k) = \binom{n}{k} \binom{n}{t - k} / \binom{2n}{t}`, and
        :math:`h_{n+1}(k) / h_n(k)` is a multiple of :math:`1 / ((n + 1 - k)(n + 1 - t + k))`,
        which is symmetric about :math:`t / 2` and grows away from it. Larger samples therefore
        move probability from the middle to both tails alike, and the tail at :math:`k > t / 2`
        or above does not shrink as :math:`n` grows. Its limit is the tail of a binomial count
        with a proportion of one half, so the counts that are significant by that are significant
        in samples of any size: they serve at the first stops, where they cost least.
        """
        low, high = sorted((self.reference, effect))
        top = min(_fisher_kept_by(low, high, self.tail, power), _fisher_kept_by(1 - high, 1 - low, self.tail, power))
        counted = math.ceil(top * min(low + high, 2 - low - high))  # or not counted, if those are fewer
        if counted > _MOST_EVENTS:
            raise ValueError(
                f"No sample size was found to keep a power of {power}: the search works with a count of "
                f"{_MOST_EVENTS:,} at most in the two samples, and a bound on the size needed expects {counted:,}."
            )
        step, of_any_size = 1, True
        while True:  # two samples of one unit are never significant, so a stop lacks the power in the end
            fewest, most = _binomial_counts(top, high)
            # Sizes no further apart than keeps the counts that are likely in any of them within double those in one.
            step = max(1, min(step, int((most - fewest + 1) / (high * _AT_A_STOP))))
            sizes = top - step * np.arange(_AT_A_STOP, -1, -1)
            sizes = sizes[sizes >= 1]
            sides = self.significant(sizes, effect, math.inf if of_any_size else top)
            # The floors are those of the side the proportion is on; the power at the stop is of every side.
            reached = self.floors(sizes, [max(sides, key=lambda side: side[1] - side[0])])
            if not of_any_size:
                reached[-1] = self.floors(sizes[-1:], sides)[0]
            short = np.flatnonzero(reached < power + _ROUNDING * (of_any_size | (sizes < top)))  # a floor has a margin
            if short.size == 0:  # every size from the lowest has the power: look further, in longer steps
                top, step = int(sizes[0]) - 1, 2 * step
            elif short[-1] < sizes.size - 1:  # sizes that may lack it: stop at the last of them, and look closely
                top, step = int(sizes[short[-1] + 1]) - 1, max(1, step // 4)
            elif of_any_size:  # the counts that are significant in samples of any size are spent
                of_any_size, step = False, 1
            else:
                return top + 1


@dataclass(frozen=True)
class _CountInterval:
    """The exact two-sided interval of a proportion, or of a rate, planned by its half-width.

    ``value`` is the proportion or the rate that the count is planned at, and the half-width is
    half of the distance between the two limits. A subclass gives the distribution of the count,
    the width of its interval, and the search for a sample size.
    """

    value: float
    conflevel: float

    @property
    def tail(self) -> float:
        """The probability that is left beyond each limit."""
        return (1 - self.conflevel) / 2

    def spread(self, value: float) -> float:
        """Return the largest variance that one unit has at a proportion, or a rate, up to ``value``."""
        raise NotImplementedError

    def total(self, sizes: Any) -> Any:  # noqa: ANN401 - sizes, and a frozen distribution
        """Return the distribution of the count of each of ``sizes``."""
        raise NotImplementedError

    def likely(self, n: int) -> np.ndarray:
        """Return the counts that ``n`` units give, but for 1e-17 of the time."""
        raise NotImplementedError

    def widths(self, counts: Any, sizes: Any) -> Any:  # noqa: ANN401 - counts and sizes, and a width for each
        """Return the distance between the two limits of the interval of ``counts`` in ``sizes`` units."""
        raise NotImplementedError

    def reached(self, sizes: np.ndarray, half_width: float) -> np.ndarray:
        """Return the probability, for each of ``sizes``, that the interval is within ``half_width``."""
        raise NotImplementedError

    def smallest_n(self, half_width: float, assurance: float) -> int:
        """Return the smallest sample size from which every larger one has ``assurance`` of ``half_width``."""
        raise NotImplementedError

    def kept_by(self, half_width: float, assurance: float) -> int:
        r"""Return a sample size from which every one has ``assurance`` that the interval is within ``half_width``.

        Write :math:`v(t)` for the largest variance of one unit at a value up to :math:`t`. A count
        at :math:`a n` lies as far as it does from a value :math:`b` with a probability of
        :math:`e^{-n (a - b)^2 / (2 v)}` at most, with :math:`v` at the larger of the two (the
        Chernoff bound, in Bernstein's form). So each limit of its interval is within :math:`h` of
        :math:`a` once :math:`n h^2 \ge 2 v(a + h) \log(1 / \text{tail})`. Take :math:`\tau` with
        :math:`v(\tau) = n h^2 / (2 \log(1 / \text{tail}))`: every count up to
        :math:`(\tau - h) n` has an interval within :math:`h` on each side, and the count is past
        that with a probability of :math:`e^{-n (\tau - h - \text{value})^2 / (2 v(\tau))}` at
        most. That is :math:`1 - \text{assurance}` at
        :math:`\tau = \text{value} + h (1 + \kappa)`, with
        :math:`\kappa^2 = \log(1 - \text{assurance}) / \log(\text{tail})`, and :math:`\tau` grows
        with :math:`n`. Where the variance has a largest value, every count is within from the
        :math:`n` of that value.
        """
        log_tail = -math.log(self.tail)
        reach = self.value + half_width * (1 + math.sqrt(-math.log1p(-assurance) / log_tail))
        return math.ceil(2 * log_tail * self.spread(reach) / half_width**2)

    def kept_within(self, n: int, assurance: float) -> float:
        """Return the half-width that the interval of ``n`` units stays within with probability ``assurance``."""
        counts = self.likely(n)
        widths = self.widths(counts, float(n))
        order = np.argsort(widths)
        reached = np.cumsum(self.total(float(n)).pmf(counts)[order])
        return float(widths[order][min(int(np.searchsorted(reached, assurance - _ROUNDING)), counts.size - 1)]) / 2


@dataclass(frozen=True)
class _ProportionInterval(_CountInterval):
    """The Clopper-Pearson interval of a proportion; ``value`` is that of the rarer outcome, a half at most.

    The interval of a count and that of the units that do not count mirror each other, so they
    are as wide as each other, and a proportion is planned as the one it leaves.
    """

    def spread(self, value: float) -> float:
        """Return the largest variance that one unit has at a proportion up to ``value``."""
        return value * (1 - value) if value < 0.5 else 0.25  # a half: the proportion with the largest variance

    def total(self, sizes: Any) -> Any:  # noqa: ANN401 - sizes, and a frozen distribution
        """Return the distribution of the count of each of ``sizes``."""
        return stats.binom(sizes, self.value)

    def likely(self, n: int) -> np.ndarray:
        """Return the counts that ``n`` units give, but for 1e-17 of the time."""
        least, most = _binomial_counts(n, self.value)
        return np.arange(least, most + 1.0)

    def widths(self, counts: Any, sizes: Any) -> Any:  # noqa: ANN401 - counts and sizes, and a width for each
        """Return the distance between the two limits of the interval of ``counts`` in ``sizes`` units."""
        lower = np.where(counts > 0, special.betaincinv(np.maximum(counts, 1), sizes - counts + 1, self.tail), 0.0)
        rest = np.maximum(sizes - counts, 1)
        return np.where(counts < sizes, special.betainccinv(counts + 1, rest, self.tail), 1.0) - lower

    def last_within(self, sizes: np.ndarray, half_width: float) -> np.ndarray:
        """Return the largest count up to half of each of ``sizes`` whose interval is within ``half_width``, or -1.

        The interval widens as the count moves to half of the units, so the counts that are
        within are those up to this one, from either end.
        """
        limit = 2 * half_width * (1 + _TIE)  # a width this near to the one asked for is at it
        low, high = np.full(sizes.shape, -1.0), sizes // 2 + 1  # within at ``low``; too wide at ``high``, or past half
        # First where the normal approximation puts it, with one unit for a count being whole: a count away, as a rule.
        root = np.maximum(limit - 1 / sizes, 0) * np.sqrt(sizes) / (2 * stats.norm.isf(self.tail))
        near = np.floor(sizes * (1 - np.sqrt(np.maximum(1 - 4 * root**2, 0))) / 2)
        first = [near - 1, near + 1]
        while (unsure := np.flatnonzero(high - low > 1)).size:
            counts = first.pop()[unsure] if first else (low[unsure] + high[unsure]) // 2
            counts = np.clip(counts, low[unsure] + 1, high[unsure] - 1)
            within = self.widths(counts, sizes[unsure]) <= limit
            low[unsure[within]], high[unsure[~within]] = counts[within], counts[~within]
        return low

    def reached(self, sizes: np.ndarray, half_width: float) -> np.ndarray:
        """Return the probability, for each of ``sizes``, that the interval is within ``half_width``."""
        count, total = self.last_within(sizes, half_width), self.total(sizes)
        return np.minimum(total.cdf(count) + total.sf(sizes - count - 1), 1.0)  # 1: the two ends meet in the middle

    def smallest_n(self, half_width: float, assurance: float) -> int:
        """Return the smallest sample size from which every larger one has ``assurance`` of ``half_width``.

        Every size from the bound down is worked, to the last one that lacks the assurance.
        """
        top = self.kept_by(half_width, assurance)
        if top > MOST_OBSERVATIONS:
            raise ValueError(
                f"No sample size up to {MOST_OBSERVATIONS:,} was found to keep an assurance of {assurance}: "
                f"a bound on the size needed is {top:,}."
            )
        return _kept_from(
            lambda sizes: self.reached(sizes.astype(float), half_width) >= assurance, top, 1, _AT_ONCE // 10
        )


@dataclass(frozen=True)
class _RateInterval(_CountInterval):
    """The exact interval of the rate of a Poisson count (Garwood's), from the limits of its mean.

    The interval of the mean widens with the count. One more event raises each limit as a
    quantile of a gamma variable rises when its shape goes up by one. That variable is spread
    wider at the larger shape (Lewis and Thompson, 1981), so the upper limit rises by the rise
    of the median at least, and the lower limit by it at most. The lower limit is of a shape one
    less, and the median rises faster at a larger shape: it is convex in the shape (Berg and
    Pedersen, 2008). From no events to one, the lower limit rises by log 2 at most, which is
    less than the upper limit does.
    """

    def spread(self, value: float) -> float:
        """Return the largest variance that one unit has at a rate up to ``value``."""
        return value

    def total(self, sizes: Any) -> Any:  # noqa: ANN401 - sizes, and a frozen distribution
        """Return the distribution of the count of each of ``sizes``."""
        return stats.poisson(sizes * self.value)

    def likely(self, n: int) -> np.ndarray:
        """Return the counts that ``n`` units give, but for 1e-17 of the time."""
        return _likely_counts(n * self.value, n * self.value)

    def widths(self, counts: Any, sizes: Any) -> Any:  # noqa: ANN401 - counts and sizes, and a width for each
        """Return the distance between the two limits of the interval of ``counts`` in ``sizes`` units."""
        lower = np.where(counts > 0, special.gammaincinv(np.maximum(counts, 1), self.tail), 0.0)
        return (special.gammainccinv(counts + 1, self.tail) - lower) / sizes

    def of_counts(self, widths: np.ndarray, sizes: np.ndarray, half_width: float) -> np.ndarray:
        """Return the assurance of each of ``sizes``; ``widths`` are of the interval of each count, in one unit."""
        last = np.searchsorted(widths, 2 * half_width * (1 + _TIE) * sizes, side="right") - 1  # the last count within
        return stats.poisson.cdf(last, sizes * self.value)

    def reached(self, sizes: np.ndarray, half_width: float) -> np.ndarray:
        """Return the probability, for each of ``sizes``, that the interval is within ``half_width``."""
        widths = self.widths(_likely_counts(0.0, float(np.max(sizes)) * self.value), 1.0)
        return self.of_counts(widths, sizes, half_width)

    def smallest_n(self, half_width: float, assurance: float) -> int:
        """Return the smallest sample size from which every larger one has ``assurance`` of ``half_width``.

        The counts that are within are those up to a last one, which does not fall as the sample
        grows. While it stays, the assurance falls with each unit, so the last size that lacks the
        assurance is one just before another count comes within. Those sizes are worked, up to the
        bound: one for each count, however many units it takes.
        """
        top = self.kept_by(half_width, assurance)
        events = math.ceil(top * self.value)
        if events > _MOST_EVENTS:
            raise ValueError(
                f"No sample size was found to keep an assurance of {assurance}: the search works with "
                f"{_MOST_EVENTS:,} events at most, and a bound on those needed is {events:,}."
            )
        widths = self.widths(_likely_counts(0.0, float(events)), 1.0)
        before = np.ceil(widths / (2 * half_width * (1 + _TIE))) - 1
        before = np.unique(np.concatenate([before - 1, before]))  # and one below, should rounding move a size
        before = before[(before >= 1) & (before < top)]
        short = before[self.of_counts(widths, before, half_width) < assurance]
        n = int(short[-1]) + 1 if short.size else 1
        if n > MOST_OBSERVATIONS:
            raise ValueError(
                f"No sample size up to {MOST_OBSERVATIONS:,} was found to keep an assurance of {assurance}."
            )
        return n


def _check_n_and_power(n: int | None, power: float | None, least: int = 2) -> None:
    """Refuse a sample size that is not a whole number of ``least`` or more, and a power outside (0, 1)."""
    if n is not None and not (isinstance(n, numbers.Integral) and n >= least):
        raise ValueError(f"n must be a whole number of at least {least}; got {n!r}.")
    if power is not None:
        _check_probability("power", power)


def _check_choices(samples: str, allowed: tuple[str, ...], alternative: str, alpha: float) -> None:
    """Refuse a kind of sample or an alternative that is not offered, and a level outside (0, 1)."""
    if samples not in allowed:
        raise ValueError(f"samples must be one of {allowed}; got {samples!r}.")
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}; got {alternative!r}.")
    _check_probability("alpha", alpha)


def _check_positive(**values: float | None) -> None:
    """Refuse a value that is not positive and finite; one left as ``None`` passes."""
    for name, value in values.items():
        if value is not None and not (value > 0 and math.isfinite(value)):
            raise ValueError(f"{name} must be positive; got {value!r}.")


def _check_difference_and_sigma(difference: float | None, sigma: float) -> None:
    """Refuse a difference that is not a finite number, and a standard deviation that is not positive."""
    if difference is not None and not math.isfinite(difference):
        raise ValueError(f"difference must be a finite number; got {difference!r}.")
    _check_positive(sigma=sigma)


def mean_test_power(
    n: int | None = None,
    power: float | None = None,
    difference: float | None = None,
    *,
    sigma: float = 1.0,
    samples: str = "two",
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    r"""Solve a t-test of means for its sample size, its power, or the difference it can detect.

    Leave one of ``n``, ``power`` and ``difference`` as ``None``; it is found from the other two.

    The statistic of a t-test follows the noncentral :math:`t` distribution when the means differ
    by :math:`\delta`. For one sample, or pairs, it has :math:`n - 1` degrees of freedom and
    noncentrality :math:`\delta \sqrt{n} / \sigma`; for two samples of :math:`n` each, with one
    standard deviation, :math:`2n - 2` and :math:`\delta \sqrt{n / 2} / \sigma`. The power is the
    probability that it falls beyond the critical value, in both tails for a two-sided test.

    Parameters
    ----------
    n : int, optional
        The observations in the sample, or in each of the two samples, or the number of pairs.
    power : float, optional
        The probability that the test rejects when the means differ by ``difference``.
    difference : float, optional
        The true difference to detect: of the mean from its stated value, between the means of the
        two samples (the first less the second), or the mean of the differences in the pairs. Its
        sign matters to a one-sided test: ``"greater"`` looks for a positive difference, ``"less"``
        for a negative one.
    sigma : float, default 1.0
        The standard deviation of an observation; for pairs, of the difference in a pair. With
        the default of 1, ``difference`` is in units of the standard deviation.
    samples : {"two", "one", "paired"}
        What is compared: two independent samples of ``n`` each, one sample with a stated value,
        or ``n`` pairs.
    alternative : {"two-sided", "greater", "less"}
        The alternative hypothesis of the test.
    alpha : float, default 0.05
        The significance level of the test.

    Returns
    -------
    dict[str, Any]
        ``n``, ``power`` and ``difference``, one of them solved for (``solved_for`` names it) and
        the others as given; ``n_total``, the observations (or pairs) in all; ``df``,
        ``noncentrality`` and ``critical_t``; ``sigma``, ``samples``, ``alternative`` and
        ``alpha`` as given; and ``curve``, the power at a range of sample sizes, as a list of
        ``{"n": ..., "power": ...}``.

        A solved ``n`` is the smallest whose power is at least the one asked for, and ``power``
        is then the power it reaches. A solved ``difference`` is the smallest in size that the
        test detects with that power; it is negative for ``alternative="less"``.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``power`` and ``difference`` is ``None``; if a value is out of
        its range; if the difference is zero, or on the side a one-sided test does not look at,
        so that no sample size detects it; if no sample size up to :data:`MOST_OBSERVATIONS`
        reaches the power; or if the power asked for is not above ``alpha``, which the test
        reaches with no difference at all.

    Notes
    -----
    The two samples are of one size and have one standard deviation, as the pooled t-test
    assumes. A known standard deviation (the z-test) is not offered: it asks for fewer
    observations than the t-test that will be run.

    Examples
    --------
    How many of each of two mortars, to find a difference of 0.5 with a probability of 0.95 when
    the standard deviation is 0.25 (Montgomery, section 2.4.2)?

    >>> found = mean_test_power(power=0.95, difference=0.5, sigma=0.25)
    >>> found["n"], round(found["power"], 6)
    (8, 0.960221)

    The power of ten of each for a difference of 0.25:

    >>> round(mean_test_power(n=10, difference=0.25, sigma=0.25)["power"], 6)
    0.562007

    The smallest difference, in standard deviations, that eleven observations detect with a power
    of 0.90, in a one-sided test of one mean:

    >>> found = mean_test_power(n=11, power=0.90, samples="one", alternative="greater")
    >>> round(found["difference"], 4)
    0.9496
    """
    _check_n_and_power(n, power)
    _check_difference_and_sigma(difference, sigma)
    _check_choices(samples, SAMPLES, alternative, alpha)
    test = _TTest(alternative, alpha, 2 if samples == "two" else 1, sigma)
    n, difference, solved_for = test.solve(n, power, difference)
    df, noncentrality, critical = test.parts(n, difference)
    return {
        "n": int(n),
        "n_total": int(n) * test.n_samples,
        "power": float(test.power(n, difference)),
        "difference": float(difference),
        "solved_for": solved_for,
        "df": int(df),
        "noncentrality": float(noncentrality),
        "critical_t": float(critical),
        "sigma": sigma,
        "samples": samples,
        "alternative": alternative,
        "alpha": alpha,
        "curve": test.curve(n, difference),
    }


def variance_test_power(
    n: int | None = None,
    power: float | None = None,
    variance_ratio: float | None = None,
    *,
    samples: str = "two",
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    r"""Solve a test of variances for its sample size, its power, or the ratio of variances it can detect.

    Leave one of ``n``, ``power`` and ``variance_ratio`` as ``None``; it is found from the other two.

    One variance is tested against a stated value by :math:`(n - 1) s^2 / \sigma_0^2`, which is
    chi-square on :math:`n - 1` degrees of freedom when the variance is the stated one; two are
    compared by :math:`s_1^2 / s_2^2`, which is :math:`F` on :math:`n - 1` and :math:`n - 1` when
    they are equal. When they are not, the statistic is that distribution times the ratio of the
    variances, so the power needs no noncentral distribution. A two-sided test puts half of
    ``alpha`` in each tail.

    Parameters
    ----------
    n : int, optional
        The observations in the sample, or in each of the two samples.
    power : float, optional
        The probability that the test rejects when the variances are in the ratio ``variance_ratio``.
    variance_ratio : float, optional
        The true ratio to detect: of the variance to its stated value, or of the first sample's
        variance to the second's. A ratio of standard deviations is squared first. ``"greater"``
        looks for a ratio above 1, ``"less"`` for one below 1.
    samples : {"two", "one"}
        What is compared: two independent samples of ``n`` each, or one sample with a stated value.
    alternative : {"two-sided", "greater", "less"}
        The alternative hypothesis of the test.
    alpha : float, default 0.05
        The significance level of the test.

    Returns
    -------
    dict[str, Any]
        ``n``, ``power`` and ``variance_ratio``, one of them solved for (``solved_for`` names it)
        and the others as given; ``n_total``, the observations in all; ``df``, the degrees of
        freedom of each variance; ``samples``, ``alternative`` and ``alpha`` as given; and
        ``curve``, the power at a range of sample sizes, as a list of ``{"n": ..., "power": ...}``.

        A solved ``n`` is the smallest whose power is at least the one asked for, and ``power``
        is then the power it reaches. A solved ``variance_ratio`` is the one nearest to 1 that the
        test detects with that power: below 1 for ``alternative="less"``, and above 1 for the
        others. A two-sided test of one variance has another power at the reciprocal of a ratio,
        so the ratio found says nothing about decreases.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``power`` and ``variance_ratio`` is ``None``; if a value is
        out of its range; if the ratio is 1, or on the side a one-sided test does not look at, so
        that no sample size detects it; if no sample size up to :data:`MOST_OBSERVATIONS` reaches
        the power; or if the power asked for is not above ``alpha``.

    Notes
    -----
    Both tests rest on normal observations, far more than a t-test of means does: with heavier
    tails they reject more often than ``alpha`` however large the sample.

    A two-sided test with equal probability in each tail has, for a ratio a little to one side of
    1, a power below ``alpha`` in small samples, which falls with the sample size before it rises.
    It falls only from a power below ``alpha``, so the sample size found is the smallest, and
    every larger sample has the power too.

    Examples
    --------
    The variance of the resistivity of a lot is claimed to be 100. How many wafers show, with a
    probability of 0.99 and a one-sided test at 0.05, that it is 155 or more (NIST e-Handbook,
    section 7.2.3.2)?

    >>> found = variance_test_power(power=0.99, variance_ratio=1.55, samples="one", alternative="greater")
    >>> found["n"], found["df"], round(found["power"], 4)
    (171, 170, 0.9902)

    The page takes 170 wafers, whose power is the nearest to 0.99, and just under it:

    >>> round(variance_test_power(n=170, variance_ratio=1.55, samples="one", alternative="greater")["power"], 4)
    0.9899

    Two samples of 20, a two-sided test: the ratio of standard deviations found with a power of 0.80.

    >>> found = variance_test_power(n=20, power=0.80)
    >>> round(found["variance_ratio"] ** 0.5, 3)
    1.934
    """
    _check_n_and_power(n, power)
    if variance_ratio is not None and not (variance_ratio > 0 and math.isfinite(variance_ratio)):
        raise ValueError(f"variance_ratio must be positive; got {variance_ratio!r}.")
    _check_choices(samples, VARIANCE_SAMPLES, alternative, alpha)
    test = _VarianceTest(alternative, alpha, 2 if samples == "two" else 1)
    n, variance_ratio, solved_for = test.solve(n, power, variance_ratio)
    return {
        "n": int(n),
        "n_total": int(n) * test.n_samples,
        "power": float(test.power(n, variance_ratio)),
        "variance_ratio": float(variance_ratio),
        "solved_for": solved_for,
        "df": int(n) - 1,
        "samples": samples,
        "alternative": alternative,
        "alpha": alpha,
        "curve": test.curve(n, variance_ratio),
    }


def equivalence_test_power(
    n: int | None = None,
    power: float | None = None,
    margin: float | None = None,
    *,
    difference: float = 0.0,
    sigma: float = 1.0,
    samples: str = "two",
    alpha: float = 0.05,
) -> dict[str, Any]:
    r"""Solve a test of the equivalence of means for its sample size, its power, or the margin it can show.

    Leave one of ``n``, ``power`` and ``margin`` as ``None``; it is found from the other two.

    Means are shown to be equivalent when their difference is shown to lie between ``-margin`` and
    ``margin``, by two one-sided t-tests (Schuirmann, 1987): one that it is above ``-margin``, and
    one that it is below ``margin``, each at ``alpha``. Both reject exactly when the
    :math:`1 - 2\alpha` confidence interval of the difference lies inside the margins. The power is
    the probability of that, from the joint distribution of the estimated difference and its
    estimated standard error (Shieh, 2016).

    Parameters
    ----------
    n : int, optional
        The observations in the sample, or in each of the two samples, or the number of pairs.
    power : float, optional
        The probability that the tests show equivalence when the means differ by ``difference``.
    margin : float, optional
        The size of the largest difference that still counts as equivalent.
    difference : float, default 0.0
        The true difference: of the mean from its stated value, between the means of the two
        samples, or the mean of the differences in the pairs. Its sign does not matter.
    sigma : float, default 1.0
        The standard deviation of an observation; for pairs, of the difference in a pair.
    samples : {"two", "one", "paired"}
        What is compared: two independent samples of ``n`` each, one sample with a stated value,
        or ``n`` pairs.
    alpha : float, default 0.05
        The significance level of each one-sided test, which is that of the two together. It is
        below 0.5.

    Returns
    -------
    dict[str, Any]
        ``n``, ``power`` and ``margin``, one of them solved for (``solved_for`` names it) and the
        others as given; ``n_total``, the observations (or pairs) in all; ``df``,
        ``standard_error`` (of the estimated difference) and ``critical_t``; ``difference``,
        ``sigma``, ``samples`` and ``alpha`` as given; and ``curve``, the power at a range of
        sample sizes, as a list of ``{"n": ..., "power": ...}``.

        A solved ``n`` is the smallest whose power is at least the one asked for, and ``power``
        is then the power it reaches. A solved ``margin`` is the narrowest within which the tests
        show equivalence with that power.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``power`` and ``margin`` is ``None``; if a value is out of its
        range; if the difference is not inside the margins, so that no sample size shows
        equivalence; if no sample size up to :data:`MOST_OBSERVATIONS` reaches the power; or if the
        power asked for is not above ``alpha``.

    Notes
    -----
    The two samples are of one size and have one standard deviation, as the pooled t-test assumes.

    When the margin is small against the standard error, the tests reject only if the standard
    deviation happens to be estimated far too low, which two or three observations do more often
    than ten. The power then falls with the sample size before it rises, as ``curve`` shows. It
    falls only from a power below ``alpha``, so the sample size found is the smallest, and every
    larger sample has the power too.

    The sum of the powers of the two tests, less one, is a lower bound of the power, and so a
    sample size worked from it is at times one more than the one found here.

    For a ratio of means with limits of 0.80 and 1.25, work with logarithms: the margin is
    :math:`\log 1.25`, and ``sigma`` the standard deviation of the logarithm of an observation.

    References
    ----------
    Schuirmann, D. J. (1987), "A comparison of the two one-sided tests procedure and the power
    approach for assessing the equivalence of average bioavailability", Journal of
    Pharmacokinetics and Biopharmaceutics 15(6), 657-680.

    Shieh, G. (2016), "Exact power and sample size calculations for the two one-sided tests of
    equivalence", PLoS ONE 11(9), e0162093.

    Examples
    --------
    Two formulations are equivalent when their means, on a logarithmic scale, are within 0.2231
    (the logarithm of 1.25). With a standard deviation of 0.10 and no true difference, how many of
    each show it with a probability of 0.80 (Shieh, 2016, table 1)?

    >>> found = equivalence_test_power(power=0.80, margin=0.2231, sigma=0.10)
    >>> found["n"], round(found["power"], 4)
    (5, 0.8823)

    A true difference of 0.1, and twice the standard deviation, take many more:

    >>> found = equivalence_test_power(power=0.80, margin=0.2231, difference=0.1, sigma=0.20)
    >>> found["n"], round(found["power"], 4)
    (34, 0.807)

    The narrowest margin, in standard deviations, that twenty pairs show with a power of 0.90:

    >>> round(equivalence_test_power(n=20, power=0.90, samples="paired")["margin"], 4)
    0.7636
    """
    _check_n_and_power(n, power)
    _check_difference_and_sigma(difference, sigma)
    if margin is not None and not (margin > 0 and math.isfinite(margin)):
        raise ValueError(f"margin must be positive; got {margin!r}.")
    _check_choices(samples, SAMPLES, "greater", alpha)
    if not alpha < 0.5:  # at 0.5 and above the critical value is not positive, and the tests are none
        raise ValueError(f"alpha must be below 0.5 for a test of equivalence; got {alpha!r}.")
    test = _Equivalence("greater", alpha, 2 if samples == "two" else 1, sigma, difference)
    n, margin, solved_for = test.solve(n, power, margin)
    df, standard_error, critical = test.parts(n)
    return {
        "n": int(n),
        "n_total": int(n) * test.n_samples,
        "power": float(test.power(n, margin)),
        "margin": float(margin),
        "solved_for": solved_for,
        "df": int(df),
        "standard_error": standard_error,
        "critical_t": critical,
        "difference": difference,
        "sigma": sigma,
        "samples": samples,
        "alpha": alpha,
        "curve": test.curve(n, margin),
    }


def _count_plan(test: _CountTest, n: int, effect: float, solved_for: str, samples: str, most: float) -> dict[str, Any]:
    """Return the result of a test of counts; ``most`` is the largest total that a sample of ``n`` can have."""
    above, below = test.critical(float(n)) if samples == "one" else (None, None)
    return {
        "n": int(n),
        "n_total": int(n) * test.n_samples,
        "power": float(test.power(n, effect)),
        test.effect: float(effect),
        "solved_for": solved_for,
        "alpha_reached": float(test.power(n, test.reference)),
        "reject_at_least": None if above is None or above > most else int(above),
        "reject_at_most": None if below is None or below < 0 else int(below),
        f"reference_{test.effect}": test.reference,
        "samples": samples,
        "alternative": test.alternative,
        "alpha": test.alpha,
        "curve": test.curve(n, effect),
    }


def rate_test_power(
    n: int | None = None,
    power: float | None = None,
    rate: float | None = None,
    *,
    reference_rate: float,
    samples: str = "two",
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    r"""Solve an exact test of the rate of a count for its sample size, its power, or the rate it can detect.

    Leave one of ``n``, ``power`` and ``rate`` as ``None``; it is found from the other two.

    The count is of events that come at a steady rate, one independently of another: defects in a
    length of film, particles in a volume, stoppages in a week. It then follows the Poisson
    distribution, and so does the total of :math:`n` units, with mean :math:`n \lambda`.

    One sample is tested against a stated rate by that total: it is significant when its
    probability in the tail, at the stated rate, is ``alpha`` at most. Two samples are compared
    by the events of the second among those of both. With equal rates each event is as likely to
    be in either, so that count is binomial with a proportion of one half, whatever the common
    rate; it is tested exactly against one half. A two-sided test puts half of ``alpha`` in each
    tail. The power is the probability of the counts that are significant, at the true rates.

    Parameters
    ----------
    n : int, optional
        The units in the sample, or in each of the two samples: lengths, volumes, weeks.
    power : float, optional
        The probability that the test rejects when the rate is ``rate``.
    rate : float, optional
        The true rate to detect, in events for each unit: of the one sample, or of the second of
        two. ``"greater"`` looks for a rate above ``reference_rate``, ``"less"`` for one below.
    reference_rate : float
        The rate the null hypothesis gives it: the stated rate, or the true rate of the first sample.
    samples : {"two", "one"}
        What is compared: two independent samples of ``n`` units each, or one sample with a stated rate.
    alternative : {"two-sided", "greater", "less"}
        The alternative hypothesis of the test.
    alpha : float, default 0.05
        The significance level of the test.

    Returns
    -------
    dict[str, Any]
        ``n``, ``power`` and ``rate``, one of them solved for (``solved_for`` names it) and the
        others as given; ``n_total``, the units in all; ``alpha_reached``, the probability that
        the test rejects when the rate is the reference rate, which is ``alpha`` at most because
        counts are whole; ``reject_at_least`` and ``reject_at_most``, the totals of one sample at
        which the test rejects, each ``None`` on a side it does not look at, where no total
        rejects, and for two samples; ``reference_rate``, ``samples``, ``alternative`` and
        ``alpha`` as given; and ``curve``, the power at a range of sample sizes, as a list of
        ``{"n": ..., "power": ...}``.

        A solved ``n`` is the smallest from which the test has the power at every larger sample
        size too, and ``power`` is then the power it reaches. A solved ``rate`` is the one
        nearest to the reference rate that the test detects with that power: below it for
        ``alternative="less"``, and above it for the others.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``power`` and ``rate`` is ``None``; if a value is out of its
        range; if the rate is the reference rate, or on the side a one-sided test does not look
        at, so that no sample size detects it; if no sample size up to :data:`MOST_OBSERVATIONS`
        is found to keep the power; if the power asked for is not above ``alpha``; or if ``n``
        units detect no rate below the reference rate with the power, a count of zero being
        significant too seldom.

    Notes
    -----
    The power of a test of counts does not rise steadily with the sample size. The total at which
    the test rejects moves up one event at a time, and each move takes some power away, as
    ``curve`` shows; a sample size that has the power can be followed by one that lacks it. The
    sample size found here is past the last of those. That every larger one has the power is
    shown by a bound on the two error rates (Chernoff's), and each smaller one down to the last
    that lacks it is worked exactly.

    The power depends on the units only through the events expected, ``n * rate``: a rate for
    each metre with ``n`` in metres plans the same test as a rate for each kilometre with ``n``
    in kilometres. ``n`` is a whole number, so choose a unit small enough.

    Counts that are more variable than Poisson, as when defects come in clusters, reject more
    often than ``alpha`` however large the sample.

    Samples of unequal size are not offered.

    References
    ----------
    Przyborowski, J. and Wilenski, H. (1940), "Homogeneity of results in testing samples from
    Poisson series", Biometrika 31(3-4), 313-323.

    Examples
    --------
    A film has 2 defects in each metre. How many metres show a rise to 3, with a probability of
    0.90 and a one-sided test at 0.05?

    >>> found = rate_test_power(power=0.90, rate=3, reference_rate=2, samples="one", alternative="greater")
    >>> found["n"], found["reject_at_least"], round(found["power"], 4), round(found["alpha_reached"], 4)
    (22, 56, 0.9046, 0.0456)

    Two films, one at each rate, with a two-sided test: the metres of each.

    >>> found = rate_test_power(power=0.90, rate=3, reference_rate=2)
    >>> found["n"], round(found["power"], 4)
    (54, 0.9002)

    The power of 30 metres of each:

    >>> round(rate_test_power(n=30, rate=3, reference_rate=2)["power"], 4)
    0.6623
    """
    _check_n_and_power(n, power, least=1)
    _check_positive(rate=rate, reference_rate=reference_rate)
    _check_choices(samples, VARIANCE_SAMPLES, alternative, alpha)
    test = _RateTest(alternative, alpha, 2 if samples == "two" else 1, reference_rate)
    return _count_plan(test, *test.solve(n, power, rate), samples, math.inf)


def proportion_test_power(
    n: int | None = None,
    power: float | None = None,
    proportion: float | None = None,
    *,
    reference_proportion: float,
    samples: str = "two",
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    r"""Solve an exact test of a proportion for its sample size, its power, or the proportion it can detect.

    Leave one of ``n``, ``power`` and ``proportion`` as ``None``; it is found from the other two.

    Each unit either counts or does not: a part that is defective, a batch that is in
    specification, a customer who buys. The count of :math:`n` independent units is binomial.

    One sample is tested against a stated proportion by its count: it is significant when its
    probability in the tail, at the stated proportion, is ``alpha`` at most. Two samples are
    compared by Fisher's exact test. With equal proportions, and the total of the two counts
    given, each unit that counts is as likely to be in either sample, so the count of the second
    is hypergeometric, whatever the common proportion; it is significant when its probability in
    the tail is ``alpha`` at most. A two-sided test puts half of ``alpha`` in each tail. The power
    is the probability of the counts that are significant, at the true proportions.

    Parameters
    ----------
    n : int, optional
        The units in the sample, or in each of the two samples.
    power : float, optional
        The probability that the test rejects when the proportion is ``proportion``.
    proportion : float, optional
        The true proportion to detect: of the one sample, or of the second of two. ``"greater"``
        looks for a proportion above ``reference_proportion``, ``"less"`` for one below.
    reference_proportion : float
        The proportion the null hypothesis gives it: the stated one, or the true proportion of
        the first sample.
    samples : {"two", "one"}
        What is compared: two independent samples of ``n`` units each, or one sample with a
        stated proportion.
    alternative : {"two-sided", "greater", "less"}
        The alternative hypothesis of the test.
    alpha : float, default 0.05
        The significance level of the test.

    Returns
    -------
    dict[str, Any]
        ``n``, ``power`` and ``proportion``, one of them solved for (``solved_for`` names it) and
        the others as given; ``n_total``, the units in all; ``alpha_reached``, the probability
        that the test rejects when the proportion is the reference proportion, which is ``alpha``
        at most because counts are whole; ``reject_at_least`` and ``reject_at_most``, the counts
        of one sample at which the test rejects, each ``None`` on a side it does not look at,
        where no count rejects, and for two samples; ``reference_proportion``, ``samples``,
        ``alternative`` and ``alpha`` as given; and ``curve``, the power at a range of sample
        sizes, as a list of ``{"n": ..., "power": ...}``.

        A solved ``n`` is the smallest from which the test has the power at every larger sample
        size too, and ``power`` is then the power it reaches. A solved ``proportion`` is the one
        nearest to the reference proportion that the test detects with that power: below it for
        ``alternative="less"``, and above it for the others.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``power`` and ``proportion`` is ``None``; if a value is out
        of its range; if the proportion is the reference proportion, or on the side a one-sided
        test does not look at, so that no sample size detects it; if no sample size is found to
        keep the power, within the reach of the search; if the power asked for is not above
        ``alpha``; if ``n`` units detect no proportion on that side with the power; or if a
        one-sided test of two samples has an ``alpha`` of one half or more.

    Notes
    -----
    The power of a test of counts does not rise steadily with the sample size. The count at which
    the test rejects moves up one unit at a time, and each move takes some power away, as
    ``curve`` shows; a sample size that has the power can be followed by one that lacks it. The
    sample size found here is past the last of those: a study that grows beyond it keeps the power
    it was planned with.

    That every larger size has the power is shown, not searched for. A bound on the two error
    rates (Chernoff's, and Hoeffding's for the test of two samples) gives a size from which all
    have it, and each smaller size down to the last that lacks the power is then accounted for.
    For two samples this rests on one fact: a pair of counts that is significant in two samples of
    :math:`n` is significant in smaller samples too. The counts that are significant at one size
    therefore give a floor under the power of every smaller size, and few sizes need the test
    worked in full.

    The sample size that the normal approximation gives is not a safe stand-in for the exact
    test's, in either direction, and neither is its continuity-corrected form. For proportions of
    0.10 and 0.20, a two-sided test at 0.05 and a power of 0.90, the first gives 266 in each
    sample and the second 286; the exact test has the power from 281, and reaches 0.8824 with 266.

    The two-sided test of two samples is the usual one: with samples of equal size the null
    distribution is symmetric, so twice the smaller tail is the probability of the tables that
    are no more likely than the one seen.

    Samples of unequal size are not offered.

    References
    ----------
    Fisher, R. A. (1935), "The logic of inductive inference", Journal of the Royal Statistical
    Society 98(1), 39-82.

    Clopper, C. J. and Pearson, E. S. (1934), "The use of confidence or fiducial limits
    illustrated in the case of the binomial", Biometrika 26(4), 404-413.

    Hoeffding, W. (1963), "Probability inequalities for sums of bounded random variables",
    Journal of the American Statistical Association 58(301), 13-30.

    Examples
    --------
    One part in ten is defective. How many parts show a rise to one in five, with a probability
    of 0.90 and a one-sided test at 0.05?

    >>> found = proportion_test_power(
    ...     power=0.90, proportion=0.20, reference_proportion=0.10, samples="one", alternative="greater"
    ... )
    >>> found["n"], found["reject_at_least"], round(found["power"], 4), round(found["alpha_reached"], 4)
    (121, 19, 0.9056, 0.0321)

    Two lines, one at each proportion, with a two-sided test: the parts from each.

    >>> found = proportion_test_power(power=0.90, proportion=0.20, reference_proportion=0.10)
    >>> found["n"], round(found["power"], 4)
    (281, 0.9005)

    The power of 100 parts from each:

    >>> round(proportion_test_power(n=100, proportion=0.20, reference_proportion=0.10)["power"], 4)
    0.4442
    """
    _check_n_and_power(n, power, least=1)
    _check_probability("reference_proportion", reference_proportion)
    if proportion is not None:
        _check_probability("proportion", proportion)
    _check_choices(samples, VARIANCE_SAMPLES, alternative, alpha)
    test = _ProportionTest(alternative, alpha, 2 if samples == "two" else 1, reference_proportion)
    if samples == "two" and not test.tail < 0.5:  # half: the middle of a distribution that is symmetric
        raise ValueError(f"alpha must be below 0.5 for a one-sided test of two samples; got {alpha!r}.")
    n, proportion, solved_for = test.solve(n, power, proportion)
    return _count_plan(test, n, proportion, solved_for, samples, n)


def _none_or_all(**values: object) -> ValueError:
    """Return the refusal of arguments of which not exactly one was left to solve for."""
    *first, last = values
    given = ", ".join(f"{name}={value!r}" for name, value in values.items())
    return ValueError(f"Leave exactly one of {', '.join(first)} and {last} as None, to be solved for; got {given}.")


def mean_interval_precision(
    n: int | None = None,
    assurance: float | None = None,
    half_width: float | None = None,
    *,
    sigma: float = 1.0,
    samples: str = "two",
    conflevel: float = 0.95,
) -> dict[str, Any]:
    r"""Solve the confidence interval of a mean for its sample size, its half-width, or the assurance of that width.

    Leave one of ``n``, ``assurance`` and ``half_width`` as ``None``; it is found from the other two.

    The interval is the estimate plus and minus :math:`t_{1 - \alpha/2, \nu} \, s \sqrt{k / n}`, with
    :math:`k = 1` for one sample or pairs and :math:`k = 2` for the difference of two samples of
    :math:`n` each. The standard deviation :math:`s` is estimated from the same data, so the
    half-width is not known until they are in: :math:`\nu s^2 / \sigma^2` follows the chi-square
    distribution with :math:`\nu` degrees of freedom, and the half-width is at most :math:`h` with
    the probability that this variable is at most :math:`\nu n h^2 / (k \, t^2 \sigma^2)`. That
    probability is the assurance.

    Parameters
    ----------
    n : int, optional
        The observations in the sample, or in each of the two samples, or the number of pairs.
    assurance : float, optional
        The probability that the interval comes out no wider than ``half_width`` on each side.
    half_width : float, optional
        The distance from the estimate to each limit of the interval, in the units of ``sigma``:
        the margin of error.
    sigma : float, default 1.0
        The standard deviation of an observation; for pairs, of the difference in a pair. With
        the default of 1, ``half_width`` is in units of the standard deviation.
    samples : {"two", "one", "paired"}
        What the interval is of: the difference between the means of two independent samples of
        ``n`` each, the mean of one sample, or the mean difference of ``n`` pairs.
    conflevel : float, default 0.95
        The confidence level of the two-sided interval.

    Returns
    -------
    dict[str, Any]
        ``n``, ``assurance`` and ``half_width``, one of them solved for (``solved_for`` names it)
        and the others as given; ``n_total``, the observations (or pairs) in all; ``df`` and
        ``critical_t``; ``half_width_at_sigma``, the half-width of a sample whose standard
        deviation comes out at ``sigma``; ``n_if_sigma_known``, the sample size of the normal
        formula; ``sigma``, ``samples`` and ``conflevel`` as given; and ``curve``, the half-width
        that a range of sample sizes stay within with that assurance, as a list of
        ``{"n": ..., "half_width": ...}``.

        A solved ``n`` is the smallest whose assurance is at least the one asked for, and
        ``assurance`` is then the one it reaches.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``assurance`` and ``half_width`` is ``None``; if a value is
        out of its range; if a sample size is asked of an assurance below 0.5; or if no sample
        size up to :data:`MOST_OBSERVATIONS` reaches the assurance.

    Notes
    -----
    The normal formula of the textbooks, :math:`n = k (z_{1 - \alpha/2} \, \sigma / h)^2`, is for
    an interval made with a known standard deviation. With the standard deviation estimated, an
    interval from that many observations is wider than :math:`h` more often than not; the result
    gives the formula's sample size as ``n_if_sigma_known``, to compare. An assurance of 0.5 asks
    for the median half-width.

    For a half-width that is small against ``sigma``, the assurance can fall with the sample size
    before it rises: two observations underestimate the standard deviation enough more often
    than five do. On a grid of confidence levels from 0.01 to 0.9999 it falls only from an
    assurance below 0.4, and at a confidence of 0.95 only from one below 0.05. A sample size is
    therefore solved for at an assurance of 0.5 or more, where the one found is the smallest and
    every larger sample reaches the assurance too.

    One-sided limits and samples of unequal size are not offered.

    References
    ----------
    Kupper, L. L. and Hafner, K. B. (1989), "How appropriate are popular sample size formulas?",
    The American Statistician 43(2), 101-105.

    Meeker, W. Q., Hahn, G. J. and Escobar, L. A. (2017), Statistical Intervals: A Guide for
    Practitioners and Researchers, 2nd edition, Wiley, chapter 8.

    Examples
    --------
    How many samples, for a 95% interval of a mean that is within 1 mg/L on each side, when the
    standard deviation is about 4 mg/L? The normal formula gives 62; to be within 1 mg/L in nine
    studies of ten takes 77.

    >>> found = mean_interval_precision(assurance=0.90, half_width=1.0, sigma=4.0, samples="one")
    >>> found["n"], found["n_if_sigma_known"], round(found["assurance"], 4)
    (77, 62, 0.9005)

    The assurance of 62 samples:

    >>> round(mean_interval_precision(n=62, half_width=1.0, sigma=4.0, samples="one")["assurance"], 4)
    0.4555

    The half-width that the difference of two samples of 20 stays within, in standard deviations,
    in nine studies of ten:

    >>> round(mean_interval_precision(n=20, assurance=0.90)["half_width"], 4)
    0.7307
    """
    _check_n_and_power(n, None)
    if assurance is not None:
        _check_probability("assurance", assurance)
    _check_positive(half_width=half_width, sigma=sigma)
    if samples not in SAMPLES:
        raise ValueError(f"samples must be one of {SAMPLES}; got {samples!r}.")
    _check_probability("conflevel", conflevel)
    n_samples = 2 if samples == "two" else 1

    def parts(size: Any) -> tuple[Any, Any]:  # noqa: ANN401 - a size, or an array of them
        """Return the degrees of freedom, and the half-width of a sample whose standard deviation is ``sigma``."""
        df = n_samples * (np.asarray(size, dtype=float) - 1)
        return df, stats.t.isf((1 - conflevel) / 2, df) * sigma * np.sqrt(n_samples / size)

    def reached(size: int, half_width: float) -> float:
        """Return the probability that the half-width of ``size`` observations is at most ``half_width``."""
        df, at_sigma = parts(size)
        return float(stats.chi2.cdf(df * (half_width / at_sigma) ** 2, df))

    def kept_within(size: Any, assurance: float) -> Any:  # noqa: ANN401 - as ``parts``
        """Return the half-width that ``size`` observations stay within with probability ``assurance``."""
        df, at_sigma = parts(size)
        return at_sigma * np.sqrt(stats.chi2.ppf(assurance, df) / df)

    if n is not None and half_width is not None and assurance is None:
        solved_for = "assurance"
    elif n is not None and assurance is not None and half_width is None:
        solved_for = "half_width"
        half_width = float(kept_within(n, assurance))
    elif assurance is not None and half_width is not None and n is None:
        if assurance < _LEAST_ASSURANCE:
            raise ValueError(
                f"assurance must be at least {_LEAST_ASSURANCE} to solve for n; got {assurance!r}. Below it the "
                "interval is wider than half_width more often than not, and more observations can lower the assurance."
            )
        solved_for = "n"
        wanted, width = assurance, half_width
        n = _smallest_n(lambda size: reached(size, width) >= wanted, 2, f"an assurance of {assurance}")
    else:
        raise _none_or_all(n=n, assurance=assurance, half_width=half_width)
    assurance = reached(n, half_width)
    df, at_sigma = parts(n)
    sizes = _curve_sizes(n, 2)
    return {
        "n": int(n),
        "n_total": int(n) * n_samples,
        "assurance": assurance,
        "half_width": float(half_width),
        "solved_for": solved_for,
        "df": int(df),
        "critical_t": float(stats.t.isf((1 - conflevel) / 2, df)),
        "half_width_at_sigma": float(at_sigma),
        "n_if_sigma_known": math.ceil(n_samples * (stats.norm.isf((1 - conflevel) / 2) * sigma / half_width) ** 2),
        "sigma": sigma,
        "samples": samples,
        "conflevel": conflevel,
        "curve": [
            {"n": int(size), "half_width": float(h)}
            for size, h in zip(sizes, kept_within(sizes, assurance), strict=True)
        ],
    }


def variance_interval_precision(
    n: int | None = None,
    limit_ratio: float | None = None,
    *,
    samples: str = "two",
    conflevel: float = 0.95,
) -> dict[str, Any]:
    r"""Solve the confidence interval of a variance for its sample size, or for the ratio of its limits.

    Leave one of ``n`` and ``limit_ratio`` as ``None``; it is found from the other.

    The limits of a variance are multiples of its estimate, so their ratio is known before the
    data are in, whatever the variance: with :math:`\nu = n - 1` degrees of freedom the interval
    runs from :math:`\nu s^2 / \chi^2_{1 - \alpha/2, \nu}` to :math:`\nu s^2 / \chi^2_{\alpha/2, \nu}`,
    and the upper limit is :math:`\chi^2_{1 - \alpha/2, \nu} / \chi^2_{\alpha/2, \nu}` times the
    lower. For the ratio of the variances of two samples of :math:`n` each, the limits are the
    ratio of the estimates divided by the upper and the lower points of the :math:`F`
    distribution with :math:`\nu` and :math:`\nu` degrees of freedom.

    Parameters
    ----------
    n : int, optional
        The observations in the sample, or in each of the two samples.
    limit_ratio : float, optional
        The upper confidence limit divided by the lower, above 1. Its square root is the ratio of
        the limits of the standard deviation.
    samples : {"two", "one"}
        What the interval is of: the ratio of the variances of two independent samples of ``n``
        each, or the variance of one sample.
    conflevel : float, default 0.95
        The confidence level of the two-sided interval, with equal probability beyond each limit.

    Returns
    -------
    dict[str, Any]
        ``n`` and ``limit_ratio``, one of them solved for (``solved_for`` names it); ``n_total``,
        the observations in all; ``df``, of each sample; ``lower_factor`` and ``upper_factor``,
        the limits as multiples of the estimate; ``std_dev_limit_ratio``, the square root of
        ``limit_ratio``; ``samples`` and ``conflevel`` as given; and ``curve``, the ratio at a
        range of sample sizes, as a list of ``{"n": ..., "limit_ratio": ...}``.

        A solved ``n`` is the smallest whose limits are within the ratio asked for, and
        ``limit_ratio`` is then the one it reaches.

    Raises
    ------
    ValueError
        If not exactly one of ``n`` and ``limit_ratio`` is ``None``; if a value is out of its
        range; or if no sample size up to :data:`MOST_OBSERVATIONS` brings the limits within the
        ratio.

    See Also
    --------
    process_improve.univariate.classical.variance_interval : The interval, once the data are in.

    Examples
    --------
    How many observations, for the upper 95% limit of a standard deviation to be at most 1.5
    times the lower, which is 2.25 times for the variance?

    >>> found = variance_interval_precision(limit_ratio=2.25, samples="one")
    >>> found["n"], round(found["std_dev_limit_ratio"], 4)
    (49, 1.4981)

    The limits of the variance of 20 observations, as multiples of its estimate:

    >>> found = variance_interval_precision(n=20, samples="one")
    >>> round(found["lower_factor"], 4), round(found["upper_factor"], 4)
    (0.5783, 2.1333)
    """
    _check_n_and_power(n, None)
    if limit_ratio is not None and not (limit_ratio > 1 and math.isfinite(limit_ratio)):
        raise ValueError(f"limit_ratio must be above 1; got {limit_ratio!r}.")
    if samples not in VARIANCE_SAMPLES:
        raise ValueError(f"samples must be one of {VARIANCE_SAMPLES}; got {samples!r}.")
    _check_probability("conflevel", conflevel)
    tail = (1 - conflevel) / 2

    def factors(size: Any) -> tuple[Any, Any]:  # noqa: ANN401 - a size, or an array of them
        """Return the lower and the upper limit of ``size`` observations, as multiples of the estimate."""
        df = np.asarray(size, dtype=float) - 1
        if samples == "two":
            return 1 / stats.f.isf(tail, df, df), 1 / stats.f.ppf(tail, df, df)
        return df / stats.chi2.isf(tail, df), df / stats.chi2.ppf(tail, df)

    def ratio(size: Any) -> Any:  # noqa: ANN401 - as ``factors``
        """Return the upper limit of ``size`` observations divided by the lower."""
        lower, upper = factors(size)
        return upper / lower

    if n is not None and limit_ratio is None:
        solved_for = "limit_ratio"
    elif limit_ratio is not None and n is None:
        solved_for = "n"
        wanted = limit_ratio
        n = _smallest_n(lambda size: bool(ratio(size) <= wanted), 2, f"a ratio of limits of {limit_ratio}")
    else:
        raise _none_or_all(n=n, limit_ratio=limit_ratio)
    lower, upper = factors(n)
    sizes = _curve_sizes(n, 2)
    return {
        "n": int(n),
        "n_total": int(n) * (2 if samples == "two" else 1),
        "limit_ratio": float(upper / lower),
        "solved_for": solved_for,
        "df": int(n) - 1,
        "lower_factor": float(lower),
        "upper_factor": float(upper),
        "std_dev_limit_ratio": float(np.sqrt(upper / lower)),
        "samples": samples,
        "conflevel": conflevel,
        "curve": [{"n": int(size), "limit_ratio": float(r)} for size, r in zip(sizes, ratio(sizes), strict=True)],
    }


def _count_interval_plan(
    interval: _CountInterval, n: int | None, assurance: float | None, half_width: float | None, **planned_at: float
) -> dict[str, Any]:
    """Solve the interval of a count for the one of ``n``, ``assurance`` and ``half_width`` that is ``None``."""
    if n is not None and half_width is not None and assurance is None:
        solved_for = "assurance"
    elif n is not None and assurance is not None and half_width is None:
        solved_for, half_width = "half_width", interval.kept_within(n, assurance)
    elif assurance is not None and half_width is not None and n is None:
        solved_for, n = "n", interval.smallest_n(half_width, assurance)
    else:
        raise _none_or_all(n=n, assurance=assurance, half_width=half_width)
    assurance = float(interval.reached(np.array([float(n)]), half_width)[0])
    return {
        "n": int(n),
        "assurance": assurance,
        "half_width": float(half_width),
        "solved_for": solved_for,
        "n_normal_approximation": math.ceil(
            stats.norm.isf(interval.tail) ** 2 * interval.spread(interval.value) / half_width**2
        ),
        **planned_at,
        "conflevel": interval.conflevel,
        "curve": [
            {"n": int(size), "half_width": interval.kept_within(int(size), assurance)} for size in _curve_sizes(n, 1)
        ],
    }


def proportion_interval_precision(
    n: int | None = None,
    assurance: float | None = None,
    half_width: float | None = None,
    *,
    proportion: float,
    conflevel: float = 0.95,
) -> dict[str, Any]:
    r"""Solve the exact interval of a proportion for its sample size, its half-width, or the assurance of that width.

    Leave one of ``n``, ``assurance`` and ``half_width`` as ``None``; it is found from the other two.

    Each unit either counts or does not, and the interval is the exact one of the count of
    :math:`n` units (Clopper and Pearson's): its limits are the proportions at which a count that
    low, or that high, has a probability of :math:`\alpha / 2`. How wide it is depends on the
    count the sample will give, so a width is planned for with an assurance: the probability,
    when the proportion is ``proportion``, of a count whose interval is no wider than asked.

    Parameters
    ----------
    n : int, optional
        The units in the sample.
    assurance : float, optional
        The probability that the interval comes out within ``half_width``.
    half_width : float, optional
        Half of the distance between the two limits of the interval, as a proportion: the margin
        of error. The limits are not the same distance from the estimate.
    proportion : float
        The proportion of units that count, which the sample is planned at. A proportion and the
        one it leaves, ``1 - proportion``, plan the same sample.
    conflevel : float, default 0.95
        The confidence level of the two-sided interval.

    Returns
    -------
    dict[str, Any]
        ``n``, ``assurance`` and ``half_width``, one of them solved for (``solved_for`` names it)
        and the others as given; ``n_normal_approximation``, the sample size of the normal
        formula; ``proportion`` and ``conflevel`` as given; and ``curve``, the half-width that a
        range of sample sizes stay within with that assurance, as a list of
        ``{"n": ..., "half_width": ...}``.

        A solved ``n`` is the smallest from which every larger sample size has the assurance too,
        and ``assurance`` is then the one it reaches. A solved ``half_width`` is the smallest
        that the interval stays within with the assurance: the half-width of one of the counts.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``assurance`` and ``half_width`` is ``None``; if a value is
        out of its range; or if no sample size up to :data:`MOST_OBSERVATIONS` is found to keep
        the assurance.

    Notes
    -----
    The normal formula of the textbooks, :math:`n = z_{1 - \alpha/2}^2 \, p (1 - p) / h^2`, gives
    the sample at which the interval of the normal approximation has a half-width of :math:`h`
    when the estimate comes out at :math:`p`. The exact interval is wider than that one, and the
    estimate comes out above :math:`p` as often as below, so the interval of that sample is wider
    than :math:`h` more often than not. The result gives the formula's sample size as
    ``n_normal_approximation``, to compare.

    The assurance does not rise steadily with the sample size. It falls with each unit until one
    more count comes within the half-width, so a sample size that has the assurance can be
    followed by one that lacks it. The sample size found here is past the last of those. That
    every larger one has the assurance is shown by a bound (Chernoff's), and every smaller one,
    down to the last that lacks it, is worked.

    The counts whose interval is within the half-width are taken to be those up to a largest
    one, from either end: the interval widens as the count moves to half of the units. That
    holds at each of the sample sizes and confidence levels it was tried at (every sample size
    to 400, and tails from 0.499 down to 1e-15); it is not proved here.

    At a proportion of one half the interval is at its widest at the counts most likely, so the
    assurance rises to 1 within a few units, and the assurance asked for changes the sample
    size little.

    One-sided limits are not offered.

    See Also
    --------
    process_improve.univariate.classical.proportion_interval : The interval, once the data are in.

    References
    ----------
    Clopper, C. J. and Pearson, E. S. (1934), "The use of confidence or fiducial limits
    illustrated in the case of the binomial", Biometrika 26(4), 404-413.

    Examples
    --------
    About one part in ten is defective. How many parts, for a 95% interval of that proportion
    that is within 0.05 on each side in nine studies of ten? The normal formula gives 139.

    >>> found = proportion_interval_precision(assurance=0.90, half_width=0.05, proportion=0.10)
    >>> found["n"], found["n_normal_approximation"], round(found["assurance"], 4)
    (193, 139, 0.9272)

    The assurance of 139 parts:

    >>> round(proportion_interval_precision(n=139, half_width=0.05, proportion=0.10)["assurance"], 4)
    0.2554

    The half-width that the interval of 500 parts stays within, in nine studies of ten:

    >>> round(proportion_interval_precision(n=500, assurance=0.90, proportion=0.10)["half_width"], 4)
    0.0293
    """
    _check_n_and_power(n, None, least=1)
    if assurance is not None:
        _check_probability("assurance", assurance)
    _check_positive(half_width=half_width)
    if half_width is not None and not half_width < 0.5:  # a half: no interval of a proportion is wider on a side
        raise ValueError(f"half_width must be below 0.5, as a proportion; got {half_width!r}.")
    _check_probability("proportion", proportion)
    _check_probability("conflevel", conflevel)
    interval = _ProportionInterval(min(proportion, 1 - proportion), conflevel)
    return _count_interval_plan(interval, n, assurance, half_width, proportion=proportion)


def rate_interval_precision(
    n: int | None = None,
    assurance: float | None = None,
    half_width: float | None = None,
    *,
    rate: float,
    conflevel: float = 0.95,
) -> dict[str, Any]:
    r"""Solve the exact interval of the rate of a count for its sample size, its half-width, or the assurance of it.

    Leave one of ``n``, ``assurance`` and ``half_width`` as ``None``; it is found from the other two.

    The count is of events that come at a steady rate, one independently of another, so the
    total of :math:`n` units is a Poisson count. The interval is the exact one of that total
    (Garwood's), divided by :math:`n`: its limits are the rates at which a total that low, or
    that high, has a probability of :math:`\alpha / 2`. How wide it is depends on the total the
    sample will give, so a width is planned for with an assurance: the probability, when the
    rate is ``rate``, of a total whose interval is no wider than asked.

    Parameters
    ----------
    n : int, optional
        The units in the sample: lengths, volumes, weeks.
    assurance : float, optional
        The probability that the interval comes out within ``half_width``.
    half_width : float, optional
        Half of the distance between the two limits of the interval, in the units of ``rate``:
        the margin of error. The limits are not the same distance from the estimate.
    rate : float
        The events in each unit, on average, which the sample is planned at.
    conflevel : float, default 0.95
        The confidence level of the two-sided interval.

    Returns
    -------
    dict[str, Any]
        ``n``, ``assurance`` and ``half_width``, one of them solved for (``solved_for`` names it)
        and the others as given; ``n_normal_approximation``, the sample size of the normal
        formula; ``rate`` and ``conflevel`` as given; and ``curve``, the half-width that a range
        of sample sizes stay within with that assurance, as a list of
        ``{"n": ..., "half_width": ...}``.

        A solved ``n`` is the smallest from which every larger sample size has the assurance too,
        and ``assurance`` is then the one it reaches. A solved ``half_width`` is the smallest
        that the interval stays within with the assurance: the half-width of one of the totals.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``assurance`` and ``half_width`` is ``None``; if a value is
        out of its range; or if no sample size up to :data:`MOST_OBSERVATIONS` is found to keep
        the assurance.

    Notes
    -----
    The normal formula, :math:`n = z_{1 - \alpha/2}^2 \, \lambda / h^2`, gives the sample at
    which the interval of the normal approximation has a half-width of :math:`h` when the
    estimate comes out at :math:`\lambda`. The exact interval is wider than that one, and the
    interval of that sample is wider than :math:`h` more often than not. The result gives the
    formula's sample size as ``n_normal_approximation``, to compare.

    The assurance does not rise steadily with the sample size. The interval is within the
    half-width for a total up to a largest one; the assurance falls with each unit until one
    more total comes within, so a sample size that has the assurance can be followed by one
    that lacks it. The sample size found here is past the last of those. That every larger one
    has the assurance is shown by a bound (Chernoff's), and each smaller one that can be the
    last to lack it is worked.

    The plan depends on the units only through the events expected: a rate for each metre with
    ``n`` in metres plans the same interval as a rate for each kilometre with ``n`` in
    kilometres, and its half-width is in the same units as the rate. ``n`` is a whole number,
    so choose a unit small enough.

    Counts that are more variable than Poisson, as when defects come in clusters, have a wider
    interval than this one. One-sided limits are not offered.

    See Also
    --------
    process_improve.univariate.classical.rate_interval : The interval, once the data are in.

    References
    ----------
    Garwood, F. (1936), "Fiducial limits for the Poisson distribution", Biometrika 28(3-4),
    437-442.

    Examples
    --------
    A film has about 2 defects in each metre. How many metres, for a 95% interval of that rate
    that is within 0.25 on each side in nine studies of ten? The normal formula gives 123.

    >>> found = rate_interval_precision(assurance=0.90, half_width=0.25, rate=2)
    >>> found["n"], found["n_normal_approximation"], round(found["assurance"], 4)
    (137, 123, 0.9117)

    The assurance of 123 metres:

    >>> round(rate_interval_precision(n=123, half_width=0.25, rate=2)["assurance"], 4)
    0.2965

    The half-width that the interval of 50 metres stays within, in nine studies of ten:

    >>> round(rate_interval_precision(n=50, assurance=0.90, rate=2)["half_width"], 4)
    0.4273
    """
    _check_n_and_power(n, None, least=1)
    if assurance is not None:
        _check_probability("assurance", assurance)
    _check_positive(half_width=half_width, rate=rate)
    _check_probability("conflevel", conflevel)
    return _count_interval_plan(_RateInterval(float(rate), conflevel), n, assurance, half_width, rate=rate)


def _check_demonstration(failures: int, conflevel: float | None, **positive: float | None) -> None:
    """Refuse failures that are not a whole number from 0, a level outside (0, 1), and a value that is not positive."""
    if not (isinstance(failures, numbers.Integral) and failures >= 0):
        raise ValueError(f"failures must be a whole number of at least 0; got {failures!r}.")
    if conflevel is not None:
        _check_probability("conflevel", conflevel)
    _check_positive(**positive)


def reliability_demonstration(
    n: int | None = None,
    conflevel: float | None = None,
    reliability: float | None = None,
    *,
    failures: int = 0,
    lives: float | None = 1.0,
    shape: float = 1.0,
) -> dict[str, Any]:
    r"""Solve a reliability demonstration test for its units, its confidence, the reliability it shows, or its length.

    Leave one of ``n``, ``conflevel`` and ``reliability`` as ``None``; it is found from the other two.
    Or give all three and ``lives=None``: the length of each unit's test is found.

    ``n`` units go on test, and the test is passed when at most ``failures`` of them fail. A
    passed test shows, with confidence :math:`C` (``conflevel``), that the reliability is at
    least :math:`R` (``reliability``): were it any lower, the test would be passed with a
    probability below :math:`1 - C`. The number that fail is binomial, so with no failures allowed
    :math:`n = \ln(1 - C) / \ln R`, rounded up: the success-run plan.

    Parameters
    ----------
    n : int, optional
        The units on test; more than ``failures``.
    conflevel : float, optional
        The confidence with which a passed test shows the reliability.
    reliability : float, optional
        The reliability to show: the probability that a unit survives one life.
    failures : int, default 0
        The failures a passed test may have.
    lives : float, optional, default 1.0
        The length of each unit's test, in lives: multiples of the time at which the reliability
        is stated. Any value but 1 takes the times to failure to follow a Weibull distribution.
        Pass ``None``, with ``n``, ``conflevel`` and ``reliability`` given, to have it solved for.
    shape : float, default 1.0
        The shape of that Weibull distribution, known from past tests; 1 is the exponential
        distribution. A unit survives its test with probability
        :math:`R^{\text{lives}^{\text{shape}}}`. It has no effect when ``lives`` is 1, and the
        plan then assumes no distribution.

    Returns
    -------
    dict[str, Any]
        ``n``, ``conflevel``, ``reliability`` and ``lives``, one of them solved for
        (``solved_for`` names it) and the others as given; ``failures`` and ``shape`` as given;
        ``survival_on_test``, the probability that a unit of that reliability survives its test;
        and ``curve``, the probability of passing at a range of true reliabilities, as a list of
        ``{"reliability": ..., "pass_probability": ...}``, from the reliability shown to the one
        at which the test is passed 99 times in 100.

        A solved ``n`` is the smallest that reaches the confidence asked for, and ``conflevel``
        is then the confidence it reaches. A solved ``reliability`` is the highest that the test
        shows with that confidence: the lower confidence limit of Clopper and Pearson, when the
        test is just passed. A solved ``lives`` is the shortest test of that many units that
        shows the reliability, and it reaches the confidence exactly.

    Raises
    ------
    ValueError
        If not exactly one of ``n``, ``conflevel``, ``reliability`` and ``lives`` is ``None``; if
        a value is out of its range; or if no number of units up to :data:`MOST_OBSERVATIONS`
        reaches the confidence.

    Notes
    -----
    ``curve`` shows what the test asks of the units. A test with no failures allowed is the
    shortest, and units that just have the reliability to show pass it with a probability of
    only :math:`1 - C`; units must be far better than that to pass it often. Allowing
    failures takes more units and passes good ones more often.

    A longer test of fewer units rests on the shape: with a shape above 1, units wear out, and
    ``lives`` above 1 counts for more than its length.

    Examples
    --------
    How many units, with none failing, show a reliability of 0.95 with a confidence of 0.90?

    >>> found = reliability_demonstration(conflevel=0.90, reliability=0.95)
    >>> found["n"], round(found["conflevel"], 4)
    (45, 0.9006)

    With one failure allowed:

    >>> reliability_demonstration(conflevel=0.90, reliability=0.95, failures=1)["n"]
    77

    Twelve units, each tested for two lives, with times to failure known to follow a Weibull
    distribution of shape 2: no failure shows the same.

    >>> found = reliability_demonstration(n=12, conflevel=0.90, lives=2.0, shape=2.0)
    >>> round(found["reliability"], 4)
    0.9532

    Only ten units are at hand. How long must each run, with none failing, to show 0.95?

    >>> found = reliability_demonstration(n=10, conflevel=0.90, reliability=0.95, lives=None, shape=2.0)
    >>> round(found["lives"], 3)
    2.119
    """
    _check_demonstration(failures, conflevel, lives=lives, shape=shape)
    if n is not None and not (isinstance(n, numbers.Integral) and n > failures):
        raise ValueError(f"n must be a whole number above failures ({failures}); got {n!r}.")
    if reliability is not None:
        _check_probability("reliability", reliability)

    def confidence(size: Any, reliability: Any, exponent: float) -> Any:  # noqa: ANN401 - numbers, or arrays of them
        """Return the probability that more than ``failures`` of ``size`` units fail on test."""
        return stats.binom.sf(failures, size, -np.expm1(exponent * np.log(reliability)))

    if n is not None and conflevel is not None and reliability is not None and lives is None:
        solved_for = "lives"
        # The units that fail on test are at most this fraction, with that confidence; the test is as long as
        # it takes units of the reliability to show to fail that often. ``log1p`` keeps a small fraction exact.
        fail_on_test = stats.beta.ppf(conflevel, failures + 1, n - failures)
        lives = float((math.log1p(-fail_on_test) / math.log(reliability)) ** (1 / shape))
    elif lives is None:
        raise _none_or_all(n=n, conflevel=conflevel, reliability=reliability, lives=lives)
    elif n is not None and reliability is not None and conflevel is None:
        solved_for = "conflevel"
        conflevel = float(confidence(n, reliability, lives**shape))
    elif n is not None and conflevel is not None and reliability is None:
        solved_for = "reliability"
        reliability = float(stats.beta.ppf(1 - conflevel, n - failures, failures + 1) ** (lives**-shape))
    elif conflevel is not None and reliability is not None and n is None:
        solved_for = "n"
        wanted, shown, on_test = conflevel, reliability, lives**shape
        n = _smallest_n(
            lambda size: bool(confidence(size, shown, on_test) >= wanted), failures + 1, f"a confidence of {conflevel}"
        )
        conflevel = float(confidence(n, shown, on_test))
    else:
        raise _none_or_all(n=n, conflevel=conflevel, reliability=reliability, lives=lives)
    exponent = lives**shape
    passed_nearly_always = stats.beta.ppf(_NEARLY_ALWAYS, n - failures, failures + 1) ** (1 / exponent)
    # Evenly spaced in the logarithm of the unreliability, which is where the curve bends.
    true = 1 - np.geomspace(1 - reliability, min(1 - reliability, 1 - passed_nearly_always), _CURVE_POINTS)
    return {
        "n": int(n),
        "conflevel": conflevel,
        "reliability": float(reliability),
        "solved_for": solved_for,
        "failures": int(failures),
        "lives": lives,
        "shape": shape,
        "survival_on_test": float(reliability**exponent),
        "curve": [
            {"reliability": float(r), "pass_probability": float(p)}
            for r, p in zip(true, 1 - confidence(n, true, exponent), strict=True)
        ],
    }


def mtbf_demonstration(
    test_time: float | None = None,
    conflevel: float | None = None,
    mtbf: float | None = None,
    *,
    failures: int = 0,
) -> dict[str, Any]:
    r"""Solve a test of a mean time between failures for its length, its confidence, or the mean it shows.

    Leave one of ``test_time``, ``conflevel`` and ``mtbf`` as ``None``; it is found from the other two.

    Equipment runs for ``test_time`` in all, each failure repaired, and the test is passed when at
    most ``failures`` occur. With a constant failure rate their number is Poisson, with a mean of
    the test time over the mean time between failures. A passed test then shows, with confidence
    ``conflevel``, a mean time between failures of at least ``mtbf``, and the three are tied by
    :math:`T = M \chi^2_{C;\,2(r + 1)} / 2`, with the chi-square quantile at the confidence.

    Parameters
    ----------
    test_time : float, optional
        The time on test, of all the equipment together: ten machines for 100 hours are 1000 hours.
    conflevel : float, optional
        The confidence with which a passed test shows the mean time between failures.
    mtbf : float, optional
        The mean time between failures to show, in the units of ``test_time``.
    failures : int, default 0
        The failures a passed test may have.

    Returns
    -------
    dict[str, Any]
        ``test_time``, ``conflevel`` and ``mtbf``, one of them solved for (``solved_for`` names
        it) and the others as given; ``failures`` as given; ``factor``, the test time over the
        mean time between failures; and ``curve``, the probability of passing at a range of true
        means, as a list of ``{"mtbf": ..., "pass_probability": ...}``, from the mean shown to
        the one at which the test is passed 99 times in 100.

    Raises
    ------
    ValueError
        If not exactly one of ``test_time``, ``conflevel`` and ``mtbf`` is ``None``, or if a value
        is out of its range.

    Notes
    -----
    A test with no failures allowed is the shortest, and ``curve`` shows its price: equipment
    whose mean is several times the one to show still fails it often. A constant failure rate
    is the assumption that lets ten machines for 100 hours stand for one machine for 1000.

    Examples
    --------
    A mean time between failures of 200 hours, at a confidence of 0.90, with up to four failures
    allowed, takes 1598 hours; with none allowed, 460 (NIST e-Handbook, section 8.3.1.1).

    >>> round(mtbf_demonstration(conflevel=0.90, mtbf=200, failures=4)["test_time"], 1)
    1598.7
    >>> found = mtbf_demonstration(conflevel=0.90, mtbf=200)
    >>> round(found["test_time"], 1), round(found["factor"], 2)
    (460.5, 2.3)

    What 1300 hours with one failure allowed show, at a confidence of 0.80:

    >>> round(mtbf_demonstration(test_time=1300, conflevel=0.80, failures=1)["mtbf"], 1)
    434.2
    """
    _check_demonstration(failures, conflevel, test_time=test_time, mtbf=mtbf)
    df = 2 * (failures + 1)
    if test_time is not None and mtbf is not None and conflevel is None:
        solved_for = "conflevel"
        conflevel = float(stats.chi2.cdf(2 * test_time / mtbf, df))
    elif test_time is not None and conflevel is not None and mtbf is None:
        solved_for = "mtbf"
        mtbf = float(2 * test_time / stats.chi2.ppf(conflevel, df))
    elif conflevel is not None and mtbf is not None and test_time is None:
        solved_for = "test_time"
        test_time = float(mtbf * stats.chi2.ppf(conflevel, df) / 2)
    else:
        raise _none_or_all(test_time=test_time, conflevel=conflevel, mtbf=mtbf)
    passed_nearly_always = 2 * test_time / stats.chi2.ppf(1 - _NEARLY_ALWAYS, df)
    true = np.geomspace(mtbf, max(mtbf, passed_nearly_always), _CURVE_POINTS)
    return {
        "test_time": float(test_time),
        "conflevel": conflevel,
        "mtbf": float(mtbf),
        "solved_for": solved_for,
        "failures": int(failures),
        "factor": float(test_time / mtbf),
        "curve": [
            {"mtbf": float(m), "pass_probability": float(p)}
            for m, p in zip(true, stats.chi2.sf(2 * test_time / true, df), strict=True)
        ],
    }
