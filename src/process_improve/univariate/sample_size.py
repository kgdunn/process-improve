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

An exact test of counts is planned by :func:`rate_test_power`: the rate of events in one sample
against a stated rate, or in two samples against each other. Its power does not rise steadily with
the sample size, so the sample size it finds is the one from which every larger one has the power.

Two plan a confidence interval instead of a test: :func:`mean_interval_precision` the sample size
at which the interval of a mean is as narrow as asked, with a stated probability, and
:func:`variance_interval_precision` the sample size at which the limits of a variance are within a
stated ratio of each other.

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
class _RateTest(_Test):
    """An exact test of the rate of a Poisson count; its effect is the rate, which the null hypothesis puts at another.

    One sample is tested by its count, which is Poisson. Two are tested by the count of the second
    among the events of both, which is binomial with a proportion of one half when the rates are equal.
    """

    reference_rate: float
    effect: ClassVar[str] = "rate"
    least_n: ClassVar[int] = 1
    at_alpha: ClassVar[str] = "the most the test reaches when the rate is the reference rate"

    @property
    def no_effect(self) -> float:
        """The rate of the null hypothesis."""
        return self.reference_rate

    def rejected(self, true: Any, from_count: Any, to_count: Any) -> Any:  # noqa: ANN401 - a distribution, counts
        """Return the probability, under ``true``, of ``from_count`` or more, or of ``to_count`` or fewer."""
        above = true.sf(from_count - 1) if self.alternative != "less" else 0.0
        return above + (true.cdf(to_count) if self.alternative != "greater" else 0.0)

    def at_events(self, events: Any, effect: float) -> Any:  # noqa: ANN401 - counts, and a power for each
        """Return the power of the test of two samples, given the number of events in both.

        The null distribution is symmetric, so the counts that are significant below mirror those above.
        """
        from_count = _reject_from(stats.binom(events, 0.5), self.tail)
        true = stats.binom(events, effect / (self.reference_rate + effect))
        return self.rejected(true, from_count, events - from_count)

    def of_two(self, sizes: np.ndarray, effect: float) -> np.ndarray:
        """Return the power with two samples of each of ``sizes``, which are near each other.

        The events in both are Poisson, so the power is the mean of :meth:`at_events` over their number.
        """
        means = sizes * (self.reference_rate + effect)
        events = _likely_counts(float(means.min()), float(means.max()))
        return stats.poisson.pmf(events, means[:, None]) @ self.at_events(events, effect)

    def power(self, n: Any, effect: float) -> Any:  # noqa: ANN401 - a size, or an array of them
        """Return the probability that the count, or the pair of counts, is significant."""
        sizes = np.asarray(n, dtype=float)
        if self.n_samples == 1:
            null = stats.poisson(sizes * self.reference_rate)
            from_count = _reject_from(null, self.tail) if self.alternative != "less" else None
            to_count = _reject_to(null, self.tail) if self.alternative != "greater" else None
            return self.rejected(stats.poisson(sizes * effect), from_count, to_count)
        if sizes.ndim:
            return np.array([self.power(size, effect) for size in sizes])
        return float(self.of_two(sizes.reshape(1), effect)[0])

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the rate, nearest to the reference rate, that ``n`` units in each sample detect with ``power``."""
        low, high = (0.0, self.reference_rate) if self.side < 0 else (self.reference_rate, 2 * self.reference_rate)
        if self.side < 0 and self.power(n, 0.0) < power:
            raise ValueError(
                f"No rate below reference_rate={self.reference_rate!r} is detected with a power of {power} "
                f"by n={n!r}: a count of zero is significant too seldom, or never."
            )
        while self.side > 0 and self.power(n, high) < power:
            high *= 2
        return float(
            optimize.brentq(lambda rate: self.power(n, rate) - power, low, high, xtol=1e-13 * self.reference_rate)
        )

    def smallest_n(self, effect: float, power: float) -> int:
        """Return the smallest number of units from which every larger number has ``power``.

        The power of a test of counts falls each time the count it takes to reject moves up by
        one, so a number that has the power can be followed by one that lacks it. A number from
        which all have it is found first, by a bound; the search then runs down from it to the
        last number that lacks the power.
        """
        wanted = f"a power of {power}"
        if self.n_samples == 1:
            top = _kept_by(_poisson_divergence, self.reference_rate, effect, self.tail, power)
            if top > 3 * MOST_OBSERVATIONS:  # the search would be longer than it is worth
                raise ValueError(f"No sample size up to {MOST_OBSERVATIONS:,} was found to keep {wanted}.")
            at_once = _AT_ONCE
        else:
            # A power above the one asked for, which the test has given any number of events from a bound on.
            surely = 1 - (1 - power) / 2
            proportion, both = effect / (self.reference_rate + effect), self.reference_rate + effect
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
        reached = self.power if self.n_samples == 1 else self.of_two
        n = _kept_from(lambda sizes: reached(sizes.astype(float), effect) >= power, top, 1, at_once)
        if n > MOST_OBSERVATIONS:
            raise ValueError(f"No sample size up to {MOST_OBSERVATIONS:,} was found to keep {wanted}.")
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
    n, rate, solved_for = test.solve(n, power, rate)
    null = stats.poisson(n * reference_rate)
    above = int(_reject_from(null, test.tail)) if samples == "one" and alternative != "less" else None
    below = int(_reject_to(null, test.tail)) if samples == "one" and alternative != "greater" else None
    return {
        "n": int(n),
        "n_total": int(n) * test.n_samples,
        "power": float(test.power(n, rate)),
        "rate": float(rate),
        "solved_for": solved_for,
        "alpha_reached": float(test.power(n, reference_rate)),
        "reject_at_least": above,
        "reject_at_most": None if below is None or below < 0 else below,
        "reference_rate": reference_rate,
        "samples": samples,
        "alternative": alternative,
        "alpha": alpha,
        "curve": test.curve(n, rate),
    }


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
