# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Sample size and power: how many observations a test needs, worked before the data exist.

A function here describes one family of tests: :func:`mean_test_power` the t-tests of means, and
:func:`variance_test_power` the chi-square and F tests of variances. It takes the sample size, the
power and the size of the effect, and solves for the one left as ``None``. The power is that of the
test itself, from the distribution of its statistic when the effect is there, not from a normal
approximation, so it is the fraction of studies of that size in which the test will reject. Each
result carries the power against the sample size as well, for a plot.

Unless ``samples`` says otherwise, a function compares two samples of ``n`` observations each.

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
from scipy import optimize, stats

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
    #: The effect at which the null hypothesis holds.
    no_effect: ClassVar[float]

    @property
    def tail(self) -> float:
        """The probability beyond each critical value when there is no effect."""
        return self.alpha / 2 if self.alternative == "two-sided" else self.alpha

    @property
    def side(self) -> float:
        """Minus one for a test that looks below the null value, and one for the others."""
        return -1.0 if self.alternative == "less" else 1.0

    def power(self, n: Any, effect: float) -> Any:  # noqa: ANN401 - a size, or an array of them
        """Return the probability that the test rejects, with ``n`` observations in each sample."""
        raise NotImplementedError

    def smallest_effect(self, n: int, power: float) -> float:
        """Return the effect, nearest to none, that ``n`` observations in each sample detect with ``power``."""
        raise NotImplementedError

    def solve(self, n: int | None, power: float | None, effect: float | None) -> tuple[int, float, str]:
        """Return the sample size and the effect, one of them found if it was ``None``, and what was solved for."""
        if n is not None and effect is not None and power is None:
            return n, effect, "power"
        if n is not None and power is not None and effect is None:
            if not power > self.alpha:
                raise ValueError(f"power must be above alpha ({self.alpha}), which the test reaches with no effect.")
            return n, self.smallest_effect(n, power), self.effect
        if power is not None and effect is not None and n is None:
            beyond = (effect - self.no_effect) * self.side
            if beyond == 0 or (self.alternative != "two-sided" and beyond < 0):
                raise ValueError(
                    f"No sample size detects {self.effect}={effect!r} with alternative={self.alternative!r}: "
                    f"it must differ from {self.no_effect:g}, on the side the test looks at."
                )
            return (
                _smallest_n(lambda size: bool(self.power(size, effect) >= power), 2, f"a power of {power}"),
                effect,
                "n",
            )
        raise ValueError(
            f"Leave exactly one of n, power and {self.effect} as None, to be solved for; "
            f"got n={n!r}, power={power!r}, {self.effect}={effect!r}."
        )

    def curve(self, n: int, effect: float) -> list[dict[str, float]]:
        """Return the power at a range of sample sizes, ``n`` among them."""
        sizes = _curve_sizes(n, 2)
        return [{"n": int(size), "power": float(p)} for size, p in zip(sizes, self.power(sizes, effect), strict=True)]


@dataclass(frozen=True)
class _TTest(_Test):
    """A t-test of means, of observations with standard deviation ``sigma``; its effect is a difference."""

    sigma: float
    effect: ClassVar[str] = "difference"
    no_effect: ClassVar[float] = 0.0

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
    no_effect: ClassVar[float] = 1.0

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


def _check_n_and_power(n: int | None, power: float | None) -> None:
    """Refuse a sample size that is not a whole number of two or more, and a power outside (0, 1)."""
    if n is not None and not (isinstance(n, numbers.Integral) and n >= 2):
        raise ValueError(f"n must be a whole number of at least 2; got {n!r}.")
    if power is not None:
        _check_probability("power", power)


def _check_choices(samples: str, allowed: tuple[str, ...], alternative: str, alpha: float) -> None:
    """Refuse a kind of sample or an alternative that is not offered, and a level outside (0, 1)."""
    if samples not in allowed:
        raise ValueError(f"samples must be one of {allowed}; got {samples!r}.")
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}; got {alternative!r}.")
    _check_probability("alpha", alpha)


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
        reaches the power; or if the power asked of a difference is not above ``alpha``, which
        the test reaches with no difference at all.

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
    if difference is not None and not math.isfinite(difference):
        raise ValueError(f"difference must be a finite number; got {difference!r}.")
    if not (sigma > 0 and math.isfinite(sigma)):
        raise ValueError(f"sigma must be positive; got {sigma!r}.")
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
        the power; or if the power asked of a ratio is not above ``alpha``.

    Notes
    -----
    Both tests rest on normal observations, far more than a t-test of means does: with heavier
    tails they reject more often than ``alpha`` however large the sample.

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
