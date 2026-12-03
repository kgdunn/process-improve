# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Sample size and power: how many observations a test needs, worked before the data exist.

A function here describes one family of tests. It takes the sample size, the power and the size of
the effect, and solves for the one left as ``None``. The power is that of the test itself, from the
noncentral distribution of its statistic, not from a normal approximation, so it is the fraction
of studies of that size in which the test will reject. Each result carries the power against the
sample size as well, for a plot.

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
from typing import Any

import numpy as np
from scipy import optimize, stats

from process_improve.univariate.classical import ALTERNATIVES
from process_improve.univariate.metrics import _check_probability

#: What a test of means compares: one sample with a stated value, two independent samples, or pairs.
SAMPLES = ("one", "two", "paired")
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
class _TTest:
    """A t-test of means: the standard deviation, the samples it compares (1 or 2), its alternative and level."""

    sigma: float
    n_samples: int
    alternative: str
    alpha: float

    def parts(self, n: Any, difference: float) -> tuple[Any, Any, Any]:  # noqa: ANN401 - a size, or an array of them
        """Return the degrees of freedom, the noncentrality and the critical value at ``n`` in each sample."""
        df = self.n_samples * (n - 1)
        tail = self.alpha / 2 if self.alternative == "two-sided" else self.alpha
        return df, difference / self.sigma * np.sqrt(n / self.n_samples), stats.t.ppf(1 - tail, df)

    def power(self, n: Any, difference: float) -> Any:  # noqa: ANN401 - as ``parts``
        """Return the probability that the statistic falls beyond the critical value."""
        df, noncentrality, critical = self.parts(np.asarray(n, dtype=float), difference)
        upper = stats.nct.sf(critical, df, noncentrality)
        # The lower tail by symmetry: scipy's own is NaN far below the noncentrality.
        lower = stats.nct.sf(critical, df, -noncentrality)
        return {"two-sided": upper + lower, "greater": upper, "less": lower}[self.alternative]

    def smallest_n(self, power: float, difference: float) -> int:
        """Return the fewest observations in each sample that detect ``difference`` with ``power``."""
        side = -1.0 if self.alternative == "less" else 1.0
        if difference == 0 or (self.alternative != "two-sided" and difference * side < 0):
            raise ValueError(
                f"No sample size detects a difference of {difference!r} with alternative={self.alternative!r}: "
                "the difference must be other than zero, and on the side the test looks at."
            )
        return _smallest_n(lambda n: bool(self.power(n, difference) >= power), 2, f"a power of {power}")

    def smallest_difference(self, n: int, power: float) -> float:
        """Return the difference, smallest in size, that ``n`` observations in each sample detect with ``power``."""
        if not power > self.alpha:
            raise ValueError(f"power must be above alpha ({self.alpha}), which the test reaches with no difference.")
        side = -1.0 if self.alternative == "less" else 1.0
        high = self.sigma
        while self.power(n, side * high) < power:
            high *= 2
        size = optimize.brentq(lambda d: self.power(n, side * d) - power, 0.0, high, xtol=1e-13 * self.sigma)
        return side * float(size)


def _check_mean_test(n: int | None, power: float | None, difference: float | None, sigma: float) -> None:
    """Refuse a sample size, a power, a difference or a standard deviation that is out of its range."""
    if n is not None and not (isinstance(n, numbers.Integral) and n >= 2):
        raise ValueError(f"n must be a whole number of at least 2; got {n!r}.")
    if power is not None:
        _check_probability("power", power)
    if difference is not None and not math.isfinite(difference):
        raise ValueError(f"difference must be a finite number; got {difference!r}.")
    if not (sigma > 0 and math.isfinite(sigma)):
        raise ValueError(f"sigma must be positive; got {sigma!r}.")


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
    _check_mean_test(n, power, difference, sigma)
    if samples not in SAMPLES:
        raise ValueError(f"samples must be one of {SAMPLES}; got {samples!r}.")
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}; got {alternative!r}.")
    _check_probability("alpha", alpha)
    test = _TTest(sigma, 2 if samples == "two" else 1, alternative, alpha)
    if n is not None and difference is not None and power is None:
        solved_for = "power"
    elif n is not None and power is not None and difference is None:
        solved_for, difference = "difference", test.smallest_difference(n, power)
    elif power is not None and difference is not None and n is None:
        solved_for, n = "n", test.smallest_n(power, difference)
    else:
        raise ValueError(
            "Leave exactly one of n, power and difference as None, to be solved for; "
            f"got n={n!r}, power={power!r}, difference={difference!r}."
        )
    df, noncentrality, critical = test.parts(n, difference)
    sizes = _curve_sizes(n, 2)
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
        "curve": [{"n": int(m), "power": float(p)} for m, p in zip(sizes, test.power(sizes, difference), strict=True)],
    }
