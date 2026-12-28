# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Classical tests and the percentage points of their distributions.

The percentage points take a cumulative probability ``p`` first, as
:func:`~process_improve.univariate.metrics.t_value` does, so the
upper 5% point of :math:`F` on 3 and 16 degrees of freedom, :math:`F_{0.05,3,16}` in most tables,
is ``f_value(0.95, 3, 16)``. Hartley's :math:`F_{max}`, the largest of several variances over the
smallest, has its distribution function, :func:`fmax_cdf`, beside its points, :func:`fmax_value`.

The tests are the ones a first course in designed experiments uses before any model is fitted:
a mean against a stated value, by :math:`t` or with :math:`\sigma` known by :math:`z`; two groups by
Wilcoxon's rank sum; and two groups, or pairs, by a randomization test that enumerates every way
the labels could have fallen, which is what Fisher's argument for randomization rests on. Several
groups are compared by the Kruskal-Wallis test, and their variances by Bartlett's test; a variance
has its chi-square interval, and a proportion and a rate their exact ones. The power of the
one-way analysis of variance, and the smallest number of runs a group needs to reach a stated
power, are worked from the noncentral :math:`F`.
The autocorrelation of a record in time order says whether its observations can be treated as
independent.

Examples
--------
>>> from process_improve.univariate.classical import f_value, randomization_test
>>> round(f_value(0.95, 3, 16), 4)
3.2389
>>> found = randomization_test([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
>>> found["n_arrangements"], found["n_at_least"], round(found["p_value"], 3)
(20, 1, 0.05)
"""

from __future__ import annotations

import itertools
import math
import numbers
import warnings
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from scipy import integrate, optimize, special, stats

from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.univariate.metrics import _check_probability

ALTERNATIVES = ("two-sided", "greater", "less")
#: Beyond this many arrangements, a randomization test samples them instead of enumerating them all.
MOST_ARRANGEMENTS = 2_000_000
#: The values in one block of arrangements: 8 MB of them, so the memory a test takes does not grow with the groups.
_BLOCK_VALUES = 2**20
_TIES = 1e-9


def f_value(p: float, df1: float, df2: float) -> float:
    """Return the point of the F distribution on ``df1`` and ``df2`` degrees of freedom below which ``p`` lies."""
    return float(stats.f.ppf(p, df1, df2))


def chi2_value(p: float, df: float) -> float:
    """Return the point of the chi-squared distribution on ``df`` degrees of freedom below which ``p`` lies."""
    return float(stats.chi2.ppf(p, df))


def z_value(p: float) -> float:
    """Return the point of the standard normal distribution below which ``p`` lies."""
    return float(stats.norm.ppf(p))


def studentized_range_value(p: float, k: int, df: float) -> float:
    r"""Return the point of the studentized range of ``k`` means on ``df`` degrees of freedom below which ``p`` lies.

    Tukey's critical difference between two of ``k`` means of ``n`` observations each is this point,
    at ``p`` = 0.95 for 95%, times :math:`\sqrt{MS_E / n}`.
    """
    return float(stats.studentized_range.ppf(p, k, df))


def z_value_cdf(z: float) -> float:
    """Return the probability that a standard normal variable lies below ``z``: the inverse of :func:`z_value`."""
    return float(stats.norm.cdf(z))


def fmax_cdf(c: float, k: int, df: float) -> float:
    r"""Return the probability that Hartley's :math:`F_{max}` of ``k`` variances, on ``df`` each, is below ``c``.

    :math:`F_{max}` is the largest of ``k`` independent estimates of one variance over the
    smallest, each on ``df`` degrees of freedom (Hartley, 1950). With :math:`f` and :math:`F` the
    density and distribution function of :math:`\chi^2_{df}`, put the smallest at :math:`x` and
    the other ``k - 1`` between :math:`x` and :math:`cx`:

    .. math:: P(F_{max} < c) = k \int_0^\infty f(x) \left[F(cx) - F(x)\right]^{k-1} dx.

    The integral is taken over :math:`\log x`, where the integrand is smooth at every ``df``, with
    the two places it moves marked for the quadrature: the median of :math:`\chi^2_{df}`, and that
    median over ``c``. For ``k = 2`` it is :math:`P(1/c < F_{df,df} < c)`, which it gives to
    :math:`10^{-12}` or better for ``df`` up to a million.

    Parameters
    ----------
    c : float
        The ratio of the largest variance to the smallest.
    k : int
        The number of variances, at least 2.
    df : float
        The degrees of freedom of each, at least 1.

    Returns
    -------
    float
        The probability, 0 for ``c`` of 1 or less.

    Examples
    --------
    Box and Draper's (2007) Table 6A.1 at ``k = 2`` and ``G = 3``: :math:`y_1^2 / y_2^2` and its
    inverse both below :math:`G^4` for two standard normal :math:`y`, on one degree of freedom each.

    >>> round(fmax_cdf(3**4, 2, 1), 4)
    0.8591
    """
    _check_fmax(k, df)
    c, df = float(c), float(df)  # a float32 input would otherwise carry the whole integral in float32
    if math.isnan(c):
        raise ValueError("c must be a number; got NaN.")
    if c <= 1:
        return 0.0
    half, log_df = df / 2, math.log(df)
    log_scale = _chi2_log_scale(half)

    def integrand(log_x: float) -> float:  # the density of the smallest at x, times x for the change to log x
        x, s = math.exp(log_x), log_x - log_df
        inside = special.chdtrc(df, x) - special.chdtrc(df, c * x)
        return math.exp(log_scale - half * (math.expm1(s) - s)) * inside ** (k - 1)

    low, high = math.log(stats.chi2.ppf(1e-17, df)), math.log(stats.chi2.isf(1e-17, df))  # all but 1e-16 of it
    median = math.log(stats.chi2.median(df))
    moves = sorted({min(max(point, low), high) for point in (median, median - math.log(c))} - {low, high})
    with warnings.catch_warnings():
        if c - 1 < 1e-9:  # F(cx) - F(x) is then mostly rounding and quad warns, but the result is within 1e-13
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
        found = integrate.quad(integrand, low, high, points=moves, limit=500, epsabs=1e-13 / k, epsrel=1e-11)[0]
    return float(min(k * found, 1.0))


def _chi2_log_scale(half: float) -> float:
    r"""Return :math:`h \log h - h - \log\Gamma(h)`, with :math:`h` half the degrees of freedom.

    The log of :math:`x f(x)` for the density :math:`f` of :math:`\chi^2_{2h}` is this less
    :math:`h(e^s - 1 - s)`, with :math:`s = \log(x / 2h)`. Its terms are of the size of :math:`h`
    and it is of the size of :math:`\log h`, so for large :math:`h` it is taken from Stirling's
    series instead, whose next term is below :math:`2 \times 10^{-15}` from :math:`h = 20`.
    """
    if half < 20:
        return half * math.log(half) - half - float(special.gammaln(half))
    square = half * half
    series = (1 / 12 - (1 / 360 - (1 / 1260 - 1 / (1680 * square)) / square) / square) / half
    return 0.5 * math.log(half / (2 * math.pi)) - series


def fmax_value(p: float, k: int, df: float) -> float:
    r"""Return the point of Hartley's :math:`F_{max}` below which ``p`` lies: the inverse of :func:`fmax_cdf`.

    The test of ``k`` variances, each on ``df`` degrees of freedom, rejects their equality at 5%
    when the largest over the smallest exceeds ``fmax_value(0.95, k, df)``. For ``k = 2`` this is
    ``f_value(1 - (1 - p) / 2, df, df)``, the two-sided F test.

    Parameters
    ----------
    p : float
        The cumulative probability, 0.95 for a 5% test.
    k : int
        The number of variances, at least 2.
    df : float
        The degrees of freedom of each, at least 1.

    Returns
    -------
    float
        The point ``c`` with ``fmax_cdf(c, k, df) == p``.

    Raises
    ------
    ValueError
        For ``p`` outside (0, 1 - 1e-10], ``k`` below 2, or ``df`` below 1 or infinite.

    Examples
    --------
    >>> round(fmax_value(0.95, 4, 10), 2)
    5.67
    """
    _check_probability("p", p)
    _check_fmax(k, df)
    p, df = float(p), float(df)
    if p > 1 - 1e-10:  # fmax_cdf is good to about 1e-12, so a point further out is not placed reliably
        raise ValueError(f"p must be at most 1 - 1e-10 for the point to be placed reliably; got {p}.")
    high = 1.0  # the root is sought in log(c), which spans many decades at df = 1
    while fmax_cdf(math.exp(high), k, df) < p:
        high *= 2
        if high > 512:  # c beyond 1e222: fmax_cdf has not reached p where it should be 1 to rounding
            raise ValueError(f"No point of F_max with k = {k} and df = {df} was found with probability {p}.")
    # xtol is tiny so the relative tolerance governs: for a small p the root sits at log(c) near 1e-13.
    return math.exp(optimize.brentq(lambda log_c: fmax_cdf(math.exp(log_c), k, df) - p, 0.0, high, xtol=1e-300))


def _check_fmax(k: int, df: float) -> None:
    """Refuse fewer than two variances, or degrees of freedom that are not a finite number of at least 1."""
    if not math.isfinite(k) or int(k) != k or k < 2:
        raise ValueError(f"k must be a whole number of at least 2 variances; got {k}.")
    if not 1 <= df < math.inf:  # below 1, the lower tail of chi-squared runs past the smallest float
        raise ValueError(f"df must be a finite number of at least 1; got {df}.")


def _dunnett_probability(d: float, fractions: np.ndarray, df: float, two_sided: bool) -> float:
    r"""Return the probability that every comparison with the control lies within ``d`` (or below it).

    Comparison i is :math:`\sqrt{c_i} W + \sqrt{1 - c_i} E_i` over the estimated standard deviation, with
    the fractions :math:`c_i` and W, the control's part, common to all of them; given W and the standard
    deviation the comparisons are independent, so the probability is a product, integrated over both.
    """
    nodes, weights = np.polynomial.hermite_e.hermegauss(48)
    weights = weights / math.sqrt(2 * math.pi)
    root, rest = np.sqrt(fractions)[:, None], np.sqrt(1 - fractions)[:, None]

    def given_scale(s: float) -> float:
        upper = stats.norm.cdf((d * s - root * nodes) / rest)
        inside = upper - stats.norm.cdf((-d * s - root * nodes) / rest) if two_sided else upper
        return float(np.sum(weights * np.prod(inside, axis=0)))

    if math.isinf(df):
        return given_scale(1.0)
    density = stats.chi(df, scale=1 / math.sqrt(df))  # s, the estimated standard deviation over the true one
    # Far out, the comparisons leave the limit only where s is below a few 1/d, too narrow a part of the range for
    # the quadrature to find by itself, so it is given that part apart.
    edges = [0, np.inf] if abs(d) <= 50 else [0, 10 / abs(d), np.inf]
    parts = [
        integrate.quad(lambda s: given_scale(s) * density.pdf(s), a, b, limit=200)[0]
        for a, b in itertools.pairwise(edges)
    ]
    return float(sum(parts))


def dunnett_value(
    p: float, k: int, df: float, alternative: str = "two-sided", correlation: float | Sequence[float] = 0.5
) -> float:
    r"""Return Dunnett's critical value: the point of the largest of ``k`` t statistics against one control.

    Each of ``k`` treatments is compared with one control on ``df`` error degrees of freedom; with
    equal numbers of runs the comparisons are correlated by one half (``correlation``). The value
    ``d`` has probability ``p`` that every comparison lies within :math:`\pm d` (two-sided) or below
    ``d`` (``alternative="greater"``) when no treatment differs from the control. The critical
    difference is ``d`` times the standard error of a difference, :math:`\sqrt{2 MS_E / n}`.

    Parameters
    ----------
    p : float
        The cumulative probability, 0.95 for a 5% test.
    k : int
        The number of treatments compared with the control.
    df : float
        The error degrees of freedom; ``numpy.inf`` for a known variance.
    alternative : {"two-sided", "greater"}
        Whether a treatment may differ from the control in either direction or only exceed it.
    correlation : float or sequence of float
        The correlation of two comparisons, :math:`n / (n + n_0)` for a control of :math:`n_0` runs
        and treatments of :math:`n` each; 0.5 when they are equal. Two comparisons share the control's
        average, which is all their covariance, :math:`\sigma^2 / n_0`, against a variance of
        :math:`\sigma^2 (1/n + 1/n_0)` each. For treatments of unequal runs, one value for each of the
        ``k``, :math:`c_i = n_i / (n_i + n_0)`: comparisons i and j then correlate by
        :math:`\sqrt{c_i c_j}`, and ``d`` is exact for them, as for equal runs.

    Returns
    -------
    float
        The critical value ``d``.

    Raises
    ------
    ValueError
        If an argument is outside its range, or ``p`` is so close to 0 or 1 for these degrees of freedom that the
        value is beyond about :math:`10^9`.
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"alternative must be 'two-sided' or 'greater'; got {alternative!r}.")
    refused = "p must lie between 0 and 1, k must be at least 1, and correlation in [0, 1)."
    if not 0 < p < 1 or k < 1:
        raise ValueError(refused)
    fractions = np.full(k, correlation, dtype=float) if np.ndim(correlation) == 0 else np.asarray(correlation, float)
    if not np.all((fractions >= 0) & (fractions < 1)):
        raise ValueError(refused)
    if fractions.shape != (k,):
        raise ValueError(f"Give one correlation, or one for each of the {k} treatments; got {fractions.size}.")
    two_sided = alternative == "two-sided"

    def excess(d: float) -> float:
        return _dunnett_probability(d, fractions, df, two_sided) - p

    low, high = 1e-6, 50.0
    if excess(low) > 0:  # one-sided at a small p, where the value is below 0
        low, high = 0.0 if two_sided else -high, low
    # On 1 or 2 degrees of freedom the value can be far out: 63.7 at p = 0.99 for one comparison on 1. Both ends
    # move out together, and neither passes the root.
    while not excess(low) <= 0 <= excess(high):
        low, high = 10 * low, 10 * high
        if max(-low, high) > 1e10:
            raise ValueError(f"The value at p = {p!r} on {df} degrees of freedom is too far out to be placed reliably.")
    return float(optimize.brentq(excess, low, high, xtol=1e-10))


def _filled(name: str, values: Sequence[float]) -> np.ndarray:
    """Return ``values`` as a float array; raise ``ValueError``, naming the argument, when there are none."""
    array = np.asarray(values, dtype=float)
    if not array.size:
        raise ValueError(f"{name} is empty: at least one observation is needed.")
    return array


def _p_values(statistic: float, distribution: Any) -> dict[str, float]:  # noqa: ANN401 - a frozen scipy distribution
    """Return the two-sided and one-sided p-values of a statistic from a symmetric distribution."""
    upper = float(distribution.sf(statistic))
    lower = float(distribution.cdf(statistic))
    return {"p_value": 2 * min(upper, lower), "p_value_greater": upper, "p_value_less": lower}


def ttest_one_sample(x: Sequence[float], mu: float = 0.0, conflevel: float = 0.95) -> dict[str, float]:
    r"""Test a mean against a stated value by Student's t, with its confidence interval.

    Parameters
    ----------
    x : sequence of float
        The observations.
    mu : float
        The stated value of the mean.
    conflevel : float
        The confidence level of the interval.

    Returns
    -------
    dict[str, float]
        ``n``, ``mean``, ``std_dev``, ``std_error`` (:math:`s / \sqrt{n}`), ``t_value``, ``df``, the
        two-sided ``p_value`` and the one-sided ``p_value_greater`` and ``p_value_less``, and
        ``ci_low`` and ``ci_high``.

    Raises
    ------
    ValueError
        If ``x`` has fewer than two observations, or they are all the same and so have no spread to
        judge the mean by.
    """
    _check_probability("conflevel", conflevel)
    values = np.asarray(x, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError("A t-test needs at least two observations.")
    if np.ptp(values) == 0:
        raise ValueError(f"Every value of x is {values[0]:g}: with no spread, the t-value is not defined.")
    mean, std_dev = float(values.mean()), float(values.std(ddof=1))
    std_error = std_dev / math.sqrt(n)
    t_value = (mean - mu) / std_error
    half = float(stats.t.ppf(0.5 + conflevel / 2, n - 1)) * std_error
    return {
        "n": n,
        "mean": mean,
        "std_dev": std_dev,
        "std_error": std_error,
        "t_value": t_value,
        "df": n - 1,
        **_p_values(t_value, stats.t(n - 1)),
        "ci_low": mean - half,
        "ci_high": mean + half,
    }


def ztest(
    x: Sequence[float], y: Sequence[float] | None = None, sigma: float = 1.0, mu: float = 0.0
) -> dict[str, float]:
    r"""Test a mean, or the difference of two means, by z, with the standard deviation known.

    With ``y`` the difference is :math:`\bar y - \bar x`, with standard error
    :math:`\sigma \sqrt{1/n_x + 1/n_y}`; without it, :math:`\bar x` is tested, with standard error
    :math:`\sigma / \sqrt{n_x}`. Either is compared with ``mu``.

    Returns
    -------
    dict[str, float]
        ``difference`` (the mean, or the difference of means), ``std_error``, ``z_value``, the
        two-sided ``p_value`` and the one-sided ``p_value_greater`` and ``p_value_less``.
    """
    if not sigma > 0:
        raise ValueError(f"sigma must be positive; got {sigma!r}.")
    first = _filled("x", x)
    if y is None:
        difference, std_error = float(first.mean()), sigma / math.sqrt(len(first))
    else:
        second = _filled("y", y)
        difference = float(second.mean() - first.mean())
        std_error = sigma * math.sqrt(1 / len(first) + 1 / len(second))
    z = (difference - mu) / std_error
    return {"difference": difference, "std_error": std_error, "z_value": z, **_p_values(z, stats.norm())}


def _blocks(n_rows: int, width: int) -> Iterator[int]:
    """Split ``n_rows`` rows of ``width`` values into blocks of at most :data:`_BLOCK_VALUES`; yield each one's rows."""
    most = max(1, _BLOCK_VALUES // max(1, width))
    for start in range(0, n_rows, most):
        yield min(most, n_rows - start)


def _arrangements(n: int, size: int, limit: int, rng: np.random.Generator) -> tuple[Iterator[np.ndarray], bool]:
    """Return every subset of ``size`` of ``range(n)``, or a random sample of ``limit`` of them.

    The subsets come in blocks, a subset a row: a table of them all takes gigabytes at two groups of 50.
    """
    total = math.comb(n, size)
    if total <= limit:
        every = itertools.combinations(range(n), size)
        return (_table(every, rows, size, np.int64) for rows in _blocks(total, size)), True
    return (np.argsort(rng.random((rows, n)), axis=1)[:, :size] for rows in _blocks(limit, n)), False


def _table(tuples: Iterator[tuple], rows: int, width: int, dtype: type) -> np.ndarray:
    """Return the next ``rows`` tuples of ``width`` as an array."""
    values = itertools.chain.from_iterable(itertools.islice(tuples, rows))
    return np.fromiter(values, dtype=dtype, count=rows * width).reshape(rows, width)


def _arrangement_sums(pooled: np.ndarray, size: int, limit: int, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
    """Return the sum of every subset of ``size`` of the pooled values, or of a random sample of subsets."""
    subsets, exact = _arrangements(len(pooled), size, limit, rng)
    return np.concatenate([pooled[block].sum(axis=1) for block in subsets]), exact


def _sign_patterns(n: int, limit: int, rng: np.random.Generator) -> tuple[Iterator[np.ndarray], bool]:
    """Return every pattern of n signs, or a random sample of ``limit`` of them, in blocks with a pattern a row."""
    if 2**n <= limit:
        every = itertools.product((1.0, -1.0), repeat=n)
        return (_table(every, rows, n, float) for rows in _blocks(2**n, n)), True
    return (rng.choice((1.0, -1.0), size=(rows, n)) for rows in _blocks(limit, n)), False


def _counts(found: np.ndarray, observed: float, scale: float, exact: bool) -> dict[str, Any]:
    """Count the arrangements above, at and below the observed statistic, and their p-values.

    The observed arrangement is one of all of them, but of a sample only by chance: beside a sample it is counted
    apart, which makes each p-value at least 1 / (n + 1).
    """
    tolerance = _TIES * max(1.0, scale)
    greater = int(np.count_nonzero(found > observed + tolerance))
    equal = int(np.count_nonzero(np.abs(found - observed) <= tolerance))
    less = len(found) - greater - equal
    extreme = int(np.count_nonzero(np.abs(found) >= abs(observed) - tolerance))
    n = len(found)
    apart = 0 if exact else 1
    return {
        "n_arrangements": n,
        "n_greater": greater,
        "n_equal": equal,
        "n_less": less,
        "n_at_least": greater + equal,
        "p_value": (greater + equal + apart) / (n + apart),
        "p_value_mid": (greater + (equal + apart) / 2) / (n + apart),
        "p_value_less": (less + equal + apart) / (n + apart),
        "p_value_two_sided": (extreme + apart) / (n + apart),
    }


def _finite_groups(x: Sequence[float], y: Sequence[float] | None) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the groups, or the differences alone, as float arrays; refuse an empty one or a value not finite."""
    first = np.asarray(x, dtype=float)
    second = None if y is None else np.asarray(y, dtype=float)
    if not all(len(v) and np.isfinite(v).all() for v in (first, second) if v is not None):
        raise ValueError("Each group, or the differences, needs a value, and every value must be a finite number.")
    return first, second


def randomization_test(
    x: Sequence[float],
    y: Sequence[float] | None = None,
    paired: bool = False,
    max_arrangements: int = MOST_ARRANGEMENTS,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    r"""Compare two groups, or pairs, against every arrangement the randomization could have made.

    For two groups the statistic is :math:`\bar y - \bar x`, and the arrangements are every way of
    splitting the pooled observations into groups of the two sizes. For pairs (``paired=True``,
    ``y`` the second of each pair, or ``y=None`` with ``x`` the differences) the statistic is the
    mean difference, and the arrangements are every pattern of signs on the differences. Under the
    null hypothesis that the treatments do not differ, each arrangement was as likely as the one
    observed. When there are more than ``max_arrangements``, that many are drawn at random instead.
    To test a stated difference, give the differences less it, or ``y`` less it for two groups;
    :func:`randomization_interval` gives every difference this test does not reject.

    Returns
    -------
    dict[str, Any]
        ``statistic``, the observed difference; ``n_arrangements``; ``n_greater``, ``n_equal`` and
        ``n_less``, the arrangements whose statistic is above, equal to and below the observed one;
        ``n_at_least``, the first two together; the one-sided ``p_value`` (the fraction at least as large
        as the observed statistic, itself included), ``p_value_mid`` (the ties counted as half, as
        Box, Hunter and Hunter count them), ``p_value_less`` and ``p_value_two_sided`` (at least as
        far from zero); and ``exact``, false when the arrangements were sampled. The counts of a
        sample are of the arrangements drawn, and its p-values count the observed one beside them:
        :math:`(b + 1) / (m + 1)` for :math:`b` of :math:`m` as extreme, so none is 0.

    Raises
    ------
    ValueError
        If a group is empty, or a value is not a finite number.
    """
    rng = check_random_state(random_state)
    first, second = _finite_groups(x, y)
    if paired or second is None:
        differences = first if second is None else second - first
        signs, exact = _sign_patterns(len(differences), max_arrangements, rng)
        found = np.concatenate([(block * np.abs(differences)).mean(axis=1) for block in signs])
        observed = float(differences.mean())
        scale = float(np.abs(differences).max(initial=0.0))
    else:
        pooled = np.concatenate([first, second])
        sums, exact = _arrangement_sums(pooled, len(second), max_arrangements, rng)
        found = sums / len(second) - (pooled.sum() - sums) / len(first)
        observed = float(second.mean() - first.mean())
        scale = float(np.abs(pooled).max(initial=0.0))
    return {"statistic": observed, **_counts(found, observed, scale, exact), "exact": exact}


def randomization_interval(
    x: Sequence[float],
    y: Sequence[float] | None = None,
    paired: bool = False,
    confidence: float = 0.95,
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    r"""Return the confidence interval for a difference that inverts the randomization test.

    The test of a stated difference :math:`\delta` is :func:`randomization_test` of the
    observations shifted by it: the differences less :math:`\delta` for pairs, or ``y`` less
    :math:`\delta` for two groups. The interval holds every :math:`\delta` that neither one-sided
    test rejects at level :math:`(1 - \text{confidence}) / 2`, counting an arrangement whose
    statistic ties the observed one as at least as extreme, as ``p_value`` does.

    Each arrangement other than the observed one passes the observed statistic at one value of
    :math:`\delta`, its breakpoint. For pairs this is the mean of the differences whose signs it
    changes; for two groups, the mean of the ``y`` it moves less the mean of the ``x`` it moves.
    Of the :math:`M` arrangements, the number at least as large as the observed statistic is 1
    plus the number of breakpoints at or below :math:`\delta`. So the limits are the
    :math:`m`-th smallest and the :math:`m`-th largest breakpoint, with
    :math:`m = \lfloor M (1 - \text{confidence}) / 2 \rfloor` (Hartigan, 1969, for pairs), and the
    interval's own confidence, :math:`1 - 2m/M`, is the smallest the arrangements allow that is
    not below the one asked for: 0.9512 for 0.95 in the example below. When there are more than
    :data:`MOST_ARRANGEMENTS` arrangements, that many are drawn at random instead.

    Parameters
    ----------
    x : sequence of float
        The first group, or the first of each pair, or, with ``y=None``, the differences.
    y : sequence of float or None
        The second group, or the second of each pair.
    paired : bool
        Whether ``x`` and ``y`` are pairs.
    confidence : float
        The confidence asked for, between 0 and 1.
    random_state : int, numpy.random.Generator or None
        Seeds the sample of arrangements, when they are too many to enumerate.

    Returns
    -------
    dict[str, Any]
        ``statistic`` (the mean difference, or :math:`\bar y - \bar x`), ``ci_low`` and
        ``ci_high``, ``confidence`` (the interval's own, :math:`1 - 2m/M`), ``n_arrangements``
        and ``exact``, false when the arrangements were sampled.

    Raises
    ------
    ValueError
        If ``confidence`` is not between 0 and 1, a group is empty, or there are too few
        arrangements for any interval at that confidence: a level of :math:`(1 - c)/2` needs at
        least :math:`2/(1 - c)` of them.

    Examples
    --------
    Box, Hunter and Hunter's boys' shoes (Section 4.2): ten differences in wear, B less A, give
    1024 patterns of signs.

    >>> from process_improve.univariate.classical import randomization_interval
    >>> found = randomization_interval([0.8, 0.6, 0.3, -0.1, 1.1, -0.2, 0.3, 0.5, 0.5, 0.3])
    >>> round(found["ci_low"], 3), round(found["ci_high"], 3), round(found["confidence"], 4)
    (0.125, 0.7, 0.9512)
    """
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1; got {confidence!r}.")
    rng = check_random_state(random_state)
    first, second = _finite_groups(x, y)
    if paired or second is None:
        differences = first if second is None else second - first
        signs, exact = _sign_patterns(len(differences), MOST_ARRANGEMENTS, rng)
        observed = float(differences.mean())
        moved = [((block < 0) @ differences, (block < 0).sum(axis=1)) for block in signs]
    else:
        pooled = np.concatenate([first, second])
        subsets, exact = _arrangements(len(pooled), len(second), MOST_ARRANGEMENTS, rng)
        observed = float(second.mean() - first.mean())
        moved = [(second.sum() - pooled[block].sum(axis=1), (block < len(first)).sum(axis=1)) for block in subsets]
    sums, counts = (np.concatenate(part) for part in zip(*moved, strict=True))
    breakpoints, n_arrangements = _breakpoints(sums, counts), len(sums)
    m = math.floor(n_arrangements * (1 - confidence) / 2)
    if m < 1:
        most = 1 - 2 / n_arrangements
        msg = f"{n_arrangements} arrangements allow no {confidence:.1%} interval: at most {most:.1%}."
        raise ValueError(msg)
    return {
        "statistic": observed,
        "ci_low": float(breakpoints[m - 1]),
        "ci_high": float(breakpoints[len(breakpoints) - m]),
        "confidence": 1 - 2 * m / n_arrangements,
        "n_arrangements": n_arrangements,
        "exact": exact,
    }


def _breakpoints(moved_sums: np.ndarray, moved_counts: np.ndarray) -> np.ndarray:
    """Return, sorted, the difference at which each arrangement that moves something passes the observed one."""
    moves = moved_counts > 0
    return np.sort(moved_sums[moves] / moved_counts[moves])


def rank_sum_test(
    x: Sequence[float],
    y: Sequence[float],
    tie_correction: bool = True,
    max_arrangements: int = MOST_ARRANGEMENTS,
) -> dict[str, Any]:
    r"""Compare two groups by Wilcoxon's rank sum: the normal approximation and, for small groups, the exact level.

    The observations are ranked together, ties taking the average of their ranks. The rank sum of
    the first group, :math:`W_x`, has mean :math:`n_x (N + 1) / 2` and variance
    :math:`n_x n_y (N + 1) / 12` when the groups do not differ, less a correction for ties
    (``tie_correction``). The exact level enumerates every split of the ranks, when there are no
    more than ``max_arrangements`` of them.

    Returns
    -------
    dict[str, Any]
        ``rank_sum_x`` and ``rank_sum_y``; ``u_statistic``, :math:`W_x - n_x (n_x + 1) / 2`;
        ``z_value``, :math:`(W_x - E W_x) / \sqrt{\operatorname{Var} W_x}`, and its two-sided
        ``p_value`` and one-sided ``p_value_greater`` and ``p_value_less``; and, when the groups are
        small enough, ``exact_p_value_less`` and ``exact_p_value_greater``, the fractions of splits
        whose rank sum for the first group is at most, or at least, the observed one.

    Raises
    ------
    ValueError
        If a group is empty, or every observation of the two groups is tied.
    """
    first, second = _filled("x", x), _filled("y", y)
    ranks = stats.rankdata(np.concatenate([first, second]))
    n_x, n_y = len(first), len(second)
    n = n_x + n_y
    w_x = float(ranks[:n_x].sum())
    variance = n_x * n_y * (n + 1) / 12
    if tie_correction:
        _, counts = np.unique(ranks, return_counts=True)
        variance *= 1 - float(np.sum(counts**3 - counts)) / (n**3 - n)
        if variance == 0:
            raise ValueError("Every observation of x and y is tied, so the ranks do not vary and z is undefined.")
    z = (w_x - n_x * (n + 1) / 2) / math.sqrt(variance)
    result: dict[str, Any] = {
        "rank_sum_x": w_x,
        "rank_sum_y": float(ranks[n_x:].sum()),
        "u_statistic": w_x - n_x * (n_x + 1) / 2,
        "z_value": z,
        **_p_values(z, stats.norm()),
    }
    if math.comb(n, n_x) <= max_arrangements:
        # Fixed sample: never drawn from, because every arrangement is listed here and the p-value is exact.
        sums, _ = _arrangement_sums(ranks, n_x, max_arrangements, np.random.default_rng(0))
        result["exact_p_value_less"] = float(np.mean(sums <= w_x + _TIES))
        result["exact_p_value_greater"] = float(np.mean(sums >= w_x - _TIES))
    return result


def _groups(groups: tuple[Sequence[float], ...], least: int) -> list[np.ndarray]:
    """Return the groups as float arrays; raise ``ValueError`` for fewer than two, or a group under ``least``."""
    arrays = [np.asarray(group, dtype=float) for group in groups]
    if len(arrays) < 2:
        raise ValueError(f"Two or more groups are needed; got {len(arrays)}.")
    if any(len(group) < least for group in arrays):
        raise ValueError(f"Each group needs at least {least} observation(s); got sizes {[len(g) for g in arrays]}.")
    return arrays


def bartlett_test(*groups: Sequence[float]) -> dict[str, Any]:
    r"""Test whether groups share one variance, by Bartlett's test.

    With :math:`a` groups of :math:`n_i` observations and variances :math:`S_i^2`, pooled to
    :math:`S_p^2` on :math:`N - a` degrees of freedom (Montgomery, section 3.4.3),

    .. math::

        q = (N - a) \log_{10} S_p^2 - \sum_i (n_i - 1) \log_{10} S_i^2, \qquad
        c = 1 + \frac{1}{3 (a - 1)} \left( \sum_i \frac{1}{n_i - 1} - \frac{1}{N - a} \right),

    and :math:`\chi^2_0 = \ln(10)\, q / c` on :math:`a - 1` degrees of freedom. The test is sensitive
    to a departure from normality, which can look like unequal variances.

    Returns
    -------
    dict[str, Any]
        ``statistic`` (:math:`\chi^2_0`), ``df``, ``p_value``, ``q``, ``c``, ``pooled_variance`` and
        the groups' ``variances``.

    Raises
    ------
    ValueError
        If there are fewer than two groups, a group has fewer than two observations, or the
        observations of a group are all the same: a variance of 0 has no logarithm.

    Examples
    --------
    Montgomery's etch rates at four RF powers (Example 3.4):

    >>> found = bartlett_test(
    ...     [575, 542, 530, 539, 570], [565, 593, 590, 579, 610], [600, 651, 610, 637, 629], [725, 700, 715, 685, 710]
    ... )
    >>> round(found["q"], 2), round(found["c"], 2), round(found["statistic"], 2), round(found["p_value"], 3)
    (0.21, 1.1, 0.43, 0.933)
    """
    arrays = _groups(groups, 2)
    constant = [i for i, group in enumerate(arrays, start=1) if np.ptp(group) == 0]
    if constant:
        raise ValueError(
            f"Every observation is the same in group(s) {constant}, counted from 1: Bartlett's test takes the "
            "logarithm of each group's variance, which a variance of 0 does not have."
        )
    a, sizes = len(arrays), np.array([len(group) for group in arrays], dtype=float)
    variances = np.array([group.var(ddof=1) for group in arrays])
    dof = sizes - 1
    pooled = float(dof @ variances / dof.sum())
    q = float(dof.sum() * math.log10(pooled) - dof @ np.log10(variances))
    c = 1 + (float(np.sum(1 / dof)) - 1 / float(dof.sum())) / (3 * (a - 1))
    statistic = math.log(10) * q / c
    return {
        "statistic": statistic,
        "df": a - 1,
        "p_value": float(stats.chi2.sf(statistic, a - 1)),
        "q": q,
        "c": c,
        "pooled_variance": pooled,
        "variances": variances.tolist(),
    }


def kruskal_wallis_test(*groups: Sequence[float]) -> dict[str, Any]:
    r"""Compare groups by the Kruskal-Wallis test: the analysis of variance of their ranks.

    The observations are ranked together, ties taking the average of their ranks. With
    :math:`R_i` the rank sum of a group of :math:`n_i` (Montgomery, section 3.11.1),

    .. math::

        H = \frac{1}{S^2} \left( \sum_i \frac{R_i^2}{n_i} - \frac{N (N + 1)^2}{4} \right), \qquad
        S^2 = \frac{1}{N - 1} \left( \sum r^2 - \frac{N (N + 1)^2}{4} \right),

    the groups' sum of squares of the ranks over the ranks' variance, which allows for ties. It is
    referred to :math:`\chi^2` on :math:`a - 1` degrees of freedom.

    Returns
    -------
    dict[str, Any]
        ``statistic`` (:math:`H`), ``df``, ``p_value``, and the groups' ``rank_sums`` and
        ``mean_ranks``.
    """
    arrays = _groups(groups, 1)
    sizes = np.array([len(group) for group in arrays], dtype=float)
    ranks = stats.rankdata(np.concatenate(arrays))
    n = len(ranks)
    sums = np.array([part.sum() for part in np.split(ranks, np.cumsum(sizes[:-1]).astype(int))])
    correction = n * (n + 1) ** 2 / 4
    spread = (float(np.sum(ranks**2)) - correction) / (n - 1)
    if spread == 0:
        raise ValueError("Every observation is tied, so the ranks do not vary and H is undefined.")
    statistic = (float(np.sum(sums**2 / sizes)) - correction) / spread
    return {
        "statistic": statistic,
        "df": len(arrays) - 1,
        "p_value": float(stats.chi2.sf(statistic, len(arrays) - 1)),
        "rank_sums": sums.tolist(),
        "mean_ranks": (sums / sizes).tolist(),
    }


def variance_interval(variance: float, df: float, conflevel: float = 0.95) -> dict[str, float]:
    r"""Return the chi-square confidence interval of a variance, and of its standard deviation.

    For a variance :math:`s^2` on :math:`\nu` degrees of freedom the interval is
    :math:`\nu s^2 / \chi^2_{1 - \alpha/2, \nu}` to :math:`\nu s^2 / \chi^2_{\alpha/2, \nu}`, the
    :math:`\chi^2` points being the upper and lower percentage points. :math:`\nu` need not be a whole
    number: a variance whose degrees of freedom come from Satterthwaite's approximation is common.

    Returns
    -------
    dict[str, float]
        ``variance``, ``df``, ``ci_low`` and ``ci_high`` for the variance, and ``std_dev_ci_low`` and
        ``std_dev_ci_high``, their square roots.

    Examples
    --------
    >>> found = variance_interval(22.75 / 12, df=12)  # Montgomery's REML table: 22.75 / 23.3367
    >>> round(found["ci_low"], 6)
    0.974861
    """
    if not variance >= 0 or not math.isfinite(variance):
        raise ValueError(f"variance must be a finite number of at least 0; got {variance!r}.")
    if not df > 0:
        raise ValueError(f"df must be positive; got {df!r}.")
    _check_probability("conflevel", conflevel)
    alpha = 1 - conflevel
    low = df * variance / float(stats.chi2.ppf(1 - alpha / 2, df))
    high = df * variance / float(stats.chi2.ppf(alpha / 2, df))
    return {
        "variance": float(variance),
        "df": float(df),
        "ci_low": low,
        "ci_high": high,
        "std_dev_ci_low": math.sqrt(low),
        "std_dev_ci_high": math.sqrt(high),
    }


def _is_whole(value: float) -> bool:
    return math.isfinite(value) and value == math.floor(value)


def _check_count(count: float, most: float = math.inf) -> None:
    """Refuse a count that is not a whole number from 0 to ``most``."""
    if not (0 <= count <= most and _is_whole(count)):
        allowed = "of at least 0" if most == math.inf else f"from 0 to {most:g}"
        raise ValueError(f"count must be a whole number {allowed}; got {count!r}.")


def proportion_interval(count: int, n: int, conflevel: float = 0.95) -> dict[str, float]:
    r"""Return the exact confidence interval of a proportion (Clopper and Pearson's).

    ``count`` of the ``n`` units count (are defective, pass, respond). The limits are the proportions
    at which a count that low, or that high, has a probability of :math:`\alpha / 2`. For a count
    of :math:`x` they are points of beta distributions: the lower :math:`\alpha / 2` point of
    :math:`B(x, n - x + 1)` and the upper :math:`\alpha / 2` point of :math:`B(x + 1, n - x)`. A
    count of 0 has a lower limit of 0, and a count of ``n`` an upper limit of 1.

    The interval holds the proportion at least as often as the confidence says, whatever the
    proportion and the sample size. The interval of the normal approximation does not.

    Returns
    -------
    dict[str, float]
        ``proportion`` (``count / n``), ``count``, ``n``, ``ci_low`` and ``ci_high``.

    See Also
    --------
    process_improve.univariate.sample_size.proportion_interval_precision : The sample size for a width.

    References
    ----------
    Clopper, C. J. and Pearson, E. S. (1934), "The use of confidence or fiducial limits
    illustrated in the case of the binomial", Biometrika 26(4), 404-413.

    Examples
    --------
    >>> found = proportion_interval(4, 20)  # 4 of 20 units are defective
    >>> round(found["ci_low"], 4), round(found["ci_high"], 4)
    (0.0573, 0.4366)
    """
    if not (n >= 1 and _is_whole(n)):
        raise ValueError(f"n must be a whole number of at least 1; got {n!r}.")
    _check_count(count, n)
    _check_probability("conflevel", conflevel)
    tail = (1 - conflevel) / 2
    return {
        "proportion": count / n,
        "count": float(count),
        "n": float(n),
        "ci_low": float(stats.beta.ppf(tail, count, n - count + 1)) if count > 0 else 0.0,
        "ci_high": float(stats.beta.isf(tail, count + 1, n - count)) if count < n else 1.0,
    }


def rate_interval(count: int, n: float = 1.0, conflevel: float = 0.95) -> dict[str, float]:
    r"""Return the exact confidence interval of the rate of a count (Garwood's).

    ``count`` events were seen in ``n`` units (metres, hours, parts), and they come at a steady
    rate, one independently of another: a Poisson count. The limits are the rates at which a count
    that low, or that high, has a probability of :math:`\alpha / 2`. For a count of :math:`x` they
    are chi-square points over twice the units: the lower :math:`\alpha / 2` point on :math:`2x`
    degrees of freedom and the upper :math:`\alpha / 2` point on :math:`2x + 2`. A count of 0 has
    a lower limit of 0.

    Returns
    -------
    dict[str, float]
        ``rate`` (``count / n``, events per unit), ``count``, ``n``, ``ci_low`` and ``ci_high``.

    See Also
    --------
    process_improve.univariate.sample_size.rate_interval_precision : The sample size for a width.

    References
    ----------
    Garwood, F. (1936), "Fiducial limits for the Poisson distribution", Biometrika 28(3-4),
    437-442.

    Examples
    --------
    >>> found = rate_interval(11, n=5)  # 11 defects in 5 metres of film
    >>> round(found["ci_low"], 4), round(found["ci_high"], 4)
    (1.0982, 3.9364)
    """
    if not n > 0 or not math.isfinite(n):
        raise ValueError(f"n must be a finite number above 0; got {n!r}.")
    _check_count(count)
    _check_probability("conflevel", conflevel)
    tail = (1 - conflevel) / 2
    return {
        "rate": count / n,
        "count": float(count),
        "n": float(n),
        "ci_low": float(stats.chi2.ppf(tail, 2 * count)) / (2 * n) if count > 0 else 0.0,
        "ci_high": float(stats.chi2.isf(tail, 2 * count + 2)) / (2 * n),
    }


def least_favorable_means(difference: float, n_groups: int) -> list[float]:
    r"""Return the means of ``n_groups`` groups at which a ``difference`` between two of them is hardest to detect.

    Two groups sit ``difference`` apart and the others midway between them, so the departures from
    the average have the least sum of squares the difference allows, :math:`D^2/2`. Commercial software works
    the power for a "maximum difference" at these means.

    Examples
    --------
    >>> least_favorable_means(75, 4)
    [-37.5, 0.0, 0.0, 37.5]
    """
    if n_groups < 2:
        raise ValueError(f"n_groups must be at least 2; got {n_groups!r}.")
    return [-difference / 2, *[0.0] * (n_groups - 2), difference / 2]


def least_favourable_means(difference: float, n_groups: int) -> list[float]:
    """Return :func:`least_favorable_means`; this, its former name, is deprecated since 2.7.0 and removed in 3.0."""
    warnings.warn(
        "process_improve.univariate.least_favourable_means is deprecated since 2.7.0 and will be removed in 3.0; "
        "use least_favorable_means instead.",
        DeprecationWarning,
        stacklevel=user_stacklevel(),
    )
    return least_favorable_means(difference, n_groups)


def one_way_power(n: int, sigma: float, means: Sequence[float], alpha: float = 0.05) -> dict[str, float]:
    r"""Return the power of the one-way analysis of variance's F test, with ``n`` runs in each group.

    The F statistic follows the noncentral :math:`F` on :math:`a - 1` and :math:`a (n - 1)` degrees
    of freedom, with noncentrality :math:`\lambda = n \sum \tau_i^2 / \sigma^2`, where
    :math:`\tau_i` are the ``means``' departures from their average. For the smallest difference
    between two groups worth detecting, pass :func:`least_favorable_means`. ``phi`` is
    :math:`\sqrt{\lambda / a}`, the parameter of the operating characteristic curves of
    Montgomery's Appendix Chart V.

    Returns
    -------
    dict[str, float]
        ``power``, ``noncentrality``, ``phi``, ``df_between``, ``df_within`` and ``critical_f``.

    Examples
    --------
    >>> found = one_way_power(5, 25, least_favorable_means(75, 4), alpha=0.01)  # Montgomery 3.7
    >>> round(found["power"], 6)
    0.804838
    """
    if n < 2:
        raise ValueError(f"n must be at least 2; got {n!r}.")
    if not sigma > 0:
        raise ValueError(f"sigma must be positive; got {sigma!r}.")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1; got {alpha!r}.")
    centred = np.asarray(means, dtype=float) - float(np.mean(means))
    a = len(centred)
    if a < 2:
        raise ValueError(f"Two or more means are needed; got {a}.")
    noncentrality = n * float(centred @ centred) / sigma**2
    df_between, df_within = a - 1, a * (n - 1)
    critical = float(stats.f.ppf(1 - alpha, df_between, df_within))
    return {
        "power": float(stats.ncf.sf(critical, df_between, df_within, noncentrality)),
        "noncentrality": noncentrality,
        "phi": math.sqrt(noncentrality / a),
        "df_between": df_between,
        "df_within": df_within,
        "critical_f": critical,
    }


def one_way_sample_size(
    power: float, sigma: float, means: Sequence[float], alpha: float = 0.05, max_n: int = 10_000
) -> dict[str, float]:
    r"""Return the smallest number of runs in each group whose one-way F test reaches ``power``.

    The groups are described as for :func:`one_way_power`; the search starts at two runs in each
    group and stops at ``max_n``.

    Returns
    -------
    dict[str, float]
        ``n`` (runs in each group), ``n_total``, the ``power`` reached, and ``power_below``, the
        power with one run fewer in each group (NaN at two).

    Raises
    ------
    ValueError
        If ``power`` is not between 0 and 1, or no number of runs up to ``max_n`` reaches it.

    Examples
    --------
    >>> found = one_way_sample_size(0.95, 0.25, least_favorable_means(0.5, 2))  # Montgomery 2.4: 8 of each
    >>> found["n"], round(found["power"], 4)
    (8, 0.9602)
    """
    if not 0 < power < 1:
        raise ValueError(f"power must be between 0 and 1; got {power!r}.")
    below = math.nan
    for n in range(2, max_n + 1):
        found = one_way_power(n, sigma, means, alpha)
        if found["power"] >= power:
            return {"n": n, "n_total": n * len(means), "power": found["power"], "power_below": below}
        below = found["power"]
    raise ValueError(f"No number of runs up to {max_n} in each group reaches a power of {power}.")


def autocorrelation(x: Sequence[float], lags: int | Sequence[int] = 1) -> dict[str, Any]:
    r"""Return the autocorrelations of a record in time order, with their approximate standard error.

    The lag-k autocorrelation is
    :math:`r_k = \sum_{t=1}^{n-k} (x_t - \bar x)(x_{t+k} - \bar x) / \sum_{t=1}^{n} (x_t - \bar x)^2`;
    when the observations are independent its standard error is about :math:`1/\sqrt{n}`.

    Returns
    -------
    dict[str, Any]
        ``autocorrelation``, one value per lag in ``lags`` (a list, in order), and ``std_error``.

    Raises
    ------
    ValueError
        If a lag is not a whole number from 1 to one less than the length of ``x``, or ``x`` has
        fewer than two observations or only one value repeated.
    """
    values = np.asarray(x, dtype=float)
    if len(values) < 2:
        raise ValueError(f"x needs at least two observations for an autocorrelation; got {len(values)}.")
    # Typed loosely: a lag that is no whole number is refused below, by name. `int` is listed for the type checker,
    # which does not count it as a `numbers.Number`.
    wanted: list[Any] = (
        np.atleast_1d(lags).tolist() if isinstance(lags, (int, numbers.Number, np.ndarray)) else list(lags)
    )
    if any(not isinstance(k, numbers.Integral) or not 1 <= int(k) < len(values) for k in wanted):
        raise ValueError(f"Each lag must be a whole number from 1 to {len(values) - 1}; got {wanted}.")
    if np.ptp(values) == 0:
        raise ValueError(f"Every value of x is {values[0]:g}: with no spread, it has no autocorrelation.")
    centred = values - values.mean()
    total = float(centred @ centred)
    return {
        "autocorrelation": [float(centred[:-k] @ centred[k:]) / total for k in wanted],
        "std_error": 1 / math.sqrt(len(values)),
    }
