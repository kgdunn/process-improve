# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Measurement system analysis: lay out a gauge repeatability and reproducibility study.

A gauge R&R study measures parts by operators (or instruments, or days), each part several times,
to split the measurement variation into *repeatability*, the spread of repeated measurements of one
part by one operator, and *reproducibility*, the spread from operator to operator. The parts are
chosen to span the process, so their own variance is the yardstick: %GRR is the measurement
system's standard deviation as a percentage of the total (AIAG, 2010).

:func:`msa_design` lays out the runs, gives each variance component's degrees of freedom, and,
from planning values of the components, the spread of each estimate and of %GRR that the study
will give. Analyze the measurements with
:func:`~process_improve.experiments.random_effects.variance_components`, and, for a study that
crosses the parts with operators, put a confidence interval on each component and on %GRR with
:func:`gauge_rr_intervals`.

References
----------
AIAG (2010), *Measurement Systems Analysis Reference Manual*, 4th edition.
Burdick, R. K., Borror, C. M. and Montgomery, D. C. (2005), *Design and Analysis of Gauge R&R
Studies*, SIAM and ASA.
Houf, R. E. and Berman, D. B. (1988), "Statistical analysis of power module thermal test equipment
performance", *IEEE Transactions on Components, Hybrids, and Manufacturing Technology* 11(4), 516-520.
Graybill, F. A. and Wang, C.-M. (1980), "Confidence intervals on nonnegative linear combinations of
variances", *Journal of the American Statistical Association* 75(372), 869-873.
Ting, N., Burdick, R. K., Graybill, F. A., Jeyaratnam, S. and Lu, T.-F. C. (1990), "Confidence
intervals on linear combinations of variance components that are unrestricted in sign", *Journal
of Statistical Computation and Simulation* 35(3-4), 135-143.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from process_improve._random import check_random_state
from process_improve.experiments.random_effects import ERROR, _nesting, expected_mean_squares

RANDOMIZE = ("within_operator", "full")

#: The number of simulated studies behind the planning quantiles. A quantile's Monte Carlo standard error is then a
#: few percent of the estimate's standard deviation: 1.5% at the 5% and 95% points of a normal estimate, 3% of an
#: exponential one's (a component on 2 degrees of freedom).
N_DRAWS = 20_000

#: The planning quantiles: the median, and the middle 90% of the estimates.
QUANTILES = (0.05, 0.5, 0.95)

#: The confidence level of the intervals ``msa_design`` reports at the planning values.
CONFIDENCE = 0.95


def msa_design(
    factors: Mapping[str, int],
    n_replicates: int,
    randomize: str = "within_operator",
    components: Mapping[str, float] | None = None,
    part: str = "part",
    random_state: int | np.random.Generator | None = None,
) -> dict[str, Any]:
    r"""Lay out a gauge R&R study, with each variance component's degrees of freedom and planning precision.

    Every part is measured ``n_replicates`` times at every combination of the other factors'
    levels. All the factors are random: the parts, operators, instruments or days of the study
    stand for the ones it is about.

    Parameters
    ----------
    factors : mapping of str to int
        Each factor's number of levels, the parts among them. A factor nested in another is named
        with it, as :func:`~process_improve.experiments.random_effects.expected_mean_squares`
        names it: ``{"operator": 3, "part(operator)": 5}`` gives each operator five parts of their
        own, as a destructive test must; its count is the levels within each level of the outer
        factor. Factors not nested are crossed: ``{"part": 10, "operator": 3}``.
    n_replicates : int
        The measurements of each part at each combination of the other factors' levels, at least 2
        (one gives repeatability no degrees of freedom).
    randomize : {"within_operator", "full"}, default "within_operator"
        ``"within_operator"`` measures in rounds, one per replicate: in each round every operator
        (each combination of the factors other than the parts) measures their parts in a fresh
        random order, as AIAG (2010) describes. ``"full"`` puts every run in a random order.
    components : mapping of str to float, optional
        Planning values of the variance components, one per term of the result's ``components``
        (``"part"``, ``"operator"``, ``"part:operator"`` and ``"Error"`` for a crossed study). With
        them, the result has the ``precision`` the study will give.
    part : str, default "part"
        The factor whose levels are the parts; its variance is the yardstick of %GRR.
    random_state : int, numpy.random.Generator or None
        Seed or generator for the run order and the planning draws.

    Returns
    -------
    dict[str, Any]
        - ``runs``: a DataFrame with ``RunOrder``, ``replicate`` and a column per factor (by its
          own name, ``"part"`` for ``"part(operator)"``), its levels numbered from 1.
        - ``components``: a DataFrame, one row per term of the analysis of variance and the
          ``"Error"`` (repeatability), with its ``df`` and its ``source``: ``"part"``,
          ``"reproducibility"`` or ``"repeatability"``.
        - ``precision``, with ``components`` only: a DataFrame, one row per component and one for
          ``%GRR``, with the planning ``value``, the quantiles ``q05``, ``q50`` and ``q95`` of the
          estimate over :data:`N_DRAWS` simulated studies, and ``zero``, the fraction of studies
          whose estimate is zero.
          For a study that crosses the parts with one other factor, and plans some measurement
          variance, it also has ``lower`` and ``upper``: the 95% confidence interval of
          :func:`gauge_rr_intervals` when each mean square of the study equals its expected value at
          the planning values, the interval a typical study gives.

    Raises
    ------
    ValueError
        If a factor has fewer than 2 levels, ``n_replicates`` is below 2, ``randomize`` is
        unknown, ``part`` is not a factor, or ``components`` does not give a non-negative number
        for every term, or gives the parts and the measurement system no variance at all.

    Notes
    -----
    In a balanced random model each mean square is its expected value times an independent
    :math:`\chi^2_\nu / \nu` (Searle, Casella and McCulloch, 1992, section 4.6), so the simulated
    studies draw the mean squares, not the measurements, and are exact under normality. Each
    study's components are the analysis-of-variance estimates, a negative one set to zero as
    AIAG (2010) does; they are what :func:`variance_components` gives on the measurements unless
    a component reaches zero. %GRR is :math:`100\,\sigma_{\mathrm{GRR}} / \sigma_{\mathrm{total}}`,
    where :math:`\sigma^2_{\mathrm{GRR}}` is every component but the parts'.

    Examples
    --------
    >>> study = msa_design({"part": 10, "operator": 3}, n_replicates=2, random_state=1)
    >>> len(study["runs"])
    60
    >>> study["components"]["df"].to_dict()
    {'part': 9, 'operator': 2, 'part:operator': 18, 'Error': 30}
    """
    levels = _check_layout(factors, n_replicates, randomize, part)
    rng = check_random_state(random_state)
    runs = _runs(levels, n_replicates, randomize, part, rng)
    ems = expected_mean_squares(factors, random=list(levels), replicates=n_replicates)
    terms = list(ems["terms"])
    df = {**ems["df"], ERROR: len(runs) - 1 - sum(ems["df"].values())}
    own = next(t for t in terms if t.partition("(")[0] == part)  # the parts' own term, nested or not
    table = pd.DataFrame(
        {
            "df": [df[t] for t in terms],
            "source": ["part" if t == own else "repeatability" if t == ERROR else "reproducibility" for t in terms],
        },
        index=pd.Index(terms, name="component"),
    )
    result: dict[str, Any] = {"runs": runs, "components": table}
    if components is not None:
        values = _planning_values(components, terms)
        result["precision"] = _precision(ems["ems"], df, own, values, rng)
        crossed = _crossed_terms(terms, part)
        if crossed is not None and any(values[t] for t in (*crossed, ERROR)):
            expected = {t: sum(k * values[c] for c, k in ems["ems"][t].items()) for t in terms}
            other = crossed[0]
            limits = _mls_intervals(
                [expected[t] for t in (part, *crossed, ERROR)], levels[part], levels[other], n_replicates, CONFIDENCE
            )
            limits = limits.drop(index=["gauge", "total", "ndc"]).set_axis([part, *crossed, ERROR, "%GRR"])
            result["precision"][["lower", "upper"]] = limits[["lower", "upper"]]
    return result


def gauge_rr_intervals(
    measurements: pd.DataFrame,
    response: str,
    part: str = "part",
    operator: str = "operator",
    confidence: float = 0.95,
) -> pd.DataFrame:
    r"""Return the variance components of a crossed gauge R&R study, and %GRR, each with a confidence interval.

    Every part is measured the same number of times, at least twice, by every operator. The parts,
    the operators and their interaction are random, and the components are the analysis-of-variance
    estimates, a negative one set to zero as AIAG (2010) does. The intervals are the modified
    large-sample (MLS) intervals of Burdick, Borror and Montgomery (2005), which reproduce the
    limits commercial software prints for the gauge R&R data of Houf and Berman (1988) to the printed
    digit.

    Parameters
    ----------
    measurements : pandas.DataFrame
        One row per measurement, with the part, the operator and the response.
    response : str
        The column of the measured values.
    part, operator : str, default "part" and "operator"
        The columns of the parts and of the operators (or instruments, or days).
    confidence : float, default 0.95
        The confidence level of each interval, which holds for that row alone.

    Returns
    -------
    pandas.DataFrame
        ``estimate``, ``lower`` and ``upper``, one row each for:

        - the part's, the operator's and their interaction's variance (named by the columns), and
          ``"Error"``, repeatability;
        - ``"gauge"``, the measurement system's variance: the operator's, the interaction's and
          repeatability together;
        - ``"total"``, the gauge's and the part's;
        - ``"%GRR"``, :math:`100\,\sigma_{\mathrm{gauge}} / \sigma_{\mathrm{total}}`;
        - ``"ndc"``, the number of distinct categories, :math:`\sqrt{2}\,\sigma_{\mathrm{part}} /
          \sigma_{\mathrm{gauge}}`, before AIAG (2010) rounds it down to a whole number.

    Raises
    ------
    ValueError
        If a column is missing, a value is missing or not a number, the study is not balanced and
        crossed (fewer than 2 parts or operators, a part not measured by every operator, or the
        cells measured different numbers of times or once each), ``confidence`` is not between 0
        and 1, the measurements vary with the part alone, so the measurement system shows no
        variance, or ``response``, ``part`` and ``operator`` are not three different columns, or
        ``part`` or ``operator`` is named as a row of the table (``"gauge"``, say).

    See Also
    --------
    msa_design : Lays out the study, and gives these intervals at planning values of the components.

    Notes
    -----
    With :math:`p` parts, :math:`o` operators, :math:`r` measurements of each part by each operator
    and the mean squares :math:`S^2_P, S^2_O, S^2_{PO}, S^2_E`, the part's variance is
    :math:`(S^2_P - S^2_{PO}) / (or)`, a difference of mean squares, whose interval is that of Ting
    et al. (1990); the gauge's and the total's are sums with positive coefficients, whose intervals
    are those of Graybill and Wang (1980); repeatability's is the exact chi-squared interval; and
    %GRR and ndc follow from the interval of the ratio of the part's variance to the gauge's
    (Burdick, Borror and Montgomery, 2005, chapter 3). A lower limit below zero is set to zero, and
    the upper limit of the gauge or the total is raised to its estimate where setting a negative
    component to zero lifts the estimate above it.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> runs = msa_design({"part": 10, "operator": 3}, n_replicates=2, random_state=0)["runs"]
    >>> part_effect = rng.normal(0, 1.0, 10)[runs["part"] - 1]
    >>> runs["width"] = 50 + part_effect + rng.normal(0, 0.2, len(runs))
    >>> table = gauge_rr_intervals(runs, "width")
    >>> list(table.index)
    ['part', 'operator', 'part:operator', 'Error', 'gauge', 'total', '%GRR', 'ndc']
    >>> bool(table.loc["%GRR", "lower"] < table.loc["%GRR", "estimate"] < table.loc["%GRR", "upper"])
    True
    """
    if isinstance(confidence, bool) or not isinstance(confidence, numbers.Real) or not 0 < confidence < 1:
        raise ValueError(f"confidence must be a number between 0 and 1, not {confidence!r}.")
    if len({response, part, operator}) < 3:
        raise ValueError(
            f"response, part and operator must be three different columns; got {[response, part, operator]}."
        )
    taken = sorted({part, operator} & set(_ROWS[3:]))
    if taken:
        raise ValueError(f"The column {taken[0]!r} names a row of the table; rename it.")
    n_parts, n_operators, n_replicates, mean_squares = _crossed_mean_squares(measurements, response, part, operator)
    table = _mls_intervals(mean_squares, n_parts, n_operators, n_replicates, float(confidence))
    return table.rename(index={"part": part, "operator": operator, "part:operator": f"{part}:{operator}"})


#: The rows of :func:`_mls_intervals`.
_ROWS = ("part", "operator", "part:operator", "Error", "gauge", "total", "%GRR", "ndc")


def _crossed_terms(terms: list[str], part: str) -> tuple[str, str] | None:
    """Return the other factor's term and the interaction's, when the study crosses the parts with one factor."""
    others = [t for t in terms if t not in (part, ERROR)]
    plain = [t for t in others if ":" not in t and "(" not in t]
    joined = [t for t in others if ":" in t]
    return (plain[0], joined[0]) if len(others) == 2 and len(plain) == len(joined) == 1 else None


def _crossed_mean_squares(
    measurements: pd.DataFrame, response: str, part: str, operator: str
) -> tuple[int, int, int, list[float]]:
    """Return the parts', operators' and replicates' counts, and the mean squares of a balanced crossed study."""
    missing = [c for c in (part, operator, response) if c not in measurements.columns]
    if missing:
        raise ValueError(f"The measurements have no column {missing}.")
    table = measurements[[part, operator, response]]
    try:
        values = table[response].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"The response {response!r} must hold numbers.") from None
    if table[[part, operator]].isna().to_numpy().any() or not np.isfinite(values).all():
        raise ValueError("Every measurement needs its part, its operator and a finite value.")
    table = table.copy()
    table[response] = values
    # observed=True: a categorical column's unused categories are not parts or operators of the study.
    counts = table.groupby([part, operator], observed=True).size()
    n_parts, n_operators = table[part].nunique(), table[operator].nunique()
    n_replicates = int(counts.min())
    if (
        min(n_parts, n_operators, n_replicates) < 2
        or len(counts) != n_parts * n_operators
        or counts.max() > n_replicates
    ):
        raise ValueError(
            "The study must be balanced and crossed: at least 2 parts and 2 operators, and every operator measuring "
            "every part the same number of times, at least twice."
        )
    cells = table.pivot_table(index=part, columns=operator, values=response, aggfunc="mean", observed=True)
    part_means, operator_means, grand = cells.mean(axis=1), cells.mean(axis=0), float(values.mean())
    interaction = cells.sub(part_means, axis=0).sub(operator_means, axis=1) + grand
    within = values - table.groupby([part, operator], observed=True)[response].transform("mean").to_numpy()
    mean_squares = [
        n_operators * n_replicates * float(((part_means - grand) ** 2).sum()) / (n_parts - 1),
        n_parts * n_replicates * float(((operator_means - grand) ** 2).sum()) / (n_operators - 1),
        n_replicates * float((interaction**2).to_numpy().sum()) / ((n_parts - 1) * (n_operators - 1)),
        float((within**2).sum()) / (n_parts * n_operators * (n_replicates - 1)),
    ]
    return n_parts, n_operators, n_replicates, mean_squares


def _mls_intervals(
    mean_squares: list[float], n_parts: int, n_operators: int, n_replicates: int, confidence: float
) -> pd.DataFrame:
    """Return the estimates and MLS intervals of a crossed study's components, from its four mean squares."""
    p, o, r = n_parts, n_operators, n_replicates
    s_p, s_o, s_po, s_e = mean_squares
    n = (p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1))
    tail = (1 - confidence) / 2
    g = [1 - k / stats.chi2.ppf(1 - tail, k) for k in n]  # Graybill and Wang's G and H, by mean square
    h = [k / stats.chi2.ppf(tail, k) - 1 for k in n]

    def difference(first: int, second: int, divisor: int) -> tuple[float, float, float]:
        """(S1 - S2) / divisor, with Ting et al.'s interval."""
        s1, s2 = mean_squares[first], mean_squares[second]
        f_high, f_low = (stats.f.ppf(q, n[first], n[second]) for q in (1 - tail, tail))
        g12 = ((f_high - 1) ** 2 - g[first] ** 2 * f_high**2 - h[second] ** 2) / f_high
        h12 = ((1 - f_low) ** 2 - h[first] ** 2 * f_low**2 - g[second] ** 2) / f_low
        low = g[first] ** 2 * s1**2 + h[second] ** 2 * s2**2 + g12 * s1 * s2
        high = h[first] ** 2 * s1**2 + g[second] ** 2 * s2**2 + h12 * s1 * s2
        estimate = (s1 - s2) / divisor
        # At a low confidence with few degrees of freedom Ting et al.'s terms can sum below zero: no width.
        return estimate, estimate - math.sqrt(max(low, 0.0)) / divisor, estimate + math.sqrt(max(high, 0.0)) / divisor

    def positive(coefficients: tuple[float, ...], divisor: int) -> tuple[float, float, float]:
        """Sum of c_q S_q / divisor, every c_q >= 0, with Graybill and Wang's interval."""
        terms = np.array(coefficients) * mean_squares
        estimate = float(terms.sum()) / divisor
        low, high = math.hypot(*(np.array(g) * terms)), math.hypot(*(np.array(h) * terms))
        return estimate, estimate - low / divisor, estimate + high / divisor

    if max(s_o, s_po, s_e) <= 1e-12 * max(mean_squares):  # rounding of measurements that vary with the part alone
        raise ValueError("The measurements vary with the part alone: the measurement system shows no variance.")
    rows = {
        "part": difference(0, 2, o * r),
        "operator": difference(1, 2, p * r),
        "part:operator": difference(2, 3, r),
        "Error": (s_e, n[3] * s_e / stats.chi2.ppf(1 - tail, n[3]), n[3] * s_e / stats.chi2.ppf(tail, n[3])),
        "gauge": positive((0, 1, p - 1, p * (r - 1)), p * r),
        "total": positive((p, o, p * o - p - o, p * o * (r - 1)), p * o * r),
    }
    # The ratio of the part's variance to the gauge's, Burdick, Borror and Montgomery (2005), chapter 3.
    f1, f2 = (stats.f.ppf(q, n[0], n[2]) for q in (1 - tail, tail))
    f3, f4 = (stats.f.ppf(q, n[0], n[1]) for q in (1 - tail, tail))
    rest = p * o * (r - 1) * s_e + o * (p - 1) * s_po
    ratio_low = max(p * (1 - g[0]) * (s_p - f1 * s_po) / (rest + o * (1 - g[0]) * f3 * s_o), 0.0)
    ratio_high = max(p * (1 + h[0]) * (s_p - f2 * s_po) / (rest + o * (1 + h[0]) * f4 * s_o), 0.0)
    table = pd.DataFrame(rows, index=["estimate", "lower", "upper"]).T.clip(lower=0.0)
    components = table.loc[["operator", "part:operator", "Error"], "estimate"]
    part_estimate = max(rows["part"][0], 0.0)
    table.loc["gauge", "estimate"] = gauge = float(components.sum())  # the components as AIAG sets them
    table.loc["total", "estimate"] = total = gauge + part_estimate
    # The intervals are about the mean squares' combinations; a component set to zero can lift an estimate past them.
    table.loc[["gauge", "total"], "upper"] = table.loc[["gauge", "total"], ["estimate", "upper"]].max(axis=1)
    table.loc["%GRR"] = [
        100 * math.sqrt(gauge / total),
        100 / math.sqrt(1 + ratio_high),
        100 / math.sqrt(1 + ratio_low),
    ]
    table.loc["ndc"] = [math.sqrt(2 * part_estimate / gauge), math.sqrt(2 * ratio_low), math.sqrt(2 * ratio_high)]
    return table.loc[list(_ROWS)].rename_axis("component")


def _check_layout(factors: Mapping[str, int], n_replicates: int, randomize: str, part: str) -> dict[str, int]:
    """Return the factors' levels (a nested factor's within each level of its outer one), refusing a bad layout."""
    levels, _ = _nesting(factors)
    if not levels:
        raise ValueError("Give at least the parts, such as {'part': 10, 'operator': 3}.")
    for name, count in levels.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise ValueError(f"A factor needs a whole number of at least 2 levels; {name!r} has {count!r}.")
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates < 2:
        raise ValueError(
            f"n_replicates must be a whole number of at least 2, not {n_replicates!r}: repeatability is the spread "
            "of repeated measurements, and one measurement of each part has none."
        )
    if randomize not in RANDOMIZE:
        raise ValueError(f"randomize must be one of {list(RANDOMIZE)}, not {randomize!r}.")
    if part not in levels:
        raise ValueError(f"part={part!r} is not one of the factors {list(levels)}.")
    return levels


def _runs(
    levels: Mapping[str, int], n_replicates: int, randomize: str, part: str, rng: np.random.Generator
) -> pd.DataFrame:
    """Return every measurement, numbered levels from 1, in the run order asked for.

    The product of the levels holds a nested factor's levels within each level of the factor it
    is nested in, which is the layout it needs.
    """
    names = ["replicate", *levels]
    cells = itertools.product(range(1, n_replicates + 1), *(range(1, n + 1) for n in levels.values()))
    runs = pd.DataFrame(list(cells), columns=names)
    key = rng.random(len(runs))
    if randomize == "full":
        order = np.argsort(key, kind="stable")
    else:  # rounds by replicate, each operator's block in turn, the parts in a random order within it
        groups = [name for name in names if name != part]
        order = np.lexsort([key, *(runs[g].to_numpy() for g in reversed(groups))])
    runs = runs.iloc[order].reset_index(drop=True)
    runs.insert(0, "RunOrder", np.arange(1, len(runs) + 1))
    return runs


def _planning_values(components: Mapping[str, float], terms: list[str]) -> dict[str, float]:
    """Return the planning value of every term, refusing a missing, unknown or negative one."""
    missing = [t for t in terms if t not in components]
    unknown = [c for c in components if c not in terms]
    if missing or unknown:
        raise ValueError(f"components must give a value for each of {terms}; missing {missing}, unknown {unknown}.")
    values = {t: float(components[t]) for t in terms}
    bad = {t: v for t, v in values.items() if not (math.isfinite(v) and v >= 0)}
    if bad:
        raise ValueError(f"A variance component is a non-negative number; {bad} are not.")
    if sum(values.values()) == 0:
        raise ValueError("The components are all zero, so %GRR has no total to be a percentage of.")
    return values


def _precision(
    ems: Mapping[str, Mapping[str, int]],
    df: Mapping[str, int],
    own: str,
    values: Mapping[str, float],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Return the quantiles of each component's estimate, and of %GRR, over simulated studies."""
    terms = list(values)
    coefficients = np.array([[ems[t].get(c, 0) for c in terms] for t in terms], dtype=float)
    expected = coefficients @ np.array([values[t] for t in terms])
    nu = np.array([df[t] for t in terms], dtype=float)
    mean_squares = expected[:, None] * rng.chisquare(nu[:, None], size=(len(terms), N_DRAWS)) / nu[:, None]
    estimates = np.maximum(np.linalg.solve(coefficients, mean_squares), 0.0)  # a negative estimate is set to zero
    estimate = dict(zip(terms, estimates, strict=True))
    gauge = sum(estimate[t] for t in terms if t != own)
    total = gauge + estimate[own]
    with np.errstate(invalid="ignore", divide="ignore"):  # a study whose estimates are all zero has no %GRR
        grr = 100 * np.sqrt(gauge / total)
    truth_gauge = sum(values[t] for t in terms if t != own)
    rows = {**estimate, "%GRR": grr}
    planned = {**values, "%GRR": 100 * math.sqrt(truth_gauge / (truth_gauge + values[own]))}
    return pd.DataFrame(
        {
            "value": [planned[name] for name in rows],
            **{f"q{round(100 * q):02d}": [np.nanquantile(r, q) for r in rows.values()] for q in QUANTILES},
            "zero": [float(np.mean(r == 0)) for r in rows.values()],
        },
        index=pd.Index(list(rows), name="component"),
    )
