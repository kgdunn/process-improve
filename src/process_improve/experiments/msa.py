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
:func:`~process_improve.experiments.random_effects.variance_components`.

References
----------
AIAG (2010), *Measurement Systems Analysis Reference Manual*, 4th edition.
Burdick, R. K., Borror, C. M. and Montgomery, D. C. (2005), *Design and Analysis of Gauge R&R
Studies*, SIAM and ASA.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from process_improve._random import check_random_state
from process_improve.experiments.random_effects import ERROR, _nesting, expected_mean_squares

RANDOMIZE = ("within_operator", "full")

#: The number of simulated studies behind the planning quantiles. A quantile's Monte Carlo standard error is then a
#: few percent of the estimate's standard deviation: 1.5% at the 5% and 95% points of a normal estimate, 3% of an
#: exponential one's (a component on 2 degrees of freedom).
N_DRAWS = 20_000

#: The planning quantiles: the median, and the middle 90% of the estimates.
QUANTILES = (0.05, 0.5, 0.95)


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
        result["precision"] = _precision(ems["ems"], df, own, _planning_values(components, terms), rng)
    return result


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
