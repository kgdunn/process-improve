# (c) Kevin Dunn, 2010-2026. MIT License.

"""Judge the effects of an unreplicated two-level factorial from the estimates alone (#803 H3).

A book or a report often prints the effects and not the runs behind them. Three checks need
only the estimates:

- :func:`lenth` sets Lenth's (1989) margins from the estimates themselves and names the
  effects beyond them, as ``analyze_experiment`` does for a fitted model.
- :func:`normal_plot_line` fits the straight line a normal plot is read by: its slope
  estimates the standard deviation of the values, its intercept their mean.
- :func:`aberrant_run` looks for one observation in error (Box and Draper, 2007,
  Appendix 4B, after Daniel, 1959) from the signs of the effects that are not active.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from process_improve.experiments._analyses.lenth import (
    NO_NOISE,
    _independent_samples,
    beyond,
    few_effects_note,
    lenth_margins,
    pseudo_standard_error,
)


def _as_values(values: Mapping[str, float] | Sequence[float] | pd.Series, what: str) -> pd.Series:
    """Return at least two finite values as a float Series with unique labels."""
    series = pd.Series(values, dtype=float)
    if len(series) < 2:
        raise ValueError(f"Give at least two {what}; {len(series)} were given.")
    if not series.index.is_unique:
        raise ValueError(f"The {what} repeat a name: {list(dict.fromkeys(series.index[series.index.duplicated()]))}.")
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError(f"The {what} must be finite numbers; {list(series.index[~np.isfinite(series)])} are not.")
    return series


def _plotting_positions(n: int) -> np.ndarray:
    """Return the probabilities the ordered values of a probability plot are drawn at: ``(i - 1/2) / n``.

    The one definition behind the plots of effects, the plot of residuals and :func:`normal_plot_line`.
    """
    return (np.arange(1, n + 1) - 0.5) / n


def _normal_scores(values: pd.Series) -> pd.DataFrame:
    """Return each value's plotting position, ``(i - 1/2) / m`` for the ``i``-th smallest, and its normal score."""
    rank = stats.rankdata(values.to_numpy(), method="ordinal").astype(int)
    position = _plotting_positions(len(values))[rank - 1]
    return pd.DataFrame({"plotting_position": position, "normal_score": stats.norm.ppf(position)}, index=values.index)


def normal_plot_line(values: Mapping[str, float] | Sequence[float] | pd.Series) -> dict[str, Any]:
    """Fit the straight line of a normal plot: the ordered values on their normal scores, by least squares.

    The ``i``-th smallest of ``m`` values is plotted at the probability ``(i - 1/2) / m``, at its
    normal score, the standard normal quantile of that probability (Box and Draper, 2007,
    Appendix 4B). On a normal plot of a sample the line's intercept, at a score of 0, estimates
    the mean and its slope the standard deviation. On one of effect estimates with the active
    effects left out, the slope estimates the standard error of an effect. The least-squares
    line stands in for one drawn by eye.

    Parameters
    ----------
    values : mapping of str to float, sequence of float or pandas.Series
        The values, at least two. Named values keep their names.

    Returns
    -------
    dict
        ``points``, a DataFrame of the values in ascending order with each ``value``, its
        ``plotting_position`` and its ``normal_score``; and the line's ``intercept`` and
        ``slope``, both in the units of the values.

    Raises
    ------
    ValueError
        For fewer than two values, a repeated name, or a missing or infinite value.

    Examples
    --------
    >>> line = normal_plot_line([5.66, 6.03, 6.04, 6.38, 6.38, 6.46, 6.59, 6.64, 6.88, 6.91])
    >>> round(line["intercept"], 3), round(line["slope"], 3)
    (6.397, 0.39)
    """
    series = _as_values(values, "values")
    points = pd.concat([series.rename("value"), _normal_scores(series)], axis=1).sort_values("normal_score")
    fit = stats.linregress(points["normal_score"], points["value"])
    return {"points": points, "intercept": float(fit.intercept), "slope": float(fit.slope)}


def lenth(effects: Mapping[str, float] | pd.Series, alpha: float = 0.05) -> dict[str, Any]:
    """Lenth's method for effect estimates given without their runs.

    Lenth (1989) estimates the standard error of an effect from the effects themselves. With
    ``m`` effects ``c_j``, ``s0 = 1.5 median |c_j|`` and the pseudo standard error is
    ``PSE = 1.5 median {|c_j| : |c_j| < 2.5 s0}``. An effect beyond the margin of error
    ``ME = t(1 - alpha/2; m/3) PSE`` is active. The simultaneous margin of error ``SME`` holds
    the level ``alpha`` for the ``m`` effects together. The estimates must be separate estimates
    of one variance, as the effects of a two-level factorial or of an orthogonal fraction are.

    Each effect's t-ratio, ``c_j / PSE``, carries the simulated p-values that
    ``analyze_experiment`` reports (Ye and Hamada, 2000): of one ratio, and of the largest of
    ``m``, at least that large when nothing is active.

    Parameters
    ----------
    effects : mapping of str to float or pandas.Series
        Each effect's name and estimate, at least two. Contrasts on any one scale serve as well.
    alpha : float
        The significance level, between 0 and 1.

    Returns
    -------
    dict
        ``pseudo_standard_error``, ``margin_of_error`` and ``simultaneous_margin_of_error``
        (Lenth's PSE, ME and SME) and the ``significance_level``; ``active``, the names of the
        effects beyond the margin of error, largest first; and ``effects``, a DataFrame in the
        order given with each ``effect``, its ``plotting_position`` and ``normal_score`` on a
        normal plot, its ``t_ratio``, ``p_value`` and ``p_value_simultaneous``, and whether it
        is ``beyond_margin`` and ``beyond_simultaneous_margin``. With two or three effects there is a ``note``
        too, on what the method cannot do with so few.

    Raises
    ------
    ValueError
        For fewer than two effects, a repeated name, a missing or infinite estimate, ``alpha``
        outside (0, 1), or a pseudo standard error of 0 but for rounding, as when many of the
        estimates are exactly 0.

    Examples
    --------
    The contrasts of Box and Draper's (2007) Exercise 4.2:

    >>> contrasts = {"1": 18, "2": 21, "12": 3, "3": 6, "13": 0, "23": 4, "123": -1, "4": 24,
    ...              "14": -8, "24": 11, "124": -9, "34": 3, "134": 1, "234": 1, "1234": -2}
    >>> result = lenth(contrasts)
    >>> result["pseudo_standard_error"], round(result["margin_of_error"], 1), result["active"]
    (4.5, 11.6, ['4', '2', '1'])
    """
    series = _as_values(effects, "effects")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    sizes = np.abs(series.to_numpy())
    pse = pseudo_standard_error(sizes)
    if pse == 0:
        raise ValueError(NO_NOISE)
    me, sme = lenth_margins(pse, len(series), alpha)
    one, largest = _independent_samples(len(series))
    table = pd.concat([series.rename("effect"), _normal_scores(series)], axis=1)
    table["t_ratio"] = series / pse
    table["p_value"] = beyond(one, sizes / pse)
    table["p_value_simultaneous"] = beyond(largest, sizes / pse)
    table["beyond_margin"] = sizes > me
    table["beyond_simultaneous_margin"] = sizes > sme
    note = few_effects_note(len(series))
    return {
        "pseudo_standard_error": pse,
        "margin_of_error": me,
        "simultaneous_margin_of_error": sme,
        "significance_level": alpha,
        "active": list(table.index[table["beyond_margin"]][np.argsort(-sizes[table["beyond_margin"]], kind="stable")]),
        "effects": table,
        **({"note": note} if note else {}),
    }


def _factors_of(name: str) -> list[str]:
    """Return the factors an effect's name multiplies: ``A:B`` by its colons, ``AB`` or ``13`` by its letters."""
    if ":" in name:
        return name.split(":")
    return list(name) if re.fullmatch(r"[A-Z]+|[1-9]+", name) else [name]


def aberrant_run(
    effects: Mapping[str, float] | pd.Series, active: str | Sequence[str] = (), factors: Sequence[str] | None = None
) -> dict[str, Any]:
    """Look for one observation in error in an unreplicated two-level factorial, from its effects alone.

    In a factorial of ``N`` runs, an observation too large by ``delta`` adds ``delta / (N/2)``
    to every effect whose column has a plus in that run, and takes it from every effect with a
    minus. With the active effects set aside, the signs of the others then follow that run's
    row of signs, or its opposite for an observation too small (Box and Draper, 2007,
    Appendix 4B, after Daniel, 1959). Each run is scored by how many of the inlying effects
    agree with its row of signs, and how many with the opposite. A run far ahead of the others
    is suspect; when two or more runs share the lead, none stands out.

    Parameters
    ----------
    effects : mapping of str to float or pandas.Series
        The ``2**k - 1`` effects of a full factorial in ``k`` factors, each named by its
        factors: ``"A:B"``, or ``"AB"`` and ``"12"`` when every factor is one capital letter or
        one of the digits 1 to 9. Give them on the scale of an effect, the difference of two
        averages, for the estimated error to be in the units of the response.
    active : str or sequence of str
        The effect, or effects, to set aside as real, such as :func:`lenth`'s ``active``.
    factors : sequence of str, optional
        The factors in the order of the design's columns, the first changing fastest, which
        numbers the runs. By default the letters or digits in order when each factor is one
        character, and otherwise the order in which the main effects are given, as
        :func:`yates_table` and ``analyze_experiment`` give them.

    Returns
    -------
    dict
        ``runs``, a DataFrame of the ``N = 2**k`` runs in standard order (the first factor
        changing fastest), numbered from 1, with each factor's level (-1 or +1), ``matches`` and
        ``opposite``, the numbers of inlying effects whose sign agrees with the run's sign in
        their column and with its opposite, and ``error``, the least-squares estimate of how
        much the run's observation is too large (negative: too small) were it the only one in
        error; ``suspected_run``, the run with the most agreements either way, and its
        ``error``, both None when two or more runs share the most; and ``inlying``, the number
        of effects compared.

    Raises
    ------
    ValueError
        For a repeated name or a missing or infinite estimate; when the names do not make up
        the effects of a full factorial; when ``active`` names an effect not given, or every
        one of them; or when ``factors`` does not list each factor once.

    Examples
    --------
    Table 4B.2 of Box and Draper (2007), with the effects 2 and 3 set aside:

    >>> estimates = {"1": -0.80, "2": -4.22, "3": 3.71, "4": 1.01, "12": 0.91, "13": -2.49, "14": -0.58,
    ...              "23": -0.80, "24": -1.18, "34": 1.49, "123": 1.20, "124": 0.72, "134": 0.40,
    ...              "234": -1.58, "1234": 1.52}
    >>> check = aberrant_run(estimates, active=["2", "3"])
    >>> check["suspected_run"], int(check["runs"].loc[13, "matches"]), check["inlying"]
    (13, 12, 13)
    """
    series = _as_values(effects, "effects")
    active = [active] if isinstance(active, str) else list(active)
    if unknown := [name for name in active if name not in series.index]:
        raise ValueError(f"{unknown} are named active but are not among the effects.")
    terms = {name: _factors_of(str(name)) for name in series.index}
    named = sorted({factor for term in terms.values() for factor in term})
    k = len(named)
    if (
        len({frozenset(term) for term in terms.values() if len(set(term)) == len(term)}) != 2**k - 1
        or len(terms) != 2**k - 1
    ):
        raise ValueError(
            f"The effects must be the {2**k - 1} effects of a full factorial in the factors {named}, each naming a "
            f"different set of them; {len(terms)} were given. A name without colons is read letter by letter only "
            "when it is in capitals or the digits 1 to 9 ('AB', '13'); write the others with colons ('a:b')."
        )
    if factors is None:
        factors = named if all(len(f) == 1 for f in named) else [term[0] for term in terms.values() if len(term) == 1]
    elif sorted(factors) != named:
        raise ValueError(f"factors must list each of the factors {named} once; got {list(factors)}.")
    inlying = series.drop(active)
    if inlying.empty:
        raise ValueError("Every effect is named active, so none is left to compare with the runs.")

    levels = 2 * ((np.arange(2**k)[:, np.newaxis] >> np.arange(k)) & 1) - 1  # standard order
    column = {factor: j for j, factor in enumerate(factors)}
    signs = np.column_stack([levels[:, [column[f] for f in terms[name]]].prod(axis=1) for name in inlying.index])
    estimates = inlying.to_numpy()
    runs = pd.DataFrame(levels, columns=list(factors), index=pd.RangeIndex(1, 2**k + 1, name="run"))
    runs["matches"] = (signs == np.sign(estimates)).sum(axis=1)
    runs["opposite"] = (signs == -np.sign(estimates)).sum(axis=1)
    runs["error"] = 2**k / 2 * signs @ estimates / len(estimates)
    most = np.maximum(runs["matches"].to_numpy(), runs["opposite"].to_numpy())
    leaders = np.flatnonzero(most == most.max())
    suspected = int(leaders[0]) + 1 if len(leaders) == 1 else None
    return {
        "runs": runs,
        "suspected_run": suspected,
        "error": None if suspected is None else float(runs["error"].to_numpy()[suspected - 1]),
        "inlying": len(estimates),
    }
