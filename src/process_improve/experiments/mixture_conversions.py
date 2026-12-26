# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Mixture blends in other coordinates: ratio variables, and component amounts.

**Ratio variables.** A recipe is often set by ratios of its components, such as
:math:`r_1 = x_2 / x_1` and :math:`r_2 = x_2 / x_3`, and the ratios vary freely where the
proportions do not: a factorial or composite design in the ratios is a mixture design in the
proportions (Box and Draper 2007, Sections 18.1 and 18.2). With :math:`q` components, :math:`q - 1`
ratios of two components that link every component fix the blend, since its proportions add up to
the mixture's total. For the two ratios above,

.. math::

    x_1 = r_2 / r, \qquad x_2 = r_1 r_2 / r, \qquad x_3 = r_1 / r, \qquad r = r_1 + r_2 + r_1 r_2.

A ratio may also divide sums of components, as Kissell and Marshall's ratios of baking powder to
the rest of a cake batter, of shortening to flour, sugar and water, and so on (Box and Draper 2007,
Eq. 18.2.7). :func:`ratios_to_proportions` gives the blend that such ratios fix, and refuses ratios
that fix none or more than one; :func:`proportions_to_ratios` gives the ratios of a blend.

**Component amounts.** Leaving components out of a mixture design gives a design in the amounts
of the components kept, :math:`a_i = x_i`, whose total amount :math:`A = \sum a_i` now varies
(Box and Draper 2007, Section 18.4). Leaving one component out of the {4, 3} simplex lattice gives
the lattices {3, 3}, {3, 2}, {3, 1} and {3, 0} at :math:`A = 1, 2/3, 1/3` and 0.
:func:`project_mixture` gives the amounts, the total amount, the blend of the kept components, and
the lattice that the blends at each amount repeat.

Examples
--------
The enamel of Box and Draper (2007), Section 18.1: :math:`r_1 = x_2 / x_1 = 0.75` and
:math:`r_2 = x_2 / x_3 = 0.60`.

>>> import pandas as pd
>>> definition = {"r1": ("x2", "x1"), "r2": ("x2", "x3")}
>>> ratios_to_proportions(pd.DataFrame({"r1": [0.75], "r2": [0.60]}), definition).round(3)
     x2     x1     x3
0  0.25  0.333  0.417

A factorial in the ratios is a mixture design in the proportions: Kenworthy's 3 x 3 factorial in
the two ratios, Table 18.1.

>>> levels = pd.MultiIndex.from_product([[0.75, 1.0, 1.25], [0.60, 0.75, 0.90]], names=["r1", "r2"])
>>> design = levels.to_frame(index=False)
>>> design.join(ratios_to_proportions(design, definition)[["x1", "x2", "x3"]].round(3))
     r1    r2     x1     x2     x3
0  0.75  0.60  0.333  0.250  0.417
1  0.75  0.75  0.364  0.273  0.364
2  0.75  0.90  0.387  0.290  0.323
3  1.00  0.60  0.273  0.273  0.455
4  1.00  0.75  0.300  0.300  0.400
5  1.00  0.90  0.321  0.321  0.357
6  1.25  0.60  0.231  0.288  0.481
7  1.25  0.75  0.255  0.319  0.426
8  1.25  0.90  0.275  0.344  0.382
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from process_improve.experiments._analyses.mixture import BLEND_SUM_TOLERANCE
from process_improve.experiments.designs_utils import off_the_total

#: A kept amount this small, as a fraction of the total, is none: the blend of the kept components is undefined.
_NO_AMOUNT = 1e-9

#: A ratio's numerator and denominator, each a list of the components whose sum it is.
_Pair = tuple[list[str], list[str]]


def ratios_to_proportions(
    ratios: pd.DataFrame, definition: Mapping[str, tuple[str | Sequence[str], str | Sequence[str]]], total: float = 1.0
) -> pd.DataFrame:
    """Return the blends that the ratios of their components give.

    Parameters
    ----------
    ratios : pandas.DataFrame
        One row per blend and one column per ratio, named as in ``definition``. Every ratio is a
        finite number above zero.
    definition : mapping of str to (str or list of str, str or list of str)
        Each ratio's numerator and denominator: a component, or a list of components whose sum it
        is: ``{"r1": ("x2", "x1"), "r2": ("x3", ["x4", "x5"]), ...}``. With ``q`` components there
        are ``q - 1`` ratios, and together they link every component.
    total : float, default 1.0
        What the components of a blend add up to: 1 for proportions, 100 for percentages.

    Returns
    -------
    pandas.DataFrame
        One row per blend, with the index of ``ratios``, and one column per component, in the
        order ``definition`` first names them. A component that is only part of a sum can be zero.

    Raises
    ------
    ValueError
        If ``definition`` is not ``q - 1`` ratios that link ``q`` components, ``ratios`` does not
        have one column for each of them, a ratio is not a finite number above zero, ``total``
        is not a finite number above zero, or ratios of sums fix no blend (they contradict each
        other, need a component below zero, or are too far from 1 to work out in floating point)
        or more than one (some say the same thing, or only ever take the sum of some
        components).
    TypeError
        If ``ratios`` is not a DataFrame.

    See Also
    --------
    proportions_to_ratios : The ratios of given blends.

    Examples
    --------
    >>> import pandas as pd
    >>> definition = {"r1": ("x2", "x1"), "r2": ("x2", "x3")}
    >>> blends = ratios_to_proportions(pd.DataFrame({"r1": [0.75], "r2": [0.75]}), definition)
    >>> blends.round(3).to_dict("records")
    [{'x2': 0.273, 'x1': 0.364, 'x3': 0.364}]
    """
    components, sides, order = _linked(definition)
    total = _check_total(total)
    values = _columns(ratios, list(definition), "ratios")
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError("Every ratio must be a finite number above zero.")
    if any(len(top) + len(bottom) > 2 for top, bottom in sides.values()):
        found = _solved(values, sides, components, total)
        return pd.DataFrame(found, index=ratios.index, columns=components)
    by_name = dict(zip(definition, np.log(values).T, strict=True))
    # In logarithms, so that a chain of very small or very large ratios does not overflow.
    logs = {components[0]: np.zeros(len(values))}
    for name in order:
        (numerator,), (denominator,) = sides[name]
        if numerator in logs:
            logs[denominator] = logs[numerator] - by_name[name]
        else:
            logs[numerator] = logs[denominator] + by_name[name]
    found = np.column_stack([logs[c] for c in components])
    found = np.exp(found - found.max(axis=1, keepdims=True, initial=-np.inf))
    return pd.DataFrame(total * found / found.sum(axis=1, keepdims=True), index=ratios.index, columns=components)


def proportions_to_ratios(
    blends: pd.DataFrame, definition: Mapping[str, tuple[str | Sequence[str], str | Sequence[str]]]
) -> pd.DataFrame:
    """Return the ratios of the components of each blend.

    Parameters
    ----------
    blends : pandas.DataFrame
        One row per blend, with a column for each component that ``definition`` names. The
        components are non-negative, and no denominator is zero.
    definition : mapping of str to (str or list of str, str or list of str)
        Each ratio's numerator and denominator, a component or a sum of them, as for
        :func:`ratios_to_proportions`.

    Returns
    -------
    pandas.DataFrame
        One row per blend, with the index of ``blends``, and one column per ratio. A numerator of
        zero gives a ratio of zero, which :func:`ratios_to_proportions` does not take: a blend on
        the boundary of the simplex does not convert back.

    Raises
    ------
    ValueError
        If ``definition`` is not ``q - 1`` ratios that link ``q`` components, a component is
        missing from ``blends``, or a component is negative, missing or makes a denominator zero.
    TypeError
        If ``blends`` is not a DataFrame.

    See Also
    --------
    ratios_to_proportions : The blends that given ratios make.

    Examples
    --------
    >>> import pandas as pd
    >>> definition = {"r1": ("x2", "x1"), "r2": ("x2", "x3")}
    >>> blend = pd.DataFrame({"x1": [0.4], "x2": [0.2], "x3": [0.4]})
    >>> proportions_to_ratios(blend, definition).to_dict("records")
    [{'r1': 0.5, 'r2': 0.5}]
    """
    components, sides, _ = _linked(definition)
    values = _columns(blends, components, "blends")
    if not (np.isfinite(values).all() and (values >= 0).all()):
        raise ValueError("Every component of a blend must be a finite number of at least zero.")
    amounts = dict(zip(components, values.T, strict=True))
    found = {}
    for name, (top, bottom) in sides.items():
        denominator = np.asarray(sum(amounts[c] for c in bottom))
        if (denominator == 0).any():
            raise ValueError(
                f"The ratio {name!r} divides by {' + '.join(map(str, bottom))!r}, which is zero in some blends."
            )
        found[name] = sum(amounts[c] for c in top) / denominator
    return pd.DataFrame(found, index=blends.index)


def project_mixture(
    design: pd.DataFrame, drop: Iterable[str], total: float = 1.0, *, components: Iterable[str] | None = None
) -> dict[str, Any]:
    """Leave components out of a mixture design, and return the design in the amounts of those kept.

    Parameters
    ----------
    design : pandas.DataFrame
        One row per blend, with a column for each component, each blend's components adding up to
        ``total`` to within 1% of it (proportions printed to three decimals add up to 0.999).
    drop : list of str
        The components to leave out. At least one component is kept.
    total : float, default 1.0
        What the components of a blend add up to: 1 for proportions, 100 for percentages.
    components : list of str or None
        The columns of ``design`` that are the components; by default every column. Name them
        when ``design`` holds other columns, such as the ``RunOrder`` of a generated design.

    Returns
    -------
    dict
        ``"amounts"``
            A DataFrame with the kept components' amounts, as in ``design``, and ``"total"``,
            their sum.
        ``"blends"``
            A DataFrame with each kept component as a proportion of the kept amount, so that each
            row adds up to ``total``; a row is missing (NaN) where the kept amount is zero, below
            ``1e-9 * total``.
        ``"runs_per_amount"``
            A Series of the number of runs at each total amount, from the largest amount. Amounts
            within 1% of the total of the largest in their group are one amount, given as their
            median, as the check that each blend adds up to ``total`` allows.
        ``"lattices"``
            A DataFrame with the same index as ``"runs_per_amount"``, and the {q, m} simplex lattice
            that the blends at each amount repeat: ``"n_components"`` (q, the number of components
            kept), ``"degree"`` (m) and ``"copies"`` (the times each of the lattice's blends is
            run). The degree is the smallest whose every blend is run, equally often, with each
            kept component's amount within 1% of the total of its amount at the lattice's point,
            as the check that each blend adds up to ``total`` allows; it stops where the lattice's
            points at that amount are no longer 2% of the total apart. Runs whose kept amount is within 1% of
            the total of zero are copies of {q, 0}, the one point with no amount. Where the blends
            are not equal copies of every blend of one lattice, as for a simplex centroid, the
            degree and the copies are missing (``pd.NA``); with one component kept, every blend is
            the same at any degree, so the degree is missing and the copies are the runs.

    Raises
    ------
    ValueError
        If ``drop`` names a component that is not one of ``components``, names none, or leaves none;
        a kept component is named ``"total"``; a component is not a column of ``design`` or does not
        hold numbers; a blend has a component that is negative or missing, or components that do
        not add up to ``total``; or ``total`` is not a finite number above zero.
    TypeError
        If ``design`` is not a DataFrame, or ``drop`` or ``components`` is a string or not a list.

    Examples
    --------
    The {3, 2} simplex lattice with the third component left out: three runs at a total amount of
    1, two at 1/2, and one at 0.

    >>> import pandas as pd
    >>> lattice = pd.DataFrame(
    ...     [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], columns=["a", "b", "c"]
    ... )
    >>> projected = project_mixture(lattice, drop=["c"])
    >>> projected["runs_per_amount"].to_dict()
    {1.0: 3, 0.5: 2, 0.0: 1}

    The runs at each amount are the {2, 2}, {2, 1} and {2, 0} lattices of the two kept components.

    >>> projected["lattices"].reset_index()
       total  n_components  degree  copies
    0    1.0             2       2       1
    1    0.5             2       1       1
    2    0.0             2       0       1
    """
    if not isinstance(design, pd.DataFrame):
        raise TypeError(f"design must be a DataFrame, not {type(design).__name__}.")
    total = _check_total(total)
    names = list(design.columns) if components is None else _names(components, "components")
    left_out = _names(drop, "drop")
    unknown = [name for name in left_out if name not in names]
    kept = [name for name in names if name not in left_out]
    if unknown or not left_out or not kept:
        raise ValueError(f"drop must name some of the components {names} and keep at least one; got {left_out}.")
    if "total" in kept:
        raise ValueError("A kept component is named 'total', the name of the kept amount's column; rename it.")
    values = _columns(design, names, "design")
    if not (np.isfinite(values).all() and (values >= 0).all()):
        raise ValueError("Every component of a blend must be a finite number of at least zero.")
    sums = values.sum(axis=1)
    off = off_the_total(sums, total)
    if off.size:
        raise ValueError(
            f"The components {names} of each blend of design must add up to the total, {total}: the blend in "
            f"row {design.index[off[0]]!r} adds up to {sums[off[0]]:g}. If design holds columns that are not "
            "components, name the components with components=[...]."
        )
    amounts = design[kept].astype(float)
    kept_total = amounts.sum(axis=1)
    blends = total * amounts.div(kept_total.where(kept_total > _NO_AMOUNT * total), axis=0)
    groups = _runs_at_each_amount(kept_total.to_numpy(), BLEND_SUM_TOLERANCE * total)
    index = pd.Index([float(np.median(kept_total.to_numpy()[group])) for group in groups], name="total")
    proportions, fractions = blends.to_numpy() / total, kept_total.to_numpy() / total
    lattices = pd.DataFrame(
        [_lattice(proportions[group], fractions[group]) for group in groups],
        index=index,
        columns=["n_components", "degree", "copies"],
    ).astype("Int64")
    return {
        "amounts": amounts.assign(total=kept_total),
        "blends": blends,
        "runs_per_amount": pd.Series([len(group) for group in groups], index=index, name="runs", dtype=int),
        "lattices": lattices,
    }


def _runs_at_each_amount(amounts: np.ndarray, tolerance: float) -> list[np.ndarray]:
    """Return the rows at each amount, from the largest, with amounts within ``tolerance`` as one."""
    groups: list[list[int]] = []
    for row in np.argsort(-amounts, kind="stable"):
        # Measured from the largest amount of the group, so a run of close amounts does not chain into one.
        if groups and amounts[groups[-1][0]] - amounts[row] <= tolerance:
            groups[-1].append(int(row))
        else:
            groups.append([int(row)])
    return [np.array(group) for group in groups]


def _lattice(proportions: np.ndarray, amounts: np.ndarray) -> tuple[int, int | None, int | None]:
    """Return the number of components, the degree and the copies of the simplex lattice that these blends repeat.

    ``proportions`` holds each run's blend of the kept components, adding up to 1; ``amounts`` each run's kept
    amount as a fraction of the total. The degree and copies are None where the blends are not equal copies of
    every blend of one lattice.
    """
    n_runs, n_components = proportions.shape
    no_amount = amounts <= BLEND_SUM_TOLERANCE
    if no_amount.all():
        return n_components, 0, n_runs
    if no_amount.any():
        return n_components, None, None
    if n_components == 1:
        return 1, None, n_runs
    # Within 1% of the total in amounts, as the blend sum's check allows. At degree m the lattice's points are
    # (smallest amount) / m apart, and points closer than twice the tolerance cannot be told apart.
    for degree in range(1, int(amounts.min() / (2 * BLEND_SUM_TOLERANCE)) + 1):
        n_points = math.comb(n_components + degree - 1, degree)
        if n_points > n_runs:
            break
        parts = np.round(proportions * degree)
        off = np.abs(proportions - parts / degree) * amounts[:, None]
        if n_runs % n_points or off.max() > BLEND_SUM_TOLERANCE or (parts.sum(axis=1) != degree).any():
            continue
        _, counts = np.unique(parts, axis=0, return_counts=True)
        if len(counts) == n_points and (counts == counts[0]).all():
            return n_components, degree, int(counts[0])
    return n_components, None, None


def _linked(
    definition: Mapping[str, tuple[str | Sequence[str], str | Sequence[str]]],
) -> tuple[list[str], dict[str, _Pair], list[str]]:
    """Return the components a definition names, each ratio's two groups of them, and the ratios in an order that
    reaches each component from the first.
    """
    if not isinstance(definition, Mapping) or not definition:
        raise ValueError("definition must map each ratio's name to its (numerator, denominator) components.")
    components: list[str] = []
    sides: dict[str, _Pair] = {}
    for name, pair in definition.items():
        # A list or tuple is a group of components; anything else, such as an integer column name, is one.
        groups: list[list[Any]] = (
            [list(s) if isinstance(s, tuple | list) else [s] for s in pair] if isinstance(pair, tuple | list) else []
        )
        named = [c for group in groups for c in group]
        valid = len(groups) == 2 and all(groups) and all(isinstance(c, Hashable) for c in named)
        if not (valid and len(named) == len(set(named))):
            raise ValueError(
                f"The ratio {name!r} must be two different components, (numerator, denominator), or two groups of "
                "different components whose sums it divides."
            )
        sides[name] = (groups[0], groups[1])
        components += [c for c in named if c not in components]
    if len(definition) != len(components) - 1:
        raise ValueError(
            f"{len(components)} components need {len(components) - 1} ratios that link them all; "
            f"definition has {len(definition)}."
        )
    reached, order, left = {components[0]}, [], dict(sides)
    while left:
        step = next((name for name, (top, bottom) in left.items() if reached.intersection(top + bottom)), None)
        if step is None:
            raise ValueError(f"The ratios do not link {sorted(set(components) - reached)} with {sorted(reached)}.")
        reached.update(*left.pop(step))
        order.append(step)
    return components, sides, order


def _solved(values: np.ndarray, sides: dict[str, _Pair], components: list[str], total: float) -> np.ndarray:
    """Return the blends of ratios of sums of components, from the linear equations that the ratios and the total give.

    Each ratio r of the sum of the components ``top`` to the sum of ``bottom`` says that sum(top) - r sum(bottom) = 0,
    and the components add up to the total: one equation for each component.
    """
    column = {c: i for i, c in enumerate(components)}
    system = np.zeros((len(values), len(components), len(components)))
    for k, (top, bottom) in enumerate(sides.values()):
        system[:, k, [column[c] for c in top]] = 1.0
        system[:, k, [column[c] for c in bottom]] = -values[:, [k]]
    system[:, -1, :] = 1.0
    # The rank to rounding error, as solve refuses only an exact zero pivot and gives one of many blends otherwise.
    rows = np.flatnonzero(np.linalg.matrix_rank(system) < len(components)).tolist()
    if rows:
        raise ValueError(
            f"The ratios of rows {rows} do not fix a blend: some of them say the same thing, or they only ever take "
            "the sum of some components."
        )
    wanted = np.zeros((len(values), len(components), 1))
    wanted[:, -1] = total
    found = np.linalg.solve(system, wanted)[..., 0]
    # Ratios that contradict each other can still solve, to a blend in which one of them is zero over zero, and ratios
    # far from 1 to one whose small components are rounding error: the blend must give back the ratios it came from.
    with np.errstate(divide="ignore", invalid="ignore"):
        given = np.column_stack(
            [
                found[:, [column[c] for c in top]].sum(axis=1) / found[:, [column[c] for c in bottom]].sum(axis=1)
                for top, bottom in sides.values()
            ]
        )
    # A component that is only part of a sum may be zero, and the solve leaves it a rounding error from zero.
    off = (found < -1e-9 * total).any(axis=1) | ~np.isclose(given, values, rtol=1e-6, atol=0).all(axis=1)
    if off.any():
        raise ValueError(
            f"No blend has the ratios of rows {np.flatnonzero(off).tolist()}: they contradict each other, need a "
            "component below zero, or are too far from 1 to work out in floating point."
        )
    return np.clip(found, 0.0, None)


def _columns(frame: pd.DataFrame, names: list[str], label: str) -> np.ndarray:
    """Return the named numeric columns of a frame as floats, refusing a frame without them."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame, not {type(frame).__name__}.")
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"{label} has no column {missing}.")
    repeated = sorted({name for name in names if (frame.columns == name).sum() > 1})
    if repeated:
        raise ValueError(f"{label} has more than one column named {repeated}.")
    try:
        return frame[names].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"The columns {names} of {label} must hold numbers.") from None


def _names(names: Iterable[str], label: str) -> list[str]:
    """Return a list of names given as any list-like, refusing a single string."""
    if isinstance(names, str) or not isinstance(names, Iterable):
        raise TypeError(f"{label} must be a list of component names, not {names!r}.")
    return list(names)


def _check_total(total: float) -> float:
    """Return the total as a float, refusing one that is not a finite number above zero."""
    if (
        isinstance(total, bool | np.bool_)
        or not isinstance(total, numbers.Real)
        or not (math.isfinite(total) and total > 0)
    ):
        raise ValueError(f"total must be a finite number above zero, not {total!r}.")
    return float(total)
