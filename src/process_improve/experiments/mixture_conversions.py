# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Mixture blends in other coordinates: ratio variables, and component amounts.

**Ratio variables.** A recipe is often set by ratios of its components, such as
:math:`r_1 = x_2 / x_1` and :math:`r_2 = x_2 / x_3`, and the ratios vary freely where the
proportions do not: a factorial or composite design in the ratios is a mixture design in the
proportions (Box and Draper 2007, Sections 18.1 and 18.2). With :math:`q` components, :math:`q - 1`
ratios that link every component fix the blend, since its proportions add up to the mixture's
total. For the two ratios above,

.. math::

    x_1 = r_2 / r, \qquad x_2 = r_1 r_2 / r, \qquad x_3 = r_1 / r, \qquad r = r_1 + r_2 + r_1 r_2.

:func:`ratios_to_proportions` gives the blend for any such set of ratios, and
:func:`proportions_to_ratios` gives the ratios of a blend.

**Component amounts.** Leaving components out of a mixture design gives a design in the amounts
of the components kept, :math:`a_i = x_i`, whose total amount :math:`A = \sum a_i` now varies
(Box and Draper 2007, Section 18.4). Leaving one component out of the {4, 3} simplex lattice gives
the lattices {3, 3}, {3, 2}, {3, 1} and {3, 0} at :math:`A = 1, 2/3, 1/3` and 0.
:func:`project_mixture` gives the amounts, the total amount and the blend of the kept components.

Examples
--------
The enamel of Box and Draper (2007), Section 18.2: :math:`r_1 = x_2 / x_1 = 0.75` and
:math:`r_2 = x_2 / x_3 = 0.60`.

>>> import pandas as pd
>>> definition = {"r1": ("x2", "x1"), "r2": ("x2", "x3")}
>>> ratios_to_proportions(pd.DataFrame({"r1": [0.75], "r2": [0.60]}), definition).round(3)
     x2     x1     x3
0  0.25  0.333  0.417
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

#: How far a blend's components may add up from the total and still be a blend.
_TOTAL_TOLERANCE = 1e-6


def ratios_to_proportions(
    ratios: pd.DataFrame, definition: Mapping[str, tuple[str, str]], total: float = 1.0
) -> pd.DataFrame:
    """Return the blends that the ratios of their components give.

    Parameters
    ----------
    ratios : pandas.DataFrame
        One row per blend and one column per ratio, named as in ``definition``. Every ratio is a
        finite number above zero.
    definition : mapping of str to (str, str)
        Each ratio's numerator and denominator components: ``{"r1": ("x2", "x1"), ...}``. With
        ``q`` components there are ``q - 1`` ratios, and together they link every component.
    total : float, default 1.0
        What the components of a blend add up to: 1 for proportions, 100 for percentages.

    Returns
    -------
    pandas.DataFrame
        One row per blend, with the index of ``ratios``, and one column per component, in the
        order ``definition`` first names them.

    Raises
    ------
    ValueError
        If ``definition`` is not ``q - 1`` ratios that link ``q`` components, ``ratios`` does not
        have one column for each of them, a ratio is not a finite number above zero, or ``total``
        is not a finite number above zero.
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
    components, order = _linked(definition)
    _check_total(total)
    values = _columns(ratios, list(definition), "ratios")
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError("Every ratio must be a finite number above zero.")
    by_name = dict(zip(definition, values.T, strict=True))
    amounts = {components[0]: np.ones(len(values))}
    for name in order:
        numerator, denominator = definition[name]
        if numerator in amounts:
            amounts[denominator] = amounts[numerator] / by_name[name]
        else:
            amounts[numerator] = amounts[denominator] * by_name[name]
    found = np.column_stack([amounts[c] for c in components])
    return pd.DataFrame(total * found / found.sum(axis=1, keepdims=True), index=ratios.index, columns=components)


def proportions_to_ratios(blends: pd.DataFrame, definition: Mapping[str, tuple[str, str]]) -> pd.DataFrame:
    """Return the ratios of the components of each blend.

    Parameters
    ----------
    blends : pandas.DataFrame
        One row per blend, with a column for each component that ``definition`` names. The
        components are non-negative, and no denominator is zero.
    definition : mapping of str to (str, str)
        Each ratio's numerator and denominator components, as for :func:`ratios_to_proportions`.

    Returns
    -------
    pandas.DataFrame
        One row per blend, with the index of ``blends``, and one column per ratio.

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
    components, _ = _linked(definition)
    values = _columns(blends, components, "blends")
    if not (np.isfinite(values).all() and (values >= 0).all()):
        raise ValueError("Every component of a blend must be a finite number of at least zero.")
    amounts = dict(zip(components, values.T, strict=True))
    for name, (_, denominator) in definition.items():
        if (amounts[denominator] == 0).any():
            raise ValueError(f"The ratio {name!r} divides by {denominator!r}, which is zero in some blends.")
    found = {name: amounts[numerator] / amounts[denominator] for name, (numerator, denominator) in definition.items()}
    return pd.DataFrame(found, index=blends.index)


def project_mixture(design: pd.DataFrame, drop: Sequence[str], total: float = 1.0) -> dict[str, Any]:
    """Leave components out of a mixture design, and return the design in the amounts of those kept.

    Parameters
    ----------
    design : pandas.DataFrame
        One row per blend and one column per component, each blend's components adding up to
        ``total``.
    drop : sequence of str
        The components to leave out. At least one component is kept.
    total : float, default 1.0
        What the components of a blend add up to: 1 for proportions, 100 for percentages.

    Returns
    -------
    dict
        ``"amounts"``
            A DataFrame with the kept components' amounts, as in ``design``, and ``"total"``,
            their sum.
        ``"blends"``
            A DataFrame with each kept component as a proportion of the kept amount, so that each
            row adds up to ``total``; a row is missing where the kept amount is zero.
        ``"runs_per_amount"``
            A Series of the number of runs at each total amount, from the largest amount.

    Raises
    ------
    ValueError
        If ``drop`` names a component that is not a column, names none, or leaves none, or a blend
        has a component that is negative or missing, or components that do not add up to ``total``.
    TypeError
        If ``design`` is not a DataFrame, or ``drop`` is not a list.

    Examples
    --------
    The {3, 2} simplex lattice with the third component left out: three runs at a total amount of
    1, two at 1/2, and one at 0.

    >>> import pandas as pd
    >>> lattice = pd.DataFrame(
    ...     [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], columns=["a", "b", "c"]
    ... )
    >>> project_mixture(lattice, drop=["c"])["runs_per_amount"].to_dict()
    {1.0: 3, 0.5: 2, 0.0: 1}
    """
    _check_total(total)
    if isinstance(drop, str) or not isinstance(drop, Sequence):
        raise TypeError(f"drop must be a list of the components to leave out, not {drop!r}.")
    unknown = [name for name in drop if name not in design.columns]
    kept = [name for name in design.columns if name not in drop]
    if unknown or not drop or not kept:
        raise ValueError(
            f"drop must name some of the components {list(design.columns)} and keep at least one; got {list(drop)}."
        )
    values = _columns(design, list(design.columns), "design")
    if not (np.isfinite(values).all() and (values >= 0).all()):
        raise ValueError("Every component of a blend must be a finite number of at least zero.")
    if not np.allclose(values.sum(axis=1), total, rtol=0, atol=_TOTAL_TOLERANCE * total):
        raise ValueError(f"The components of each blend of design must add up to the total, {total}.")
    amounts = design[kept].astype(float)
    kept_total = amounts.sum(axis=1)
    blends = total * amounts.div(kept_total.where(kept_total > _TOTAL_TOLERANCE * total), axis=0)
    levels = kept_total.round(9).value_counts().sort_index(ascending=False).rename("runs").rename_axis("total")
    return {"amounts": amounts.assign(total=kept_total), "blends": blends, "runs_per_amount": levels}


def _linked(definition: Mapping[str, tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Return the components a definition names, and its ratios in an order that reaches each from the first."""
    if not isinstance(definition, Mapping) or not definition:
        raise ValueError("definition must map each ratio's name to its (numerator, denominator) components.")
    components: list[str] = []
    for name, pair in definition.items():
        if not (isinstance(pair, tuple | list) and len(pair) == 2 and pair[0] != pair[1]):
            raise ValueError(f"The ratio {name!r} must be two different components, (numerator, denominator).")
        components += [c for c in pair if c not in components]
    if len(definition) != len(components) - 1:
        raise ValueError(
            f"{len(components)} components need {len(components) - 1} ratios that link them all; "
            f"definition has {len(definition)}."
        )
    reached, order, left = {components[0]}, [], dict(definition)
    while left:
        step = next((name for name, pair in left.items() if reached.intersection(pair)), None)
        if step is None:
            raise ValueError(f"The ratios do not link {sorted(set(components) - reached)} with {sorted(reached)}.")
        reached.update(left.pop(step))
        order.append(step)
    return components, order


def _columns(frame: pd.DataFrame, names: list[str], label: str) -> np.ndarray:
    """Return the named numeric columns of a frame as floats, refusing a frame without them."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a DataFrame, not {type(frame).__name__}.")
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(f"{label} has no column {missing}.")
    try:
        return frame[names].to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"The columns {names} of {label} must hold numbers.") from None


def _check_total(total: float) -> None:
    if isinstance(total, bool) or not isinstance(total, int | float) or not (np.isfinite(total) and total > 0):
        raise ValueError(f"total must be a finite number above zero, not {total!r}.")
