# (c) Kevin Dunn, 2010-2026. MIT License.

"""Saturated designs: as many runs as the model has coefficients.

- **The regular simplex** (Box 1952): ``k + 1`` runs for the first-order model in ``k`` factors, the
  vertices of a regular simplex about the center. Its columns are orthogonal, and every run is as far
  from the center as every other, and from every other run. At the published scale, with runs up to
  ``k^(1/2)`` from the center on a factor, it estimates every slope as precisely as a two-level design
  of ``k + 1`` runs at -1 and +1 can. ``generate_design`` shrinks it into the factors' ranges, and the
  variance of a slope is then ``k`` times that of the two-level design in the same ranges.
- **Koshal's designs** (Koshal 1933): one factor at a time from a base run, for a polynomial of
  order ``d``. Each run is a term's exponents read as levels (the term ``x1^2 x3`` is the run
  ``(2, 0, 1)``), so the model matrix is square and of full rank: the points of a set of exponents
  that holds every term of lower degree determine the polynomial uniquely.

Neither leaves a degree of freedom to estimate the error or to test the fit: add center runs to the
simplex, or runs of another design, for that.

References
----------
Box, G. E. P. (1952). Multi-factor designs of first order. *Biometrika*, 39(1/2), 49-57.

Box, G. E. P. and Draper, N. R. (2007). *Response Surfaces, Mixtures, and Ridge Analyses*, 2nd
edition, Wiley. Sections 15.2 and 15.6.

Koshal, R. S. (1933). Application of the method of maximum likelihood to the improvement of curves
fitted by the method of moments. *Journal of the Royal Statistical Society*, 96(2), 303-313.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from process_improve.experiments.factor import Factor

#: The most settings (runs times factors) :func:`koshal_design` builds, 80 MB of floats. Its runs number
#: ``C(k + order, order)``.
_MAX_SETTINGS = 10_000_000
#: The order of the polynomial each process model is, for Koshal's design.
_KOSHAL_ORDER = {"main_effects": 1, "interactions": 2, "quadratic": 2}


def regular_simplex(k: int, scale: float = 1.0) -> np.ndarray:
    """Return Box's regular simplex design in ``k`` factors: ``N = k + 1`` runs, the vertices of a regular simplex.

    Column ``i`` (from 1) is ``-1`` in its first ``i`` runs, ``i`` in run ``i + 1`` and 0 after, times
    ``(scale * N / (i (i + 1)))^(1/2)``, so that its squares add up to ``scale * N`` (Box and Draper 2007,
    Section 15.2 and Exercise 15.9, where ``scale`` is ``c``). The columns are orthogonal and add up to
    zero, every run is ``(scale * (N - 1))^(1/2)`` from the center, and every edge is ``(2 scale N)^(1/2)``
    long.

    Parameters
    ----------
    k : int
        The number of factors, 1 or more.
    scale : float
        The sum of each column's squares, over ``N``. With 1, the default, a run reaches
        ``k^(1/2)`` on its last factor, past the coded range of plus or minus 1, as the axial runs
        of a rotatable central composite design do; ``1 / k`` keeps every run inside it.

    Returns
    -------
    np.ndarray
        ``k + 1`` rows, one per run, and ``k`` columns, in coded units.

    Raises
    ------
    ValueError
        For fewer than 1 factor, or a scale that is not a positive, finite number.

    Examples
    --------
    >>> (regular_simplex(3) ** 2).sum(axis=0)  # each column's squares add up to N = 4
    array([4., 4., 4.])
    """
    if k < 1:
        raise ValueError(f"A regular simplex design needs at least 1 factor; got k={k}.")
    if not (scale > 0 and math.isfinite(scale)):
        raise ValueError(f"scale must be a positive, finite number; got {scale}.")
    n_runs = k + 1
    design = np.zeros((n_runs, k))
    for i in range(1, k + 1):
        design[:i, i - 1] = -1.0
        design[i, i - 1] = i
        design[:, i - 1] *= math.sqrt(scale * n_runs / (i * (i + 1)))
    return design


def koshal_design(k: int, order: int = 1) -> np.ndarray:
    """Return Koshal's design for the polynomial of order ``order`` in ``k`` factors, at its printed levels.

    Each run is the exponents of one term of the polynomial, so the design has
    ``C(k + order, order)`` runs, as many as the polynomial's coefficients. The runs are listed by the
    terms' degree, then by how many factors they move, then by which: the base run (every factor at 0),
    each factor alone at 1, then at 2 and each pair at 1, as Box and Draper print them (Tables 15.14a
    and 15.15). A factor takes the levels 0 to ``order``.

    Parameters
    ----------
    k : int
        The number of factors, 1 or more.
    order : int
        The order of the polynomial, 1 or more.

    Returns
    -------
    np.ndarray
        One row per run and one column per factor, the levels 0, 1, ..., ``order``.

    Raises
    ------
    ValueError
        For fewer than 1 factor, an order below 1, or more than ten million settings (runs times factors).

    Examples
    --------
    >>> koshal_design(2).tolist()
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    """
    if k < 1 or order < 1:
        raise ValueError(
            f"A Koshal design needs at least 1 factor and an order of at least 1; got k={k}, order={order}."
        )
    n_runs = math.comb(k + order, order)
    if n_runs * k > _MAX_SETTINGS:
        raise ValueError(
            f"Koshal's design of order {order} in {k} factors has {n_runs} runs of {k} settings, more than "
            f"{_MAX_SETTINGS} settings in all."
        )
    design, row = np.zeros((n_runs, k)), 1
    for degree in range(1, order + 1):
        for size in range(1, min(k, degree) + 1):  # a term of degree d moves at most d factors
            for moved in itertools.combinations(range(k), size):
                for cuts in itertools.combinations(range(1, degree), size - 1):
                    design[row, list(moved)] = np.diff([0, *cuts, degree])  # the degree, split over them
                    row += 1
    return design


def dispatch_regular_simplex(factors: list[Factor]) -> tuple[np.ndarray, dict]:
    """Generate the regular simplex of :func:`regular_simplex` for ``generate_design``, inside the factors' ranges.

    The scale is ``1 / k``: every run is 1 from the center in coded units, inside every factor's range, and
    the last factor reaches its high in the last run. At the published scale (1) every factor goes past its
    range. The variance of each slope is ``k`` times that at the published scale, which is that of a
    two-level design of as many runs with every setting at the ends of the ranges: a Plackett-Burman design,
    where ``k + 1`` is a multiple of 4, is the more precise.

    Parameters
    ----------
    factors : list[Factor]
        The factors, 1 or more.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design and metadata: ``construction`` and ``scale``.
    """
    scale = 1 / len(factors)
    return regular_simplex(len(factors), scale), {"construction": "regular_simplex", "scale": scale}


def dispatch_koshal(factors: list[Factor], model_type: str = "interactions") -> tuple[np.ndarray, dict]:
    """Generate Koshal's design for ``model_type``, each factor's levels spread from its low to its high.

    ``"main_effects"`` gives the design of order 1, ``"quadratic"`` that of order 2, and ``"interactions"``
    that of order 2 without the runs of the squares, one run per term of each model. The levels
    0 to ``d`` of :func:`koshal_design` become the coded settings -1 to +1, so the base run is every
    factor at its low.

    Parameters
    ----------
    factors : list[Factor]
        The factors, 1 or more.
    model_type : str
        ``"main_effects"``, ``"interactions"`` or ``"quadratic"``.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design and metadata: ``construction``, ``order`` and ``model_type``.

    Raises
    ------
    ValueError
        For another model.
    """
    if model_type not in _KOSHAL_ORDER:
        raise ValueError(
            f"A Koshal design is built for the model 'main_effects', 'interactions' or 'quadratic'; got {model_type!r}."
        )
    order = _KOSHAL_ORDER[model_type]
    levels = koshal_design(len(factors), order)
    if model_type == "interactions":  # no squares: drop the runs that set a factor to 2
        levels = levels[(levels < 2).all(axis=1)]
    coded = 2 * levels / levels.max() - 1
    return coded, {"construction": "koshal", "order": order, "model_type": model_type}
