# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Mixture designs in orthogonal blocks, built from mated Latin squares.

A block effect leaves the coefficients of a Scheffé model unchanged when every block holds the
same mean of each term of the model (Nigam 1970; John 1984): the mean of each proportion
:math:`x_i` and, for the quadratic model, of each product :math:`x_i x_j`. A Latin square whose
rows are the orderings of one set of levels :math:`(a, b, c, \ldots)` gives each component every
level once, so every such square has the same mean of each :math:`x_i`. Two squares are *mates*
when they also have the same sum of :math:`x_i x_j` for every pair of components; a block made of
one square and the same common run as each other block is then orthogonal to the model.

Box and Draper (2007, section 18.5) build the designs below from such squares, after Czitrom
(1988, 1989) and Draper et al. (1993):

- three components: the two 3 x 3 squares of Table 18.13, one in each block, and the common run
  in each, 8 runs;
- four components: two pairs of mated 4 x 4 squares, one square of each pair in each block, and
  the common run in each, 18 runs (Table 18.16); one pair alone gives 10 runs for 11 parameters.

The levels and the common run are free, and set how much the design tells about the Scheffé
quadratic model, as the determinant of :math:`X'X` with the block coded -1 and +1, as Box and
Draper code it. Box and Draper take the centroid as the common run; for four components a pure
component gives a larger determinant, which ``common_run="search"`` finds.

Examples
--------
>>> found = orthogonal_mixture_blocks(3)
>>> found["levels"].round(4).tolist(), f"{found['determinant']:.5e}"
([0.0, 0.1685, 0.8315], '2.66872e-04')
>>> blocks_orthogonal(found["design"], "Block")
True

References
----------
Box, G.E.P. and Draper, N.R. (2007) *Response Surfaces, Mixtures, and Ridge Analyses*, 2nd
edition, Wiley, section 18.5.

Czitrom, V. (1988) Mixture experiments with process variables: D-optimal orthogonal
experimental designs. *Communications in Statistics: Theory and Methods* 17, 105-121.

Draper, N.R., Prescott, P., Lewis, S.M., Dean, A.M., John, P.W.M. and Tuck, M.G. (1993) Mixture
designs for four components in orthogonal blocks. *Technometrics* 35, 268-276.

John, P.W.M. (1984) Experiments with mixtures involving process variables. Technical report 8,
Center for Statistical Sciences, University of Texas, Austin.

Nigam, A.K. (1970) Block designs for mixture experiments. *Annals of Mathematical Statistics*
41, 1861-1869.
"""

from __future__ import annotations

import itertools
import math
import numbers
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from process_improve._warnings import user_stacklevel
from process_improve.experiments.designs_mixture_constrained import _ROUNDING, _rounded, scheffe_matrix
from process_improve.experiments.designs_utils import BLOCK_COL, RESERVED_COLUMN_NAMES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

#: The squares of each block, one row a run, each letter the place of a level in ``levels``:
#: Box and Draper's Tables 18.13 (three components) and 18.16 (four components).
_SQUARES = {
    3: (("abc", "bca", "cab"), ("acb", "bac", "cba")),
    4: (
        ("abcd", "bdac", "cadb", "dcba", "abcd", "bcda", "cdab", "dabc"),
        ("acbd", "badc", "cdab", "dbca", "adcb", "badc", "cbad", "dcba"),
    ),
}
#: The search starts from the levels in steps of 1/_GRID.
_GRID = 20
#: Tolerance on a proportion's sign and on |X'X|'s logarithm, where rounding blurs a tie.
_TOL = 1e-9
#: Tolerance on a total of given proportions, which a float32 or a rounded value misses by more than _TOL.
_SUM_TOL = 1e-6
#: How far apart the components' totals may lie, as a fraction of the largest: a response left among the
#: components is caught, and a table printed to three decimals (1/3 as 0.333) is not.
_TOTALS_TOL = 1e-2


def _proportions(values: Sequence[float], q: int, what: str) -> np.ndarray:
    """Return ``values`` as ``q`` proportions that add to 1, or refuse them."""
    if isinstance(values, str) or not all(
        isinstance(v, numbers.Real) and not isinstance(v, bool) for v in np.ravel(np.asarray(values, dtype=object))
    ):
        raise ValueError(f"{what} must be {q} numbers; got {values!r}.")
    found = np.asarray(values, dtype=float)
    if found.shape != (q,) or not np.isfinite(found).all() or (found < -_TOL).any():
        raise ValueError(f"{what} must be {q} finite numbers, none below 0; got {values!r}.")
    off = abs(found.sum() - 1.0)
    # proportions written with five decimals or fewer sum to 1 to their rounding, as 0.33333 three times does (#1742)
    if off > _SUM_TOL + (q * _ROUNDING if _rounded(found[None, :])[0] else 0.0):
        raise ValueError(f"{what} must add to 1, as the proportions of one blend do; they add to {found.sum():.9g}.")
    found = np.clip(found, 0.0, None)  # a value rounded just below 0, as 1 - 0.8 - 0.2 is
    return found / found.sum()


def _runs(levels: np.ndarray, common_run: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the runs and their blocks (1, 2, ...) of the squares at these levels."""
    rows, blocks = [], []
    for block, square in enumerate(_SQUARES[len(levels)], start=1):
        rows += [[levels["abcd".index(letter)] for letter in row] for row in square] + [common_run]
        blocks += [block] * (len(square) + 1)
    return np.asarray(rows, dtype=float), np.asarray(blocks)


def _log_determinant(levels: np.ndarray, common_run: np.ndarray) -> float:
    """Return log |X'X| of the Scheffé quadratic model with the block coded -1 and +1."""
    x, blocks = _runs(levels, common_run)
    model = np.column_stack([scheffe_matrix(x, "scheffe_quadratic"), np.where(blocks == 1, -1.0, 1.0)])
    if np.linalg.matrix_rank(model) < model.shape[1]:  # rounding leaves a tiny |X'X| where the true one is 0
        return -math.inf
    return float(np.linalg.slogdet(model.T @ model)[1])


def _best_blend(q: int, score: Callable[[np.ndarray], float]) -> np.ndarray:
    """Return the ``q`` proportions that make ``score`` largest: the best of a grid, then polished."""
    grid = (
        np.array([*point, _GRID - sum(point)]) / _GRID for point in itertools.product(range(_GRID + 1), repeat=q - 1)
    )
    candidates = [blend for blend in grid if blend.min() >= 0]
    values = np.array([score(blend) for blend in candidates])
    # Orderings of one set of levels often tie: take the first in order, so rounding does not choose.
    tied = [tuple(blend) for blend, value in zip(candidates, values, strict=True) if value >= values.max() - _TOL]
    start = np.array(min(tied))
    if values.max() == -math.inf:  # no blend of the grid fits the model: there is nothing to polish
        return start
    polished = minimize(
        lambda blend: -score(blend),
        start,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * q,
        constraints=({"type": "eq", "fun": lambda blend: blend.sum() - 1.0},),
        options={"ftol": 1e-14, "maxiter": 500},
    )
    # The optimum lies on the boundary, which SLSQP reaches only to within its tolerance.
    blend = np.where(polished.x < _TOL, 0.0, np.clip(polished.x, 0.0, 1.0))
    blend /= blend.sum()
    return max((blend, start), key=score)


def _best_levels(q: int, common_run: np.ndarray) -> np.ndarray:
    """Return the levels that make |X'X| largest with this common run."""
    return _best_blend(q, lambda levels: _log_determinant(levels, common_run))


def _best_pair(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the levels and the common run that make |X'X| largest together.

    The common run is the best of the centroid and the pure components, with the levels searched
    for each; the first of a tie is kept. For four components the centroid is not the best of them.
    """
    found = [(_best_levels(q, common), common) for common in (np.full(q, 1.0 / q), *np.eye(q))]
    values = [_log_determinant(*pair) for pair in found]
    return found[next(i for i, value in enumerate(values) if value >= max(values) - _TOL)]


def orthogonal_mixture_blocks(
    n_components: int,
    levels: Sequence[float] | None = None,
    common_run: Sequence[float] | str | None = None,
    *,
    components: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a mixture design in two blocks orthogonal to the Scheffé quadratic model.

    Each block holds one square of each mated pair, its rows the orderings of the ``levels``, and
    the ``common_run``; the blocks then hold the same mean of each term of the Scheffé quadratic
    model, so a block effect leaves its coefficients unchanged (see the module notes).

    Parameters
    ----------
    n_components : int
        Number of mixture components, 3 (8 runs) or 4 (18 runs).
    levels : sequence of float or None, default None
        The proportions :math:`(a, b, c)` or :math:`(a, b, c, d)`, adding to 1; each run of a
        square is one ordering of them. ``None`` searches for the levels that make
        :math:`|X'X|` largest. Proportions written with five decimals or fewer add to 1 to
        their rounding: ``0.33333`` three times is the centroid.
    common_run : sequence of float, "search" or None, default None
        The blend run once in every block, adding to 1 as the ``levels`` do. ``None`` takes the centroid, as Box and
        Draper (2007, section 18.5) do: with the levels searched for three components, it makes
        :math:`|X'X|` largest. It need not otherwise: for four components, or with ``levels``
        given, a pure component as the common run can give a larger :math:`|X'X|`. ``"search"``
        searches for the common run that makes :math:`|X'X|` largest with the ``levels`` given.
        Without ``levels``, it takes the best of the centroid and the pure components as the
        common run, with the levels searched for each: for four components a pure component, and
        :math:`|X'X|` about 10% larger than at the centroid.
    components : sequence of str or None, default None
        The component names, ``x1``, ``x2``, ... when ``None``.

    Returns
    -------
    dict
        ``design``, a DataFrame of the runs, a column per component and a ``Block`` column of 1
        and 2; ``levels`` and ``common_run``, arrays of the proportions used; and ``determinant``,
        :math:`|X'X|` of the Scheffé quadratic model with the block coded -1 and +1, 0 when the
        design cannot fit that model.

    Raises
    ------
    ValueError
        If ``n_components`` is not 3 or 4, the ``levels`` or ``common_run`` are not proportions
        adding to 1 (to their rounding, when written with five decimals or fewer), ``common_run``
        is a string other than ``"search"``, or the ``components`` are not that many distinct names.

    Warns
    -----
    UserWarning
        When the ``levels`` and the ``common_run`` leave the Scheffé quadratic model with no
        unique fit.

    Examples
    --------
    Box and Draper's four-component design, its levels (0, 0, 0.24, 0.76) rounded:

    >>> found = orthogonal_mixture_blocks(4)
    >>> found["levels"].round(2).tolist(), f"{found['determinant']:.5e}"
    ([0.0, 0.0, 0.24, 0.76], '1.23976e-06')
    >>> found["design"].groupby("Block").size().tolist()
    [9, 9]
    """
    if not isinstance(n_components, numbers.Integral) or isinstance(n_components, bool) or n_components not in _SQUARES:
        raise ValueError(
            f"Orthogonal blocks from mated Latin squares are built for 3 or 4 components; got {n_components!r}."
        )
    q = int(n_components)
    names = [f"x{i}" for i in range(1, q + 1)] if components is None else list(components)
    if (
        isinstance(components, str)
        or len(names) != q
        or len(set(names)) != q
        or not all(isinstance(name, str) for name in names)
        or any(name in RESERVED_COLUMN_NAMES for name in names)
    ):
        raise ValueError(
            f"components must be {q} distinct names, none of them {', '.join(RESERVED_COLUMN_NAMES)}; "
            f"got {components!r}."
        )
    if isinstance(common_run, str) and common_run != "search":
        raise ValueError(f"common_run must be {q} proportions adding to 1, 'search' or None; got {common_run!r}.")
    given = None if levels is None else _proportions(levels, q, "levels")
    searching = isinstance(common_run, str)  # an array compared with a string would compare each element
    if searching and given is None:
        chosen, common = _best_pair(q)
    elif searching:
        chosen, common = given, _best_blend(q, lambda blend: _log_determinant(given, blend))
    else:
        common = np.full(q, 1.0 / q) if common_run is None else _proportions(common_run, q, "common_run")
        chosen = _best_levels(q, common) if given is None else given
    x, blocks = _runs(chosen, common)
    log_determinant = _log_determinant(chosen, common)
    if log_determinant == -math.inf:
        warnings.warn(
            f"The levels {chosen.tolist()} and the common run {common.tolist()} leave the Scheffé quadratic "
            "model with no unique fit: |X'X| is 0. Leave levels out to search for the best ones"
            + ("." if searching else ", or move the common run."),
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    design = pd.DataFrame(x, columns=names)
    design[BLOCK_COL] = blocks
    return {"design": design, "levels": chosen, "common_run": common, "determinant": math.exp(log_determinant)}


def blocks_orthogonal(
    design: pd.DataFrame,
    blocks: str,
    components: Sequence[str] | None = None,
    *,
    model: str = "scheffe_quadratic",
    tol: float = 1e-9,
) -> bool:
    """Whether the blocks of a mixture design are orthogonal to a Scheffé model.

    They are when every block holds the same mean of each term of the model as the whole design
    (Nigam 1970; John 1984): of each proportion, and for the quadratic model of each product of
    two. A block effect then leaves the model's coefficients unchanged. Blocks may differ in size.

    Parameters
    ----------
    design : pandas.DataFrame
        The runs.
    blocks : str
        The column that labels each run's block.
    components : sequence of str or None, default None
        The mixture components; every column but ``blocks`` when ``None``. Each run's
        components must add to the same total.
    model : str, default "scheffe_quadratic"
        The Scheffé model: ``"scheffe_linear"``, ``"scheffe_quadratic"``,
        ``"scheffe_special_cubic"`` or ``"scheffe_cubic"``.
    tol : float, default 1e-9
        How far a block's mean of a term may lie from the design's, as a fraction of the largest
        term; raise it for a design printed with rounded proportions.

    Returns
    -------
    bool
        True when each block's mean of every model term equals the design's.

    Raises
    ------
    ValueError
        If the design has no runs, a column is missing, the components hold a value that is not a
        finite number, a block label is missing, or the runs' components do not add to one total
        (to within 1% of it).

    Examples
    --------
    Box and Draper's Table 18.13 at a = 0, b = 0.168 and c = 0.832, and the same runs with two
    swapped between the blocks:

    >>> found = orthogonal_mixture_blocks(3, levels=[0, 0.168, 0.832])
    >>> blocks_orthogonal(found["design"], "Block")
    True
    >>> swapped = found["design"].assign(Block=[1, 1, 2, 1, 2, 2, 1, 2])
    >>> blocks_orthogonal(swapped, "Block")
    False
    """
    if isinstance(components, str):
        raise TypeError(f"components must be a list of column names, not the string {components!r}.")
    names = [column for column in design.columns if column != blocks] if components is None else list(components)
    missing = [name for name in [blocks, *names] if name not in design.columns]
    if missing or not names or design.empty:
        raise ValueError(
            f"The design has no column {missing[0]!r}." if missing else "Give a design with runs and components."
        )
    if design[blocks].isna().any():
        raise ValueError(f"Every run needs a block; {blocks!r} has a missing label.")
    try:
        x = design[names].to_numpy(dtype=float)
    except (TypeError, ValueError):
        x = np.full((1, 1), np.nan)
    if not np.isfinite(x).all():
        raise ValueError(f"The components {names} must hold finite numbers only.")
    totals = x.sum(axis=1)
    if np.ptp(totals) > _TOTALS_TOL * float(np.abs(totals).max()):
        raise ValueError(
            f"The components {names} of each run must add to one total, as a mixture's do; "
            f"they add to between {totals.min():.9g} and {totals.max():.9g}. Name the components."
        )
    terms = scheffe_matrix(x, model)
    overall = terms.mean(axis=0)
    codes = pd.factorize(design[blocks])[0]  # labels of any kind, tuples too
    scale = tol * float(np.abs(terms).max())
    return all(np.abs(terms[codes == code].mean(axis=0) - overall).max() <= scale for code in np.unique(codes))
