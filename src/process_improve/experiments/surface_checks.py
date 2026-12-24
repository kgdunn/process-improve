# (c) Kevin Dunn, 2010-2026. MIT License.

"""Checks on a fitted response surface before it is read (#797).

A second-order surface fitted to a composite design is read for its optimum. Three questions come
first: does the quadratic fail along an axis, how large is the noise the surface is read against,
and how well is its stationary point located?

- :func:`third_order_contrasts` compares, for each factor, the slope its axial runs give with the
  slope its factorial runs give, which agree under a second-order model.
- :func:`curvature_contrast` compares the curvature a composite design run in two blocks measures in
  its cube block with the curvature it measures in its star block, which agree under a second-order
  model.
- :func:`pooled_pure_error` pools the replicated runs of every design of one investigation, each
  set of replicates compared with its own mean.
- :func:`stationary_point_region` gives the confidence region of the stationary point: the
  settings at which the fitted surface's slope does not differ significantly from zero.
- :func:`fit_canonical_form` fits a ridge's canonical form to the runs directly, with fewer curved
  axes than the second-order surface has, and tests what the rest of that surface adds (#971 K4).

Whether the fitted values change by enough to read at all is ``analyze_experiment``'s
``model_summary["adequate_precision"]``, with a note in ``model_note`` when it is below 4.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from process_improve.experiments._analyses.lack_of_fit import pure_error
from process_improve.experiments.designs_utils import BLOCK_COL
from process_improve.experiments.optimization import _FLAT_EIGENVALUE_TOL, _eigen_by_size, _surface_shape

#: The second-order terms' largest contribution over the runs, as a fraction of the response's range, at or below
#: which a fit has no curvature (a tolerance in the response's own units, so a change of units changes nothing).
_NO_CURVATURE_TOL = 1e-9
#: A residual sum of squares at or below this fraction of the total is no error to test against, only rounding.
_NO_ERROR_TOL = 1e-12
#: The axial distances on the two sides of a factor are the same when they differ by no more than this fraction, which
#: settings rounded to four figures do (1.414 for the square root of 2). The slope then holds at most this fraction
#: of the distance times the factor's squared coefficient: under 0.002 of that coefficient at a distance of 2.
_SAME_DISTANCE_TOL = 1e-3
#: Entries of an axis this close in size tie for the largest, which decides the axis's sign.
_TIE_TOL = 1e-9


def third_order_contrasts(
    design: pd.DataFrame,
    response_col: str,
    factor_cols: Sequence[str],
    sigma: float | None = None,
) -> dict[str, Any]:
    """Return, for each factor of a composite design, the slope its axial runs give less the slope its cube gives.

    A composite design measures each factor's slope twice: from its axial runs, at plus and minus
    alpha with the other factors at their centers, and from the runs of its factorial cube. Under
    a second-order model the two agree. Their difference estimates (alpha^2 - 1) b_iii less the sum
    of b_ijj over the other factors j, which is b_iii - b_ijj for two factors at alpha = sqrt(2), as
    Box, Hunter and Hunter (15.20, 15.21) write it. A contrast many standard errors from zero says
    the quadratic fails along that axis, which the lack-of-fit F test, pooling every axis, does not.
    Each slope is a difference within one set of runs, so a block effect between the cube and the
    axial runs cancels.

    Parameters
    ----------
    design : DataFrame
        The runs: the factors in coded units (-1 and +1 at the cube's levels), and the response.
    response_col : str
        The response column.
    factor_cols : sequence of str
        The factors, two or more.
    sigma : float or None
        The standard deviation of one run, when it is known beforehand (Box, Hunter and Hunter
        take 1.5). By default it is the pure error of the replicated runs, each set compared
        with its own mean, within blocks when the design has a ``Block`` column.

    Returns
    -------
    dict
        ``contrasts``: for each factor, its ``axial_slope``, ``factorial_slope``, their difference
        ``contrast``, and the ``std_error`` of that difference. ``sigma`` is the standard deviation
        used, and ``sigma_df`` its degrees of freedom when it comes from the runs (``None`` for a
        given ``sigma``).

    Raises
    ------
    ValueError
        If there are fewer than two factors, no runs of a factorial cube, a factor without an
        axial run on each side of the center, or no replicated runs and no ``sigma``. Also where a
        slope would hold another term of the second-order model, so that the contrast would not be
        0 under it: a cube that is not balanced and orthogonal, as when one of its runs is lost (or
        has no response) or run twice; a cube of resolution III, in which a factor's slope is
        aliased with the interaction of two others, as in a small composite design; or a factor
        whose axial runs are farther out on one side than on the other.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import third_order_contrasts
    >>> a = 2 ** 0.5
    >>> runs = pd.DataFrame(
    ...     [(-1, -1, 78.8), (1, -1, 84.5), (-1, 1, 91.2), (1, 1, 77.4), (-a, 0, 83.3), (a, 0, 81.2),
    ...      (0, -a, 81.2), (0, a, 79.5), (0, 0, 87.0), (0, 0, 86.0)],
    ...     columns=["time", "temperature", "y"],
    ... )
    >>> out = third_order_contrasts(runs, "y", ["time", "temperature"], sigma=1.5)
    >>> {name: round(c["contrast"], 2) for name, c in out["contrasts"].items()}
    {'time': 1.28, 'temperature': -1.93}
    >>> round(out["contrasts"]["time"]["std_error"], 2)
    1.06
    """
    names = list(factor_cols)
    if len(names) < 2:
        raise ValueError(f"A composite design has two factors or more; got {names}.")
    design = design[design[response_col].notna()]  # a run without a result is a run lost
    x = design[names].to_numpy(dtype=float)
    y = design[response_col].to_numpy(dtype=float)
    cube = np.all(np.isclose(np.abs(x), 1.0), axis=1)
    if cube.sum() < 2:
        raise ValueError("The design has no factorial cube: no two runs with every factor at -1 or +1.")
    _check_cube(x[cube], "that the slope of each holds no other term")
    _refuse_aliased_slopes(x[cube], names)
    scale, scale_df = _run_sigma(design, response_col, names, sigma)
    contrasts = {}
    for i, name in enumerate(names):
        alone = ~np.isclose(x[:, i], 0.0) & np.all(np.isclose(np.delete(x, i, axis=1), 0.0), axis=1)
        plus, minus = alone & (x[:, i] > 0), alone & (x[:, i] < 0)
        if not (plus.any() and minus.any()):
            raise ValueError(f"{name!r} needs an axial run on each side of the center, the other factors at 0.")
        below, above = (float(np.sqrt((x[side, i] ** 2).mean())) for side in (minus, plus))
        if not math.isclose(below, above, rel_tol=_SAME_DISTANCE_TOL):
            raise ValueError(
                f"The axial runs of {name!r} need the same distance from the center on both sides, so that their slope "
                f"holds no quadratic term; it is {below:.6g} below the center and {above:.6g} above it."
            )
        reach = x[plus, i].mean() - x[minus, i].mean()
        axial = (y[plus].mean() - y[minus].mean()) / reach
        factorial = float(y[cube] @ x[cube, i] / cube.sum())
        variance = (1 / plus.sum() + 1 / minus.sum()) / reach**2 + 1 / cube.sum()
        contrasts[name] = {
            "axial_slope": float(axial),
            "factorial_slope": factorial,
            "contrast": float(axial - factorial),
            "std_error": scale * math.sqrt(variance),
        }
    return {"contrasts": contrasts, "sigma": scale, "sigma_df": scale_df}


def curvature_contrast(
    design: pd.DataFrame,
    response_col: str,
    factor_cols: Sequence[str],
    block_col: str = BLOCK_COL,
    sigma: float | None = None,
) -> dict[str, Any]:
    """Return the curvature a two-block composite design measures in its cube block less that of its star block.

    A composite design is often run in two blocks: the factorial cube with center runs, then the axial
    runs with center runs of their own. Each block measures the sum of the quadratic coefficients
    against its own center, so a block effect cancels. The cube block gives
    ``c2 = ybar_c - ybar_c0``, and the star block gives ``c2' = (k / alpha^2) (ybar_s - ybar_s0)``,
    with ``k`` factors and the axial runs at distance ``alpha``. Under a second-order model the two
    agree. Their difference ``c2 - c2'`` many standard errors from zero says the quadratic does not
    hold over the whole design, or the curvature changed between the blocks (Box and Draper, 2007,
    Section 13.8, Eqs. 13.8.26 to 13.8.29). Its standard error is ``sigma (1/nc + 1/nc0 + (k^2 /
    alpha^4) (1/ns + 1/ns0))^(1/2)``, with ``nc`` and ``ns`` the cube and axial runs, and ``nc0`` and
    ``ns0`` the center runs of each block.

    Parameters
    ----------
    design : DataFrame
        The runs: the factors in coded units (-1 and +1 at the cube's levels), the block and the
        response.
    response_col : str
        The response column.
    factor_cols : sequence of str
        The factors, two or more.
    block_col : str
        The column of the blocks: one holds the cube runs, the other the axial runs, and each has
        center runs. ``"Block"`` by default.
    sigma : float or None
        The standard deviation of one run, when it is known beforehand. By default it is the pure
        error of the replicated runs, each set compared with its own mean within its block.

    Returns
    -------
    dict
        ``cube_curvature`` (``c2``), ``star_curvature`` (``c2'``), their difference ``contrast`` and
        its ``std_error``; ``alpha``, the axial distance; ``sigma``, the standard deviation used, and
        ``sigma_df`` its degrees of freedom when it comes from the runs (``None`` for a given ``sigma``).

    Raises
    ------
    ValueError
        If there are fewer than two factors; no ``block_col``; a missing response; a run that is not
        a cube, axial or center run in coded units; the cube runs or the axial runs not each in one
        block of their own, or a third block; a block with no center run; a cube that is not
        balanced and orthogonal; axial runs at more than one distance, or not as many at ``-alpha``
        as at ``+alpha`` for every factor alike; or no replicated runs and no ``sigma``. Each of
        these would leave a linear or interaction term in a block's mean, or no block to compare.

    Examples
    --------
    Box and Draper's (2007, Table 13.7) composite design in two factors: a cube of 8 runs with one
    center run, then 4 axial runs at alpha = 2 with 5 center runs. With their s^2 = 0.457 the
    contrast is 1.39, with a standard error of 0.75.

    >>> import pandas as pd
    >>> from process_improve.experiments import curvature_contrast
    >>> runs = pd.DataFrame(
    ...     [(-1, -1, 1, 37.5), (-1, -1, 1, 38.3), (1, -1, 1, 34.7), (1, -1, 1, 35.1), (-1, 1, 1, 27.7),
    ...      (-1, 1, 1, 29.2), (1, 1, 1, 12.2), (1, 1, 1, 11.4), (0, 0, 1, 30.1), (-2, 0, 2, 30.2),
    ...      (2, 0, 2, 16.1), (0, -2, 2, 31.4), (0, 2, 2, 16.7), (0, 0, 2, 30.5), (0, 0, 2, 29.9),
    ...      (0, 0, 2, 29.9), (0, 0, 2, 29.8), (0, 0, 2, 30.2)],
    ...     columns=["x1", "x2", "Block", "y"],
    ... )
    >>> out = curvature_contrast(runs, "y", ["x1", "x2"], sigma=0.457 ** 0.5)
    >>> round(out["contrast"], 4), round(out["std_error"], 4)
    (1.3925, 0.752)
    """
    names = list(factor_cols)
    if len(names) < 2:
        raise ValueError(f"A composite design has two factors or more; got {names}.")
    if block_col not in design.columns:
        raise ValueError(f"The design has no {block_col!r} column to tell its cube block from its star block.")
    y = design[response_col].to_numpy(dtype=float)
    if np.isnan(y).any():
        raise ValueError(f"The response is missing in rows {design.index[np.isnan(y)].tolist()}: give every run's.")
    x = design[names].to_numpy(dtype=float)
    cube, axial, cube_center, star_center = _two_block_composite(x, np.array(design[block_col].tolist()), block_col)
    alpha, k = float(np.abs(x[axial]).max()), len(names)
    scale, scale_df = _run_sigma(design, response_col, names, sigma, block_col)
    cube_curvature = float(y[cube].mean() - y[cube_center].mean())
    star_curvature = float(k / alpha**2 * (y[axial].mean() - y[star_center].mean()))
    weight = 1 / cube.sum() + 1 / cube_center.sum() + (k / alpha**2) ** 2 * (1 / axial.sum() + 1 / star_center.sum())
    return {
        "cube_curvature": cube_curvature,
        "star_curvature": star_curvature,
        "contrast": cube_curvature - star_curvature,
        "std_error": scale * math.sqrt(weight),
        "alpha": alpha,
        "sigma": scale,
        "sigma_df": scale_df,
    }


def _check_cube(cube: np.ndarray, so: str) -> None:
    """Refuse cube runs that are not balanced and orthogonal, as when one is lost or run twice; ``so`` says what for."""
    signs = np.sign(cube)  # every setting is -1 or +1 to rounding
    if signs.sum(axis=0).any() or np.triu(signs.T @ signs, 1).any():
        raise ValueError(
            f"The cube runs need each factor at -1 and at +1 equally often, and every two factors orthogonal, so {so}."
        )


def _refuse_aliased_slopes(cube: np.ndarray, names: list[str]) -> None:
    """Refuse a balanced cube in which a factor's slope holds the interaction of two others (resolution III)."""
    signs = np.sign(cube)
    for i, j, k in itertools.combinations(range(len(names)), 3):
        if signs[:, i] @ (signs[:, j] * signs[:, k]):
            raise ValueError(
                f"The cube runs alias the slope of {names[i]!r} with the interaction of {names[j]!r} and "
                f"{names[k]!r}, so it does not agree with the slope of the axial runs under a second-order model. "
                "The contrasts need a cube of resolution IV or higher."
            )


def _two_block_composite(
    x: np.ndarray, blocks: np.ndarray, block_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the cube runs, the axial runs, and the center runs of each block, or say why there are none.

    Each block's mean must cancel every linear and interaction term, so that it measures the quadratic terms
    alone: the cube is balanced and orthogonal, and every factor has as many axial runs at ``-alpha`` as at
    ``+alpha``, as many as every other factor has.
    """
    zero = np.isclose(x, 0.0)
    kinds = {
        "cube": np.all(np.isclose(np.abs(x), 1.0), axis=1),
        "axial": (~zero).sum(axis=1) == 1,
        "center": zero.all(axis=1),
    }
    stray = ~(kinds["cube"] | kinds["axial"] | kinds["center"])
    if stray.any():
        raise ValueError(
            f"Runs {np.flatnonzero(stray).tolist()} (by position) are not cube, axial or center runs. Give the "
            "factors in coded units, -1 and +1 at the cube's levels."
        )
    homes = {kind: set(blocks[kinds[kind]].tolist()) for kind in ("cube", "axial")}
    if not all(len(home) == 1 for home in homes.values()) or homes["cube"] == homes["axial"]:
        raise ValueError(
            f"The cube runs and the axial runs each need one block of their own in {block_col!r}; the cube runs are "
            f"in {sorted(homes['cube'], key=str)} and the axial runs in {sorted(homes['axial'], key=str)}."
        )
    cube_block, star_block = (blocks == next(iter(homes[kind])) for kind in ("cube", "axial"))
    if not (cube_block | star_block).all():
        others = sorted(set(blocks[~(cube_block | star_block)].tolist()), key=str)
        raise ValueError(f"Blocks {others} hold no cube run and no axial run; the design has two blocks.")
    if not (kinds["center"] & cube_block).any() or not (kinds["center"] & star_block).any():
        raise ValueError("Each block needs a center run, which its curvature is measured against.")
    _check_cube(x[kinds["cube"]], "that their mean holds no linear or interaction term")
    axial = x[kinds["axial"]]
    distances = np.abs(axial).max(axis=1)
    if not np.allclose(distances, distances[0]):
        raise ValueError(
            f"The axial runs need one distance from the center; they are at {sorted(set(distances.tolist()))}."
        )
    sides = np.vstack([(axial < 0).sum(axis=0), (axial > 0).sum(axis=0)])
    if not (sides == sides[0, 0]).all():
        raise ValueError(
            "The axial runs need every factor at -alpha and at +alpha, the same number of times for each factor; "
            f"by factor, they have {sides[0].tolist()} at -alpha and {sides[1].tolist()} at +alpha."
        )
    return kinds["cube"], kinds["axial"], kinds["center"] & cube_block, kinds["center"] & star_block


def pooled_pure_error(designs: Sequence[pd.DataFrame], response_col: str, factor_cols: Sequence[str]) -> dict[str, Any]:
    """Return the pure error pooled over the designs of one investigation (#797 R3).

    Each design's replicated runs are compared with their own mean, and the sums of squares and
    the degrees of freedom are added over the designs. Runs of two designs at the same coded
    setting are not replicates of each other, since the design's center moves from one to the
    next. Box, Hunter and Hunter (15.16, 15.24) pool the center runs of three designs this way. A
    blocked design whose blocks may differ goes in as one design per block.

    Parameters
    ----------
    designs : sequence of DataFrame
        The designs, each with its factor columns and the response.
    response_col : str
        The response column.
    factor_cols : sequence of str
        The factors whose settings say which runs are replicates.

    Returns
    -------
    dict
        ``ss_pure_error``, ``df_pure_error``, ``ms_pure_error`` (the pooled variance) and
        ``std_dev``, its square root, with ``per_design``, each design's ``ss`` and ``df``.

    Raises
    ------
    ValueError
        If no design is given, or none has replicated runs.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import pooled_pure_error
    >>> first = pd.DataFrame({"x": [0, 0, 0], "y": [60.3, 64.3, 62.3]})
    >>> later = pd.DataFrame({"x": [0, 0], "y": [89.7, 86.8]})
    >>> round(pooled_pure_error([first, later], "y", ["x"])["ms_pure_error"], 2)
    4.07
    """
    if not designs:
        raise ValueError("Give at least one design whose replicated runs to pool.")
    parts = [pure_error(design, response_col, list(factor_cols)) for design in designs]
    ss, df = sum(ss for ss, _ in parts), sum(df for _, df in parts)
    if df == 0:
        raise ValueError("No design has replicated runs, so there is no pure error to pool.")
    return {
        "ss_pure_error": ss,
        "df_pure_error": df,
        "ms_pure_error": ss / df,
        "std_dev": math.sqrt(ss / df),
        "per_design": [{"ss": ss, "df": df} for ss, df in parts],
    }


def stationary_point_region(
    design: pd.DataFrame,
    response_col: str,
    factor_cols: Sequence[str],
    sigma: float | None = None,
    significance_level: float = 0.05,
) -> dict[str, Any]:
    """Return the confidence region of the stationary point of the second-order surface fitted to the runs (#797 R5).

    At the true stationary point the true surface's slope in every direction, its gradient
    b + 2Bx, is zero. The fitted surface's gradient at any setting x is linear in the estimated
    coefficients, so its covariance follows from theirs, and an F test on k and n - p degrees of
    freedom asks whether it differs from zero there. The settings at which it does not, at level
    ``significance_level``, form a 1 - ``significance_level`` confidence region for the stationary
    point (Box and Hunter, 1954, "A confidence region for the solution of a set of simultaneous
    equations with an application to experimental design", *Biometrika* 41, 190-199). The region
    need not be an ellipse around the estimate, nor bounded: along a ridge it runs out of the
    experiment. With one factor it is Fieller's interval for -b1 / (2 b11).

    The full second-order model is fitted with a fixed effect for each block when the design has a
    ``Block`` column, and with each factor coded from its smallest setting to its largest, so that
    no choice of units costs precision. The region does not depend on the coding, and every
    setting and result is in the factors' units as given. Beside it, ``std_error`` gives the
    delta-method standard error of each coordinate of the estimated stationary point
    x_s = -B^-1 b / 2, whose derivative with respect to the coefficients is -(2B)^-1 times the
    gradient's: a summary that holds near x_s when the region is small and nearly elliptical.

    Parameters
    ----------
    design : DataFrame
        The runs: the factors and the response, and optionally a ``Block`` column.
    response_col : str
        The response column.
    factor_cols : sequence of str
        The factors of the surface, one or more.
    sigma : float or None
        The standard deviation of one run, when it is known beforehand. The test is then on the
        chi-square distribution with k degrees of freedom, scaled to the F statistic's units. By
        default it is the residual standard deviation of the fit.
    significance_level : float
        Default 0.05, for a 95% region.

    Returns
    -------
    dict
        ``stationary_point``, the estimate in the units of the factors as given (``None`` when the
        fitted surface has none: a rising ridge), ``classification`` (``"maximum"``,
        ``"minimum"``, ``"saddle_point"``, ``"stationary_ridge"`` or ``"rising_ridge"``, as
        :func:`~process_improve.experiments.optimize_responses` reads the eigenvalues of B), and
        ``std_error``, each coordinate's delta-method standard error (``None`` for a ridge, along
        which the point is not determined). ``statistic`` is a function of settings returning the
        F statistic of the gradient there, and ``contains`` one returning whether each setting is
        in the region, where the statistic is at most ``critical_value``. Both take a DataFrame or
        a mapping of the factors' names to values or arrays (a grid from ``numpy.meshgrid``, say),
        or an array whose last axis holds the factors in order, and return an array of the shape
        of the settings. ``confidence_level`` is 1 - ``significance_level``; ``sigma`` is the
        standard deviation used, and ``sigma_df`` its degrees of freedom when it comes from the
        runs (``None`` for a given ``sigma``).

    Raises
    ------
    ValueError
        If there is no factor, a run has a missing value, the runs cannot estimate every term of
        the second-order model, the response does not vary, there is no residual and no
        ``sigma``, or ``sigma`` or ``significance_level`` is out of range.

    Examples
    --------
    Box, Hunter and Hunter's composite design (Table 15.4), at alpha = sqrt(2). The fitted
    surface is a maximum whose smaller eigenvalue is 3% of the larger, nearly a ridge, so its
    stationary point lies far outside the runs and is poorly located: the center of the design
    is inside the 95% region, while (1, 0) is not.

    >>> import pandas as pd
    >>> from process_improve.experiments import stationary_point_region
    >>> a = 2 ** 0.5
    >>> runs = pd.DataFrame(
    ...     [(-1, -1, 78.8), (1, -1, 84.5), (-1, 1, 91.2), (1, 1, 77.4), (0, 0, 89.7), (0, 0, 86.8),
    ...      (-a, 0, 83.3), (a, 0, 81.2), (0, -a, 81.2), (0, a, 79.5), (0, 0, 87.0), (0, 0, 86.0)],
    ...     columns=["time", "temperature", "y"],
    ... )
    >>> region = stationary_point_region(runs, "y", ["time", "temperature"])
    >>> region["classification"]
    'maximum'
    >>> {name: round(value, 1) for name, value in region["stationary_point"].items()}
    {'time': -3.7, 'temperature': 3.0}
    >>> {name: round(value) for name, value in region["std_error"].items()}
    {'time': 22, 'temperature': 18}
    >>> region["contains"]({"time": [0.0, 1.0], "temperature": [0.0, 0.0]}).tolist()
    [True, False]
    """
    names = list(factor_cols)
    k = len(names)
    if not names:
        raise ValueError("Name at least one factor of the surface.")
    if not 0 < significance_level < 1:
        raise ValueError(f"significance_level must be between 0 and 1; got {significance_level!r}.")
    sigma = None if sigma is None else _positive(sigma)
    blocked = BLOCK_COL in design.columns
    used = [*names, response_col, *([BLOCK_COL] if blocked else [])]
    if design[used].isna().to_numpy().any():
        raise ValueError(f"A run has a missing value in {used}; leave it out, or fill it in.")
    raw = design[names].to_numpy(dtype=float)
    # coded from each factor's smallest setting to its largest, so that no choice of units costs precision
    centre, half = (raw.max(axis=0) + raw.min(axis=0)) / 2, np.ptp(raw, axis=0) / 2
    half[half == 0] = 1.0  # a factor at one setting, which the rank check below refuses
    x = (raw - centre) / half
    pairs = [(i, j) for i in range(k) for j in range(i, k)]
    model = np.column_stack([np.ones(len(x)), x, *(x[:, i] * x[:, j] for i, j in pairs)])
    surface_terms = model.shape[1]
    if blocked:  # one column for each block after the first; none for a single block
        model = np.column_stack([model, pd.get_dummies(design[BLOCK_COL], drop_first=True, dtype=float)])
    if np.linalg.matrix_rank(model) < model.shape[1]:
        raise ValueError(
            f"The runs cannot estimate every term of the second-order model in {names}: it has {model.shape[1]} "
            f"terms and {len(x)} runs, and each factor needs three levels or more."
        )
    y = design[response_col].to_numpy(dtype=float)
    if np.ptp(y) == 0:
        raise ValueError("The response does not vary, so its surface is flat and has no stationary point.")
    unscaled = np.linalg.inv(model.T @ model)
    coefficients = unscaled @ model.T @ y
    scale, scale_df = _region_scale(y - model @ coefficients, model.shape[1], sigma)
    level = 1 - significance_level
    # with a known sigma the statistic times k is chi-square on k df; put its critical value on the F scale
    critical = float(stats.chi2.ppf(level, k) / k if scale_df is None else stats.f.ppf(level, k, scale_df))
    theta = coefficients[:surface_terms]
    covariance = scale**2 * unscaled[:surface_terms, :surface_terms]

    def statistic(points: Any) -> np.ndarray:  # noqa: ANN401 - a DataFrame, mapping or array of settings
        z = (_settings(points, names) - centre) / half
        rows = _gradient_rows(z.reshape(-1, k), pairs)
        gradient = rows @ theta
        spread = rows @ covariance @ rows.transpose(0, 2, 1)
        found = np.einsum("mi,mi->m", gradient, np.linalg.solve(spread, gradient[..., None])[..., 0])
        return (found / k).reshape(z.shape[:-1])

    point, shape = _stationary_point(theta, pairs, k)
    errors = _delta_std_errors(point, theta, covariance, pairs)
    return {
        "stationary_point": None if point is None else dict(zip(names, map(float, centre + half * point), strict=True)),
        "classification": shape,
        "std_error": None if errors is None else dict(zip(names, map(float, half * errors), strict=True)),
        "statistic": statistic,
        "contains": lambda points: statistic(points) <= critical,
        "critical_value": critical,
        "confidence_level": level,
        "sigma": scale,
        "sigma_df": scale_df,
    }


def fit_canonical_form(
    design: pd.DataFrame,
    response_col: str,
    factor_cols: Sequence[str],
    curved_axes: int = 1,
    *,
    rising: bool = False,
) -> dict[str, Any]:
    """Fit the canonical form of a ridge to the runs by least squares, with its approximate analysis of variance.

    A second-order surface whose canonical analysis shows one or two large eigenvalues and the rest
    near zero is a ridge. Box and Draper (2007, Section 11.3, Eq. 11.3.12, and Section 11.4,
    Eq. 11.4.14) then fit the ridge's canonical form to the runs directly, with only the curved axes:

    y = y_S + sum of lambda_i X_i^2 (+ slope * d'x along a rising ridge),  X_i = m_i'x + c_i,

    where the m_i are orthonormal. The form is linear in y_S, the lambda's and the linear terms once
    the plane of the curved axes is fixed, so the search is over that plane alone, from the plane
    of the largest eigenvalues of the second-order fit (variable projection). The form leaves out
    the second-order terms off that plane, and the analysis of variance tests them as the
    ``remainder``: the second-order fit's residual sum of squares less this one's.

    A stationary ridge (``rising=False``) has no slope off the curved axes: the response is the same
    along every line of centres, X_i = 0. A rising ridge (``rising=True``) adds one slope, taken
    perpendicular to the curved axes, so that each X_i is still centred where the response stops
    changing along it. The parameters are y_S, the r(r + 1)/2 of the curved part, the r(k - r) of
    the plane's position, and r linear terms, or k along a rising ridge.

    Parameters
    ----------
    design : DataFrame
        The runs: the factors and the response, and optionally a ``Block`` column, which gives
        each block a level of its own in both fits. The factors are used in the units given: code
        them first, as the canonical form depends on their scales.
    response_col : str
        The response column.
    factor_cols : sequence of str
        The factors of the surface, one or more.
    curved_axes : int
        The number of axes with curvature, r, from 1 to the number of factors. With every factor
        curved and no slope the form is the second-order fit itself, rotated.
    rising : bool
        Whether the ridge rises: a slope along the axes that are not curved.

    Returns
    -------
    dict
        ``stationary_response`` y_S, for the runs' average block when there are blocks;
        ``eigenvalues``, the lambda's, largest in size first; and
        ``axes``, each X_i in the same order as its ``coefficients`` m_i (a dict by factor, signed
        so that the largest in size is positive) and ``constant`` c_i. ``slope`` and
        ``slope_direction`` d (a dict by factor) give the rise along a rising ridge; both are
        ``None`` for a stationary one, and the direction is ``None`` when the slope is zero.
        ``n_parameters`` is the count of the form's parameters, the mean included and the blocks
        not. ``anova`` holds the rows of Box and Draper's Tables 11.3 and 11.6, each with
        ``sum_sq``, ``df`` and ``mean_sq``: ``canonical_form`` (after the mean and the blocks),
        ``remainder`` (the second-order fit's terms that the form leaves out) and ``residual``,
        and the ``second_order_residual`` of the full second-order fit. The first two also carry
        ``f`` and ``p_value``: the form tested against its own residual, and the remainder
        against the second-order residual (``None`` when either side has no degrees of freedom,
        as the remainder has none when every axis is curved, or the side tested against has no
        error, as with a response without noise). A sum of squares that rounding would make
        negative is 0.

    Raises
    ------
    ValueError
        If there is no factor, a factor is named twice, ``curved_axes`` is out of range, a rising
        ridge leaves no axis to rise along, a run has a missing value, the response does not vary,
        the runs cannot estimate every term of the second-order model, the second-order fit has no
        curvature, the form leaves no residual, the search does not converge from any start, or the
        fitted form is flat along one of its curved axes.

    Examples
    --------
    A surface without noise, whose one curved axis runs at 45 degrees to the two factors, and that
    rises along the other axis at a slope of 1.

    >>> import pandas as pd
    >>> from process_improve.experiments import fit_canonical_form
    >>> runs = pd.DataFrame(
    ...     [(-1, -1), (1, -1), (-1, 1), (1, 1), (-1.4, 0), (1.4, 0), (0, -1.4), (0, 1.4), (0, 0), (0, 0)],
    ...     columns=["x1", "x2"],
    ... )
    >>> along, across = (runs.x1 + runs.x2) / 2**0.5, (runs.x2 - runs.x1) / 2**0.5
    >>> runs["y"] = 50 - 4 * (along - 0.2) ** 2 + across
    >>> fit = fit_canonical_form(runs, "y", ["x1", "x2"], rising=True)
    >>> round(fit["eigenvalues"][0], 2), round(fit["slope"], 2)
    (-4.0, 1.0)
    >>> {name: round(value, 2) for name, value in fit["axes"][0]["coefficients"].items()}
    {'x1': 0.71, 'x2': 0.71}
    >>> fit["anova"]["canonical_form"]["df"], fit["anova"]["remainder"]["df"]
    (4, 1)
    """
    names = list(factor_cols)
    x, y, blocks = _canonical_runs(design, response_col, names, curved_axes, rising=rising)
    second, theta, curvatures, start = _second_order_fit(x, y, blocks, names)
    k, r = len(names), int(curved_axes)
    curved_pairs = [(i, j) for i in range(r) for j in range(i, r)]
    n_parameters = 1 + len(curved_pairs) + (k if rising else r) + r * (k - r)
    residual_df = len(y) - n_parameters - blocks.shape[1]
    if residual_df <= 0:
        raise ValueError(
            f"The form has {n_parameters} parameters, and {blocks.shape[1]} more for the blocks, and the runs are "
            f"{len(y)}: it leaves no residual."
        )
    plane, matrix, coefficients = _plane_of_curved_axes(x, y, blocks, start, r, rising=rising)
    sse = float(np.sum((y - matrix @ coefficients) ** 2))
    form = _canonical_parameters(
        plane, coefficients[: n_parameters - r * (k - r)], curved_pairs, float(np.abs(curvatures).max()), rising=rising
    )
    sse_second = float(np.sum((y - second @ theta) ** 2))
    null = np.column_stack([np.ones(len(y)), blocks])  # the mean, and the blocks
    sse_null = float(np.sum((y - null @ np.linalg.lstsq(null, y, rcond=None)[0]) ** 2))
    anova = {  # the form is nested in the second-order fit, so a negative difference is rounding
        "canonical_form": _anova_row(max(sse_null - sse, 0.0), n_parameters - 1),
        "remainder": _anova_row(max(sse - sse_second, 0.0), second.shape[1] - blocks.shape[1] - n_parameters),
        "residual": _anova_row(sse, residual_df),
        "second_order_residual": _anova_row(sse_second, len(y) - second.shape[1]),
    }
    total = float(np.sum((y - y.mean()) ** 2))
    _f_test(anova["canonical_form"], anova["residual"], total)
    _f_test(anova["remainder"], anova["second_order_residual"], total)
    return {
        "stationary_response": form["stationary_response"],
        "eigenvalues": form["eigenvalues"],
        "axes": [
            {"coefficients": dict(zip(names, map(float, axis), strict=True)), "constant": constant}
            for axis, constant in zip(form["axes"].T, form["constants"], strict=True)
        ],
        "slope": form["slope"],
        "slope_direction": (
            None
            if form["slope_direction"] is None
            else dict(zip(names, map(float, form["slope_direction"]), strict=True))
        ),
        "n_parameters": n_parameters,
        "anova": anova,
    }


def _canonical_runs(
    design: pd.DataFrame, response_col: str, names: list[str], curved_axes: int, *, rising: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the factors, response and block columns of :func:`fit_canonical_form`, refusing what it cannot fit.

    The blocks are a column for each block after the first, centred so that the constant is the runs' average block's.
    """
    k = len(names)
    if not names:
        raise ValueError("Name at least one factor of the surface.")
    if len(set(names)) < k:
        raise ValueError(f"A factor is named twice in {names}.")
    if isinstance(curved_axes, bool) or not isinstance(curved_axes, int | np.integer) or not 1 <= curved_axes <= k:
        raise ValueError(
            f"curved_axes must be a whole number from 1 to {k}, the number of factors; got {curved_axes!r}."
        )
    if rising and curved_axes == k:
        raise ValueError("A rising ridge rises along an axis that is not curved: ask for fewer curved axes.")
    blocked = BLOCK_COL in design.columns
    used = [*names, response_col, *([BLOCK_COL] if blocked else [])]
    if design[used].isna().to_numpy().any():
        raise ValueError(f"A run has a missing value in {used}; leave it out, or fill it in.")
    x, y = design[names].to_numpy(dtype=float), design[response_col].to_numpy(dtype=float)
    if np.ptp(y) == 0:
        raise ValueError("The response does not vary, so it has no canonical form to fit.")
    blocks = x[:, :0]
    if blocked:  # by the codes of the blocks run: a categorical Block's unused categories would be columns of zeros
        blocks = pd.get_dummies(pd.factorize(design[BLOCK_COL])[0], drop_first=True, dtype=float).to_numpy()
    return x, y, blocks - blocks.mean(axis=0)


def _second_order_fit(
    x: np.ndarray, y: np.ndarray, blocks: np.ndarray, names: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the second-order fit's model matrix and coefficients, and the eigenvalues and eigenvectors of its B."""
    k = len(names)
    pairs = [(i, j) for i in range(k) for j in range(i, k)]
    second = np.column_stack([np.ones(len(x)), x, *(x[:, i] * x[:, j] for i, j in pairs), blocks])
    if np.linalg.matrix_rank(second) < second.shape[1]:
        raise ValueError(
            f"The runs cannot estimate every term of the second-order model in {names}: it has {second.shape[1]} "
            f"terms and {len(x)} runs, and each factor needs three levels or more."
        )
    theta = np.linalg.lstsq(second, y, rcond=None)[0]
    surface = _quadratic_matrix(theta[: 1 + k + len(pairs)], pairs, k)
    curvature = second[:, 1 + k : 1 + k + len(pairs)] @ theta[1 + k : 1 + k + len(pairs)]
    if np.abs(curvature).max() <= _NO_CURVATURE_TOL * np.ptp(y):  # in the response's own units
        raise ValueError("The second-order fit has no curvature, so the runs have no canonical form to fit.")
    curvatures, axes = _eigen_by_size(surface)
    return second, theta, curvatures, axes


def _plane_of_curved_axes(
    x: np.ndarray, y: np.ndarray, blocks: np.ndarray, axes: np.ndarray, r: int, *, rising: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the plane of the r curved axes that fits best, with the form's model matrix and coefficients on it.

    The search is local. It starts from the plane of the second-order fit's r largest eigenvalues, and also from
    whichever plane of r of its *axes* fits best as it stands, since the first can sit where the residual is
    largest (a saddle or a maximum of it) and stay there; the better of the two ends is kept.
    """
    starts = list(itertools.combinations(range(axes.shape[1]), r))
    best_start = min(starts, key=lambda chosen: _sse(y, *_form_on(axes[:, list(chosen)], x, y, blocks, rising=rising)))
    best: tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
    for chosen in dict.fromkeys([starts[0], best_start]):  # one search when the two starts are the same
        others = [i for i in range(axes.shape[1]) if i not in chosen]
        found = _plane_from(x, y, blocks, axes[:, list(chosen)], axes[:, others], rising=rising)
        if found is not None and (best is None or _sse(y, *found[1:]) < best[0] * (1 - 1e-12)):
            best = (_sse(y, *found[1:]), found)  # a tie keeps the first start's: the largest eigenvalues
    if best is None:
        raise ValueError("The search for the plane of the curved axes did not converge from any start.")
    return best[1]


def _sse(y: np.ndarray, matrix: np.ndarray, coefficients: np.ndarray) -> float:
    """Return the residual sum of squares of a fit of ``y``."""
    return float(np.sum((y - matrix @ coefficients) ** 2))


def _form_on(
    plane: np.ndarray, x: np.ndarray, y: np.ndarray, blocks: np.ndarray, *, rising: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return the canonical form's model matrix on the orthonormal *plane* of the curved axes, and its least squares.

    On a fixed plane the form is linear: c + z'Sz + h'z with z = P'x, or c + z'Sz + g'x along a rising ridge.
    """
    r = plane.shape[1]
    z = x @ plane
    matrix = np.column_stack(
        [np.ones(len(z)), *(z[:, i] * z[:, j] for i in range(r) for j in range(i, r)), x if rising else z, blocks]
    )
    return matrix, np.linalg.lstsq(matrix, y, rcond=None)[0]


def _plane_from(
    x: np.ndarray, y: np.ndarray, blocks: np.ndarray, curved: np.ndarray, others: np.ndarray, *, rising: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return the best plane near the columns of *curved*, with the form's fit on it; None if the search fails.

    The plane is moved by r(k - r) numbers towards *others*: one chart of every plane near the start.
    """
    r = curved.shape[1]

    def fitted(shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        plane = np.linalg.qr(curved + others @ shift.reshape(-1, r))[0]
        return (plane, *_form_on(plane, x, y, blocks, rising=rising))

    def residuals(shift: np.ndarray) -> np.ndarray:
        _, matrix, coefficients = fitted(shift)
        return y - matrix @ coefficients

    shift = np.zeros(r * others.shape[1])
    if shift.size:  # with every axis curved the plane is the whole space: nothing to search
        # The budget is set, not left to scipy, whose default changed between releases and runs out on a flat valley.
        found = optimize.least_squares(
            residuals, shift, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=1000 * shift.size
        )
        if found.status <= 0:
            return None
        shift = found.x
    return fitted(shift)


def _canonical_parameters(
    plane: np.ndarray, coefficients: np.ndarray, curved_pairs: list[tuple[int, int]], largest: float, *, rising: bool
) -> dict[str, Any]:
    """Return the canonical form's parameters from its fit on the plane of the curved axes.

    The fit is c + z'Sz + h'z with z = P'x for the plane P, or c + z'Sz + g'x along a rising ridge.
    The axes are P times the eigenvectors of S; each axis's linear term theta_i moves its centre to
    c_i = theta_i / (2 lambda_i), and what is left of the linear terms, perpendicular to every axis, is the slope.
    A curvature is flat when it is at most the library's tolerance of *largest*, the second-order fit's largest in size.
    """
    r = plane.shape[1]
    curved = np.zeros((r, r))
    for value, (i, j) in zip(coefficients[1 : 1 + len(curved_pairs)], curved_pairs, strict=True):
        curved[i, j] = curved[j, i] = value if i == j else value / 2
    linear = coefficients[1 + len(curved_pairs) :]
    gradient = linear if rising else plane @ linear
    eigenvalues, eigenvectors = _eigen_by_size(curved)
    if np.abs(eigenvalues).min() <= _FLAT_EIGENVALUE_TOL * largest:
        raise ValueError("The fitted form is flat along a curved axis: ask for fewer curved axes.")
    axes = plane @ eigenvectors
    # An axis has no sign: its largest entry is made positive, the first of those that tie to rounding.
    size = np.abs(axes)
    lead = np.argmax(size >= size.max(axis=0) - _TIE_TOL, axis=0)
    axes *= np.sign(axes[lead, np.arange(r)])
    along = axes.T @ gradient
    rest = gradient - axes @ along
    slope = float(np.linalg.norm(rest)) if rising else None
    return {
        "stationary_response": float(coefficients[0] - np.sum(along**2 / (4 * eigenvalues))),
        "eigenvalues": [float(value) for value in eigenvalues],
        "axes": axes,
        "constants": [float(value) for value in along / (2 * eigenvalues)],
        "slope": slope,
        "slope_direction": rest / slope if slope else None,
    }


def _anova_row(sum_sq: float, df: int) -> dict[str, Any]:
    """Return a row of an analysis of variance: its sum of squares, degrees of freedom and mean square."""
    return {"sum_sq": sum_sq, "df": df, "mean_sq": sum_sq / df if df > 0 else None}


def _f_test(row: dict[str, Any], against: dict[str, Any], total: float) -> None:
    """Add to ``row`` its F test against the mean square of ``against``.

    ``None`` when either has no mean square, or ``against`` has no error: a sum of squares that is rounding
    beside the *total* sum of squares, as a response without noise leaves.
    """
    if row["mean_sq"] is None or against["mean_sq"] is None or against["sum_sq"] <= _NO_ERROR_TOL * total:
        row["f"] = row["p_value"] = None
        return
    row["f"] = row["mean_sq"] / against["mean_sq"]
    row["p_value"] = float(stats.f.sf(row["f"], row["df"], against["df"]))


def _region_scale(residual: np.ndarray, n_terms: int, sigma: float | None) -> tuple[float, int | None]:
    """Return the standard deviation of one run, given or from the residual, and its degrees of freedom."""
    if sigma is not None:
        return sigma, None
    df = len(residual) - n_terms
    if df == 0:
        raise ValueError("The fit leaves no residual to estimate the noise from: add runs, or give sigma.")
    return math.sqrt(float(residual @ residual) / df), df


def _settings(points: Any, names: list[str]) -> np.ndarray:  # noqa: ANN401 - a DataFrame, mapping or array
    """Return settings as an array whose last axis holds the factors in the order of ``names``."""
    if isinstance(points, (Mapping, pd.DataFrame)):
        return np.stack(np.broadcast_arrays(*(np.asarray(points[name], dtype=float) for name in names)), axis=-1)
    z = np.asarray(points, dtype=float)
    if z.ndim == 0 or z.shape[-1] != len(names):
        raise ValueError(f"Give each setting's {len(names)} values in the last axis, in the order {names}.")
    return z


def _gradient_rows(z: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Return, at each setting, the matrix that turns the second-order coefficients into the surface's gradient.

    The coefficients are the intercept, the k linear terms, and the products x_i x_j (i <= j) in the order of
    ``pairs``; row l of each matrix is the derivative of the model's terms with respect to x_l.
    """
    m, k = z.shape
    rows = np.zeros((m, k, 1 + k + len(pairs)))
    rows[:, np.arange(k), 1 + np.arange(k)] = 1.0
    for column, (i, j) in enumerate(pairs, start=1 + k):
        rows[:, i, column] += z[:, j]
        rows[:, j, column] += z[:, i]  # twice x_i for a square, i == j
    return rows


def _quadratic_matrix(theta: np.ndarray, pairs: list[tuple[int, int]], k: int) -> np.ndarray:
    """Return the symmetric B of the surface b0 + b'x + x'Bx from its coefficients, as optimize_responses forms it."""
    quadratic = np.zeros((k, k))
    for coefficient, (i, j) in zip(theta[1 + k :], pairs, strict=True):
        quadratic[i, j] = quadratic[j, i] = coefficient if i == j else coefficient / 2
    return quadratic


def _stationary_point(theta: np.ndarray, pairs: list[tuple[int, int]], k: int) -> tuple[np.ndarray | None, str]:
    """Return the fitted surface's stationary point and its classification, read as optimize_responses reads them.

    Along a stationary ridge the point is the one nearest the center; a rising ridge has none.
    """
    b, quadratic = theta[1 : 1 + k], _quadratic_matrix(theta, pairs, k)
    eigenvalues, eigenvectors = _eigen_by_size(quadratic)
    shape = _surface_shape(b, eigenvalues, eigenvectors)
    if shape.drifts:
        return None, shape.classification
    curved = eigenvectors[:, ~shape.flat]
    return curved @ (-0.5 * (curved.T @ b) / eigenvalues[~shape.flat]), shape.classification


def _delta_std_errors(
    point: np.ndarray | None, theta: np.ndarray, covariance: np.ndarray, pairs: list[tuple[int, int]]
) -> np.ndarray | None:
    """Return the delta-method standard error of each coordinate of the stationary point; None along a ridge."""
    if point is None:
        return None
    quadratic = _quadratic_matrix(theta, pairs, len(point))
    eigenvalues = np.linalg.eigvalsh(quadratic)
    if np.abs(eigenvalues).min() <= _FLAT_EIGENVALUE_TOL * np.abs(eigenvalues).max():
        return None  # a ridge: the point moves freely along it
    jacobian = -np.linalg.solve(2 * quadratic, _gradient_rows(point[None, :], pairs)[0])
    return np.sqrt(np.diag(jacobian @ covariance @ jacobian.T))


def _positive(sigma: float) -> float:
    """Return ``sigma`` as a float, refusing anything but a positive finite number."""
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a positive number; got {sigma!r}.")
    return float(sigma)


def _run_sigma(
    design: pd.DataFrame, response_col: str, names: list[str], sigma: float | None, block_col: str = BLOCK_COL
) -> tuple[float, int | None]:
    """Return the standard deviation of one run, given or from the replicated runs within each block."""
    if sigma is not None:
        return _positive(sigma), None
    groups = [*names, block_col] if block_col in design.columns and block_col not in names else names
    ss, df = pure_error(design, response_col, groups)
    if df == 0:
        raise ValueError("The design has no replicated runs to estimate the noise from: give sigma.")
    return math.sqrt(ss / df), df
