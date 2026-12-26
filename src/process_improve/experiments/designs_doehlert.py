# (c) Kevin Dunn, 2010-2026. MIT License.

"""Doehlert (uniform shell) designs: a quadratic design that can be moved, or given another factor.

The design in ``k`` factors is every difference of two vertices of a regular simplex with edges of
length 1: ``k^2 + k`` runs at distance 1 from the center and from their nearest neighbours, with
the center (Doehlert 1970). For two factors it is a hexagon and its center. It fits the full
quadratic model, with ``k (k - 1) / 2`` degrees of freedom left to test the fit, and it has two
properties no other design here has:

- **It can be moved.** The design centered on any run of its shell holds ``2k`` runs of the
  first: the old center, the new one, and ``2 (k - 1)`` neighbours of both
  (:func:`move_doehlert`).
- **It can take another factor.** Every run of the design in ``k`` factors, with the new factor
  at its middle, is a run of the design in ``k + 1`` factors, which adds ``2 (k + 1)`` runs
  (:func:`add_doehlert_factor`).

In coded units it is neither rotatable nor orthogonal. Each column of the shell is stretched to span
-1 to +1, so every factor reaches its own ``low`` and ``high``. The runs are evenly spread only before
that stretch, when the design for two factors, six runs on a circle and the center, is rotatable:
after it, in coded units, they are from 1 to 1.12 from the center for two factors, and
to 1.30 for six. The factors' order sets their levels: the first has 5 (0, +/-1/2, +/-1), the
``i``-th between the first and the last 7 (0, +/-1/(i + 1), +/-i/(i + 1), +/-1), and the last 3.

References
----------
Doehlert, D. H. (1970). Uniform shell designs. *Journal of the Royal Statistical Society, Series C
(Applied Statistics)*, 19(3), 231-239.
"""

from __future__ import annotations

import math
import numbers
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from process_improve.experiments.factor import Factor

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from process_improve.experiments.factor import DesignResult

#: Decimals the coded settings are rounded to: they are rational numbers (see the module docstring),
#: so this clears the rounding error of the square roots and lets equal levels compare equal.
_DECIMALS = 12
#: How far, in coded units, ``onto`` may be from a run of the shell and be taken as that run: a run
#: sheet that prints a setting to a few decimals still names its run.
_SNAP = 1e-3


def doehlert_shell(k: int) -> np.ndarray:
    """Return the ``k^2 + k`` runs around the center of the Doehlert design, each column stretched to -1 to +1.

    Parameters
    ----------
    k : int
        The number of factors, 2 or more.

    Returns
    -------
    np.ndarray
        One row per run, the largest first setting first, and one column per factor.
    """
    simplex = np.zeros((k + 1, k))
    for j in range(1, k + 1):
        simplex[j, : j - 1] = [1 / math.sqrt(2 * i * (i + 1)) for i in range(1, j)]
        simplex[j, j - 1] = math.sqrt((j + 1) / (2 * j))
    others = ~np.eye(k + 1, dtype=bool)
    shell = (simplex[:, None, :] - simplex[None, :, :])[others]
    shell = np.round(shell / np.abs(shell).max(axis=0), _DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0
    return shell[np.lexsort(-shell.T[::-1])]


def dispatch_doehlert(factors: list[Factor], n_center_points: int = 3) -> tuple[np.ndarray, dict]:
    """Generate a Doehlert design: the shell of :func:`doehlert_shell`, then ``n_center_points`` center runs.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors, 2 or more. Their order sets their levels (see the module docstring).
    n_center_points : int
        The number of center runs, 1 or more.

    Returns
    -------
    tuple[np.ndarray, dict]
        The coded design and metadata: ``construction`` and ``n_levels``, each factor's number of levels.

    Raises
    ------
    ValueError
        For fewer than 2 factors, or no center run: every other run is at the same distance from the
        center, so without one the intercept and the sum of the squares cannot be told apart.
    """
    k = len(factors)
    if k < 2:
        raise ValueError(f"A Doehlert design needs at least 2 factors; got {k}.")
    if n_center_points < 1:
        raise ValueError(
            f"A Doehlert design needs at least one center run; got n_center_points={n_center_points}. Every "
            "other run is at the same distance from the center, so without one the quadratic model cannot be "
            "estimated."
        )
    design = np.vstack([doehlert_shell(k), np.zeros((n_center_points, k))])
    n_levels = {f.name: len(np.unique(design[:, j])) for j, f in enumerate(factors)}
    return design, {"construction": "doehlert_uniform_shell", "n_levels": n_levels}


def _ranges(factors: list[Factor]) -> np.ndarray:
    """Return each factor's ``low`` and ``high``, one row per factor.

    Raises
    ------
    ValueError
        If a factor has no ``low`` or ``high``: a Doehlert design takes continuous factors only.
    """
    without = [f.name for f in factors if f.low is None or f.high is None]
    if without:
        raise ValueError(f"A Doehlert design takes continuous factors with a low and a high; {without} have none.")
    return np.array([[float(f.low), float(f.high)] for f in factors])  # type: ignore[arg-type]


def _already_made(new: DesignResult, earlier: np.ndarray, factors: list[Factor]) -> list[bool]:
    """Mark each run of ``new`` whose settings are those of a run of ``earlier``, each earlier run used once.

    Settings are compared from the center of each factor's range, in units of the range, to a millionth of it.
    """
    names = [f.name for f in factors]
    ranges = _ranges(factors)
    centers, spans = ranges.mean(axis=1), np.diff(ranges, axis=1)[:, 0]

    def key(row: np.ndarray) -> tuple[float, ...]:
        return tuple(np.round((row - centers) / spans, 6) + 0.0)

    left = Counter(key(row) for row in earlier)
    made = []
    for row in new.design_actual[names].to_numpy(dtype=float):
        made.append(left[key(row)] > 0)
        left[key(row)] -= made[-1]
    return made


def _settings_of(runs_made: pd.DataFrame | Sequence[Mapping[str, float]], names: list[str]) -> np.ndarray:
    """Return the settings of runs given as a frame or as records, one column per factor named.

    Raises
    ------
    ValueError
        If a factor has no column, or a run has no setting of a factor.
    """
    table = pd.DataFrame(runs_made) if len(runs_made) else pd.DataFrame(columns=names)  # [] has no columns
    missing = [name for name in names if name not in table.columns]
    if missing:
        raise ValueError(f"runs_made must give a setting of each factor {names} in every run; it has no {missing}.")
    settings = table[names].to_numpy(dtype=float)
    unset = np.flatnonzero(~np.isfinite(settings).all(axis=1)).tolist()
    if unset:  # a missing key or a NaN would be carried into every later runs_made
        raise ValueError(f"runs_made must give a setting of each factor {names} in every run; runs {unset} do not.")
    return settings


def _snapped(earlier: np.ndarray, runs: np.ndarray, halves: np.ndarray) -> np.ndarray:
    """Return ``earlier`` with each row within a thousandth of each half-range of a run of ``runs`` made that run.

    A run sheet prints settings rounded, and a rounded setting would not match the run it records.
    """
    distance = (np.abs(earlier[:, None, :] - runs[None, :, :]) / halves).max(axis=2)
    nearest = distance.argmin(axis=1)
    close = distance[np.arange(len(earlier)), nearest] <= _SNAP
    return np.where(close[:, None], runs[nearest], earlier)


def _runs_made(result: DesignResult, earlier: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Return the runs made once ``result`` is run: ``earlier``, then its runs that are not already made."""
    new = result.design_actual[names].to_numpy(dtype=float)[~np.array(result.metadata["already_made"])]
    return pd.DataFrame(np.vstack([earlier, new]), columns=names)


def move_doehlert(
    factors: list[Factor],
    onto: Mapping[str, float],
    n_center_points: int = 3,
    runs_made: pd.DataFrame | Sequence[Mapping[str, float]] | None = None,
) -> DesignResult:
    """Return the Doehlert design of ``factors`` moved onto one of its runs, and which runs are already made.

    The new design is centered on ``onto`` and keeps the width of each factor's range, and every
    other attribute of each factor. ``2k`` of its runs, for ``k`` factors, are runs of the design
    moved: the old center, the new center, and ``2 (k - 1)`` runs next to both; with one center run
    a move costs ``k^2 - k + 1`` new runs. A center anywhere else would share no run, so ``onto``
    must be a run of the design's shell, to within a thousandth of each factor's half-range (it is
    then taken as that run). After several moves, ``runs_made`` compares the new design with every
    earlier one, so a move back onto an earlier design finds all the runs it made. A run made is
    taken as a run of the new design within the same thousandth, so settings rounded on a run sheet
    still match.

    Parameters
    ----------
    factors : list[Factor]
        The factors of the design moved, as given to ``generate_design(factors, design_type="doehlert")``.
    onto : Mapping[str, float]
        A run of the shell of that design, in the factors' own units: the new center. A row of the
        design (a ``pandas.Series``) will do.
    n_center_points : int
        The number of center runs of the new design.
    runs_made : pandas.DataFrame, sequence of mappings, or None
        Every run made so far, in the factors' own units, one column (or key) per factor: the
        ``metadata["runs_made"]`` of the design moved, when it came from this function or from
        :func:`add_doehlert_factor`. None takes the runs of the design of ``factors`` with as many
        center runs as the new design (at least one); if it made another number, give its
        ``design_actual`` here.

    Returns
    -------
    DesignResult
        The new design. ``metadata["already_made"]`` holds one flag per run of ``design_actual``: true
        for a run of the design moved, or of ``runs_made``, each run made counted once.
        ``metadata["factors"]`` holds the factors with their moved ranges, to give to a later move or
        added factor, and ``metadata["runs_made"]`` the runs made once this design is run (a
        ``pandas.DataFrame``: those made before it, then its runs not already made), to give to a later move.

    Raises
    ------
    ValueError
        If ``onto`` does not give a setting of every factor, names one that is not a factor, or is not a
        run of the design's shell; if a factor with ``hard_limits`` would move; or if ``runs_made`` has
        no column for a factor, or a run without a setting of one.

    Examples
    --------
    >>> from process_improve.experiments import Factor, move_doehlert
    >>> factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    >>> moved = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1)
    >>> moved.n_runs, sum(moved.metadata["already_made"])
    (7, 4)
    >>> again = move_doehlert(moved.metadata["factors"], onto={"T": 160, "P": 2}, n_center_points=1)
    >>> again.design_actual["T"].max()
    np.float64(180.0)
    >>> back = move_doehlert(moved.metadata["factors"], {"T": 120, "P": 2}, 1, moved.metadata["runs_made"])
    >>> back.n_runs, sum(back.metadata["already_made"])
    (7, 7)
    """
    from process_improve.experiments.designs import generate_design  # noqa: PLC0415

    onto = dict(onto)  # a row of a design, as a Series, then gives its names and not its values
    names = [f.name for f in factors]
    if len(names) < 2:
        raise ValueError(f"A Doehlert design needs at least 2 factors; got {len(names)}.")
    missing, unknown = sorted(set(names) - set(onto)), sorted(set(onto) - set(names))
    if missing or unknown:
        raise ValueError(f"onto must give a setting of each factor {names} and nothing else; it gives {sorted(onto)}.")
    ranges = _ranges(factors)
    centers, halves = ranges.mean(axis=1), np.diff(ranges, axis=1)[:, 0] / 2
    shell = doehlert_shell(len(factors))
    distance = np.abs(shell - (np.array([float(onto[name]) for name in names]) - centers) / halves).max(axis=1)
    if distance.min() > _SNAP:
        raise ValueError(
            f"onto={onto} is not a run of the Doehlert design's shell, so a design centered on it would "
            "share no run with this one. Give one of the design's runs other than its center."
        )
    offset = shell[distance.argmin()] * halves  # the run itself, not the setting as printed
    fixed = [f.name for f, shift in zip(factors, offset, strict=True) if f.hard_limits and shift != 0]
    if fixed:
        raise ValueError(f"{fixed} have hard_limits, so their range cannot move; this move would shift it.")
    # Validated again, as a later move or added factor takes these: a range that cannot start where it now does
    # (a factor used only from some amount up starts at 0) is refused here, not passed on.
    moved = [
        Factor.model_validate({**f.model_dump(), "low": float(low + shift), "high": float(high + shift)})
        for f, (low, high), shift in zip(factors, ranges, offset, strict=True)
    ]
    result = generate_design(moved, design_type="doehlert", n_center_points=n_center_points)
    if runs_made is None:
        made = max(result.n_runs - len(shell), 1)  # the center runs of the new design, or one
        earlier = np.vstack([centers + shell * halves, np.tile(centers, (made, 1))])
    else:
        earlier = _settings_of(runs_made, names)
    earlier = _snapped(earlier, result.design_actual[names].to_numpy(dtype=float), halves)
    result.metadata["already_made"] = _already_made(result, earlier, factors)
    result.metadata["factors"] = moved
    result.metadata["runs_made"] = _runs_made(result, earlier, names)
    return result


def add_doehlert_factor(
    factors: list[Factor],
    new_factor: Factor,
    n_center_points: int = 3,
    earlier_center_points: int | None = None,
    runs_made: pd.DataFrame | Sequence[Mapping[str, float]] | None = None,
) -> DesignResult:
    """Return the Doehlert design of ``factors`` and ``new_factor``, and which runs the design of ``factors`` made.

    Every run of the design in ``k`` factors, with the new factor at the middle of its range, is a run
    of the design in ``k + 1`` factors, which adds ``2 (k + 1)`` runs. The earlier runs count only if
    the new factor was held at that middle while they were made. The new factor is the last, with
    3 levels. After moves, ``runs_made`` compares the new design with the runs of every earlier
    design, as :func:`move_doehlert` does.

    Parameters
    ----------
    factors : list[Factor]
        The factors of the earlier design, as given to ``generate_design(factors, design_type="doehlert")``.
    new_factor : Factor
        The factor to add, continuous.
    n_center_points : int
        The number of center runs of the new design.
    earlier_center_points : int or None
        The number of center runs the earlier design made; None takes ``n_center_points``. Center
        runs of the new design beyond these are new runs.
    runs_made : pandas.DataFrame, sequence of mappings, or None
        Every run made so far in ``factors``, in their own units, one column (or key) per factor:
        the ``metadata["runs_made"]`` of the design the factor is added to, when it came from
        :func:`move_doehlert` or from this function. Each was made with the new factor at the middle
        of its range. None
        takes the runs of the design of ``factors`` with ``earlier_center_points`` center runs.

    Returns
    -------
    DesignResult
        The design in ``k + 1`` factors. ``metadata["already_made"]`` holds one flag per run of
        ``design_actual``: true for a run of the earlier design, or of ``runs_made``, each run made
        counted once.
        ``metadata["factors"]`` holds ``factors`` and ``new_factor``, and ``metadata["runs_made"]`` the
        runs made once this design is run (``runs_made``, or the earlier design's with its
        ``earlier_center_points`` center runs, with the new factor at its middle, then the new runs), to
        give to a later move.

    Raises
    ------
    ValueError
        If a factor has no ``low`` and ``high``, ``earlier_center_points`` is not a whole number of 1 or more,
        ``runs_made`` has no column for a factor or a run without a setting of one, or both ``runs_made`` and
        ``earlier_center_points`` are given.

    Examples
    --------
    >>> from process_improve.experiments import Factor, add_doehlert_factor
    >>> factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    >>> wider = add_doehlert_factor(factors, Factor(name="t", low=10, high=30), n_center_points=1)
    >>> wider.n_runs, wider.n_runs - sum(wider.metadata["already_made"])
    (13, 6)
    """
    from process_improve.experiments.designs import generate_design  # noqa: PLC0415

    if earlier_center_points is not None and (
        isinstance(earlier_center_points, bool)
        or not isinstance(earlier_center_points, numbers.Integral)
        or earlier_center_points < 1
    ):
        raise ValueError(
            f"earlier_center_points must be a whole number, 1 or more: a Doehlert design without a center run "
            f"cannot fit the quadratic model; got {earlier_center_points!r}."
        )
    if runs_made is not None and earlier_center_points is not None:
        raise ValueError(
            "Give runs_made or earlier_center_points, not both: runs_made lists every run made, its center runs "
            "included."
        )
    names = [f.name for f in factors]
    middle = float(_ranges([new_factor]).mean())
    result = generate_design([*factors, new_factor], design_type="doehlert", n_center_points=n_center_points)
    if runs_made is None:
        centers = result.n_runs - (len(factors) + 1) * (len(factors) + 2)  # less the (k + 1)^2 + (k + 1) shell runs
        # Every center run made is kept for runs_made; already_made still counts no more than the new design's.
        made = centers if earlier_center_points is None else int(earlier_center_points)
        earlier = generate_design(factors, design_type="doehlert", n_center_points=made)
        settings = earlier.design_actual[names].to_numpy(dtype=float)
    else:
        settings = _settings_of(runs_made, names)
    runs = np.column_stack([settings, np.full(len(settings), middle)])
    every = [*factors, new_factor]
    halves = np.diff(_ranges(every), axis=1)[:, 0] / 2
    runs = _snapped(runs, result.design_actual[[f.name for f in every]].to_numpy(dtype=float), halves)
    result.metadata["already_made"] = _already_made(result, runs, every)
    result.metadata["factors"] = [f.model_copy() for f in every]
    result.metadata["runs_made"] = _runs_made(result, runs, [f.name for f in every])
    return result
