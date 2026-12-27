# (c) Kevin Dunn, 2010-2026. MIT License.

"""Shared utilities for design generation: randomization, center points, blocking, coded/actual mapping."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from patsy.util import SortAnythingKey

from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.experiments._blocking import (
    Blocking,
    _estimable,
    _model_columns,
    ccd_blocks,
    exchange_blocks,
    foldover_blocks,
    foldover_center_pairs,
    two_level_blocks,
)
from process_improve.experiments.designs_three_level_screening import quadratic_projection
from process_improve.experiments.structures import Column, Expt, c, gather

if TYPE_CHECKING:
    from process_improve.experiments.factor import DesignResult, Factor


#: The design column that names each run's block. Blocks enter a model as sum-coded
#: (deviation) contrast columns: with two blocks the contrast is a -1/+1 column, which
#: aliases exactly with the interaction it is confounded with, and setting every
#: contrast to zero predicts the average over the blocks.
BLOCK_COL = "Block"

#: The design column that names each run's whole plot in a split-plot design. Runs in one
#: whole plot share its hard-to-change factor settings, and so share that whole plot's error.
WHOLE_PLOT_COL = "WholePlot"

#: The design columns that name each run's other plots: the subplot of a split-split-plot design, and
#: the row and the column of a strip-plot design. A factor may use these names in any other design.
SUB_PLOT_COL = "SubPlot"
ROW_COL = "Row"
COLUMN_COL = "Column"
#: The metadata entry that holds each run's plot, for each column a design with plots adds.
PLOT_COLUMNS = {"whole_plot": WHOLE_PLOT_COL, "subplot": SUB_PLOT_COL, "row": ROW_COL, "column": COLUMN_COL}

#: How far from 1 a run's proportions may sum and still be read as a blend: proportions printed
#: to three decimals (1/3 as 0.333) sum to 0.999 or 1.001. It is here, and not beside the analysis of
#: a mixture, so that a design is evaluated without loading what a model is fitted with.
BLEND_SUM_TOLERANCE = 1e-2


def off_the_total(sums: np.ndarray, total: float, wider: float = 1.0) -> np.ndarray:
    """Return the positions of the *sums* that are not within ``BLEND_SUM_TOLERANCE`` of *total*, as a fraction of it.

    Thirds printed to two decimals sum to 0.99: 1% from 1 and, as a float, past it by its last bit. The limit is
    a part in a billion wider, so that "within 1%" holds as it is written. *wider* multiplies the limit, for sums
    that are on another scale than the blends.
    """
    return np.flatnonzero(np.abs(sums - total) > BLEND_SUM_TOLERANCE * abs(total) * wider * (1 + 1e-9))


#: Columns that ``build_design_result`` adds to a design, so no factor may use these names:
#: ``RunOrder`` on every design, ``Block`` on a blocked one and ``WholePlot`` on a split-plot one.
RESERVED_COLUMN_NAMES = ("RunOrder", BLOCK_COL, WHOLE_PLOT_COL)


def few_names(names: list[str], most: int = 10) -> str:
    """Return the first ``most`` names, and how many more there are, for a message that a long list would flood."""
    return f"{names[:most]}" + (f" and {len(names) - most} more" if len(names) > most else "")


def refuse_reserved_names(factors: list[Factor]) -> None:
    """Raise when a factor is named like a column the design adds (``RunOrder``, ``Block``, ``WholePlot``).

    Raises
    ------
    ValueError
        If a factor name is one of :data:`RESERVED_COLUMN_NAMES`; the design would
        otherwise overwrite that factor's settings or fail inside pandas.
    """
    clash = [f.name for f in factors if f.name in RESERVED_COLUMN_NAMES]
    if clash:
        raise ValueError(
            f"Factor name(s) {clash} are reserved: every design has a 'RunOrder' column, a blocked design a "
            "'Block' column and a split-plot design a 'WholePlot' column. Rename the factor(s)."
        )


def refuse_budget_below_model(budget: int, n_parameters: int, model: str) -> None:
    """Raise when a budget the caller gave has fewer runs than the model has coefficients.

    The budget is often a hard limit (batches, reactor time, cost), so a design larger than
    the one asked for is not built silently. A default budget is raised to the model size
    by its caller instead, since nobody chose that number.

    Raises
    ------
    ValueError
        If ``budget < n_parameters``.
    """
    if budget < n_parameters:
        raise ValueError(
            f"budget={budget} run(s) cannot estimate the {model} model, which has {n_parameters} coefficients. "
            f"Use budget >= {n_parameters}, a smaller model, or fewer factors."
        )


def categorical_codes(n_levels: int) -> np.ndarray:
    """Coded values that stand for the levels of a categorical factor in a numeric design matrix.

    Level ``i`` of ``n_levels`` is ``np.linspace(-1, 1, n_levels)[i]``: -1 and +1 for a
    two-level factor, as in every two-level design, and -1, 0, +1 for three levels.
    """
    return np.linspace(-1.0, 1.0, n_levels)


def orthogonal_contrasts(n_levels: int) -> np.ndarray:
    """Orthogonal contrasts of a categorical factor of three or more levels: one row per level.

    The effect-coding columns (level ``j`` at +1 in column ``j``, the last level at -1 in
    every column, patsy's ``Sum``) are made orthogonal in order by Gram-Schmidt, and each is
    scaled so its squares over the levels sum to ``n_levels``. A design that runs every level
    equally often then has ``X'X = N I`` in the factor's columns: the ideal design that D-, A-
    and estimation efficiency are measured against. The A-, E- and K-criteria depend on the
    coding, so the design searches and ``evaluate_design`` share this one.

    Parameters
    ----------
    n_levels : int
        Number of levels of the factor.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_levels, n_levels - 1)``.
    """
    effect = np.vstack([np.eye(n_levels - 1), -np.ones((1, n_levels - 1))])
    q, r = np.linalg.qr(effect)
    return q * np.sign(np.diag(r)) * np.sqrt(n_levels)  # each column points the way its effect column does


def categorical_design_columns(codes: np.ndarray, n_levels: int) -> np.ndarray:
    """Model columns of a categorical factor as the design searches code it, one row per run.

    The factor contributes ``n_levels - 1`` columns, each summing to zero over the levels.
    ``evaluate_design`` builds the same columns for the design's properties, so the two agree
    exactly when ``codes`` index the levels in the order patsy sorts them (see
    :func:`sorted_level_ranks`):

    * two levels: the first is -1 and the second +1, like a coded continuous factor and
      like the effects of ``analyze_experiment`` (patsy ``Sum(omit=0)``);
    * three or more: :func:`orthogonal_contrasts`.

    Parameters
    ----------
    codes : numpy.ndarray
        Integer level index of each run, from 0 to ``n_levels - 1``.
    n_levels : int
        Number of levels of the factor.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(codes), n_levels - 1)``.
    """
    codes = np.asarray(codes, dtype=int).reshape(-1)
    if n_levels == 2:
        return np.where(codes == 0, -1.0, 1.0)[:, None]
    return orthogonal_contrasts(n_levels)[codes]


def sorted_level_ranks(levels: list) -> np.ndarray:
    """Position of each declared level once the levels are sorted the way patsy sorts labels.

    ``evaluate_design`` reads a categorical factor from its label column, whose levels
    patsy puts in sorted order; indexing :func:`categorical_design_columns` by these
    ranks makes the design builder code the levels the same way.

    Parameters
    ----------
    levels : list
        The factor's levels in declared order.

    Returns
    -------
    numpy.ndarray
        ``ranks[i]`` is the sorted position of ``levels[i]``.
    """
    order = sorted(range(len(levels)), key=lambda i: SortAnythingKey(levels[i]))
    ranks = np.empty(len(levels), dtype=int)
    ranks[order] = np.arange(len(levels))
    return ranks


def categorical_labels(values: np.ndarray, factor: Factor) -> list:
    """Map a categorical factor's column of a numeric design matrix to its level labels.

    Raises
    ------
    ValueError
        If a value is not one of :func:`categorical_codes`, such as the 0 of a center
        point for a two-level factor.
    """
    levels = list(factor.levels or [])
    codes = categorical_codes(len(levels))
    index = np.abs(np.asarray(values, dtype=float)[:, None] - codes[None, :]).argmin(axis=1)
    bad = ~np.isclose(np.asarray(values, dtype=float), codes[index], atol=1e-9)
    if bad.any():
        raise ValueError(
            f"Categorical factor {factor.name!r} has {len(levels)} levels, coded {codes.tolist()}, but the "
            f"design asks for the setting {float(np.asarray(values, dtype=float)[bad][0])}; this design type "
            "cannot place a categorical factor there."
        )
    return [levels[i] for i in index]


def matrix_to_columns(
    matrix: np.ndarray,
    factors: list[Factor],
    *,
    is_actual: bool = False,
) -> list[Column]:
    """Convert a numpy design matrix to a list of Column objects with factor metadata.

    Parameters
    ----------
    matrix : np.ndarray
        Design matrix of shape (n_runs, n_factors).
    factors : list[Factor]
        Factor specifications (must match column order of *matrix*).
    is_actual : bool
        If ``True``, the matrix values are already in actual (real-world)
        units (e.g. mixture proportions).  If ``False`` (default), values
        are in coded -1/+1 units, except for mixture components, which are
        proportions in both (a mixture-process design).

    Returns
    -------
    list[Column]
        One ``Column`` per factor, with ``pi_*`` metadata set from the ``Factor``.
    """
    from process_improve.experiments.factor import FactorType  # noqa: PLC0415

    columns: list[Column] = []
    for i, factor in enumerate(factors):
        values = matrix[:, i].tolist()
        if factor.type == FactorType.categorical:
            if matrix.dtype != object:
                # Numeric designs carry level codes (see categorical_codes); optimal designs carry labels.
                values = categorical_labels(matrix[:, i], factor)
            # A categorical factor carries labels, not coded numbers. Build it
            # from its levels and mark it not-coded so the coded<->actual affine
            # map (which assumes a numeric low/high range) is skipped and the
            # labels pass straight through to both the coded and actual designs.
            col = c(values, name=factor.name, levels=factor.levels, units=factor.units)
            col.pi_is_coded = False
        else:
            col = c(
                matrix[:, i].tolist(),
                name=factor.name,
                lo=factor.low,
                hi=factor.high,
                units=factor.units,
                coded=not is_actual and factor.type != FactorType.mixture,
            )
        columns.append(col)
    return columns


def columns_to_expt(columns: list[Column], title: str | None = None) -> Expt:
    """Assemble a list of Columns into an Expt dataframe.

    Parameters
    ----------
    columns : list[Column]
        Factor columns (all must have the same length).
    title : str or None
        Optional experiment title.

    Returns
    -------
    Expt
    """
    return gather(**cast("dict[str, Column]", {col.pi_name: col for col in columns}), title=title)


def coded_to_actual(columns: list[Column]) -> list[Column]:
    """Convert a list of coded Columns to real-world units.

    Parameters
    ----------
    columns : list[Column]
        Columns in coded units.

    Returns
    -------
    list[Column]
        Columns converted to actual (real-world) units via ``to_realworld()``.
    """
    return [col.to_realworld() for col in columns]


def add_center_points(matrix: np.ndarray, n_center: int, factors: list[Factor] | None = None) -> np.ndarray:
    """Append center point rows to a coded design matrix.

    Continuous factors sit at 0. A categorical factor has no center, so its center runs
    cycle through its levels (the usual practice of a center point per level).

    Parameters
    ----------
    matrix : np.ndarray
        Coded design matrix of shape (n_runs, n_factors).
    n_center : int
        Number of center point replicates to add.
    factors : list[Factor] or None
        The factors, to find the categorical columns; ``None`` treats every column as continuous.

    Returns
    -------
    np.ndarray
        Design matrix with center points appended.
    """
    if n_center <= 0:
        return matrix
    center_rows = np.zeros((n_center, matrix.shape[1]))
    for j, factor in enumerate(factors or []):
        if factor.levels and factor.type.value == "categorical":
            codes = categorical_codes(len(factor.levels))
            center_rows[:, j] = codes[np.arange(n_center) % len(codes)]
    return np.vstack([matrix, center_rows])


def replicate_design(matrix: np.ndarray, n_replicates: int) -> np.ndarray:
    """Replicate an entire design matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Design matrix of shape (n_runs, n_factors).
    n_replicates : int
        Number of full replicates (1 = no replication).

    Returns
    -------
    np.ndarray
        Vertically stacked matrix with ``n_replicates`` copies.
    """
    if n_replicates <= 1:
        return matrix
    return np.tile(matrix, (n_replicates, 1))


def own_center_copies(metadata: dict[str, Any] | None, n_replicates: int) -> int:
    """Return how many times a design's own center runs are made: once, or once a replicate for ORTH-augment.

    An ORTH-augment definitive screening design's center runs take back the 2 its fold-over pairs add
    to each categorical column, so they are replicated with those pairs to keep every main effect
    orthogonal to the intercept (#1633). Other center runs are not replicated.
    """
    return n_replicates if (metadata or {}).get("categorical_method") == "orth" else 1


def _numeric_codes(matrix: np.ndarray, factors: list[Factor]) -> np.ndarray:
    """Return the design as floats, categorical labels replaced by their level codes."""
    if matrix.dtype != object:
        return matrix.astype(float)
    out = np.empty(matrix.shape)
    for j, factor in enumerate(factors):
        if factor.type.value == "categorical" and factor.levels:
            codes = categorical_codes(len(factor.levels))
            out[:, j] = [codes[list(factor.levels).index(v)] if v in factor.levels else v for v in matrix[:, j]]
        else:
            out[:, j] = matrix[:, j].astype(float)
    return out


def foldover_half(design_type: str, metadata: dict[str, Any], factors: list[Factor]) -> int | None:
    """Return the conference order of a definitive screening design that is blocked by its fold-over pairs.

    That is the design built from a conference matrix of that order, ``m``: its rows ``i`` and
    ``i + m`` mirror each other in every numeric column. Any other design gives None, and is
    blocked otherwise; so does one with no numeric factor, which has no fold-over pairs.
    """
    if design_type != "dsd" or not any(f.type.value != "categorical" for f in factors):
        return None
    return metadata.get("conference_order")


def foldover_center_runs(
    coded_matrix: np.ndarray, factors: list[Factor], half: int, n_blocks: int, n_replicates: int, own_copies: int
) -> int:
    """Return the center runs a definitive screening design in blocks takes when ``n_center_points`` is not given.

    One a block with numeric factors only (Jones and Nachtsheim 2016). With categorical factors,
    its own center runs (``own_copies`` times, :func:`own_center_copies`) and the mirrored pairs of
    center runs that every square needs to be estimable beside the blocks
    (:func:`~process_improve.experiments._blocking.foldover_center_pairs`).
    """
    numeric = np.array([f.type.value != "categorical" for f in factors])
    if numeric.all():
        return n_blocks
    codes = _numeric_codes(coded_matrix, factors)
    own = replicate_design(codes[2 * half :], own_copies)
    runs = np.vstack([replicate_design(codes[: 2 * half], n_replicates), own])
    return len(own) + 2 * foldover_center_pairs(runs, half, n_blocks, numeric, n_replicates)


def _assign_blocks(
    matrix: np.ndarray,
    factors: list[Factor],
    design_type: str,
    n_blocks: int,
    rng: np.random.Generator | None,
    half: int | None = None,
    n_replicates: int = 1,
) -> Blocking:
    """Block a design by its fold-over pairs, or by exchange when it has none.

    ``half`` is :func:`foldover_half` of the design, whose ``n_replicates`` copies come first in ``matrix``.
    """
    numeric = _numeric_codes(matrix, factors)
    if half:
        is_numeric = np.array([f.type.value != "categorical" for f in factors])
        return foldover_blocks(numeric, half, n_blocks, rng, is_numeric, n_replicates)
    blocking = exchange_blocks(numeric, n_blocks, rng if rng is not None else np.random.default_rng())
    _warn_if_blocks_drop_the_quadratic(design_type, blocking, numeric)
    return blocking


#: Design types built for the full quadratic model whose blocks are chosen by exchange after the design is built.
_QUADRATIC_BLOCKED_BY_EXCHANGE = frozenset({"box_behnken", "doehlert"})


def _warn_if_blocks_drop_the_quadratic(design_type: str, blocking: Blocking, runs: np.ndarray) -> None:
    """Warn when the blocks of a Box-Behnken or Doehlert design are chosen for a smaller model than the quadratic.

    The exchange chooses the blocks for the largest model they leave estimable (``blocking.model``). With too
    few runs for the quadratic model's terms and a mean for each block, that is the interactions model; without
    a center run, the quadratic model cannot be fitted even in one block.
    """
    if design_type not in _QUADRATIC_BLOCKED_BY_EXCHANGE or blocking.model == "quadratic":
        return
    n_runs, n_blocks = len(runs), len(np.unique(blocking.labels))
    quadratic = _model_columns(runs, "quadratic")
    terms, centers = quadratic.shape[1], int((runs == 0).all(axis=1).sum())
    short = terms + n_blocks - n_runs
    if not _estimable(quadratic, np.zeros(n_runs, dtype=int), 1):  # no center run: the blocks are not the cause
        why = (
            "cannot fit the quadratic model it is built for, even in one block: without a center run every run "
            "is as far from the center as the others, so the intercept and the squares cannot be told apart"
        )
        remedy = f"Add center runs (n_center_points={max(short, 1)})"
    elif short > 0:
        why = (
            f"cannot fit the quadratic model it is built for in {n_blocks} blocks: the model's {terms} terms "
            f"besides the intercept and a mean for each block need {terms + n_blocks} runs, and the design has {n_runs}"
        )
        remedy = f"Add center runs (n_center_points={centers + short}) or use fewer blocks"
    else:
        why = (
            f"cannot fit the quadratic model it is built for in {n_blocks} blocks: no split of its {n_runs} runs "
            "that the exchange tried keeps every term estimable"
        )
        remedy = "Use fewer blocks"
    warnings.warn(
        f"This {design_type!r} design {why}. The blocks were chosen for the {blocking.model!r} model instead, as the "
        f"design's metadata records, so not every term of the quadratic model can be estimated beside them. {remedy}.",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )


def _factorial_blocks(
    matrix: np.ndarray,
    factors: list[Factor],
    n_blocks: int,
    n_center_points: int,
    generators: list[str] | None,
    rng: np.random.Generator | None,
) -> Blocking | None:
    """Block a factorial of two-level factors (:func:`two_level_blocks`); None for one with a factor of more levels.

    The center runs are the last ``n_center_points`` rows. They are found by position: a categorical factor is
    at one of its levels there, not at 0, and a three-level factor is at 0 in ordinary runs too. With every
    factor categorical they are ordinary runs.
    """
    numeric = _numeric_codes(matrix, factors)
    centered = any(f.type.value != "categorical" for f in factors)
    centre = np.arange(len(matrix)) >= len(matrix) - (n_center_points if centered else 0)
    if generators is None and not np.isin(numeric[~centre], (-1.0, 1.0)).all():
        return None
    rng = rng if rng is not None else np.random.default_rng()
    return two_level_blocks(numeric, n_blocks, [f.name for f in factors], rng, centre, generators)


def _projection_after_blocking(metadata: dict[str, Any], runs: np.ndarray, labels: np.ndarray) -> None:
    """Count again the factors in which every choice fits the quadratic model, once each block has its own mean."""
    if "quadratic_projection" not in metadata:
        return
    before, after = metadata["quadratic_projection"], quadratic_projection(runs, labels)
    metadata["quadratic_projection"] = after
    if after < before:
        now = {
            0: "the square of some factor cannot be told apart from the blocks",
            1: "each factor alone fits its line and square",
        }.get(after, f"every choice of {after} factors fits the full quadratic model")
        warnings.warn(
            f"With a mean for each of its {len(np.unique(labels))} blocks, {now}, where in one block every choice of "
            f"{before} factors does. Fewer blocks, or the blocks of another random_state, may keep it; "
            "metadata['quadratic_projection'] gives the number.",
            category=UserWarning,
            stacklevel=user_stacklevel(),
        )


def _blocking_metadata(blocking: Blocking) -> dict[str, Any]:
    """Describe how the blocks were made, for ``metadata["blocking"]``."""
    info: dict[str, Any] = {
        "method": blocking.method,
        "generators": blocking.generators,
        "confounded_with": blocking.confounded_with,
        "model": blocking.model,
    }
    if blocking.aliases:
        info["aliases"] = blocking.aliases
    if blocking.partly_confounded_with:
        info["partly_confounded_with"] = blocking.partly_confounded_with
    if blocking.orthogonal is not None:
        info["orthogonal"] = blocking.orthogonal
    return info


def _run_order(
    n_runs: int, blocking: Blocking | None, rng: np.random.Generator | None, n_leading_fixed: int
) -> np.ndarray:
    """Return the run order: shuffled within each block, blocks in turn, with runs already made first and unmoved.

    Without ``rng`` the order is kept, for designs whose order is part of the solution
    (a split-plot design, say). In a blocked design the runs already made are the first block.
    """
    if blocking is not None:
        groups = [np.flatnonzero(blocking.labels == b) for b in np.unique(blocking.labels)]
        return np.concatenate(
            [g if rng is None or (n_leading_fixed and b == 0) else rng.permutation(g) for b, g in enumerate(groups)]
        )
    if rng is not None:
        return np.concatenate([np.arange(n_leading_fixed), n_leading_fixed + rng.permutation(n_runs - n_leading_fixed)])
    return np.arange(n_runs)


def _final_rows(flags: list | None, own: np.ndarray, n_replicates: int, n_runs: int) -> np.ndarray | None:
    """Carry a per-row flag of the dispatched design to the rows of the replicated design.

    The design is the replicated rows, then the design's own center runs, then the
    appended center runs (flagged ``False``), in the order :func:`build_design_result`
    stacks them.
    """
    if flags is None:
        return None
    flags_array = np.asarray(flags, dtype=bool)
    rows = np.concatenate([np.tile(flags_array[~own], n_replicates), flags_array[own]])
    return np.concatenate([rows, np.zeros(n_runs - len(rows), dtype=bool)])


def _design_frames(matrix: np.ndarray, factors: list[Factor], design_type: str, is_actual: bool) -> tuple[Expt, Expt]:
    """Return the coded and the actual design, each with a ``RunOrder`` column and a 1-based index.

    A design already in actual units (mixture proportions) is the same in both.
    """
    if is_actual:
        actual_columns = matrix_to_columns(matrix, factors, is_actual=True)
        title = f"{design_type} design (proportions)"
        frames = (columns_to_expt(actual_columns, title=title), columns_to_expt(actual_columns, title=title))
    else:
        coded_columns = matrix_to_columns(matrix, factors)
        frames = (
            columns_to_expt(coded_columns, title=f"{design_type} design (coded)"),
            columns_to_expt(coded_to_actual(coded_columns), title=f"{design_type} design (actual)"),
        )
    n_runs = matrix.shape[0]
    for frame in frames:
        frame.insert(0, "RunOrder", list(range(1, n_runs + 1)))
        frame.index = pd.RangeIndex(1, n_runs + 1)
    return frames


def _whole_plot_labels(whole_plot: list[int], n_replicates: int, perm: np.ndarray) -> np.ndarray:
    """Return each run's whole plot, numbered from 1 in run order.

    ``whole_plot`` numbers the whole plots of one replicate from 0. A replicate is run
    again from scratch, so its whole plots are new ones: replicate ``r`` continues the
    numbering where replicate ``r - 1`` stopped. The subplots of a split-split-plot design,
    and the rows and the columns of a strip-plot design, are numbered in the same way.
    """
    labels = np.asarray(whole_plot, dtype=int)
    n_plots = int(labels.max()) + 1
    return np.concatenate([labels + r * n_plots for r in range(n_replicates)])[perm] + 1


def _with_plot_columns(
    frames: tuple[pd.DataFrame, pd.DataFrame], metadata: dict | None, n_replicates: int, perm: np.ndarray
) -> dict | None:
    """Add each run's plots to the design's frames; return the metadata with them numbered as the frames have them."""
    for key, column in PLOT_COLUMNS.items():
        if metadata and key in metadata:
            plots = _whole_plot_labels(metadata[key], n_replicates, perm)
            for frame in frames:
                frame[column] = plots
            metadata = {**metadata, key: (plots - 1).tolist(), f"n_{key}s": int(plots.max())}
    return metadata


def build_design_result(  # noqa: PLR0913
    coded_matrix: np.ndarray,
    factors: list[Factor],
    design_type: str,
    n_center_points: int = 0,
    n_replicates: int = 1,
    n_blocks: int | None = None,
    random_state: int | np.random.Generator | None = 42,
    generators: list[str] | None = None,
    defining_relation: list[str] | None = None,
    resolution: int | None = None,
    alpha: float | None = None,
    metadata: dict | None = None,
    is_actual: bool = False,
    n_leading_fixed: int = 0,
    randomize: bool = True,
    center_rows: np.ndarray | None = None,
    block_generators: list[str] | None = None,
) -> DesignResult:
    """Post-process a raw design matrix into a complete DesignResult.

    This is the common pipeline shared by all dispatch handlers:
    1. Add center points
    2. Replicate
    3. Randomize run order
    4. Convert to Column/Expt (coded + actual)
    5. Assign blocks if requested
    6. Label the whole plots of a split-plot design
    7. Build DesignResult

    Parameters
    ----------
    coded_matrix : np.ndarray
        Raw design matrix from a dispatch handler.  In coded -1/+1 units
        unless *is_actual* is ``True``.
    factors : list[Factor]
        Factor specifications.
    design_type : str
        Name of the design type.
    n_center_points : int
        Number of center runs to append, once: they are not replicated.
    n_replicates : int
        Number of replicates of the design's runs, center runs excepted, so a
        replicated design has the center runs asked for, not that many per replicate.
    n_blocks : int or None
        Number of blocks (None = no blocking).
    random_state : int, numpy.random.Generator or None
        Seed for the run-order randomization; ``None`` draws a fresh, unseeded
        random order (see :func:`process_improve._random.check_random_state`).
    generators : list[str] or None
        Generator strings (fractional factorials).
    defining_relation : list[str] or None
        Defining relation words.
    resolution : int or None
        Design resolution.
    alpha : float or None
        Axial distance (CCD).
    metadata : dict or None
        Extra design-specific metadata.
    is_actual : bool
        If ``True``, *coded_matrix* contains actual-unit values (e.g.
        mixture proportions).  Both the coded and actual ``Expt`` will
        contain these values directly.
    n_leading_fixed : int
        Number of leading rows that are runs already performed (the fixed runs
        of an augmentation). They keep their place at the top of the run sheet;
        only the remaining rows are randomized. Cannot be combined with
        ``n_replicates > 1`` or with blocks.
    randomize : bool
        When ``False`` the run order of *coded_matrix* is kept (for designs whose
        run order is part of the solution, e.g. split-plot optimal designs).
    center_rows : np.ndarray or None
        Boolean mask of the rows of *coded_matrix* that are center runs the design
        built in (a CCD's, a DSD's). Like the appended ones, they are not replicated.
    block_generators : list[str] or None
        The interaction words that define the blocks of a regular two-level
        factorial, in place of the words the library would choose.

    Returns
    -------
    DesignResult

    Raises
    ------
    ValueError
        If a factor uses a reserved column name, or *n_leading_fixed* is combined
        with replicates or blocks.
    """
    from process_improve.experiments.factor import DesignResult  # noqa: PLC0415

    refuse_reserved_names(factors)
    if n_leading_fixed and n_replicates > 1:
        raise ValueError(
            "n_replicates cannot be combined with fixed_runs: replicating the design would repeat runs "
            "that were already made. Replicate the new runs by raising the budget instead."
        )

    # 1. Replicate the runs, then add the center runs once: n_center_points counts the
    #    center runs of the whole design, and a design's own center runs are not
    #    replicated either, but for those that balance the design (own_center_copies).
    own = np.zeros(len(coded_matrix), dtype=bool) if center_rows is None else np.asarray(center_rows, dtype=bool)
    own_runs = replicate_design(coded_matrix[own], own_center_copies(metadata, n_replicates))
    matrix = np.vstack([replicate_design(coded_matrix[~own], n_replicates), own_runs])
    if not is_actual:
        matrix = add_center_points(matrix, n_center_points, factors)

    n_runs = matrix.shape[0]

    # 3. Blocks, then randomize: the run order is shuffled within each block, blocks in turn.
    #    Without randomization the original order is preserved (used for optimal designs
    #    whose run order is part of the solution, e.g. split-plot).
    #    An optimal design whose exchange built the blocks in brings its own labels, and
    #    there the fixed runs, already made, are the first block and keep their order.
    rng = check_random_state(random_state) if randomize else None
    metadata = dict(metadata or {})
    exchange_labels = metadata.pop("block_labels", None)
    axial = _final_rows(metadata.pop("axial_portion", None), own, n_replicates, len(matrix))
    blocking = None
    if n_blocks is not None and n_blocks > 1:
        if axial is not None:
            blocking = ccd_blocks(_numeric_codes(matrix, factors), axial, n_blocks, [f.name for f in factors])
        elif exchange_labels is not None:
            blocking = Blocking(np.asarray(exchange_labels), "optimal_exchange", model=metadata.get("model_type"))
        elif n_leading_fixed:
            raise ValueError(
                "n_blocks cannot be combined with fixed_runs here: the fixed runs were already made. A D-, A- or "
                "I-optimal design from the built-in exchange puts them in a block of their own."
            )
        else:
            if design_type in ("full_factorial", "fractional_factorial"):
                blocking = _factorial_blocks(matrix, factors, n_blocks, n_center_points, block_generators, rng)
            if blocking is None:
                half = foldover_half(design_type, metadata, factors)
                blocking = _assign_blocks(matrix, factors, design_type, n_blocks, rng, half, n_replicates)
    perm = _run_order(n_runs, blocking, rng, n_leading_fixed)
    matrix_randomized = matrix[perm]
    run_order = (perm + 1).tolist()

    # 4. Convert to Columns and Expt, with a run-order column and a 1-based index
    design_coded, design_actual = _design_frames(matrix_randomized, factors, design_type, is_actual)
    factor_names = [f.name for f in factors]

    # 5. Blocks
    block_assignments = None
    if blocking is not None:
        block_assignments = blocking.labels[perm].tolist()
        design_coded["Block"] = block_assignments
        design_actual["Block"] = block_assignments
        metadata["blocking"] = _blocking_metadata(blocking)
        _projection_after_blocking(metadata, _numeric_codes(matrix, factors), blocking.labels)

    # 6. Plots: the runs of a design with plots carry their whole plot (and subplot), or row and column, as Block does.
    metadata = _with_plot_columns((design_coded, design_actual), metadata, n_replicates, perm)
    # The region goes with the runs, into an analysis of them.
    design_coded.pi_region = design_actual.pi_region = (metadata or {}).get("region")

    return DesignResult(
        design=design_coded,
        design_actual=design_actual,
        run_order=run_order,
        design_type=design_type,
        n_runs=n_runs,
        n_factors=len(factors),
        factor_names=factor_names,
        generators=generators,
        defining_relation=defining_relation,
        resolution=resolution,
        alpha=alpha,
        blocks=block_assignments,
        metadata=metadata or {},
    )
