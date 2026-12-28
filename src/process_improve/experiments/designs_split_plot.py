# (c) Kevin Dunn, 2010-2026. MIT License.
r"""Split-plot optimal designs, found by coordinate exchange on the GLS information matrix.

In a split-plot design the hard-to-change factors are set once for each *whole plot*, a group of
consecutive runs, and the easy-to-change factors are reset for every run. The runs of a whole plot
share its random effect, so their responses are correlated: :math:`V = I + \eta Z Z^T` in units of
the run-to-run variance, with :math:`\eta` the ratio of the whole-plot variance to it and :math:`Z`
the runs' whole-plot indicators. A design is judged on :math:`M = X^T V^{-1} X`, the information of
the generalized least squares estimates (Goos and Jones, *Optimal Design of Experiments: A Case
Study Approach*, chapter 10):

- D-optimal: the largest :math:`|M|`;
- A-optimal: the smallest :math:`\operatorname{tr}(M^{-1})`;
- I-optimal: the smallest :math:`\operatorname{tr}(M^{-1} W)`, the variance of a prediction averaged
  over the factor box, :math:`W` holding the averages of the products of the model terms there.

The search is a coordinate exchange. From a random start, each whole plot's setting of each
hard-to-change factor, then each run's setting of each easy-to-change factor, is replaced by the
level that improves the criterion most, until a pass changes nothing; the best of several starts
is kept. :math:`V^{-1}` is block diagonal, so :math:`M` is a sum over the whole plots,

.. math::

    M = \sum_w X_w^T X_w - c_w (X_w^T \mathbf{1})(\mathbf{1}^T X_w), \qquad
    c_w = \frac{\eta}{1 + m_w \eta},

for a whole plot of :math:`m_w` runs, and a change replaces one whole plot's term.

A two-way split-plot (strip-plot) design has two such groupings, crossed: rows, whose factors are
set once for the runs of a row, and columns, whose factors are set once for the runs of a column
(:func:`strip_plot_design`). Then :math:`V = I + \eta_r Z_r Z_r^T + \eta_c Z_c Z_c^T`, and the
search updates :math:`M` by the runs a change touches.

A split-split-plot design has two groupings, nested: whole plots, whose factors are the hardest to
change, and subplots inside them, whose factors are set once for the runs of a subplot
(:func:`split_split_plot_design`). Then :math:`V = I + \eta_w Z_w Z_w^T + \eta_s Z_s Z_s^T`, and the
search is that of the strip-plot design on these groups.
"""

from __future__ import annotations

import bisect
import itertools
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from process_improve._random import check_random_state
from process_improve.experiments.designs_constrained import _improves
from process_improve.experiments.designs_utils import categorical_design_columns, sorted_level_ranks
from process_improve.experiments.factor import FactorType

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import pandas as pd

    from process_improve.experiments.factor import Factor
    from process_improve.experiments.region import DesignRegion

logger = logging.getLogger(__name__)

#: The criteria the search optimizes.
CRITERIA = ("d_optimal", "a_optimal", "i_optimal")

#: Levels a continuous factor may take: three for a model without squares, five with them, since
#: A- and I-optimal designs for a quadratic model use interior levels (as the pyoptex backend does).
_LINEAR_LEVELS = np.array([-1.0, 0.0, 1.0])
_QUADRATIC_LEVELS = np.linspace(-1.0, 1.0, 5)

#: Averages over [-1, 1] of x**0 to x**4, the products of a continuous factor's terms 1, x and x**2.
_UNIFORM_MOMENTS = np.array([1.0, 0.0, 1.0 / 3.0, 0.0, 1.0 / 5.0])

#: Most passes over the coordinates in one start.
_MAX_PASSES = 100

#: A change is kept when it lowers the criterion by more than this fraction of its size.
_IMPROVEMENT = 1e-10

#: Ridge, per run, added to M while searching, so a singular start has a finite criterion.
_RIDGE = 1e-9

#: Random starts drawn, at most, for one that estimates the model.
_START_DRAWS = 50


@dataclass(frozen=True)
class SplitPlotOptions:
    r"""How a split-plot design is searched for.

    The defaults are an interactions model and a variance ratio of 0.5, as ``generate_design`` uses;
    :class:`StripPlotOptions` and :class:`SplitSplitPlotOptions` default to main effects and ratios of 1.0, and
    the cost-aware functions to a quadratic model and 1.0.

    Attributes
    ----------
    criterion : str
        One of :data:`CRITERIA`.
    model_type : str
        ``"main_effects"``, ``"interactions"`` or ``"quadratic"``. A categorical factor has no
        square, so ``"quadratic"`` squares the continuous factors only.
    n_whole_plots : int
        The number of whole plots. The runs are shared out in order, the last whole plot
        taking any that are left over, as the pyoptex backend does.
    variance_ratio : float
        :math:`\eta`, the whole-plot variance over the run-to-run variance.
    n_starts : int
        Random starts; the best design of them is kept.
    region : DesignRegion or None
        The limits on the settings every run keeps to, a limit on some levels of a categorical
        factor among them; None for the whole box. The search starts from runs inside them and
        takes no exchange that leaves them, so a design's runs lie on the grid of levels inside the
        limits, not on the limits' own corners.
    fixed_runs : pandas.DataFrame or None
        Runs kept as given, one column per factor (continuous factors coded, categorical factors
        as their labels), validated as ``generate_design`` validates them. They are the design's
        first runs, so they fill its first whole plots in order. A whole plot that holds one keeps
        its hard-to-change settings for all its runs, as the pyoptex backend does, and the search
        chooses the rest. Fixed runs that share a whole plot must share its hard-to-change
        settings. A fixed run may lie off the grid of levels, or outside the limits (with a
        warning).
    """

    criterion: str = "d_optimal"
    model_type: str = "interactions"
    n_whole_plots: int = 4
    variance_ratio: float = 0.5
    n_starts: int = 10
    region: DesignRegion | None = None
    fixed_runs: pd.DataFrame | None = None


@dataclass(frozen=True)
class _Model:
    """The model's columns as products of one part of each factor, with what the search needs."""

    tables: tuple[np.ndarray, ...]  # per factor: (n_levels, n_parts) the value of each part at each level
    parts: np.ndarray  # (p, k) which part of each factor a model column takes
    moments: np.ndarray  # (p, p) averages of the products of the columns over the factor box
    settings: tuple[list, ...]  # per factor: the coded value or the label of each level
    choices: tuple[int, ...]  # per factor: the levels the search may give a run, the first of its levels

    def rows(self, levels: np.ndarray) -> np.ndarray:
        """Return the model columns of runs given as level indices, one run per row (any leading shape)."""
        x = np.ones((*levels.shape[:-1], len(self.parts)))
        for j, table in enumerate(self.tables):
            x *= table[levels[..., j]][..., self.parts[:, j]]
        return x


@dataclass(frozen=True)
class _Layout:
    """Each run's whole plot (from 0), the hard-to-change factors' columns, and the fixed runs' levels."""

    whole_plot: np.ndarray
    hard: tuple[int, ...]
    fixed: np.ndarray  # (n_fixed, k) the levels of the runs kept as given, which are the design's first

    @property
    def pinned(self) -> np.ndarray:
        """Return the whole plots that hold a fixed run, whose hard-to-change settings are therefore fixed too."""
        return np.unique(self.whole_plot[: len(self.fixed)])

    def pin(self, levels: np.ndarray) -> np.ndarray:
        """Set the fixed runs, and the hard-to-change levels of their whole plots' other runs to theirs."""
        levels[: len(self.fixed)] = self.fixed
        for w in self.pinned:
            runs = self.whole_plot == w
            levels[np.ix_(runs, self.hard)] = levels[np.argmax(runs), list(self.hard)]  # its first run is fixed
        return levels


def split_plot_design(
    factors: list[Factor],
    hard_to_change: list[str],
    n_runs: int,
    options: SplitPlotOptions,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    r"""Search for a split-plot design that is optimal on the GLS information :math:`X^T V^{-1} X`.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors (coded from -1 to +1) and categorical factors.
    hard_to_change : list[str]
        The factors set once for each whole plot.
    n_runs : int
        The number of runs.
    options : SplitPlotOptions
        The criterion, the model, the whole plots, the variance ratio and the number of starts.
    random_state : int, numpy.random.Generator or None
        Seeds the random starts.

    Returns
    -------
    tuple[numpy.ndarray, dict]
        The design, one run per row in whole-plot order (continuous factors coded, categorical
        factors as their labels). The order is the search's and is not randomized: before running, put
        the whole plots in random order, and the runs in random order within each whole plot. Then
        metadata: ``optimality_criterion``, ``model_type``,
        ``backend`` (``"split_plot_exchange"``), ``hard_to_change``, ``whole_plot`` (each run's
        whole plot, from 0), ``n_whole_plots``, ``whole_plot_variance_ratio``, ``n_starts``, and
        the criterion of the design on :math:`M = X^T V^{-1} X`: ``log_det_information`` for D,
        ``trace_criterion`` (:math:`\operatorname{tr}(M^{-1})` or :math:`\operatorname{tr}(M^{-1} W)`)
        for A and I.

    Raises
    ------
    ValueError
        If the criterion is not one of :data:`CRITERIA`, the variance ratio is not a finite number
        of at least 0, there are fewer runs than whole plots or than model terms, or no design of
        this structure can estimate the model.
    """
    _check(factors, n_runs, options)
    model = _build_model(factors, options.model_type)
    if n_runs < len(model.parts):
        msg = f"{n_runs} runs cannot estimate the {len(model.parts)} terms of the {options.model_type} model."
        raise ValueError(msg)
    model, fixed = _with_fixed_runs(model, factors, options.fixed_runs, n_runs)
    hard_names = set(hard_to_change)
    hard = tuple(j for j, f in enumerate(factors) if f.name in hard_names)
    layout = _layout(_whole_plots(n_runs, options.n_whole_plots), hard, fixed, factors)
    rng = check_random_state(random_state)
    feasible = _feasibility(model, factors, options.region)
    best_levels, best_score = None, np.inf
    for _ in range(options.n_starts):
        start = _estimable_start(model, lambda: _feasible_start(model, layout, rng, feasible))
        levels, score = _climb(model, start, layout, options, rng, feasible)
        if _improves(-score, -best_score):  # of starts that tie to within rounding, the first (#1169)
            best_levels, best_score = levels, score
    assert best_levels is not None  # n_starts >= 1, checked above
    information = _information(model.rows(best_levels), layout.whole_plot, options.variance_ratio)
    if np.linalg.matrix_rank(information) < len(model.parts):
        msg = (
            f"No split-plot design of {n_runs} runs in {options.n_whole_plots} whole plots estimates the "
            f"{options.model_type} model; give more runs or more whole plots."
        )
        raise ValueError(msg)
    meta = {
        "optimality_criterion": options.criterion,
        "model_type": options.model_type,
        "backend": "split_plot_exchange",
        "hard_to_change": list(hard_to_change),
        "whole_plot": layout.whole_plot.tolist(),
        "n_whole_plots": options.n_whole_plots,
        "whole_plot_variance_ratio": options.variance_ratio,
        "n_starts": options.n_starts,
        **({"constraints_enforced": True} if feasible is not None else {}),
        **_fixed_run_metadata(layout.fixed, feasible),
        **_criterion_value(information, model.moments, options.criterion),
    }
    return _settings(model, best_levels, factors), meta


def _check(factors: list[Factor], n_runs: int, options: SplitPlotOptions) -> None:
    """Refuse a criterion, a variance ratio or a run count the search cannot work with."""
    if options.criterion not in CRITERIA:
        msg = f"A split-plot design is searched for on {list(CRITERIA)}; got criterion={options.criterion!r}."
        raise ValueError(msg)
    ratio = options.variance_ratio
    if not isinstance(ratio, (int, float)) or not np.isfinite(ratio) or ratio < 0:
        msg = f"The whole-plot variance ratio must be a finite number of at least 0; got {ratio!r}."
        raise ValueError(msg)
    if not 1 <= options.n_whole_plots <= n_runs or options.n_starts < 1 or not factors:
        msg = (
            f"A split-plot design needs factors, at least one start, and from 1 to {n_runs} whole plots for "
            f"{n_runs} runs; got {options.n_whole_plots} whole plots and {options.n_starts} starts."
        )
        raise ValueError(msg)


def _build_model(factors: list[Factor], model_type: str) -> _Model:
    """Write the model's columns as products of one part of each factor: 1, x or x**2, or a level contrast.

    A continuous factor's parts are 1, x and x**2; a categorical factor's are 1 and its
    sum-to-zero contrasts (orthogonal ones for three or more levels), the levels in sorted
    order, as the candidate exchange and ``evaluate_design`` code it.
    """
    tables, moments, settings, mains = [], [], [], []
    for f in factors:
        if f.type == FactorType.categorical:
            labels = list(f.levels or [])
            contrasts = categorical_design_columns(sorted_level_ranks(labels), len(labels))
            table = np.column_stack([np.ones(len(labels)), contrasts])
            tables.append(table)
            moments.append(table.T @ table / len(labels))  # the levels equally often
            settings.append(labels)
            mains.append(list(range(1, len(labels))))
        else:
            values = _QUADRATIC_LEVELS if model_type == "quadratic" else _LINEAR_LEVELS
            tables.append(np.column_stack([np.ones_like(values), values, values**2]))
            moments.append(_UNIFORM_MOMENTS[np.add.outer(np.arange(3), np.arange(3))])
            settings.append(values.tolist())
            mains.append([1])
    k = len(factors)
    columns = [np.zeros(k, dtype=int)]
    for j, own in enumerate(mains):
        columns.extend(_one_part(k, {j: part}) for part in own)
    if model_type in ("interactions", "quadratic"):
        for i, j in itertools.combinations(range(k), 2):
            columns.extend(_one_part(k, {i: a, j: b}) for a in mains[i] for b in mains[j])
    if model_type == "quadratic":
        columns.extend(_one_part(k, {j: 2}) for j, f in enumerate(factors) if f.type != FactorType.categorical)
    parts = np.array(columns)
    joint = np.ones((len(parts), len(parts)))
    for j, moment in enumerate(moments):
        joint *= moment[np.ix_(parts[:, j], parts[:, j])]  # the factors vary independently over the box
    return _Model(tuple(tables), parts, joint, tuple(settings), tuple(len(table) for table in tables))


def _with_fixed_runs(
    model: _Model, factors: list[Factor], fixed_runs: pd.DataFrame | None, n_runs: int
) -> tuple[_Model, np.ndarray]:
    """Return the model with a level for each fixed setting off the grid, and the fixed runs as levels.

    A fixed run is kept as given, so a continuous setting between the grid's levels becomes a level of
    its own, after the grid's: ``model.choices`` keeps the search to the grid for every other run.

    Raises
    ------
    ValueError
        If the fixed runs are not as ``generate_design`` takes them, or span less of the model than the
        other runs can make up.
    """
    if fixed_runs is None:
        return model, np.zeros((0, len(factors)), dtype=int)
    from process_improve.experiments.designs_constrained import refuse_budget_short_of_fixed_runs  # noqa: PLC0415
    from process_improve.experiments.designs_optimal import _prepare_prior_runs  # noqa: PLC0415

    prior = _prepare_prior_runs(fixed_runs, factors, n_runs)
    tables, settings = list(model.tables), list(model.settings)
    levels = np.zeros((len(prior), len(factors)), dtype=int)
    for j, f in enumerate(factors):
        for r, value in enumerate(prior[f.name]):
            if f.type == FactorType.categorical:
                levels[r, j] = [str(label) for label in settings[j]].index(str(value))
                continue
            known = np.flatnonzero(np.isclose(settings[j], value))
            if len(known):
                levels[r, j] = known[0]
                continue
            settings[j] = [*settings[j], float(value)]  # off the grid: a level of its own
            tables[j] = np.vstack([tables[j], [1.0, value, value**2]])
            levels[r, j] = len(settings[j]) - 1
    model = replace(model, tables=tuple(tables), settings=tuple(settings))
    refuse_budget_short_of_fixed_runs(model.rows(levels), len(model.parts), n_runs)
    return model, levels


def _layout(whole_plot: np.ndarray, hard: tuple[int, ...], fixed: np.ndarray, factors: list[Factor]) -> _Layout:
    """Return the layout, the fixed runs first; refuse fixed runs that share a whole plot but not its settings."""
    for w in np.unique(whole_plot[: len(fixed)]):
        sharing = fixed[whole_plot[: len(fixed)] == w]
        for j in hard:
            if len(set(sharing[:, j])) > 1:
                msg = (
                    f"The fixed runs that fall in whole plot {w + 1} set the hard-to-change factor "
                    f"{factors[j].name!r} to different levels. The fixed runs are the design's first runs, "
                    f"{np.sum(whole_plot == 0)} to a whole plot, and the runs of a whole plot share its "
                    "hard-to-change settings: order the fixed runs so that those sharing a whole plot share them."
                )
                raise ValueError(msg)
    return _Layout(whole_plot, hard, fixed)


def _fixed_run_metadata(fixed: np.ndarray, feasible: Callable[[np.ndarray], np.ndarray] | None) -> dict:
    """Return how many runs were kept as given and, with limits, how many of them lie outside, as a warning says."""
    if not len(fixed):
        return {}
    meta = {"n_fixed_runs": len(fixed)}
    if feasible is not None and (n_outside := int((~feasible(fixed)).sum())):
        logger.warning("%d fixed run(s) lie outside the constrained region; they are kept as given.", n_outside)
        meta["n_fixed_runs_outside_region"] = n_outside
    return meta


def _one_part(k: int, chosen: dict[int, int]) -> np.ndarray:
    """Return a model column's parts: the chosen part of the factors named, the constant 1 of the rest."""
    parts = np.zeros(k, dtype=int)
    for j, part in chosen.items():
        parts[j] = part
    return parts


def _whole_plots(n_runs: int, n_whole_plots: int) -> np.ndarray:
    """Share the runs out among the whole plots in order, the last whole plot taking any left over."""
    per_plot = n_runs // n_whole_plots
    return np.minimum(np.arange(n_runs) // per_plot, n_whole_plots - 1)


def _random_start(model: _Model, layout: _Layout, rng: np.random.Generator) -> np.ndarray:
    """Return random levels: one for each whole plot of a hard-to-change factor, one for each run of the rest.

    The fixed runs, and the hard-to-change levels of their whole plots, are then set to theirs.
    """
    levels = np.column_stack([rng.integers(n, size=len(layout.whole_plot)) for n in model.choices])
    for j in layout.hard:
        levels[:, j] = rng.integers(model.choices[j], size=layout.whole_plot.max() + 1)[layout.whole_plot]
    return layout.pin(levels)


def _feasibility(
    model: _Model, factors: list[Factor], region: DesignRegion | None
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Return the test of runs given as level indices (any leading shape) against the limits; None without any."""
    if region is None or not region.constraints:
        return None
    numeric = [j for j, f in enumerate(factors) if f.type != FactorType.categorical]
    labelled = [j for j, f in enumerate(factors) if f.type == FactorType.categorical]
    values = [np.asarray(column, dtype=object if j in labelled else float) for j, column in enumerate(model.settings)]

    def feasible(levels: np.ndarray) -> np.ndarray:
        flat = levels.reshape(-1, levels.shape[-1])
        coded = np.column_stack([values[j][flat[:, j]] for j in numeric]) if numeric else np.zeros((len(flat), 0))
        labels = {factors[j].name: values[j][flat[:, j]] for j in labelled} or None
        return region.feasible(coded, labels=labels).reshape(levels.shape[:-1])

    return feasible


def _feasible_start(
    model: _Model, layout: _Layout, rng: np.random.Generator, feasible: Callable[[np.ndarray], np.ndarray] | None
) -> np.ndarray:
    """Return random levels, as :func:`_random_start` draws them, with every run inside the limits.

    Each whole plot's hard-to-change levels are drawn, then each of its runs' other levels until the run is
    inside; a whole plot whose runs cannot all be is drawn again. A fixed run is kept as given, inside or
    not, and so are the hard-to-change levels of its whole plot.
    """
    levels = _random_start(model, layout, rng)
    if feasible is None:
        return levels
    easy = [j for j in range(len(model.choices)) if j not in layout.hard]
    for w in range(layout.whole_plot.max() + 1):
        rows = np.flatnonzero(layout.whole_plot == w)
        free = rows[rows >= len(layout.fixed)]
        drawn = [] if len(free) < len(rows) else layout.hard  # a fixed run's whole plot keeps its settings
        for _ in range(_START_DRAWS):
            for j in drawn:
                levels[rows, j] = rng.integers(model.choices[j])
            for r in free:
                for _ in range(_START_DRAWS):
                    if feasible(levels[r])[()]:
                        break
                    levels[r, easy] = [rng.integers(model.choices[j]) for j in easy]
            if feasible(levels[free]).all():
                break
        else:
            msg = "No whole plot of runs inside the limits on the settings was found; check that the limits leave room."
            raise ValueError(msg)
    return levels


def _estimable_start(model: _Model, draw: Callable[[], np.ndarray]) -> np.ndarray:
    """Return a start from ``draw``, drawn again up to ``_START_DRAWS`` times until it estimates the model.

    From a singular start the search works on M plus the small ridge, whose condition number is
    about 1e9, so the criteria of its first exchanges differ in the eighth digit from one BLAS
    kernel to another. The search then follows a different path, and ends at a different design,
    on a different processor. From a start that estimates the model the criteria agree far closer
    than the improvement a change must make.
    """
    levels = draw()
    for _ in range(_START_DRAWS - 1):
        if np.linalg.matrix_rank(model.rows(levels)) == len(model.parts):
            break
        levels = draw()
    return levels


def _plot_terms(rows: np.ndarray, shrink: float) -> np.ndarray:
    """Return a whole plot's fraction of M: X'X less ``shrink`` times the outer product of its column sums."""
    totals = rows.sum(axis=-2)
    return np.einsum("...ri,...rj->...ij", rows, rows) - shrink * totals[..., :, None] * totals[..., None, :]


def _information(rows: np.ndarray, whole_plot: np.ndarray, ratio: float) -> np.ndarray:
    """Return :math:`M = X^T V^{-1} X` of runs whose model rows are given, summed over the whole plots."""
    information = np.zeros((rows.shape[1], rows.shape[1]))
    for w in range(whole_plot.max() + 1):
        mine = rows[whole_plot == w]
        information += _plot_terms(mine, ratio / (1.0 + len(mine) * ratio))
    return information


def _scores(information: np.ndarray, criterion: str, moments: np.ndarray, ridge: float) -> np.ndarray:
    """Return each information matrix's criterion, lower being better: -log|M|, tr(M^-1) or tr(M^-1 W)."""
    regular = information + ridge * np.eye(information.shape[-1])
    if criterion == "d_optimal":
        sign, log_det = np.linalg.slogdet(regular)
        return np.where(sign > 0, -log_det, np.inf)
    inverse = np.linalg.inv(regular)
    if criterion == "a_optimal":
        return np.trace(inverse, axis1=-2, axis2=-1)
    return np.einsum("...ij,ji->...", inverse, moments)


def _climb(
    model: _Model,
    levels: np.ndarray,
    layout: _Layout,
    options: SplitPlotOptions,
    rng: np.random.Generator,
    feasible: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Exchange coordinates from a start until a pass improves nothing; return the levels and their criterion.

    With limits (``feasible``), an exchange that puts a run of the whole plot outside them is not taken. A
    fixed run is never changed, nor are the hard-to-change levels of a whole plot that holds one.
    """
    plots = [np.flatnonzero(layout.whole_plot == w) for w in range(layout.whole_plot.max() + 1)]
    free = [np.flatnonzero(rows >= len(layout.fixed)) for rows in plots]  # each whole plot's runs to search
    pinned = set(layout.pinned.tolist())
    shrinks = [options.variance_ratio / (1.0 + len(rows) * options.variance_ratio) for rows in plots]
    terms = [_plot_terms(model.rows(levels[rows]), s) for rows, s in zip(plots, shrinks, strict=True)]
    information = np.sum(terms, axis=0)
    ridge = _RIDGE * len(layout.whole_plot)
    score = float(_scores(information, options.criterion, model.moments, ridge))
    easy = [j for j in range(levels.shape[1]) if j not in layout.hard]
    # Each coordinate is (whole plot, factor, the positions in the whole plot of the runs it sets).
    for _ in range(_MAX_PASSES):
        moves = [
            (w, j, np.arange(len(plots[w])))
            for w in rng.permutation(len(plots))
            if w not in pinned
            for j in layout.hard
        ]
        moves += [(w, j, np.array([r])) for w in rng.permutation(len(plots)) for r in free[w] for j in easy]
        improved = False
        for w, j, runs in moves:
            options_here = np.repeat(levels[plots[w]][None], model.choices[j], axis=0)
            options_here[:, runs, j] = np.arange(model.choices[j])[:, None]
            candidates = _plot_terms(model.rows(options_here), shrinks[w])
            scores = _scores(information - terms[w] + candidates, options.criterion, model.moments, ridge)
            if feasible is not None:
                scores = np.where(feasible(options_here[:, free[w]]).all(axis=1), scores, np.inf)
            best = int(np.argmin(scores))
            if scores[best] < score - _IMPROVEMENT * max(1.0, abs(score)):
                levels[plots[w]] = options_here[best]
                information += candidates[best] - terms[w]
                terms[w], score, improved = candidates[best], float(scores[best]), True
        if not improved:
            break
    return levels, score


def _criterion_value(information: np.ndarray, moments: np.ndarray, criterion: str) -> dict[str, float]:
    """Return the design's criterion on M under the candidate exchange's key."""
    if criterion == "d_optimal":
        return {"log_det_information": float(np.linalg.slogdet(information)[1])}
    return {"trace_criterion": float(_scores(information, criterion, moments, 0.0))}


def _settings(model: _Model, levels: np.ndarray, factors: list[Factor]) -> np.ndarray:
    """Return the runs as settings: coded values of the continuous factors, labels of the categorical ones."""
    columns = [np.asarray(model.settings[j], dtype=object)[levels[:, j]] for j in range(len(factors))]
    design = np.column_stack(columns)
    if all(f.type != FactorType.categorical for f in factors):
        return design.astype(float)
    return design


# --------------------------------------------------------------------------- two-way split-plot designs
@dataclass(frozen=True)
class StripPlotLayout:
    """The structure of a two-way split-plot (strip-plot) design.

    Attributes
    ----------
    row_factors, column_factors : tuple of str
        The factors set once for each row and once for each column of the grid, as the two
        stages of a process set them (lots, then curing cycles, say). Any other factor is set
        for each run.
    cells : tuple of (int, int)
        Each run's row and column, from 0.
    """

    row_factors: tuple[str, ...]
    column_factors: tuple[str, ...]
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class StripPlotOptions:
    r"""How a two-way split-plot design is searched for.

    The defaults are a main-effects model and variance ratios of 1.0; ``generate_design(crossed=True)`` gives this
    search an interactions model and ratios of 0.5, which are also the defaults of :class:`SplitPlotOptions`.

    Attributes
    ----------
    criterion : str
        One of :data:`CRITERIA`.
    model_type : str
        ``"main_effects"``, ``"interactions"`` or ``"quadratic"``.
    row_variance_ratio, column_variance_ratio : float
        :math:`\eta_r` and :math:`\eta_c`: the row and the column variance over the run-to-run
        variance.
    n_starts : int
        Random starts; the best design of them is kept.
    region : DesignRegion or None
        The limits on the settings every run keeps to; None for the whole box. As in
        :class:`SplitPlotOptions`, the search starts from runs inside them and takes no exchange
        that leaves them.
    fixed_runs : pandas.DataFrame or None
        Runs kept as given, one column per factor (continuous factors coded, categorical factors
        as their labels), validated as ``generate_design`` validates them. They are the design's
        first runs, in the order of the layout. A group of runs that holds one keeps its settings
        for all its runs, and fixed runs that share a group must share its settings. A fixed run
        may lie off the grid of levels, or outside the limits (with a warning) where the other
        runs of its groups can still keep to them.
    """

    criterion: str = "d_optimal"
    model_type: str = "main_effects"
    row_variance_ratio: float = 1.0
    column_variance_ratio: float = 1.0
    n_starts: int = 10
    region: DesignRegion | None = None
    fixed_runs: pd.DataFrame | None = None


@dataclass(frozen=True)
class _Grid:
    """For each factor, the groups of runs that share its setting; the inverse of the runs' covariance; the fixed
    runs' levels, which are the design's first runs; and the test of runs against the limits, None without any.
    """

    groups: tuple[tuple[np.ndarray, ...], ...]
    weight: np.ndarray
    fixed: np.ndarray
    feasible: Callable[[np.ndarray], np.ndarray] | None

    @property
    def free(self) -> list[tuple[int, np.ndarray]]:
        """Return the settings the search may change: each factor's groups that hold no fixed run."""
        return [(j, runs) for j, groups in enumerate(self.groups) for runs in groups if runs[0] >= len(self.fixed)]


def strip_plot_design(
    factors: list[Factor],
    layout: StripPlotLayout,
    options: StripPlotOptions,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    r"""Search for a two-way split-plot (strip-plot) design that is optimal on :math:`X^T V^{-1} X`.

    The runs sit in the cells of a grid. A row's factors are set once for all its runs and a
    column's once for all of its runs; any other factor is set for each run. The rows and the
    columns are crossed random effects, :math:`V = I + \eta_r Z_r Z_r^T + \eta_c Z_c Z_c^T` in
    units of the run-to-run variance (Goos and Jones, chapter 11). The search is the coordinate
    exchange of :func:`split_plot_design`: each row's setting of each row factor, each column's
    setting of each column factor and each run's setting of the other factors is replaced by the
    level that improves the criterion most, until a pass changes nothing.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors (coded from -1 to +1) and categorical factors.
    layout : StripPlotLayout
        The row factors, the column factors and the cell of each run.
    options : StripPlotOptions
        The criterion, the model, the two variance ratios, the number of starts, the limits and
        the fixed runs. A fixed run sets its row's settings for the whole row, and its column's
        for the whole column.
    random_state : int, numpy.random.Generator or None
        Seeds the random starts.

    Returns
    -------
    tuple[numpy.ndarray, dict]
        The design, one run per row in the order of ``layout.cells`` (continuous factors coded,
        categorical factors as their labels). The order is not randomized: before running, put
        the rows and the columns in random order. Then metadata: ``optimality_criterion``,
        ``model_type``, ``backend`` (``"strip_plot_exchange"``), ``row_factors``,
        ``column_factors``, ``row`` and ``column`` (each run's), ``row_variance_ratio``,
        ``column_variance_ratio``, ``n_starts``, ``constraints_enforced`` with limits,
        ``n_fixed_runs`` and ``n_fixed_runs_outside_region`` with fixed runs, and
        ``log_det_information`` for D or ``trace_criterion`` for A and I, on
        :math:`M = X^T V^{-1} X`.

    Raises
    ------
    ValueError
        If the criterion is not one of :data:`CRITERIA`, a variance ratio is not a finite number of
        at least 0, a row or column factor is not a factor or is both, a cell is not a pair of
        whole numbers from 0, there are fewer runs than model terms, the fixed runs are not as
        ``generate_design`` takes them or set a group's setting to different levels, no start inside
        the limits is found, or no design on this grid can estimate the model.

    Examples
    --------
    Goos and Jones's twelve runs in four rows and four columns (Table 11.9), each row in three
    columns: x1 and x2 set by row, x3 by column.

    >>> from process_improve.experiments import Factor
    >>> cells = tuple((r, (r + c) % 4) for r in range(4) for c in range(3))
    >>> layout = StripPlotLayout(("x1", "x2"), ("x3",), cells)
    >>> design, meta = strip_plot_design(
    ...     [Factor(name=n, low=-1, high=1) for n in ("x1", "x2", "x3")], layout, StripPlotOptions(), random_state=1
    ... )
    >>> design.shape, round(meta["log_det_information"], 3)
    ((12, 3), 3.767)
    """
    ratios = (options.row_variance_ratio, options.column_variance_ratio)
    staged = {"row": layout.row_factors, "column": layout.column_factors}
    cells = _check_groupings(factors, options, ratios, staged, (layout.cells, "two-way split-plot", "cells"))
    model = _build_model(factors, options.model_type)
    grid = _grid(factors, dict(zip(staged.values(), cells.T, strict=True)), list(zip(cells.T, ratios, strict=True)))
    model, best_levels, information, searched = _best_on_grid(factors, model, grid, options, random_state)
    if np.linalg.matrix_rank(information) < len(model.parts):
        msg = f"No design on this grid of {len(cells)} runs estimates the {options.model_type} model."
        raise ValueError(msg)
    meta = {
        "optimality_criterion": options.criterion,
        "model_type": options.model_type,
        "backend": "strip_plot_exchange",
        "row_factors": list(layout.row_factors),
        "column_factors": list(layout.column_factors),
        "row": cells[:, 0].tolist(),
        "column": cells[:, 1].tolist(),
        "row_variance_ratio": options.row_variance_ratio,
        "column_variance_ratio": options.column_variance_ratio,
        "n_starts": options.n_starts,
        **searched,
        **_criterion_value(information, model.moments, options.criterion),
    }
    return _settings(model, best_levels, factors), meta


# --------------------------------------------------------------------------- split-split-plot designs
@dataclass(frozen=True)
class SplitSplitPlotLayout:
    """The structure of a split-split-plot design.

    Attributes
    ----------
    whole_plot_factors, subplot_factors : tuple of str
        The factors set once for each whole plot, which are the hardest to change, and the
        factors set once for each subplot. Any other factor is set for each run.
    plots : tuple of (int, int)
        Each run's whole plot and its subplot, from 0. A subplot is in one whole plot, so the
        subplots of each whole plot may be numbered from 0 again.
    """

    whole_plot_factors: tuple[str, ...]
    subplot_factors: tuple[str, ...]
    plots: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class SplitSplitPlotOptions:
    r"""How a split-split-plot design is searched for.

    The defaults are a main-effects model and variance ratios of 1.0; ``generate_design`` with
    ``very_hard_to_change`` gives this search an interactions model and ratios of 0.5, which are also the defaults
    of :class:`SplitPlotOptions`.

    Attributes
    ----------
    criterion : str
        One of :data:`CRITERIA`.
    model_type : str
        ``"main_effects"``, ``"interactions"`` or ``"quadratic"``.
    whole_plot_variance_ratio, subplot_variance_ratio : float
        :math:`\eta_w` and :math:`\eta_s`: the whole-plot and the subplot variance over the
        run-to-run variance.
    n_starts : int
        Random starts; the best design of them is kept.
    region : DesignRegion or None
        The limits on the settings every run keeps to; None for the whole box. As in
        :class:`SplitPlotOptions`, the search starts from runs inside them and takes no exchange
        that leaves them.
    fixed_runs : pandas.DataFrame or None
        Runs kept as given, one column per factor (continuous factors coded, categorical factors
        as their labels), validated as ``generate_design`` validates them. They are the design's
        first runs, in the order of the layout. A group of runs that holds one keeps its settings
        for all its runs, and fixed runs that share a group must share its settings. A fixed run
        may lie off the grid of levels, or outside the limits (with a warning) where the other
        runs of its groups can still keep to them.
    """

    criterion: str = "d_optimal"
    model_type: str = "main_effects"
    whole_plot_variance_ratio: float = 1.0
    subplot_variance_ratio: float = 1.0
    n_starts: int = 10
    region: DesignRegion | None = None
    fixed_runs: pd.DataFrame | None = None


def split_split_plot_design(
    factors: list[Factor],
    layout: SplitSplitPlotLayout,
    options: SplitSplitPlotOptions,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    r"""Search for a split-split-plot design that is optimal on :math:`X^T V^{-1} X`.

    The runs are in subplots, and the subplots in whole plots. A whole plot's factors are set
    once for all its runs, a subplot's once for the runs of the subplot, and any other factor
    for each run. The whole plots and the subplots are nested random effects,
    :math:`V = I + \eta_w Z_w Z_w^T + \eta_s Z_s Z_s^T` in units of the run-to-run variance. The
    search is the coordinate exchange of :func:`strip_plot_design`, on these groups of runs.

    Parameters
    ----------
    factors : list[Factor]
        Continuous factors (coded from -1 to +1) and categorical factors.
    layout : SplitSplitPlotLayout
        The whole-plot factors, the subplot factors, and the whole plot and subplot of each run.
    options : SplitSplitPlotOptions
        The criterion, the model, the two variance ratios, the number of starts, the limits and
        the fixed runs.
    random_state : int, numpy.random.Generator or None
        Seeds the random starts.

    Returns
    -------
    tuple[numpy.ndarray, dict]
        The design, one run per row in the order of ``layout.plots`` (continuous factors coded,
        categorical factors as their labels). The order is not randomized: before running, put
        the whole plots in random order, the subplots within
        each whole plot, and the runs within each subplot. Then metadata: ``optimality_criterion``,
        ``model_type``, ``backend`` (``"split_split_plot_exchange"``), ``whole_plot_factors``,
        ``subplot_factors``, ``whole_plot`` and ``subplot`` (each run's, the subplots numbered
        from 0 over the whole design), ``whole_plot_variance_ratio``,
        ``subplot_variance_ratio``, ``n_starts``, ``constraints_enforced`` with limits,
        ``n_fixed_runs`` and ``n_fixed_runs_outside_region`` with fixed runs, and
        ``log_det_information`` for D or ``trace_criterion`` for A and I, on
        :math:`M = X^T V^{-1} X`.

    Raises
    ------
    ValueError
        If the criterion is not one of :data:`CRITERIA`, a variance ratio is not a finite number of
        at least 0, a whole-plot or subplot factor is not a factor or is both, a plot is not a
        pair of whole numbers from 0, there are fewer runs than model terms, the fixed runs are not
        as ``generate_design`` takes them or set a group's setting to different levels, no start
        inside the limits is found, or no design of this structure can estimate the model.

    Examples
    --------
    Sixteen runs in four whole plots of two subplots, each of two runs: ``x1`` is set by whole
    plot, ``x2`` by subplot and ``x3`` by run.

    >>> from process_improve.experiments import Factor
    >>> plots = tuple((w, s) for w in range(4) for s in range(2) for _ in range(2))
    >>> layout = SplitSplitPlotLayout(("x1",), ("x2",), plots)
    >>> factors = [Factor(name=n, low=-1, high=1) for n in ("x1", "x2", "x3")]
    >>> design, meta = split_split_plot_design(factors, layout, SplitSplitPlotOptions(), random_state=1)
    >>> design.shape, round(meta["log_det_information"], 3)
    ((16, 3), 6.1)
    """
    ratios = (options.whole_plot_variance_ratio, options.subplot_variance_ratio)
    staged = {"whole-plot": layout.whole_plot_factors, "subplot": layout.subplot_factors}
    plots = _check_groupings(factors, options, ratios, staged, (layout.plots, "split-split-plot", "plots"))
    whole_plot = plots[:, 0]
    # A subplot is its whole plot and its number in it.
    subplot = np.unique(plots, axis=0, return_inverse=True)[1].ravel()
    model = _build_model(factors, options.model_type)
    shared = dict(zip(staged.values(), (whole_plot, subplot), strict=True))
    grid = _grid(factors, shared, list(zip((whole_plot, subplot), ratios, strict=True)))
    model, best_levels, information, searched = _best_on_grid(factors, model, grid, options, random_state)
    if np.linalg.matrix_rank(information) < len(model.parts):
        msg = (
            f"No split-split-plot design of {len(plots)} runs (whole plots: {len(np.unique(whole_plot))}; subplots: "
            f"{len(np.unique(subplot))}) estimates the {options.model_type} model; give more runs or more plots."
        )
        raise ValueError(msg)
    meta = {
        "optimality_criterion": options.criterion,
        "model_type": options.model_type,
        "backend": "split_split_plot_exchange",
        "whole_plot_factors": list(layout.whole_plot_factors),
        "subplot_factors": list(layout.subplot_factors),
        "whole_plot": whole_plot.tolist(),
        "subplot": subplot.tolist(),
        "whole_plot_variance_ratio": options.whole_plot_variance_ratio,
        "subplot_variance_ratio": options.subplot_variance_ratio,
        "n_starts": options.n_starts,
        **searched,
        **_criterion_value(information, model.moments, options.criterion),
    }
    return _settings(model, best_levels, factors), meta


def _check_groupings(
    factors: list[Factor],
    options: StripPlotOptions | SplitSplitPlotOptions,
    ratios: tuple[float, float],
    staged: dict[str, tuple[str, ...]],
    pairs: tuple[object, str, str],
) -> np.ndarray:
    """Refuse options, factors or groups the search cannot work with; return each run's two groups as an array.

    ``staged`` gives the two kinds of group, by name, with the factors set once for a group of each.
    ``pairs`` is each run's two groups, the design's name and the pairs' name, for the messages.
    """
    (first, first_factors), (second, second_factors) = staged.items()
    groups, design, plural = pairs
    if options.criterion not in CRITERIA:
        msg = f"A {design} design is searched for on {list(CRITERIA)}; got criterion={options.criterion!r}."
        raise ValueError(msg)
    for ratio in ratios:
        if not isinstance(ratio, (int, float)) or not np.isfinite(ratio) or ratio < 0:
            msg = f"A variance ratio must be a finite number of at least 0; got {ratio!r}."
            raise ValueError(msg)
    names = {f.name for f in factors}
    named = [*first_factors, *second_factors]
    if not factors or options.n_starts < 1 or not set(named) <= names or len(set(named)) < len(named):
        msg = (
            f"The {first} factors {list(first_factors)} and the {second} factors {list(second_factors)} must "
            f"be different factors of {sorted(names)}, and the search needs at least one start."
        )
        raise ValueError(msg)
    cells = np.asarray(groups)
    if cells.ndim != 2 or cells.shape[1:] != (2,) or len(cells) == 0 or cells.dtype.kind not in "iu" or cells.min() < 0:
        msg = f"The {plural} must be ({first}, {second}) pairs of whole numbers from 0, one for each run."
        raise ValueError(msg)
    return cells


def _grid(
    factors: list[Factor], shared: dict[tuple[str, ...], np.ndarray], effects: list[tuple[np.ndarray, float]]
) -> _Grid:
    """Return the runs that share each factor's setting, and V^-1 for the random effects.

    ``shared`` gives, for the factors that are not set run by run, each run's group. ``effects`` gives
    each random effect's group of each run, and its variance over the run-to-run variance.
    """
    n_runs = len(effects[0][0])
    each_run = tuple(np.array([i]) for i in range(n_runs))
    of = {name: labels for names, labels in shared.items() for name in names}
    groups = tuple(
        tuple(np.flatnonzero(of[f.name] == value) for value in np.unique(of[f.name])) if f.name in of else each_run
        for f in factors
    )
    covariance = np.eye(n_runs)
    for labels, ratio in effects:
        covariance = covariance + ratio * (labels[:, None] == labels[None, :]).astype(float)
    return _Grid(groups, np.linalg.inv(covariance), np.zeros((0, len(factors)), dtype=int), None)


def _best_on_grid(
    factors: list[Factor],
    model: _Model,
    grid: _Grid,
    options: StripPlotOptions | SplitSplitPlotOptions,
    random_state: int | np.random.Generator | None,
) -> tuple[_Model, np.ndarray, np.ndarray, dict]:
    """Return the best of several starts of the exchange on the grid: its model, levels, information and metadata.

    The model gains a level for each fixed setting off the grid; the metadata say whether the limits were kept
    to and how many runs were fixed.
    """
    n_runs = len(grid.weight)
    if n_runs < len(model.parts):
        msg = f"{n_runs} runs cannot estimate the {len(model.parts)} terms of the {options.model_type} model."
        raise ValueError(msg)
    model, fixed = _with_fixed_runs(model, factors, options.fixed_runs, n_runs)
    grid = replace(grid, fixed=fixed, feasible=_feasibility(model, factors, options.region))
    _check_fixed_groups(grid, factors)
    rng = check_random_state(random_state)
    best_levels, best_score = None, np.inf
    for _ in range(options.n_starts):
        start = _estimable_start(model, lambda: _grid_start(model, grid, rng))
        levels, score = _climb_grid(model, start, grid, options.criterion, rng)
        if _improves(-score, -best_score):  # of starts that tie to within rounding, the first (#1169)
            best_levels, best_score = levels, score
    assert best_levels is not None  # n_starts >= 1, checked before
    rows = model.rows(best_levels)
    meta = {
        **({"constraints_enforced": True} if grid.feasible is not None else {}),
        **_fixed_run_metadata(fixed, grid.feasible),
    }
    return model, best_levels, rows.T @ grid.weight @ rows, meta


def _check_fixed_groups(grid: _Grid, factors: list[Factor]) -> None:
    """Refuse fixed runs that share a group of runs but not the setting the group shares."""
    for j, groups in enumerate(grid.groups):
        for runs in groups:
            held = runs[runs < len(grid.fixed)]
            if len(set(grid.fixed[held, j])) > 1:
                msg = (
                    f"The fixed runs {(held + 1).tolist()} are in one group of runs, which shares one setting of "
                    f"{factors[j].name!r}, but they set it to different levels. The fixed runs are the design's first "
                    f"runs, in the order of the layout, and this group holds runs {(runs + 1).tolist()}: order the "
                    "fixed runs, or choose a layout, so that those in a group share its settings."
                )
                raise ValueError(msg)


#: The steps of the search for a place for each fixed run before it gives up (:func:`_placed`).
_PLACEMENT_STEPS = 20_000


def _fixed_runs_first(
    cells: Sequence[tuple[int, int]],
    fixed_runs: pd.DataFrame | None,
    staged: tuple[Sequence[str], Sequence[str]],
    crossed: bool,
) -> tuple[tuple[int, int], ...]:
    """Return ``cells`` with the fixed runs' cells first, chosen so that every group of runs keeps one setting.

    Parameters
    ----------
    cells : Sequence[tuple[int, int]]
        Each run's two groups: (whole plot, subplot), with subplots numbered over the whole
        design, or (row, column).
    fixed_runs : pandas.DataFrame or None
        The runs already made, which are the design's first runs.
    staged : tuple[Sequence[str], Sequence[str]]
        The factors set once for a group of each kind.
    crossed : bool
        Whether the groups are rows and columns, which names them in the message.

    Returns
    -------
    tuple[tuple[int, int], ...]
        The cells, the fixed runs' first and the others after them in their order. Fixed runs the
        search refuses for another reason (no column for a factor, more runs than cells) leave
        ``cells`` as given, so that the search names the reason.

    Raises
    ------
    ValueError
        If no cells are found where every whole plot and subplot, or row and column, holds
        fixed runs with one setting of its factors.
    """
    cells = tuple(cells)
    names = {name for group in staged for name in group}
    columns = getattr(fixed_runs, "columns", None)
    if fixed_runs is None or columns is None or not 0 < len(fixed_runs) <= len(cells) or not names <= set(columns):
        return cells
    settings = [
        [tuple(round(v, 9) if isinstance(v, float) else v for v in run) for run in fixed_runs[list(group)].to_numpy()]
        for group in staged
    ]
    chosen = _placed(cells, list(zip(*settings, strict=True)))
    if chosen is None:
        kinds = ("rows", "columns") if crossed else ("whole plots", "subplots")
        counts = [len({cell[kind] for cell in cells}) for kind in (0, 1)]
        msg = (
            f"The {len(fixed_runs)} fixed runs find no place in the {len(cells)} runs of {counts[0]} {kinds[0]} and "
            f"{counts[1]} {kinds[1]} where each of the {kinds[0]} keeps one setting of {list(staged[0])} and each of "
            f"the {kinds[1]} one of {list(staged[1])}. Choose another budget, or call "
            f"{'strip_plot_design' if crossed else 'split_split_plot_design'} with a layout that holds them."
        )
        raise ValueError(msg)
    rest = sorted(set(range(len(cells))) - set(chosen))
    return tuple(cells[i] for i in [*chosen, *rest])


def _placed(cells: tuple[tuple[int, int], ...], wanted: list[tuple]) -> list[int] | None:
    """Return a cell for each fixed run, whose groups then hold one setting each, or None if none is found.

    ``wanted`` holds each fixed run's settings of the two kinds of group. A depth-first search places
    the runs in order and goes back when a run finds no cell; a cell whose groups hold the run's
    settings already is tried first, so the fixed runs fill few groups, and cells with the same two
    groups are tried once. It gives up after ``_PLACEMENT_STEPS`` steps.
    """
    free: dict[tuple[int, int], list[int]] = {}
    for i, cell in enumerate(cells):
        free.setdefault(cell, []).append(i)
    held: tuple[dict[int, tuple], dict[int, tuple]] = ({}, {})
    path: list[tuple[int, list[int]]] = []
    tries = [_fits(free, held, wanted[0])]
    for _ in range(_PLACEMENT_STEPS):
        if tries[-1]:
            cell, setting = tries[-1].pop(0), wanted[len(path)]
            new = [kind for kind in (0, 1) if cell[kind] not in held[kind]]
            for kind in new:
                held[kind][cell[kind]] = setting[kind]
            path.append((free[cell].pop(0), new))
            if len(path) == len(wanted):
                return [i for i, _ in path]
            tries.append(_fits(free, held, wanted[len(path)]))
            continue
        tries.pop()
        if not path:
            return None
        i, new = path.pop()
        bisect.insort(free[cells[i]], i)
        for kind in new:
            del held[kind][cells[i][kind]]
    return None


def _fits(
    free: dict[tuple[int, int], list[int]], held: tuple[dict[int, tuple], dict[int, tuple]], setting: tuple
) -> list[tuple[int, int]]:
    """Return the cells with a free place whose groups hold no other ``setting``, those holding it first."""
    fits = [
        cell
        for cell, places in free.items()
        if places and all(held[kind].get(cell[kind], setting[kind]) == setting[kind] for kind in (0, 1))
    ]
    return sorted(fits, key=lambda cell: (cell[0] not in held[0], cell[1] not in held[1], free[cell][0]))


def _trials(model: _Model, levels: np.ndarray, runs: np.ndarray, j: int) -> np.ndarray:
    """Return the runs' levels once for each level the search may give factor ``j``, which they then share."""
    trial = np.repeat(levels[runs][None], model.choices[j], axis=0)
    trial[:, :, j] = np.arange(model.choices[j])[:, None]
    return trial


def _grid_start(model: _Model, grid: _Grid, rng: np.random.Generator) -> np.ndarray:
    """Return random levels, one for each group of runs that shares a factor's setting, the fixed runs as given.

    A group that holds a fixed run takes the fixed run's setting. With limits, the start is then moved inside
    them (:func:`_moved_inside`); a start that cannot be is drawn again.
    """
    for _ in range(_START_DRAWS):
        levels = np.zeros((len(grid.weight), len(grid.groups)), dtype=int)
        for j, groups in enumerate(grid.groups):
            for runs in groups:
                held = runs[0] < len(grid.fixed)
                levels[runs, j] = grid.fixed[runs[0], j] if held else rng.integers(model.choices[j])
        if _moved_inside(model, grid, levels, rng):
            return levels
    msg = (
        "No design with every run inside the limits on the settings was found; check that the limits leave room, "
        "also for the runs that share a group with a fixed run, which keep its settings."
    )
    raise ValueError(msg)


def _moved_inside(model: _Model, grid: _Grid, levels: np.ndarray, rng: np.random.Generator) -> bool:
    """Move the levels inside the limits, in place; return whether every run that is not fixed is inside.

    Each free setting in turn is given the level that leaves the fewest of its runs outside. A setting reaches
    only its own runs, so each change lowers the number outside, and the loop ends; it can end with runs still
    outside, where no one setting brings any of them in.
    """
    if grid.feasible is None:
        return True
    free, n_fixed = grid.free, len(grid.fixed)
    moved = True
    while moved and not grid.feasible(levels[n_fixed:]).all():
        moved = False
        for i in rng.permutation(len(free)):
            j, runs = free[i]
            trial = _trials(model, levels, runs, j)
            outside = (~grid.feasible(trial)).sum(axis=1)
            best = int(np.argmin(outside))
            if outside[best] < outside[levels[runs[0], j]]:
                levels[runs], moved = trial[best], True
    return bool(grid.feasible(levels[n_fixed:]).all())


def _climb_grid(
    model: _Model, levels: np.ndarray, grid: _Grid, criterion: str, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Exchange coordinates on the grid until a pass improves nothing; return the levels and their criterion.

    A change to the runs S changes the model rows by D there, and :math:`M = X^T W X` by
    :math:`D^T (WX)_S + (WX)_S^T D + D^T W_{SS} D`, so a trial costs little more than the runs it
    changes. M and WX are worked afresh at the start of each pass. A setting shared with a fixed run
    is not changed, and with limits no change that puts a run outside them is taken.
    """
    ridge = _RIDGE * len(levels)
    coordinates = grid.free
    rows = model.rows(levels)
    score = float(_scores(rows.T @ grid.weight @ rows, criterion, model.moments, ridge))
    for _ in range(_MAX_PASSES):
        weighted = grid.weight @ rows
        information = rows.T @ weighted
        improved = False
        for i in rng.permutation(len(coordinates)):
            j, runs = coordinates[i]
            trial = _trials(model, levels, runs, j)
            change = model.rows(trial) - rows[runs]
            cross = np.einsum("lri,rj->lij", change, weighted[runs])
            own = np.einsum("lri,rs,lsj->lij", change, grid.weight[np.ix_(runs, runs)], change)
            candidates = information + cross + cross.transpose(0, 2, 1) + own
            found = _scores(candidates, criterion, model.moments, ridge)
            if grid.feasible is not None:
                found = np.where(grid.feasible(trial).all(axis=1), found, np.inf)
            best = int(np.argmin(found))
            if found[best] < score - _IMPROVEMENT * max(1.0, abs(score)):
                levels[runs] = trial[best]
                rows[runs] += change[best]
                weighted += grid.weight[:, runs] @ change[best]
                information, score, improved = candidates[best], float(found[best]), True
        if not improved:
            break
    return levels, score
