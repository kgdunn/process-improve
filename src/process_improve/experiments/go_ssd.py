# (c) Kevin Dunn, 2010-2026. MIT License.

"""Two-stage analysis of a group-orthogonal supersaturated design (GO-SSD).

A GO-SSD (Jones, Lekivetz, Majumdar, Nachtsheim and Stallrich 2020; see
:func:`~process_improve.experiments.designs_supersaturated.dispatch_go_ssd`) puts its factors in
groups whose columns are orthogonal to the columns of every other group, and leaves a group of
fake factors that no factor is assigned to. :func:`analyze_go_ssd` uses that structure as the
paper's Section 4.1 does:

1. The error variance is estimated from what the factors' columns leave: the fake factors'
   columns, and any columns of a group that no factor took. No active effect is there, so the
   estimate is unbiased, whatever the factors do (two-factor interactions aside).
2. Stage 1 tests each group: the sum of squares of the response's projection onto the group's
   columns, over the group's rank, against that error, by an F-test at ``alpha``. The groups are
   orthogonal, so each test is free of the others' effects.
3. The groups found inactive are pooled into the error, from the smallest sum of squares to the
   largest, each when its degrees of freedom lower the F-test's critical value by more than they
   raise the error estimate (the paper's condition (6)).
4. Stage 2, in each active group from the most significant to the least: the best one-factor
   model of the group's part of the response, then the best two-factor model, and so on, each
   chosen by the smallest residual sum of squares over every subset of that size (in a large
   group, past 5,000 fits, the best model one size smaller with one factor added: a
   forward-selection step). The search stops at the first model whose
   residual, ``RSS_j / (rank - j)`` over the error, is not significant at ``alpha``; that model's
   factors are active. Its residual is then pooled into the error by the same condition. A group
   of rank ``w`` can resolve up to ``w - 1`` active factors (or all its factors, when it has no
   more than its rank): when even the best model of ``w - 1`` factors leaves a significant
   residual, the group is *unresolved*, its best model is kept, and runs that vary only its
   factors are needed to say which other factor is active.
5. The combined model is the least-squares fit of the active factors of every group, with the
   pooled error estimate.

The paper's condition (6) compares critical values for ``df_num`` numerator degrees of freedom,
the rank of the group pooled. When the part of a group its active factors leave is pooled, the
degrees of freedom pooled take that place here. The paper finds the inactive factors of an active
group, whose degrees of freedom it pools, by forward stepwise regression; here they are the
factors that the group's best-subset model of step 4 leaves out, so the part pooled and the
factors reported active always split the group the same way. The pooled error, and so the
selections in the groups after it, then differ from the paper's in a few data sets: in a
simulation of the paper's N20C32G4 design (20 runs, 4 groups of 8 columns) with 24 factors, 4 of
them active, 3.6% of the responses gave a different set of active factors, with a power of 0.822
both ways and type I error rates of 0.014 here and 0.017 with forward stepwise.

References
----------
Jones, B., Lekivetz, R., Majumdar, D., Nachtsheim, C. J. and Stallrich, J. W. (2020),
"Construction, properties, and analysis of group-orthogonal supersaturated designs",
Technometrics 62(3), 403-414.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats
from scipy.sparse.csgraph import connected_components

from process_improve._warnings import user_stacklevel
from process_improve.experiments.omars import _code_design

if TYPE_CHECKING:
    import pandas as pd

#: Most models a group's search fits, over all its sizes, before it only extends the best model one size smaller.
_EXHAUSTIVE_FITS = 5_000
#: A cross product below this fraction of the runs is rounding error: the two columns are orthogonal.
_ORTHOGONAL = 1e-9
#: A sum of squares below this fraction of the response's is rounding error: it holds no estimate of the error.
_NO_VARIATION = 1e-12


@dataclass
class GoSsdResult:
    """Container returned by :func:`analyze_go_ssd`.

    Attributes
    ----------
    success : bool
        ``False`` when the design leaves no degrees of freedom for error, or the factors fit the
        response exactly; ``details["reason"]`` says which. The other fields are then empty.
    groups : dict[str, list[str]]
        The factors of each group, by label: ``"group 2"``, ``"group 3"``, and so on, as the
        paper numbers them, its group 1 being the intercept and the fake factors.
    initial_error_df : int
        Degrees of freedom of the first error estimate: the columns the factors leave.
    initial_rmse : float
        Square root of the first error estimate.
    group_tests : list[dict]
        Stage 1, one record per group: ``group``, ``factors``, ``df`` (the group's rank),
        ``sum_sq``, ``mean_sq``, ``f_value`` and ``p_value``, against the first error estimate.
    active_groups : list[str]
        The groups whose test is significant at ``alpha``.
    updated_error_df : int
        Degrees of freedom of the error estimate after pooling inactive groups and the parts of
        active groups their active factors leave.
    updated_rmse : float
        Square root of that pooled error estimate.
    active_main_effects : list[str]
        The factors found active, group by group: the combined model's factors.
    unresolved_groups : list[str]
        Active groups whose best model of as many factors as the group can resolve still leaves
        a significant residual: another of their factors is active, and further runs on the
        group's factors are needed to say which.
    coefficients : list[dict]
        The combined model, one record per term, the intercept first: ``term``, ``coefficient``
        (in coded units, -1 and +1), ``std_error``, ``t_value`` and ``p_value`` (two-sided), on
        ``updated_error_df`` degrees of freedom.
    details : dict[str, Any]
        ``selection``: for each active group, each model size searched, with its factors,
        residual sum of squares, ``f_value``, ``p_value`` and ``exhaustive`` (``False`` when the
        model is the best one size smaller with one factor added, not the best of every subset of
        its size: see the module's documentation). ``pooled``: each part pooled into
        the error, in order. ``design_structure``: whether the groups are orthogonal to each
        other. ``reason``: why ``success`` is ``False``.
    """

    success: bool = False
    groups: dict[str, list[str]] = field(default_factory=dict)
    initial_error_df: int = 0
    initial_rmse: float = float("nan")
    group_tests: list[dict[str, Any]] = field(default_factory=list)
    active_groups: list[str] = field(default_factory=list)
    updated_error_df: int = 0
    updated_rmse: float = float("nan")
    active_main_effects: list[str] = field(default_factory=list)
    unresolved_groups: list[str] = field(default_factory=list)
    coefficients: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Error:
    """The current estimate of the error variance, its degrees of freedom, and what was pooled into it."""

    mean_sq: float
    df: int
    alpha: float
    pooled: list[dict[str, Any]] = field(default_factory=list)

    def pool(self, source: str, sum_sq: float, df: int) -> bool:
        """Pool ``sum_sq`` on ``df`` degrees of freedom when it lowers the critical value more than it raises the error.

        Jones et al. (2020), condition (6): ``mse_new / mse_old < F(1 - alpha, df, df_old) / F(1 - alpha, df, df_new)``.
        """
        if df <= 0:
            return False
        new_df = self.df + df
        new_mean_sq = (self.mean_sq * self.df + sum_sq) / new_df
        critical = stats.f.ppf(1 - self.alpha, df, self.df) / stats.f.ppf(1 - self.alpha, df, new_df)
        if new_mean_sq / self.mean_sq >= critical:
            return False
        self.pooled.append({"source": source, "sum_sq": float(sum_sq), "df": int(df)})
        self.mean_sq, self.df = new_mean_sq, new_df
        return True


def _inputs(design_matrix: pd.DataFrame, response: Any) -> tuple[list[str], np.ndarray, np.ndarray]:  # noqa: ANN401
    """Return the factor names, the factors coded to -1 and +1, and the response; refuse what cannot be analysed."""
    names = [str(c) for c in design_matrix.columns]
    repeated = [name for name, count in Counter(names).items() if count > 1]
    if repeated:
        raise ValueError(f"Each factor is one column of design_matrix; {repeated} appear more than once.")
    try:
        raw = np.asarray(design_matrix.to_numpy(), dtype=float)
    except (TypeError, ValueError):
        text = [str(name) for name, column in design_matrix.items() if column.dtype.kind not in "biuf"]
        raise ValueError(
            f"A factor's two levels must be numbers; {text} hold text. Code each as -1 and +1: which level is +1 "
            "sets the sign of the factor's effect."
        ) from None
    try:
        y = np.asarray(response, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise ValueError("The response must be numbers.") from None
    if raw.shape[0] != y.shape[0]:
        raise ValueError(f"design_matrix has {raw.shape[0]} rows but response has {y.shape[0]} values.")
    if not np.isfinite(raw).all() or not np.isfinite(y).all():
        raise ValueError("design_matrix and response must not contain missing or infinite values.")
    levels = {name: len(np.unique(raw[:, j])) for j, name in enumerate(names)}
    if not names or any(count != 2 for count in levels.values()):  # two levels
        odd = {name: count for name, count in levels.items() if count != 2}
        raise ValueError(f"A GO-SSD runs each factor at two levels; these have another number: {odd or 'no factors'}.")
    return names, _code_design(raw), y


def _factor_groups(centred: np.ndarray, names: list[str], groups: list[list[str]] | None) -> list[np.ndarray]:
    """Return the column indices of each group: those given, or the sets of factors joined by correlated columns."""
    if groups is None:
        linked = np.abs(centred.T @ centred) > _ORTHOGONAL * len(centred)
        _, label = connected_components(linked, directed=False)
        return [np.flatnonzero(label == g) for g in dict.fromkeys(label)]
    listed = [name for group in groups for name in group]
    if sorted(listed) != sorted(names) or not all(groups):
        raise ValueError(
            f"groups must hold each factor of design_matrix once, in non-empty groups; got {groups!r} for {names}."
        )
    return [np.array([names.index(name) for name in group]) for group in groups]


def _residual_sum_sq(columns: np.ndarray, target: np.ndarray) -> float:
    """Residual sum of squares of ``target`` regressed on ``columns`` (no intercept)."""
    if columns.shape[1] == 0:
        return float(target @ target)
    fitted = columns @ np.linalg.lstsq(columns, target, rcond=None)[0]
    return float(np.sum((target - fitted) ** 2))


def _best_subset(
    columns: np.ndarray, target: np.ndarray, size: int, previous: tuple[int, ...], *, exhaustive: bool
) -> tuple[int, ...]:
    """Return the ``size`` columns that leave the smallest residual sum of squares of ``target``.

    Every subset of ``size`` columns is fitted when ``exhaustive``; otherwise ``previous``, the
    best subset one size smaller, takes the one column that lowers its residual sum of squares
    most (a forward-selection step): the column whose part orthogonal to ``previous`` explains
    most of the residual, found for every column in one least-squares solve.
    """
    if exhaustive:
        subsets = itertools.combinations(range(columns.shape[1]), size)
        return min(subsets, key=lambda subset: _residual_sum_sq(columns[:, list(subset)], target))
    model, both = columns[:, list(previous)], np.column_stack([target, columns])
    left = both - model @ np.linalg.lstsq(model, both, rcond=None)[0] if previous else both
    residual, rest = left[:, 0], left[:, 1:]
    norms = np.einsum("ij,ij->j", rest, rest)
    gain = np.divide((rest.T @ residual) ** 2, norms, out=np.zeros_like(norms), where=norms > _ORTHOGONAL * len(target))
    gain[list(previous)] = -np.inf
    return tuple(sorted((*previous, int(np.argmax(gain)))))


def _select_in_group(
    columns: np.ndarray, target: np.ndarray, rank: int, error: _Error
) -> tuple[tuple[int, ...], float, list[dict[str, Any]], bool]:
    """Stage 2 in one group: the smallest model whose residual is not significant.

    Returns the chosen columns, their residual sum of squares, each size's step, and whether the
    group is resolved.
    """
    chosen: tuple[int, ...] = ()
    steps: list[dict[str, Any]] = []
    for size in range(1, rank):
        # shortcut: a search that would pass 5,000 fits in a group (a fifth of a second; a group of 16 factors passes
        # it at size 5, one of 20 at size 4) extends the best model one size smaller instead, which can miss the best
        # subset; upgrade to a branch-and-bound subset search if such groups must be searched in full.
        exhaustive = sum(math.comb(columns.shape[1], s) for s in range(1, size + 1)) <= _EXHAUSTIVE_FITS
        chosen = _best_subset(columns, target, size, chosen, exhaustive=exhaustive)
        rss = _residual_sum_sq(columns[:, list(chosen)], target)
        f_value = rss / (rank - size) / error.mean_sq
        p_value = float(stats.f.sf(f_value, rank - size, error.df))
        steps.append({"size": size, "columns": chosen, "rss": rss, "f_value": f_value, "p_value": p_value})
        steps[-1]["exhaustive"] = exhaustive
        if p_value >= error.alpha:
            return chosen, rss, steps, True
    if columns.shape[1] == rank:  # as many factors as the group's rank: the model of all of them is unique
        return tuple(range(rank)), 0.0, steps, True
    return chosen, _residual_sum_sq(columns[:, list(chosen)], target), steps, False


def _combined_model(coded: np.ndarray, y: np.ndarray, names: list[str], error: _Error) -> list[dict[str, Any]]:
    """Least squares of the response on the intercept and the named factors, on the pooled error estimate."""
    model = np.column_stack([np.ones(len(y)), coded])
    coefficient = np.linalg.lstsq(model, y, rcond=None)[0]
    std_error = np.sqrt(error.mean_sq * np.diag(np.linalg.pinv(model.T @ model)))
    t_value = coefficient / std_error
    p_value = 2 * stats.t.sf(np.abs(t_value), error.df)
    return [
        {
            "term": term,
            "coefficient": float(coefficient[i]),
            "std_error": float(std_error[i]),
            "t_value": float(t_value[i]),
            "p_value": float(p_value[i]),
        }
        for i, term in enumerate(["Intercept", *names])
    ]


def _group_tests(
    centred: np.ndarray, y_centred: np.ndarray, members: list[np.ndarray], labels: list[str], error: _Error
) -> list[dict[str, Any]]:
    """Stage 1: each group's projection of the response, tested against the error, with what stage 2 needs."""
    tests = []
    for label, columns in zip(labels, members, strict=True):
        block = centred[:, columns]
        fitted = block @ np.linalg.lstsq(block, y_centred, rcond=None)[0]
        rank = int(np.linalg.matrix_rank(block))
        sum_sq = float(fitted @ fitted)
        f_value = sum_sq / rank / error.mean_sq
        p_value = float(stats.f.sf(f_value, rank, error.df))
        tests.append({"group": label, "df": rank, "sum_sq": sum_sq, "mean_sq": sum_sq / rank})
        tests[-1].update({"f_value": f_value, "p_value": p_value, "fitted": fitted, "columns": columns})
    return tests


def analyze_go_ssd(
    design_matrix: pd.DataFrame,
    response: pd.Series | np.ndarray,
    *,
    groups: list[list[str]] | None = None,
    alpha: float = 0.05,
) -> GoSsdResult:
    """Analyze data from a group-orthogonal supersaturated design in two stages: groups, then factors.

    Parameters
    ----------
    design_matrix : DataFrame
        One column per factor, one row per run, each factor at two levels (coded to -1 and +1
        from its own lowest and highest value). The fake factors are not columns: the error is
        estimated from what the factors' columns leave.
    response : Series or ndarray
        The response, one value per run.
    groups : list of list of str, optional
        The factors of each group, as ``generate_design`` gives them in
        ``metadata["factor_groups"]``. Default: factors whose columns are correlated are put in
        one group, and a factor orthogonal to every other is a group of its own.
    alpha : float, optional
        Significance level of every test: the group tests, the selection inside a group, and
        the condition for pooling into the error. Default 0.05, as the paper uses.

    Returns
    -------
    GoSsdResult
        The groups, their tests, the active factors, the unresolved groups and the combined
        model. See the class documentation.

    Raises
    ------
    ValueError
        If ``alpha`` is not between 0 and 1, the inputs have missing values, mismatched
        lengths or a factor with other than two levels, or ``groups`` does not hold each
        factor exactly once.

    Warns
    -----
    RuntimeWarning
        When the given groups are not orthogonal to each other: the group tests are then not
        independent, and stage 2 leaks effects between groups.

    Notes
    -----
    The steps are those of the module's documentation, after Jones et al. (2020), Section 4.1.

    Examples
    --------
    >>> import numpy as np
    >>> from process_improve.experiments import Factor, analyze_go_ssd, generate_design
    >>> factors = [Factor(name=f"X{i}", low=-1, high=1) for i in range(1, 13)]
    >>> design = generate_design(factors, design_type="go_ssd")
    >>> runs = design.design[design.factor_names]
    >>> y = 3 + 1.2 * runs["X1"] + 0.7 * runs["X5"] + np.random.default_rng(1).normal(scale=0.1, size=12)
    >>> result = analyze_go_ssd(runs, y, groups=design.metadata["factor_groups"])
    >>> result.active_main_effects
    ['X1', 'X5']
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie strictly between 0 and 1; got {alpha!r}.")
    names, coded, y = _inputs(design_matrix, response)
    centred = coded - coded.mean(axis=0)
    members = _factor_groups(centred, names, groups)
    labels = [f"group {g}" for g in range(2, len(members) + 2)]
    result = GoSsdResult(groups={label: [names[i] for i in m] for label, m in zip(labels, members, strict=True)})
    between = [np.abs(centred[:, a].T @ centred[:, b]).max() for a, b in itertools.combinations(members, 2)]
    orthogonal = not between or max(between) <= _ORTHOGONAL * len(y)
    result.details["design_structure"] = {"groups_orthogonal": bool(orthogonal)}
    if not orthogonal:
        warnings.warn(
            "The groups are not orthogonal to each other, as a GO-SSD's are: the group tests are not independent, "
            "and an effect in one group is found in another.",
            RuntimeWarning,
            stacklevel=user_stacklevel(),
        )
    y_centred = y - y.mean()
    error_df = len(y) - 1 - int(np.linalg.matrix_rank(centred))
    rss = _residual_sum_sq(centred, y_centred)
    if error_df <= 0 or rss <= _NO_VARIATION * float(y_centred @ y_centred):
        result.details["reason"] = (
            "the factors' columns leave no degrees of freedom for error (a GO-SSD's fake factors give them)"
            if error_df <= 0
            else "the factors fit the response exactly, so the error has no estimate"
        )
        return result
    error = _Error(rss / error_df, error_df, alpha)
    result.initial_error_df, result.initial_rmse = error_df, math.sqrt(error.mean_sq)
    tests = _group_tests(centred, y_centred, members, labels, error)
    result.active_groups = [t["group"] for t in tests if t["p_value"] < alpha]
    for test in sorted((t for t in tests if t["p_value"] >= alpha), key=lambda t: t["sum_sq"]):
        error.pool(test["group"], test["sum_sq"], test["df"])
    selection: dict[str, list[dict[str, Any]]] = {}
    active: dict[str, list[str]] = {}
    for test in sorted((t for t in tests if t["p_value"] < alpha), key=lambda t: (t["p_value"], -t["f_value"])):
        columns = test["columns"]
        chosen, rss, steps, resolved = _select_in_group(centred[:, columns], test["fitted"], test["df"], error)
        active[test["group"]] = [names[columns[j]] for j in chosen]
        selection[test["group"]] = [{**s, "columns": [names[columns[j]] for j in s["columns"]]} for s in steps]
        if resolved:
            error.pool(f"{test['group']}, beside its active factors", rss, test["df"] - len(chosen))
        else:
            result.unresolved_groups.append(test["group"])
    result.group_tests = [{k: v for k, v in t.items() if k not in ("fitted", "columns")} for t in tests]
    for test in result.group_tests:
        test["factors"] = result.groups[test["group"]]
    result.active_main_effects = [name for label in labels for name in active.get(label, [])]
    result.updated_error_df, result.updated_rmse = error.df, math.sqrt(error.mean_sq)
    keep = [names.index(name) for name in result.active_main_effects]
    result.coefficients = _combined_model(coded[:, keep], y, result.active_main_effects, error)
    result.details.update(selection=selection, pooled=error.pooled)
    result.success = True
    return result
