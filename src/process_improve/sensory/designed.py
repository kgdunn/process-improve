"""(c) Kevin Dunn. MIT License.

Designed-mode comparison of descriptive panel data: factorial ANOVA of the
product (formulation) effect, with all-pairwise and against-a-control post-hoc
multiple comparisons.

The observational half of this subpackage relates attributes to *measured*
covariates of products whose formulation is unknown. This module covers the
complementary **designed** question: the products are controlled treatments
(formulations, aging conditions, ...), the same panelists score every treatment
(a randomized complete block design, with panelist as the block), and we want to
know which treatments differ, and by how much, on each attribute.

Per attribute the workhorse is the ANOVA of

    score ~ C(factor_1) * C(factor_2) * ... + C(block)

with **Type III** sums of squares, so an unbalanced grid (missing cells, a
panelist who skipped a sample) is handled correctly and the interaction terms
test whether one factor's effect depends on another (e.g. does aging change some
formulations more than others).

**The error of each test is the disagreement of the panelists on that term**: the
formulations are tested against the formulation-by-panelist interaction, and the
conditions against the condition-by-panelist interaction. The panelists are a
sample of the people who could have scored, and a difference between products
counts when it is large beside the differences between people about it (Naes,
Brockhoff and Tomic, 2010). Scores that a panelist repeated are averaged first:
they say how well the panelist repeats, and are no more panelists. With one score
for each panelist and product, and one factor, that error is the residual of the
model above. Without a block the scores are independent, and every test is on the
residual.

When the omnibus factor effect is real, two post-hoc procedures answer the
follow-up question. Both compare means adjusted for the panelists, on the same
error as the F test of the factor:

* :func:`tukey_hsd` - all-pairwise Tukey HSD, with the studentized-range
  distribution. Answers "which treatments differ from which". A compact-letter
  display groups treatments that are not separable.
* :func:`dunnett_vs_control` - Dunnett's two-sided test of every treatment
  against a single named control, controlling the family-wise error for the
  "many treatments, one control" comparison only, which makes it a tighter test
  than Tukey's for that question.

:func:`compare_products` runs the whole sequence and returns a
:class:`ComparisonResult`. Everything is generic in the factor column names, so
the same code serves a one-factor formulation screen or a
formulation-by-aging-condition stability study.

References
----------
Tukey, J. W. (1949). Comparing individual means in the analysis of variance.
*Biometrics*, 5(2), 99-114.

Dunnett, C. W. (1955). A multiple comparison procedure for comparing several
treatments with a control. *JASA*, 50(272), 1096-1121.

Piepho, H.-P. (2004). An algorithm for a letter-based representation of
all-pairwise comparisons. *Journal of Computational and Graphical Statistics*,
13(2), 456-466.

Naes, T., Brockhoff, P. B. & Tomic, O. (2010). *Statistics for Sensory and
Consumer Science*. Wiley.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import f as f_dist
from scipy.stats import multivariate_t, studentized_range
from scipy.stats import t as t_dist

from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.univariate.metrics import _check_probability

#: A term of the model: the names of its factors, in the caller's order.
_Term = tuple[str, ...]


@dataclass
class ComparisonResult:
    """Outcome of :func:`compare_products`.

    Attributes
    ----------
    anova : pandas.DataFrame
        Type III ANOVA table, one row per (attribute, source) with ``df``,
        ``sum_sq``, ``mean_sq``, ``F``, ``p_value`` and ``error``, the source of the
        row that the test is made against (see :func:`factorial_anova`). Without
        ``within``, and with a block, the error of the primary factor is that of
        ``tukey`` and ``dunnett`` too.
    tukey : pandas.DataFrame
        All-pairwise Tukey HSD contrasts (see :func:`tukey_hsd`), prefixed with
        the stratum column when the comparison was stratified.
    dunnett : pandas.DataFrame
        Dunnett-vs-control contrasts (see :func:`dunnett_vs_control`); empty when
        no ``control`` was given.
    letters : pandas.DataFrame
        Compact-letter display: one row per (stratum, attribute, level) with a
        ``letters`` string. Treatments that share a letter are not separable at
        the chosen ``alpha``, or could not be compared: see the NaN rows of
        ``tukey``.
    means : pandas.DataFrame
        Per (stratum, attribute, level): the ``mean`` over the panelists who scored it
        with its confidence interval, each of them one observation however often they
        scored, ``adjusted_mean`` and ``n``, the number of scores. The adjusted
        means are the ones that ``tukey`` and ``letters`` compare (see
        :func:`tukey_hsd`); they differ from ``mean`` only when the blocks did
        not all score every level, and are NaN when the blocks do not connect all the levels.
    config : dict
        The resolved call arguments, for provenance.
    """

    anova: pd.DataFrame
    tukey: pd.DataFrame
    dunnett: pd.DataFrame
    letters: pd.DataFrame
    means: pd.DataFrame
    config: dict[str, Any]


def _coded(labels: pd.Series) -> tuple[pd.Index, np.ndarray]:
    """Return the levels in order, and a column for each level but the last, coded to sum to zero over the levels.

    With such columns the coefficients of a term are its effects averaged over the levels of everything else in
    the model, each level counted once, so that the Type III row of a factor is its main effect. The order is that
    of the labels themselves, also where they are categories that have an order of their own.
    """
    codes, levels = pd.factorize(labels.astype(object), sort=True)
    return pd.Index(levels), np.vstack([np.eye(len(levels) - 1), -np.ones(len(levels) - 1)])[codes]


def _crossed(*parts: np.ndarray) -> np.ndarray:
    """Return the columns of an interaction: every product of a column of each part."""
    return reduce(lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(a), -1), parts)


def _basis(columns: np.ndarray, size: float) -> np.ndarray:
    """Return an orthonormal basis of what the columns span; ``size`` is the length that rounding is judged by."""
    if not columns.size:
        return np.empty((len(columns), 0))
    basis, triangle, _ = qr(columns, mode="economic", pivoting=True)
    return basis[:, np.abs(np.diag(triangle)) > size * max(columns.shape) * np.finfo(float).eps * 10]


@dataclass
class _Source:
    """One row of the ANOVA, on the scale of a single score."""

    sum_sq: float
    df: int

    @property
    def mean_sq(self) -> float:
        return self.sum_sq / self.df if self.df > 0 else float("nan")


class _Model:
    """The scores of one attribute, one for each block and combination of levels, and the terms that explain them.

    Scores that a block gave the same combination are averaged: they are repeats, and no more blocks. Without a
    block every score stands for itself.
    """

    def __init__(self, sub: pd.DataFrame, factors: Sequence[str], block: str | None, *, interactions: bool) -> None:
        block = None if block in factors else block  # named as a factor, it is one
        names = [*factors, *([block] if block else [])]
        data = sub.dropna(subset=["score", *names])
        data = data[names].assign(score=data["score"].astype(float))
        if data.empty:
            raise ValueError("The attribute has no score.")
        self.factors, self.block = tuple(factors), block
        cells, counts = data, pd.Series(1, index=data.index)
        if block is not None:
            grouped = data.groupby(names, observed=True)["score"]
            cells, counts = grouped.mean().reset_index(), grouped.size()
        # Centred, as every model has a constant: the sums of squares are then those about the mean.
        self.mean = float(cells["score"].mean())
        self.scores = cells["score"].to_numpy() - self.mean
        #: How many scores one of these stands for: the harmonic mean, as for an analysis of unweighted means.
        self.repeats = len(counts) / float((1 / counts).sum())
        within = data["score"] - data.groupby(names, observed=True)["score"].transform("mean")
        self.within = _Source(float(np.sum(within**2)), len(data) - len(cells)) if block else _Source(0.0, 0)
        orders = range(1, len(factors) + 1 if interactions else 2)
        levels, coded = {}, {}
        for name in names:
            levels[name], coded[name] = _coded(cells[name])
        self.levels = levels[factors[0]]
        self.terms: dict[_Term, np.ndarray] = {
            term: _crossed(*(coded[name] for name in term)) for size in orders for term in combinations(factors, size)
        }
        self.blocks = coded[block] if block else np.empty((len(cells), 0))
        codes = pd.factorize(cells[block])[0] if block else np.zeros(len(cells), dtype=int)
        self.rows = [np.flatnonzero(codes == one) for one in np.unique(codes)]  # of each block
        self._fits: dict[tuple, tuple[float, int]] = {}

    @property
    def fixed(self) -> list[np.ndarray]:
        """The columns of ``score ~ factors + block``, the constant first."""
        return [np.ones((len(self.scores), 1)), *self.terms.values(), self.blocks]

    def less_the_blocks(self, columns: np.ndarray, own: Sequence[_Term]) -> tuple[np.ndarray, int]:
        """Return columns less what each block fits with a constant and the terms of ``own``, and the rank of that.

        Each block has coefficients of its own, so it is fitted alone: the model with the interactions of
        those terms and the blocks has thousands of columns for a large panel, and a block a few.
        """
        beside = np.hstack([np.ones((len(self.scores), 1)), *(self.terms[term] for term in own)])
        left, rank = columns.copy(), 0
        for rows in self.rows:
            basis = _basis(beside[rows], float(np.linalg.norm(beside[rows], axis=0).max()))
            left[rows] -= basis @ (basis.T @ left[rows])
            rank += basis.shape[1]
        return left, rank

    def _fit(self, terms: Sequence[_Term], own: Sequence[_Term] = ()) -> tuple[float, int]:
        """Return the residual sum of squares, and the rank, of a model with the blocks.

        ``terms`` have the same coefficients in every block, and those of ``own`` differ from block to block.
        """
        key = (tuple(terms), tuple(own))
        if key not in self._fits:
            columns = np.hstack([self.scores[:, None], *(self.terms[term] for term in terms)])
            left, rank = self.less_the_blocks(columns, own)
            basis = _basis(left[:, 1:], float(np.linalg.norm(columns[:, 1:], axis=0).max(initial=0.0)))
            residual = left[:, 0] - basis @ (basis.T @ left[:, 0])
            self._fits[key] = float(residual @ residual), rank + basis.shape[1]
        return self._fits[key]

    def _gain(self, less: tuple[float, int], more: tuple[float, int]) -> _Source:
        """Return what a model explains beside a smaller one."""
        return _Source(self._squares(less[0] - more[0]), more[1] - less[1])

    def _squares(self, found: float) -> float:
        """Return a sum of squares on the scale of a single score, and zero for the rounding error of a difference."""
        return self.repeats * found if found > 1e-12 * float(self.scores @ self.scores) else 0.0

    def _beside(self, term: _Term) -> list[_Term]:
        """Return the terms that do not hold ``term``: what else the blocks may disagree on."""
        return [name for name in self.terms if not set(term) <= set(name)]

    def own(self, term: _Term) -> list[_Term]:
        """Return the terms on which each block has an effect of its own, in the test of ``term``.

        They are all those that do not hold ``term``. Where a combination is missing, the disagreement of the blocks
        on a condition would otherwise pass for a difference between products. There are none where they leave
        nothing to test, as in a Latin square, or where the levels of a factor went to separate blocks.
        """
        beside, others = self._beside(term), [name for name in self.terms if name != term]
        tested = self._gain(self._fit(others, beside), self._fit([*self.terms], beside))
        return beside if tested.df > 0 and self.disagreement(term).df > 0 else []

    def disagreement(self, term: _Term) -> _Source:
        """Return the interaction of a term with the blocks, beside all else on which they disagree."""
        beside = self._beside(term)
        return self._gain(self._fit([*self.terms], beside), self._fit([*self.terms], [*beside, term]))

    def source(self, term: _Term) -> _Source:
        """Return the Type III row of a term, or of the block when the term is empty."""
        if not term:
            basis = _basis(np.hstack([np.ones((len(self.scores), 1)), *self.terms.values()]), np.sqrt(len(self.scores)))
            residual = self.scores - basis @ (basis.T @ self.scores)
            return self._gain((float(residual @ residual), basis.shape[1]), self._fit([*self.terms]))
        own = self.own(term) if self.block else []
        return self._gain(self._fit([name for name in self.terms if name != term], own), self._fit([*self.terms], own))

    def _left(self, own: list[_Term]) -> _Source:
        """Return what a model leaves of the scores that stand for the repeats."""
        squares, rank = self._fit([*self.terms], own)
        return _Source(self._squares(squares), len(self.scores) - rank)

    def residual(self) -> _Source:
        """Return what no row explains: the repeats and, where a disagreement is not a row of its own, that as well."""
        if self.within.df > 0 and self.factors in self.terms:
            return self.within
        left = self._left([] if self.block is None else [name for name in self.terms if name != self.factors])
        return _Source(left.sum_sq + self.within.sum_sq, left.df + self.within.df)

    def error(self, term: _Term) -> tuple[str, _Source]:
        """Return the error of the test of a term, or of the block when the term is empty: its name, and its row.

        It is the disagreement of the blocks on the term or, where that has no degrees of freedom of its own, all their
        disagreements pooled.
        """
        term = term or self.factors
        if self.block is None or (term not in self.terms and self.residual().df > 0):
            return "Residual", self.residual()
        if term not in self.terms:
            return f"(pooled):{self.block}", self._left([])
        found = self.disagreement(term)
        if found.df > 0 and self.own(term) == self._beside(term):
            whole = term == self.factors and self.within.df == 0
            return ("Residual" if whole else ":".join([*term, self.block])), found
        pooled = self._left([])
        alone = [name for name in self.terms if name != term and self.disagreement(name).df == pooled.df]
        return ":".join([*(alone[0] if alone else ["(pooled)"]), self.block]), pooled

    def untestable(self) -> set[_Term]:
        """Return the terms whose coefficients have no one value, because a combination of levels has no score.

        A term is testable when each of its coefficients has one least-squares value, whatever the
        other coefficients are. Where a combination is empty, the solver still returns a number, which
        is one of many that fit equally well.
        """
        exog = np.hstack(self.fixed)
        unique = np.linalg.pinv(exog) @ exog - np.eye(exog.shape[1])
        ends = np.cumsum([1, *(columns.shape[1] for columns in self.terms.values()), self.blocks.shape[1]])
        slices = dict(zip([*self.terms, ()], map(slice, ends[:-1], ends[1:]), strict=True))
        return {term for term, at in slices.items() if not np.allclose(unique[at], 0, atol=1e-8)}


def _check_columns(panel: pd.DataFrame, factors: Sequence[str], block: str | None) -> None:
    """Raise when the panel lacks a column that the call names."""
    missing = [c for c in [*factors, *([block] if block else []), "attribute", "score"] if c not in panel.columns]
    if missing:
        raise KeyError(f"panel is missing required column(s): {missing}")


def factorial_anova(
    panel: pd.DataFrame,
    *,
    factors: list[str],
    block: str | None = "panelist_id",
    interactions: bool = True,
) -> pd.DataFrame:
    """Type III factorial ANOVA of the panel scores, one model per attribute.

    Parameters
    ----------
    panel : pandas.DataFrame
        Descriptive-long panel data (columns ``attribute`` and ``score`` plus the
        factor and block columns named below).
    factors : list of str
        Column names of the fixed factors of interest (e.g.
        ``["formulation", "condition"]``). With more than one factor and
        ``interactions=True`` their full crossed model is fitted. The row of a
        factor is then still its main effect: its levels are compared on their
        averages over the levels of the other factors, each level counted equally.
    block : str or None
        Column treated as a blocking factor (default ``"panelist_id"``). Pass
        ``None`` for no block: every score is then independent of the others.
    interactions : bool
        Include the factor-by-factor interaction terms (default ``True``).

    Returns
    -------
    pandas.DataFrame
        One row per (attribute, source) with ``df``, ``sum_sq``, ``mean_sq``,
        ``F``, ``p_value``, ``error`` and ``note``. ``error`` names the row of the same
        attribute whose mean square the test divides by. For a term that is its
        interaction with the block, such as ``formulation:panelist_id``: how much the
        panelists disagree on it, beside all else on which they disagree. Where the design
        leaves that nothing (a Latin square, or products that went to separate panelists),
        it is all their disagreements pooled, in a row ``(pooled):panelist_id`` or in the
        one row that holds them all. For the term of all the factors together, when no
        panelist scored a combination twice, that is the ``Residual`` row. The block
        is tested against the disagreement on the whole combination. ``Residual``
        otherwise holds the repeats of a score, which test nothing here.

        An attribute whose model cannot be fitted (too few observations, a singular
        design) yields a single ``source="(model failed)"`` row rather than
        aborting the sweep. A term that the scores cannot test, because a
        combination of its levels has no score, has NaN in every column and the
        reason in ``note``. Where the empty combination is one of factors, their
        interaction is tested on the degrees of freedom that are left, and ``note``
        says so, and ``interactions=False`` can still test the main effects; it does
        not help a factor confounded with the block, such as one whose levels went
        to separate panelists.

    Notes
    -----
    With a complete panel these are the exact tests of a repeated-measures analysis
    of variance. Where panelists missed combinations, each row is adjusted for the other
    terms and for the panelists' disagreement on them. The mean squares then no longer have
    quite the same expectation, also where some combinations were repeated more than others, and the
    tests are approximate.

    Examples
    --------
    >>> factorial_anova(panel, factors=["formulation", "condition"]).head()
    """
    _check_columns(panel, factors, block)
    rows: list[dict[str, Any]] = []
    for attribute in sorted(panel["attribute"].unique()):
        sub = panel[panel["attribute"] == attribute]
        try:
            found = _anova_rows(_Model(sub, factors, block, interactions=interactions))
        except Exception as exc:  # noqa: BLE001 - degenerate design should not abort the sweep
            found = [_row("(model failed)", None, note=(str(exc).splitlines() or [type(exc).__name__])[0][:120])]
        rows.extend({"attribute": str(attribute)} | row for row in found)
    return pd.DataFrame(rows)


def _row(
    source: str, found: _Source | None, error: tuple[str, _Source] | None = None, note: str = ""
) -> dict[str, Any]:
    """Return one row of the ANOVA table; ``found`` is None where there is nothing to report."""
    nan = float("nan")
    row = dict.fromkeys(("df", "sum_sq", "mean_sq", "F", "p_value"), nan)
    if found is not None:
        row |= {"df": float(found.df), "sum_sq": found.sum_sq, "mean_sq": found.mean_sq}
    if found is not None and error is not None:
        if found.df > 0 and error[1].df > 0 and error[1].mean_sq > 0:
            row["F"] = found.mean_sq / error[1].mean_sq
            row["p_value"] = float(f_dist.sf(row["F"], found.df, error[1].df))
        elif not note:
            note = f"Not tested: {error[0]} leaves no error to test against."
    return {"source": source} | row | {"error": error[0] if error else "", "note": note}


def _anova_rows(model: _Model) -> list[dict[str, Any]]:
    """Return the rows of one attribute: the terms with the block after the main effects, then the errors."""
    untestable = model.untestable()
    order: list[_Term] = [term for term in model.terms if len(term) == 1]
    order += [()] if model.block else []
    order += [term for term in model.terms if len(term) > 1]
    rows: list[dict[str, Any]] = []
    errors: dict[str, _Source] = {}
    for term in order:
        name = ":".join(term) if term else str(model.block)
        found, error = model.source(term), model.error(term)
        errors[error[0]] = error[1]
        if term not in untestable:
            rows.append(_row(name, found, error))
        elif len(term) > 1 and found.df > 0 and not any(set(term) < set(other) for other in model.terms):
            part = f"on {found.df} of its {model.terms[term].shape[1]} degrees of freedom"
            rows.append(_row(name, found, error, f"Tested {part}: a combination of the levels has no score."))
        else:
            rows.append(_row(name, None, note="Not testable: a combination of the levels in the model has no score."))
    errors.pop("Residual", None)
    return [*rows, *(_row(name, found) for name, found in errors.items()), _row("Residual", model.residual())]


def _warn_left_out(table: str, attribute: object, why: str) -> None:
    """Warn that ``table`` has no row for an attribute."""
    warnings.warn(
        f"{table} leaves out the attribute {str(attribute)!r}: {why}.",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )


@dataclass
class LevelMeans:
    """The means of the levels of a factor, adjusted for the block and for the other factors."""

    means: pd.Series
    unscaled: np.ndarray  # their covariance matrix, for an error mean square of one
    separable: np.ndarray  # for each pair of levels, whether the scores can tell them apart
    error: _Source  # the disagreement of the blocks on the factor, for one score of each

    @property
    def covariance(self) -> np.ndarray:
        """The covariance matrix of the means."""
        return self.error.mean_sq * self.unscaled


def adjusted_means(sub: pd.DataFrame, factor: str, block: str | None, averaged_over: Sequence[str] = ()) -> LevelMeans:
    """Return the least-squares means of the levels of ``factor``, adjusted for ``block``.

    The mean of a level is its average over all the blocks, each counted once, whoever scored it, and over
    all the levels of the factors in ``averaged_over``, on which each block may have an effect of its own. Two
    levels that no chain of blocks connects cannot
    be separated: their difference is mixed with the difference between the blocks that scored them.
    Where a combination of the factors has no score, their effects are taken to add up.
    """
    factors = [factor, *averaged_over]
    scored = sub.dropna(subset=["score", *factors, *([block] if block else [])])[factors]
    complete = len(scored.drop_duplicates()) == np.prod([scored[name].nunique() for name in factors])
    model = _Model(sub, factors, block, interactions=bool(complete))
    n_levels = len(model.levels)
    # Each other column sums to zero over its levels, so the constant is the average of the means of the levels.
    centre = model.mean + float((np.linalg.pinv(np.hstack(model.fixed)) @ model.scores)[0])
    own = model.own((factor,)) if model.block else []
    exog, _ = model.less_the_blocks(np.hstack([*model.terms.values()]), own)
    inverse = np.linalg.pinv(exog, rcond=max(exog.shape) * np.finfo(float).eps * 10)
    wanted = np.zeros((n_levels, exog.shape[1]))
    wanted[:, : n_levels - 1] = np.vstack([np.eye(n_levels - 1), -np.ones(n_levels - 1)])
    # A difference has one least-squares value when it is a combination of the rows of the model.
    missed = wanted @ inverse @ exog - wanted
    separable = np.isclose(missed[:, None, :], missed[None, :, :], atol=1e-8).all(axis=2)
    weights = wanted @ inverse
    return LevelMeans(
        pd.Series(centre + weights @ model.scores, index=model.levels),
        weights @ weights.T / model.repeats,
        separable,
        model.error((factor,))[1],
    )


def _comparable(
    table: str, panel: pd.DataFrame, factor: str, block: str | None, averaged_over: Sequence[str]
) -> Iterator[tuple[str, LevelMeans]]:
    """Yield each attribute whose levels can be compared, with its means; warn of each that is left out."""
    for attribute in sorted(panel["attribute"].unique()):
        sub = panel[panel["attribute"] == attribute]
        n_levels = sub.dropna(subset=["score"])[factor].nunique()
        if n_levels < 2:
            _warn_left_out(table, attribute, f"it has scores for {n_levels} level(s) of {factor!r}, and 2 are needed")
            continue
        try:
            found = adjusted_means(sub, factor, block, averaged_over)
        except Exception as error:  # noqa: BLE001 - one attribute should not abort the sweep
            _warn_left_out(table, attribute, f"its fit failed ({type(error).__name__}: {error})")
            continue
        if found.error.mean_sq > 0:
            yield str(attribute), found
        else:  # no degrees of freedom, or every difference the same for every block
            _warn_left_out(table, attribute, "its scores leave no error to compare the levels against")


_TUKEY_COLUMNS = ["attribute", "group1", "group2", "meandiff", "se", "q_stat", "p_value", "ci_low", "ci_high", "reject"]
_DUNNETT_COLUMNS = ["attribute", "level", "control", "meandiff", "statistic", "p_value", "reject"]


def tukey_hsd(
    panel: pd.DataFrame,
    *,
    factor: str,
    block: str | None = "panelist_id",
    alpha: float = 0.05,
    averaged_over: Sequence[str] = (),
) -> pd.DataFrame:
    """All-pairwise Tukey HSD of ``factor`` levels, one comparison per attribute.

    The error is the disagreement of the blocks (the panelists) on the levels, as in
    :func:`factorial_anova`, and the critical value is from the studentized-range
    distribution. Scores that a panelist repeated are averaged first, so the differences between
    the panelists' levels are removed and a repeat does not pass for another panelist.
    The means compared are the least-squares means: each block counts
    once in every mean, so a panelist who scores high and missed one level does not
    lower that level. When every block scored every level the same number of
    times, they are the plain means. Unequal numbers of scores follow Tukey-Kramer.

    Parameters
    ----------
    panel : pandas.DataFrame
        Descriptive-long panel data.
    factor : str
        Column whose levels are compared all-pairwise.
    block : str or None
        Blocking column (default ``"panelist_id"``); ``None`` for no block.
    alpha : float
        Family-wise significance level (default ``0.05``).
    averaged_over : sequence of str
        The other factors of the design. A mean is then the average over their levels,
        each counted once, also where a panelist missed some of them (where a combination
        has no score from anyone, the effects of the factors are taken to add up). Without
        it, scores that differ in another factor are averaged as they stand.

    Returns
    -------
    pandas.DataFrame
        One row per (attribute, pair) with ``group1``, ``group2``, ``meandiff``
        (group1 minus group2, adjusted for the block), ``se``, ``q_stat``,
        ``p_value``, the ``(ci_low, ci_high)`` simultaneous interval and
        ``reject``. The numbers are NaN, and ``reject`` is False, for two levels
        that no chain of blocks connects (one group of panelists scored one, and
        another group the other): their difference cannot be told from the
        difference between the panelists. An attribute that cannot be compared has no
        row, and a ``UserWarning`` names it and says why.
    """
    _check_columns(panel, [factor, *averaged_over], block)
    rows: list[dict[str, Any]] = []
    for attribute, found in _comparable("tukey_hsd", panel, factor, block, averaged_over):
        means, covariance, df_err = found.means, found.covariance, found.error.df
        n_levels = len(means)
        q_crit = float(studentized_range.ppf(1.0 - alpha, n_levels, df_err))
        for i, j in combinations(range(n_levels), 2):
            variance = covariance[i, i] + covariance[j, j] - 2.0 * covariance[i, j]
            se = float(np.sqrt(variance / 2.0)) if found.separable[i, j] else float("nan")
            diff = float(means.iloc[i] - means.iloc[j]) if found.separable[i, j] else float("nan")
            q_stat = abs(diff) / se if se > 0 else float("nan")
            p_value = float(studentized_range.sf(q_stat, n_levels, df_err)) if se > 0 else float("nan")
            half = q_crit * se
            rows.append(
                {
                    "attribute": attribute,
                    "group1": str(means.index[i]),
                    "group2": str(means.index[j]),
                    "meandiff": diff,
                    "se": se,
                    "q_stat": q_stat,
                    "p_value": p_value,
                    "ci_low": diff - half,
                    "ci_high": diff + half,
                    "reject": bool(p_value < alpha),
                }
            )
    return pd.DataFrame(rows, columns=_TUKEY_COLUMNS)


def dunnett_vs_control(
    panel: pd.DataFrame,
    *,
    factor: str,
    control: str,
    block: str | None = "panelist_id",
    alpha: float = 0.05,
    averaged_over: Sequence[str] = (),
    random_state: int | np.random.Generator | None = 0,
) -> pd.DataFrame:
    """Dunnett's two-sided test of every ``factor`` level against ``control``.

    Controls the family-wise error for the many-treatments-vs-one-control family,
    with the multivariate t distribution of the comparisons. It compares the means that
    :func:`tukey_hsd` compares, on the same error. Without a block it is the test of
    :func:`scipy.stats.dunnett`.

    Parameters
    ----------
    panel : pandas.DataFrame
        Descriptive-long panel data.
    factor : str
        Column whose levels are compared to the control.
    control : str
        The level of ``factor`` used as the reference.
    block : str or None
        Blocking column (default ``"panelist_id"``); ``None`` for no block, when
        every score is independent of the others.
    alpha : float
        Significance level (default ``0.05``).
    averaged_over : sequence of str
        As for :func:`tukey_hsd`.
    random_state : int, numpy.random.Generator or None
        Seed for the p-values, which SciPy integrates by a randomized rule: another
        seed moves them by about 0.0001. The default of 0 gives the same p-values in
        every call; ``None`` draws a fresh seed each time.

    Returns
    -------
    pandas.DataFrame
        One row per (attribute, level) for every non-control level, with
        ``meandiff`` (level minus control), ``statistic``, ``p_value`` and
        ``reject``. The numbers are NaN, and ``reject`` is False, for a level that no
        chain of blocks connects to the control. An attribute that cannot be compared has
        no row, and a ``UserWarning`` names it and says why.
    """
    _check_columns(panel, [factor, *averaged_over], block)
    rng = check_random_state(random_state)
    rows: list[dict[str, Any]] = []
    for attribute, found in _comparable("dunnett_vs_control", panel, factor, block, averaged_over):
        levels = list(found.means.index)
        if control not in levels:
            _warn_left_out("dunnett_vs_control", attribute, f"it has no score for the control {control!r}")
            continue
        at = levels.index(control)
        others = [i for i in range(len(levels)) if i != at]
        joined = [i for i in others if found.separable[i, at]]
        less_control = np.eye(len(levels)) - np.eye(len(levels))[at]
        covariance = less_control @ found.covariance @ less_control.T
        statistics = (less_control @ found.means.to_numpy()) / np.sqrt(
            np.where(np.arange(len(levels)) == at, 1.0, np.diag(covariance))
        )
        p_values = dict(
            zip(joined, _p_of_the_largest(statistics, covariance, joined, found.error.df, rng), strict=True)
        )
        for i in others:
            p_value = p_values.get(i, float("nan"))
            rows.append(
                {
                    "attribute": attribute,
                    "level": str(levels[i]),
                    "control": str(control),
                    "meandiff": float(found.means.iloc[i] - found.means.iloc[at]) if i in p_values else float("nan"),
                    "statistic": float(statistics[i]) if i in p_values else float("nan"),
                    "p_value": p_value,
                    "reject": bool(p_value < alpha),
                }
            )
    return pd.DataFrame(rows, columns=_DUNNETT_COLUMNS)


def _p_of_the_largest(
    statistics: np.ndarray, covariance: np.ndarray, chosen: list[int], df: int, rng: np.random.Generator
) -> list[float]:
    """Return, for each chosen comparison, the chance that the largest of them all is as large in size."""
    if len(chosen) < 2:
        return [2 * float(t_dist.sf(abs(statistics[i]), df)) for i in chosen]
    spread = np.sqrt(np.diag(covariance)[chosen])
    joint = multivariate_t(shape=covariance[np.ix_(chosen, chosen)] / np.outer(spread, spread), df=df, seed=rng)
    limits = [np.full(len(chosen), abs(statistics[i])) for i in chosen]
    return [float(np.clip(1 - joint.cdf(limit, lower_limit=-limit), 0, 1)) for limit in limits]


def _compact_letter_display(levels_by_mean: list[str], sig_pairs: set[frozenset[str]]) -> dict[str, str]:
    """Map each level to a letter string (Piepho 2004 insert-and-absorb).

    ``levels_by_mean`` is ordered by descending mean so the first letter tends to
    mark the highest group. ``sig_pairs`` holds the frozenset ``{a, b}`` for every
    pair judged significantly different. Levels sharing a letter are not separable.
    """
    columns: list[set[str]] = [set(levels_by_mean)]
    for pair in sig_pairs:
        a, b = tuple(pair)
        rebuilt: list[set[str]] = []
        for col in columns:
            if a in col and b in col:
                rebuilt.append(col - {a})
                rebuilt.append(col - {b})
            else:
                rebuilt.append(col)
        # Absorb: drop empties and any column that is a subset of another.
        rebuilt = [c for c in rebuilt if c]
        keep: list[set[str]] = []
        for col in rebuilt:
            if any(col < other for other in rebuilt if col is not other) or any(col == other for other in keep):
                continue
            keep.append(col)
        columns = keep

    # Order columns by the position of their highest-mean member, then letter them.
    order = {lvl: i for i, lvl in enumerate(levels_by_mean)}
    columns.sort(key=lambda col: min(order[lvl] for lvl in col))
    letters: dict[str, list[str]] = {lvl: [] for lvl in levels_by_mean}
    for idx, col in enumerate(columns):
        tag = chr(ord("a") + idx) if idx < 26 else f"({idx + 1})"
        for lvl in col:
            letters[lvl].append(tag)
    return {lvl: "".join(tags) for lvl, tags in letters.items()}


def _letters_table(tukey: pd.DataFrame, means: pd.DataFrame, factor: str, alpha: float) -> pd.DataFrame:
    """Build the compact-letter-display table from a Tukey frame and level means."""
    rows: list[dict[str, Any]] = []
    for attribute, grp in means.groupby("attribute", observed=True):
        ordered = list(grp.sort_values(["adjusted_mean", "mean"], ascending=False)[factor].astype(str))
        pairs = tukey[tukey["attribute"] == attribute]
        sig = {frozenset((str(r.group1), str(r.group2))) for r in pairs.itertuples() if bool(r.reject)}
        mapping = _compact_letter_display(ordered, sig)
        rows.extend({"attribute": str(attribute), factor: lvl, "letters": mapping.get(lvl, "")} for lvl in ordered)
    return pd.DataFrame(rows)


def panelist_interval(sub: pd.DataFrame, block: str | None, conf_level: float) -> tuple[float, float]:
    """Return the mean of these scores over the blocks, and half the width of its interval: NaN from fewer than two.

    Each block is one observation, the mean of its scores: panelists differ more from one another than from
    themselves, and a score repeated is no second panelist.
    """
    scores = sub["score"].astype(float)
    each = (scores.groupby(sub[block], observed=True).mean() if block else scores).dropna()
    half = t_dist.ppf((1 + conf_level) / 2, len(each) - 1) * each.std(ddof=1) / np.sqrt(len(each))
    return float(each.mean()), float(half) if len(each) > 1 else float("nan")


def _means_table(
    panel: pd.DataFrame, factor: str, block: str | None, conf_level: float, averaged_over: Sequence[str]
) -> pd.DataFrame:
    """Per (attribute, level) mean with a confidence interval, block-adjusted mean and count."""
    rows: list[dict[str, Any]] = []
    nan = float("nan")
    for attribute, of_attribute in panel.groupby("attribute", observed=True):
        scored = of_attribute.dropna(subset=["score"])
        try:
            found = adjusted_means(scored, factor, block, averaged_over)
            adjusted = found.means.to_dict() if found.separable.all() else {}
        except ValueError:  # no score, or a word among them: the comparisons name the attribute
            adjusted = {}
        for level, grp in of_attribute.groupby(factor, observed=True):
            known = grp.dropna(subset=["score"])
            try:
                center, half = panelist_interval(known, block, conf_level)
            except ValueError:
                half = center = nan
            rows.append(
                {
                    "attribute": str(attribute),
                    factor: str(level),
                    "mean": center,
                    "ci_low": center - half,
                    "ci_high": center + half,
                    "adjusted_mean": float(adjusted.get(level, nan)),
                    "n": len(known),
                }
            )
    return pd.DataFrame(rows)


def compare_products(  # noqa: PLR0913
    panel: pd.DataFrame,
    *,
    factors: list[str],
    block: str | None = "panelist_id",
    primary: str | None = None,
    within: str | None = None,
    control: str | None = None,
    interactions: bool = True,
    alpha: float = 0.05,
    conf_level: float = 0.95,
    random_state: int | np.random.Generator | None = 0,
) -> ComparisonResult:
    """Compare product treatments per attribute: ANOVA plus post-hoc contrasts.

    Fits the factorial ANOVA over ``factors`` (with a blocking factor), then runs
    all-pairwise Tukey HSD and, when ``control`` is given, Dunnett vs the control,
    on the ``primary`` factor. When ``within`` is set the post-hoc tests are run
    as *simple effects* separately within each level of that factor (e.g. compare
    formulations within each aging condition), which is the right follow-up once
    the ``primary x within`` interaction is significant.

    Parameters
    ----------
    panel : pandas.DataFrame
        Descriptive-long panel data.
    factors : list of str
        Fixed factors for the ANOVA (e.g. ``["formulation", "condition"]``).
    block : str or None
        Blocking column (default ``"panelist_id"``).
    primary : str or None
        Factor whose levels the post-hoc tests compare. Defaults to
        ``factors[0]``.
    within : str or None
        If given, run the post-hoc tests separately within each level of this
        factor (simple effects). If ``None``, they compare averages over the levels of
        the other factors.
    control : str or None
        Level of ``primary`` used as the Dunnett reference. If ``None``, the
        Dunnett table is empty.
    interactions : bool
        Include interaction terms in the ANOVA (default ``True``).
    alpha : float
        Post-hoc significance level (default ``0.05``).
    conf_level : float
        Confidence level for the reported means (default ``0.95``).
    random_state : int, numpy.random.Generator or None
        Seed for Dunnett's p-values (see :func:`dunnett_vs_control`).

    Returns
    -------
    ComparisonResult
        The ANOVA table, Tukey and Dunnett contrasts, compact-letter display and
        per-level means; see the class docstring.

    Examples
    --------
    >>> res = compare_products(
    ...     panel, factors=["formulation", "condition"], within="condition", control="Control"
    ... )
    >>> res.letters.query("condition == 'REF'").head()
    """
    _check_probability("conf_level", conf_level)
    primary = primary or factors[0]
    stratum_col = within or "stratum"
    others = [name for name in factors if name not in (primary, within)]
    anova = factorial_anova(panel, factors=factors, block=block, interactions=interactions)

    strata = [None] if within is None else sorted(panel[within].dropna().unique())
    tukey_frames: list[pd.DataFrame] = []
    dunnett_frames: list[pd.DataFrame] = []
    letter_frames: list[pd.DataFrame] = []
    means_frames: list[pd.DataFrame] = []
    for stratum in strata:
        sub = panel if stratum is None else panel[panel[within] == stratum]
        label = "all" if stratum is None else str(stratum)

        means = _means_table(sub, primary, block, conf_level, others)
        tukey = tukey_hsd(sub, factor=primary, block=block, alpha=alpha, averaged_over=others)
        letters = _letters_table(tukey, means, primary, alpha)
        for frame in (means, tukey, letters):
            frame.insert(0, stratum_col, label)
        means_frames.append(means)
        tukey_frames.append(tukey)
        letter_frames.append(letters)

        if control is not None:
            dunnett = dunnett_vs_control(
                sub,
                factor=primary,
                control=control,
                block=block,
                alpha=alpha,
                averaged_over=others,
                random_state=random_state,
            )
            dunnett.insert(0, stratum_col, label)
            dunnett_frames.append(dunnett)

    def joined(frames: list[pd.DataFrame], columns: Sequence[str] = ()) -> pd.DataFrame:
        """Join the strata; an empty one would turn the numbers of the others into objects."""
        filled = [frame for frame in frames if len(frame)]
        return pd.concat(filled, ignore_index=True) if filled else pd.DataFrame(columns=[stratum_col, *columns])

    return ComparisonResult(
        anova=anova,
        tukey=joined(tukey_frames, _TUKEY_COLUMNS),
        dunnett=joined(dunnett_frames, _DUNNETT_COLUMNS),
        letters=joined(letter_frames, ("attribute", primary, "letters")),
        means=joined(means_frames),
        config={
            "factors": list(factors),
            "block": block,
            "primary": primary,
            "within": within,
            "control": control,
            "interactions": interactions,
            "alpha": alpha,
            "conf_level": conf_level,
        },
    )
