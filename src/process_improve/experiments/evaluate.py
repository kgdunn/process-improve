# (c) Kevin Dunn. MIT License.

"""Design evaluation: quality metrics for experimental designs.

Provides :func:`evaluate_design`, which computes properties and quality metrics
of an existing design matrix.  Supported metrics include efficiency values
(D/I/G), prediction variance, VIF, condition number, power analysis, alias
structure, confounding, resolution, defining relation, clear effects, minimum
aberration, moment aberration, and degrees of freedom.

Example
-------
>>> from process_improve.experiments import evaluate_design, generate_design, Factor
>>> factors = [Factor(name="A", low=0, high=10), Factor(name="B", low=0, high=10)]
>>> result = generate_design(factors, design_type="full_factorial", n_center_points=0)
>>> metrics = evaluate_design(result, model="interactions", metric=["d_efficiency", "vif"])
"""

from __future__ import annotations

import ast
import contextlib
import functools
import itertools
import logging
import math
import operator
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from patsy import (
    INTERCEPT,
    ContrastMatrix,
    EvalFactor,
    ModelDesc,
    Sum,
    Term,
    Treatment,
    build_design_matrices,
    dmatrix,
)
from patsy import categorical as patsy_categorical
from patsy.design_info import DesignInfo
from scipy import stats

from process_improve._linalg import DEFAULT_RTOL, is_singular, relative_tolerance, safe_inverse
from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.experiments._criterion_report import QUADRATURE_MOST_POINTS, crossed_rule
from process_improve.experiments._expression_text import refuse_unreadable
from process_improve.experiments._formula import (
    UnsafeFormulaError,
    block_levels,
    check_term_count,
    named_levels,
    one_line,
    pairwise_rhs,
    real_names,
    stand_ins_for,
    validate_contrast_levels,
    validate_formula_is_safe,
    validate_identifiers_are_safe,
    with_stand_ins,
)
from process_improve.experiments._moment_aberration import NotTwoLevelError, moment_aberration
from process_improve.experiments._planned_error import PlannedError, SharedRuns
from process_improve.experiments._polytope_quadrature import box_rule
from process_improve.experiments._words import MAX_RELATION_WORDS, codeword_weights, joined, words_of_length
from process_improve.experiments.designs_mixture_constrained import SCHEFFE_MODELS, scheffe_formula_rhs, scheffe_model
from process_improve.experiments.designs_mixture_of_mixtures import (
    blending_products,
    component_groups,
    crossed_scheffe_model,
    group_totals,
    names_crossed_model,
)
from process_improve.experiments.designs_mixture_process import ReducedRank, category_levels, mixture_process_model
from process_improve.experiments.designs_three_level import MODULUS
from process_improve.experiments.designs_utils import (
    BLEND_SUM_TOLERANCE,
    RESERVED_COLUMN_NAMES,
    WHOLE_PLOT_COL,
    orthogonal_contrasts,
)
from process_improve.experiments.factor import DesignResult, Factor, FactorType
from process_improve.experiments.region import DesignRegion
from process_improve.experiments.true_process import _canonical

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal context shared across metric computations
# ---------------------------------------------------------------------------


@dataclass
class _EvalRequest:
    """Caller-supplied evaluation request.

    Bundles every piece of metric-independent input so
    :func:`_build_context` can accept a single dataclass instead of
    nine positional / keyword arguments (ENG-25 / #307: removes one
    ``noqa: PLR0913``).
    """

    design_df: pd.DataFrame
    factor_names: list[str]
    model: str | None
    generators: list[str] | None
    defining_relation: list[str] | None
    resolution: int | None
    effect_size: float | None
    alpha: float
    sigma: float | None
    region: str | DesignRegion | pd.DataFrame = "cuboidal"
    n_samples: int = 100_000
    include_vertices: bool = True
    random_state: int | np.random.Generator | None = 42
    fds_resolution: int | None = None
    design_type: str | None = None
    categorical_coding: str = "effect"
    integration: str = "sample"
    max_search: str = "sample"
    # each random effect's group labels, one array per run, and its variance over the run variance (GLS)
    random_effects: dict[str, tuple[np.ndarray, float]] | None = None
    alias_terms: str = "interactions"  # the terms outside the model the alias matrix is worked against
    max_alias_order: int = 3  # the most factors in an interaction an alias chain lists
    block_labels: np.ndarray | None = None  # each run's fixed block, when the design has two or more
    sigma_known: bool = False  # the analysis will be given sigma: a coefficient's test reads the normal, not the t
    target_power: float = 0.8  # the power replicates_for_power asks each test to reach


@dataclass
class _EvalContext:
    """Shared evaluation context, computed once and reused by all metrics."""

    X: np.ndarray
    column_names: list[str]
    factor_names: list[str]
    design_df: pd.DataFrame
    design_info: DesignInfo  # patsy DesignInfo of the fitted model matrix
    N: int
    p: int
    XtX: np.ndarray
    XtX_inv: np.ndarray | None  # None when X'X is singular
    is_singular: bool  # XtX_inv is None: X lacks full rank, or X'X has no inverse in double precision
    rank: int  # of X, decided with each column scaled to unit length
    generators: list[str] | None
    defining_relation: list[str] | None
    resolution: int | None
    effect_size: float | None
    alpha: float
    sigma: float | None
    region: str | DesignRegion | pd.DataFrame = "cuboidal"  # a DataFrame: the candidate points themselves
    n_samples: int = 100_000
    include_vertices: bool = True
    random_state: int | np.random.Generator | None = 42
    fds_resolution: int | None = None
    design_type: str | None = None
    is_scheffe: bool = False  # a Scheffé mixture model, or a crossed one (no intercept; blending terms)
    blending_terms: frozenset[str] = frozenset()  # the linear blending terms of a mixture or mixture-process model
    reduced_rank: bool = False  # every categorical in L - 1 columns: a mixture-process model has no intercept
    categorical_coding: str = "effect"
    integration: str = "sample"  # the region average: "sample" or "exact" (quadrature over the cube)
    max_search: str = "sample"  # the region maximum: "sample" or "optimize" (a local search from the best points)
    alias_terms: str = "interactions"  # "interactions", or "quadratic" for the squares too
    max_alias_order: int = 3  # the most factors in an interaction an alias chain lists
    random_effects: dict[str, tuple[np.ndarray, float]] | None = None  # each effect's group labels and variance ratio
    # the model columns kept when the region's rules leave some inestimable (None keeps all), and those lost
    kept_columns: np.ndarray | None = None
    lost_columns: list[str] | None = None
    block_labels: np.ndarray | None = None  # each run's fixed block, when the design has two or more
    sigma_known: bool = False  # the analysis will be given sigma: a coefficient's test reads the normal, not the t
    target_power: float = 0.8  # the power replicates_for_power asks each test to reach

    def error_df(self, df_resid: float) -> float:
        """Return the degrees of freedom of a test's error: infinite when sigma is known, else *df_resid*."""
        return math.inf if self.sigma_known else df_resid

    @functools.cached_property
    def shared_runs(self) -> SharedRuns | None:
        """The random effects that the runs share; None when the runs are independent."""
        effects = self.random_effects or {}
        return SharedRuns(self.N, effects) if any(ratio > 0 for _, ratio in effects.values()) else None

    @functools.cached_property
    def planned_error(self) -> PlannedError | None:
        """The error of each test of the model when the runs share random effects; None when they are independent."""
        if self.shared_runs is None:
            return None
        blocks = [n for term, n in self._term_columns().items() if term in {"Block", "C(Block)"}]
        own = [i for i, name in enumerate(self.column_names) if name in itertools.chain(*blocks)]
        # Each copy has a mean of its own too, whether the model names it or its terms add up to it, as a blend's do
        return PlannedError(
            self.shared_runs, self.X, np.column_stack([np.ones(self.N), self.X[:, own]]) if blocks else None
        )

    def _term_columns(self) -> dict[str, list[str]]:
        return {term: self.design_info.column_names[at] for term, at in self.design_info.term_name_slices.items()}

    def test_df(self, index: list[int], copies: np.ndarray | None = None) -> np.ndarray:
        """Return the error's degrees of freedom in the test that these coefficients are zero, for copies of the design.

        The residual's, or those of the test's own stratum when the runs share random effects
        (:class:`~process_improve.experiments._planned_error.PlannedError`).
        """
        copies = np.ones(1) if copies is None else copies
        if self.planned_error is None:
            return (copies * self.N - self.p - (copies - 1) * _fixed_blocks(self)).astype(float)
        return self.planned_error.df(np.eye(self.p)[index], copies)

    def column_df(self, matrix: np.ndarray) -> np.ndarray:
        """Return the degrees of freedom of the error that tests each coefficient of a model with this matrix."""
        n, p = matrix.shape
        if self.shared_runs is None or self.sigma_known or n <= p or is_singular(self.information(matrix)):
            return np.full(p, self.error_df(n - p), dtype=float)
        error = PlannedError(self.shared_runs, matrix)
        return np.array([error.df(row[None])[0] for row in np.eye(p)])

    @property
    def no_fit_note(self) -> str:
        """Say why a metric read from the coefficients' variances has no value, when ``is_singular``."""
        if self.rank < self.p:
            return "Design is rank-deficient for the specified model."
        return (
            "The model's columns are so nearly collinear that no digit is left in the variances of its coefficients "
            "(see condition_number)."
        )

    def information(self, X: np.ndarray) -> np.ndarray:
        """Return ``X'X``, or ``X' V^-1 X`` when the runs share random effects (:func:`_random_effects_information`)."""
        return X.T @ X if not self.random_effects else _random_effects_information(X, self.random_effects)

    def log_determinant(self) -> float:
        """Return the natural log of the determinant of the information matrix, of a model the design can fit.

        With ``X = QR`` it is that of ``R' (Q' V^-1 Q) R``, a product free of the units of the columns. The determinant
        of ``X'X`` itself loses half of the digits, and for nearly collinear columns rounding can turn its sign.
        """
        q, r = np.linalg.qr(self.X)
        return float(2 * np.log(np.abs(np.diag(r))).sum() + np.linalg.slogdet(self.information(q))[1])

    @property
    def patsy_data(self) -> dict[str, Any] | pd.DataFrame:
        """The design as patsy reads it: each categorical column carries its contrast."""
        return _patsy_data(self.design_df, self.categorical_coding, self.reduced_rank)

    def model_rows(self, points: pd.DataFrame) -> np.ndarray:
        """Expand factor-space points (one column per factor) into the model's columns, as ``X`` holds them."""
        (expanded,) = build_design_matrices([self.design_info], points[self.factor_names], return_type="matrix")
        rows = np.asarray(expanded, dtype=float)
        return rows if self.kept_columns is None else rows[:, self.kept_columns]


# ---------------------------------------------------------------------------
# Model matrix construction
# ---------------------------------------------------------------------------

_ROMAN_DIGITS = ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))


def _roman(n: int) -> str:
    """Write a design resolution as a Roman numeral (``2 -> "II"``, ``12 -> "XII"``)."""
    if n < 1:
        return str(n)
    out = ""
    for value, digits in _ROMAN_DIGITS:
        count, n = divmod(n, value)
        out += digits * count
    return out


#: Codings for a categorical (label) factor; see ``categorical_coding`` in :func:`evaluate_design`.
CATEGORICAL_CODINGS = ("effect", "treatment", "orthogonal")

#: The metrics that describe a fitted model's coefficients, so they keep the coding the model is fitted
#: in (effect coding) when ``categorical_coding`` is left to its default; the others describe the design.
_FITTED_CODING_METRICS = frozenset({"power", "replicates_for_power", "vif"})

#: The metrics taken over the region.
_REGION_METRICS = frozenset({"average_prediction_variance", "g_efficiency", "fds"})

#: The models named in place of a formula.
_NAMED_MODELS = ("main_effects", "interactions", "quadratic", *SCHEFFE_MODELS)


class _Orthogonal:
    """Orthogonal contrasts for a categorical factor of three or more levels.

    The effect-coding (``Sum``) columns, each with the last level at -1, are made orthogonal
    in order by Gram-Schmidt, and each is scaled so its squares over the ``L`` levels sum to
    ``L``. A design that runs every level equally often then has ``X'X = N I`` in the
    factor's columns: the ideal design that D-, A- and estimation efficiency are measured
    against, so such a design scores 100. The columns are contrasts, not levels, and are
    named ``[O.1]``, ``[O.2]``, ...
    """

    def code_without_intercept(self, levels: list) -> ContrastMatrix:
        """Return the ``L - 1`` orthogonal contrast columns, the ones the design searches use."""
        return ContrastMatrix(orthogonal_contrasts(len(levels)), [f"[O.{j}]" for j in range(1, len(levels))])

    def code_with_intercept(self, levels: list) -> ContrastMatrix:
        """Return the full-rank coding a model without an intercept needs: a constant column, then the contrasts."""
        contrasts = self.code_without_intercept(levels)
        return ContrastMatrix(
            np.column_stack([np.ones(len(levels)), contrasts.matrix]), ["[mean]", *contrasts.column_suffixes]
        )


def _patsy_data(
    design_df: pd.DataFrame, categorical_coding: str, reduced_rank: bool = False
) -> dict[str, Any] | pd.DataFrame:
    """Return the data handed to patsy, each categorical (label) column carrying its contrast.

    With ``"effect"`` coding a categorical column gets patsy's ``Sum`` contrast: a
    two-level factor is coded -1 for its first level (in sorted order) and +1 for its
    second (``Sum(omit=0)``), and a factor with more levels has the last level at -1 in
    every column. A ``Block`` column gets plain ``Sum``, as ``analyze_experiment`` codes
    blocks. The contrast travels with the data, not the formula, so the column names
    read ``C[S.y]`` and ``A:C[S.y]``, and a formula that names a contrast itself
    (``C(cat, Treatment)``) overrides it. ``"treatment"`` returns the data unchanged, so
    patsy's default treatment (0/1) coding applies. ``"orthogonal"`` codes a factor of
    three or more levels by :class:`_Orthogonal` and a two-level factor as ``"effect"`` does
    (for two levels the two codings are the same).

    With ``reduced_rank`` (a mixture-process model, which has no intercept) every contrast
    is wrapped in :class:`~process_improve.experiments.designs_mixture_process.ReducedRank`,
    so a categorical factor takes ``L - 1`` columns in every term it appears in.
    """
    if categorical_coding not in CATEGORICAL_CODINGS:
        raise ValueError(
            f"categorical_coding must be one of {', '.join(map(repr, CATEGORICAL_CODINGS))}; "
            f"got {categorical_coding!r}."
        )
    labels = [str(name) for name, column in design_df.items() if not pd.api.types.is_numeric_dtype(column)]
    if not labels or (categorical_coding == "treatment" and not reduced_rank):
        return design_df
    data: dict[str, Any] = {str(name): column for name, column in design_df.items()}
    for name in labels:
        column = design_df[name]
        n_levels = len(column.cat.categories) if isinstance(column.dtype, pd.CategoricalDtype) else column.nunique()
        contrast: Any
        if categorical_coding == "treatment":
            contrast = Treatment()
        elif categorical_coding == "orthogonal" and n_levels > 2:
            contrast = _Orthogonal()
        else:
            contrast = Sum(omit=0) if n_levels == 2 and name != "Block" else Sum()
        if reduced_rank:
            contrast = ReducedRank(contrast)
        data[name] = patsy_categorical.C(column, contrast)
    return data


def _build_model_matrix(
    design_df: pd.DataFrame,
    model: str | None,
    factor_names: list[str],
    categorical_coding: str = "effect",
    reduced_rank: bool = False,
) -> tuple[np.ndarray, list[str], DesignInfo]:
    """Build the expanded model matrix *X* using patsy.

    Parameters
    ----------
    design_df : DataFrame
        Design matrix with one column per factor (coded units).
    model : str or None
        ``"main_effects"``, ``"interactions"``, ``"quadratic"``, an explicit
        patsy formula, or *None* (defaults to ``"interactions"``).
    factor_names : list[str]
        Ordered factor names.
    categorical_coding : {"effect", "treatment", "orthogonal"}
        How a categorical (label) column is coded; see :func:`_patsy_data`.
    reduced_rank : bool
        Code every categorical factor in ``L - 1`` columns, as a model without an
        intercept needs; see :func:`_patsy_data`.

    Returns
    -------
    X : ndarray of shape (N, p)
        The model matrix including the intercept column.
    column_names : list[str]
        Human-readable names for each column of *X*.
    design_info : patsy.DesignInfo
        The patsy design info describing the expansion.  Pass it to
        :func:`patsy.build_design_matrices` to expand *new* factor-space points
        through the identical model (see :func:`_prediction_variance_of_frame`).
    """
    # Factor names are interpolated into the formula; reject non-identifiers.
    validate_identifiers_are_safe(factor_names)
    rhs = _model_rhs(design_df, model, factor_names)

    # Patsy evaluates each term as Python, so a custom ``model`` is a code-
    # execution vector. Permit only safe column arithmetic, with I()/Q() (SEC-14).
    validate_formula_is_safe(rhs, design_df.columns, allow_transforms=True)
    validate_contrast_levels(rhs, design_df)
    # A transform that is not defined at a run (I(A ** 0.5) at A = -1) must not drop the run unsaid.
    data = _patsy_data(design_df, categorical_coding, reduced_rank)
    with refuse_unreadable(rhs, UnsafeFormulaError):  # patsy's evaluator recurses once a term
        dm = dmatrix(rhs, data, NA_action="raise", return_type="dataframe")
    X = np.asarray(dm, dtype=float)
    column_names = list(dm.columns)
    return X, column_names, dm.design_info


def _model_rhs(design_df: pd.DataFrame, model: str | None, factor_names: list[str]) -> str:
    """Write the model as a patsy right-hand side: a model name as its terms, a formula without its response."""
    if model is None:
        model = "interactions"

    # A categorical factor is carried as a non-numeric (label) column; patsy
    # contrast-codes it (see _patsy_data), so it must NOT be manually expanded into
    # dummy columns by the caller (that is what creates singular within-factor
    # cross terms). Only quantitative factors get a pure-quadratic term - a
    # categorical has no square - so "quadratic" becomes a partial response
    # surface model when a categorical factor is present.
    numeric_factors = [f for f in factor_names if pd.api.types.is_numeric_dtype(design_df[f])]

    # Map shorthand names to patsy right-hand-side formulas
    joined = " + ".join(factor_names)
    if model == "main_effects":
        rhs = joined
    elif model == "interactions":
        rhs = pairwise_rhs(factor_names)
    elif model == "quadratic":
        squared = " + ".join(f"I({f} ** 2)" for f in numeric_factors)
        rhs = pairwise_rhs(factor_names) + (f" + {squared}" if squared else "")
    elif model in SCHEFFE_MODELS:
        rhs = scheffe_formula_rhs(factor_names, model)
    elif "~" in model:
        # Explicit formula with response side - strip LHS
        rhs = model.split("~", 1)[1].strip()
    elif re.fullmatch(r"[A-Za-z_]\w*", model) and model not in design_df.columns:  # "1" is a formula
        raise ValueError(
            f"model {model!r} is neither a named model ({', '.join(_NAMED_MODELS)}) nor a formula over the "
            f"design's columns {list(design_df.columns)}."
        )
    else:
        # Assume it is already a valid RHS formula
        rhs = model
    return one_line(rhs)


def _stand_in_factors(
    design_df: pd.DataFrame,
    factor_names: list[str],
    model: str | None,
    region: str | DesignRegion | pd.DataFrame,
    words: list[str],
) -> tuple[pd.DataFrame, list[str], str | None, str | DesignRegion | pd.DataFrame, dict[str, str]]:
    """Put each factor whose name the model calls under a stand-in name, so ``I`` and ``C`` are names a factor can have.

    A factor named ``I`` hides patsy's ``I()`` in every square term, and one named ``C`` hides
    ``C()`` (see :func:`~process_improve.experiments._formula.stand_ins_for`); the squares the alias
    matrix adds call ``I()`` as well. Returns the design, the factor names, the model and the
    region under the stand-ins, and each real name mapped to its stand-in, through which the
    results are read back (#986). ``words`` are the design's generators and defining relation.
    """
    squares = [f"I({name} ** 2)" for name in factor_names]
    stand_ins = stand_ins_for(" + ".join([_model_rhs(design_df, model, factor_names), *squares]), design_df.columns)
    if not stand_ins or words or isinstance(region, DesignRegion):
        # shortcut: the generators' words and a region's limits name the factors too, so such a design keeps
        # the refusal of a factor named I or C; rename those as well if one with such a factor is met.
        return design_df, factor_names, model, region, {}
    return (
        design_df.rename(columns=stand_ins),
        [stand_ins.get(name, name) for name in factor_names],
        with_stand_ins(model, stand_ins) if model else model,  # a model's name has no factor in it to rename
        region.rename(columns=stand_ins) if isinstance(region, pd.DataFrame) else region,
        stand_ins,
    )


def _unit_length_columns(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``X`` with each column scaled to unit length, and the lengths; a column of zeros stays as it is."""
    lengths = np.linalg.norm(X, axis=0)
    lengths = np.where(lengths > 0, lengths, 1.0)
    return X / lengths, lengths


def _random_effects_information(X: np.ndarray, random_effects: dict[str, tuple[np.ndarray, float]]) -> np.ndarray:
    """Return the generalized least squares information ``X' V^-1 X`` of runs that share random effects.

    ``V = I + sum_k eta_k Z_k Z_k'`` is the runs' covariance in units of the run variance, with
    ``Z_k`` the indicators of the groups of random effect ``k`` (the whole plots of a split-plot
    design, the rows and the columns of a two-way split-plot design) and ``eta_k`` its variance
    over the run variance. With ``Z = [Z_1 ... Z_K]`` and ``D`` the diagonal of the ``eta_k``,
    Woodbury's identity gives ``V^-1 = I - Z (D^-1 + Z'Z)^-1 Z'``, so only a matrix the size of
    the number of groups is inverted. A random effect of ratio zero leaves ``V`` unchanged.
    """
    indicators, ratios = [], []
    for name, (labels, ratio) in random_effects.items():
        codes, _ = pd.factorize(labels)
        if (codes < 0).any():
            # pd.factorize codes a missing label -1, which indexing would read as the last group.
            raise ValueError(f"Random effect {name!r} has runs with no group label; give every run its group.")
        if ratio > 0:
            indicators.append(np.eye(int(codes.max()) + 1)[codes])
            ratios.append(np.full(indicators[-1].shape[1], 1.0 / ratio))
    if not indicators:
        return X.T @ X
    Z = np.hstack(indicators)
    sums = Z.T @ X
    return X.T @ X - sums.T @ np.linalg.solve(np.diag(np.concatenate(ratios)) + Z.T @ Z, sums)


def _blending_terms(req: _EvalRequest, column_names: list[str]) -> frozenset[str]:
    """Return the model's linear blending terms: a Scheffé model's factors, a mixture-process model's components.

    The components sum to 1, so these terms are not tested against zero.
    """
    if req.model in SCHEFFE_MODELS:
        return frozenset(req.factor_names)
    if isinstance(req.region, DesignRegion) and req.region.kind == "mixture_process":
        return frozenset(f.name for f in req.region.factors if f.type == FactorType.mixture)
    if isinstance(req.region, DesignRegion) and req.region.kind == "mixture":
        return _crossed_blending_terms(req.design_df, req.region.factors, column_names)
    return frozenset()


def _crossed_blending_terms(design_df: pd.DataFrame, factors: list[Factor], column_names: list[str]) -> frozenset[str]:
    """Return a crossed model's blending terms: the products of one component from each group.

    They hold the model's intercept when every group's total is the same in every run,
    since their sum is then the product of those totals. So they are the blending terms
    when ``column_names``, the columns the evaluation keeps, hold all of them, in a design
    that holds every total fixed. A model with lower-order terms before them loses some
    products as inestimable, and has none.
    """
    names = [f.name for f in factors]
    if len(component_groups(factors)) < 2 or any(f.group is None for f in factors) or set(names) - set(design_df):
        return frozenset()
    products = {frozenset(product.split(":")) for product in blending_products(factors)}
    blends = design_df[names].to_numpy(dtype=float)
    if any(high - low > 1e-9 for low, high in group_totals(factors, blends).values()):
        return frozenset()
    written = {frozenset(name.split(":")): name for name in column_names}
    return frozenset(written[product] for product in products) if products <= set(written) else frozenset()


def _has_intercept(rhs: str) -> bool:
    """Whether a model's right-hand side keeps the intercept.

    Without one patsy gives the blocks a column each, which take the intercept's place. A mixture's
    components sum to 1 and take it already, so the blocks are then coded in ``L - 1`` columns, as
    a mixture-process model codes its categorical factors.
    """
    with refuse_unreadable(rhs, UnsafeFormulaError):
        return INTERCEPT in ModelDesc.from_formula(rhs).rhs_termlist


def _build_context(req: _EvalRequest) -> _EvalContext:
    """Build the shared evaluation context."""
    reduced_rank = (isinstance(req.region, DesignRegion) and req.region.kind == "mixture_process") or (
        "Block" in req.design_df.columns and not _has_intercept(_model_rhs(req.design_df, req.model, req.factor_names))
    )
    X, column_names, design_info = _build_model_matrix(
        req.design_df, req.model, req.factor_names, req.categorical_coding, reduced_rank
    )
    kept = _columns_the_rules_leave(req, X, design_info)
    lost = None
    if kept is not None:
        lost = [name for j, name in enumerate(column_names) if j not in set(kept.tolist())]
        X, column_names = X[:, kept], [column_names[j] for j in kept]
    N, p = X.shape

    def information(Xs: np.ndarray) -> np.ndarray:
        return Xs.T @ Xs if not req.random_effects else _random_effects_information(Xs, req.random_effects)

    XtX = information(X)

    # The rank and (X'X)^-1 are worked on X with unit-length columns, which changes neither. In
    # the factors' own units the columns' lengths can differ by many orders (x1 beside x1^2 x2);
    # X'X squares X's condition number, and a full-rank model could fall under the rank tolerance.
    scaled, lengths = _unit_length_columns(X)
    # Columns so nearly collinear that X has its rank and X'X none in double precision (a condition number of
    # X above about 1e8) leave no digit in a variance, so the model counts as one the design cannot fit.
    rank = int(np.linalg.matrix_rank(scaled))
    XtX_inv: np.ndarray | None = None
    if rank == p:
        with contextlib.suppress(np.linalg.LinAlgError):
            XtX_inv = safe_inverse(information(scaled)) / np.outer(lengths, lengths)

    blending = _blending_terms(req, column_names)
    crossed = isinstance(req.region, DesignRegion) and req.region.kind == "mixture" and bool(blending)
    return _EvalContext(
        X=X,
        column_names=column_names,
        factor_names=req.factor_names,
        design_df=req.design_df,
        design_info=design_info,
        N=N,
        p=p,
        XtX=XtX,
        XtX_inv=XtX_inv,
        is_singular=XtX_inv is None,
        rank=rank,
        generators=req.generators,
        defining_relation=req.defining_relation,
        resolution=req.resolution,
        effect_size=req.effect_size,
        alpha=req.alpha,
        sigma=req.sigma,
        region=req.region,
        n_samples=req.n_samples,
        include_vertices=req.include_vertices,
        random_state=req.random_state,
        fds_resolution=req.fds_resolution,
        design_type=req.design_type,
        is_scheffe=req.model in SCHEFFE_MODELS or crossed,
        blending_terms=blending,
        reduced_rank=reduced_rank,
        categorical_coding=req.categorical_coding,
        integration=req.integration,
        max_search=req.max_search,
        alias_terms=req.alias_terms,
        max_alias_order=req.max_alias_order,
        random_effects=req.random_effects,
        kept_columns=kept,
        lost_columns=lost,
        block_labels=req.block_labels,
        sigma_known=req.sigma_known,
        target_power=req.target_power,
    )


def _lost_by_term(ctx: _EvalContext) -> str | None:
    """Say what the region costs a term that keeps some of its columns: ``"1 of the 2 columns of T:catalyst"``.

    Such a term is named rather than its column, as a contrast column of a categorical factor
    stands for no single level, and which of the term's columns is set aside is a choice.
    ``None`` when every lost column is a whole term, which its column's name then says.
    """
    lost = set(ctx.lost_columns or [])
    parts, partial = [], False
    for term, columns in ctx.design_info.term_name_slices.items():
        names = ctx.design_info.column_names[columns]
        count = len(lost.intersection(names))
        if count:
            partial = partial or count < len(names)
            parts.append(term if count == len(names) == 1 else f"{count} of the {len(names)} columns of {term}")
    return ", ".join(parts) if partial else None


#: Points of a region with rules on which the model's estimable columns are judged.
_RULES_SAMPLE = 4000


def _columns_the_rules_leave(req: _EvalRequest, X: np.ndarray, design_info: DesignInfo) -> np.ndarray | None:
    """Return the model columns the region leaves estimable, or None when every column is.

    A combination of levels the rules do not allow is a missing cell, which costs an
    interaction of the factors it names some of its columns over the whole region, not
    only in this design. The columns are judged on a sample of the region and on its
    support points, and kept in model order while each adds rank, as
    :func:`generate_design` does; a design that cannot estimate even those is still
    reported rank-deficient. The support points hold every allowed combination of levels,
    which the sample draws by volume, so a combination whose limits leave little or no
    volume still counts, as it does among the engine's candidates.

    A region without such rules can leave columns inestimable too: a limit on how many
    factors a run uses keeps two factors from ever being used together, which costs
    their interaction, and limits that hold a group of mixture components to a fixed
    total cost one column of the group. That is looked for only when this design cannot
    estimate the model, so a design that can is judged on all of it, as before. A
    mixture-process region is left as it is: no design is generated for one whose limits
    cost the model a column.
    """
    from process_improve.experiments.designs_constrained import independent_columns  # noqa: PLC0415

    region = req.region
    if not isinstance(region, DesignRegion):
        return None
    if any(name not in req.design_df.columns for name in [f.name for f in region.factors]):
        return None
    # Fixed sample: points of the region that show which columns the rules leave, so the answer does not vary.
    rng = np.random.default_rng(0)
    if region.rules is not None:
        frames = [region.sample_frame(_RULES_SAMPLE, rng)[region.names + region.rules.factors]]
        with contextlib.suppress(ValueError):  # too many support points: the sample only
            frames.append(region.support_frame())
        sample = pd.concat(frames, ignore_index=True)
    elif region.kind != "mixture_process" and np.linalg.matrix_rank(_unit_length_columns(X)[0]) < X.shape[1]:
        sample = _settings_over(region, rng)
    else:
        return None
    for name in req.factor_names:
        if name not in sample.columns:  # a factor the region does not hold: at the design's own values
            sample[name] = rng.choice(req.design_df[name].unique(), size=len(sample))
    seen = np.ones(len(sample), dtype=bool)
    for f in region.factors:
        if f.type == FactorType.categorical:
            seen &= sample[f.name].isin(req.design_df[f.name].unique()).to_numpy()
    if not seen.any():
        return None
    (rows,) = build_design_matrices([design_info], sample[seen][req.factor_names], return_type="matrix")
    kept = independent_columns(np.asarray(rows, dtype=float))
    return None if len(kept) == X.shape[1] else kept


def _settings_over(region: DesignRegion, rng: np.random.Generator) -> pd.DataFrame:
    """Return settings spread over a region without rules on levels: a sample of it, and its candidate settings.

    The candidates are the ones the design engines choose from (the blends of a mixture
    region, the support points of a box), so a column is judged here as
    :func:`generate_design` judged it. A mixture region whose components can be left out
    is not sampled, and a box with too many support points gives none: the other source
    is then used alone.
    """
    from process_improve.experiments.designs_mixture_constrained import candidate_blends  # noqa: PLC0415

    points = [np.empty((0, len(region.names)))]
    with contextlib.suppress(ValueError):
        points.append(region.sample(_RULES_SAMPLE, rng))
    with contextlib.suppress(ValueError):
        if region.kind == "mixture":
            points.append(candidate_blends(region.factors, region.constraints))
        else:
            points.append(region.support_points())
    return pd.DataFrame(np.vstack(points), columns=region.names)


# ---------------------------------------------------------------------------
# Metric implementations
# ---------------------------------------------------------------------------


def _compute_d_efficiency(ctx: _EvalContext) -> dict[str, Any]:
    """D-efficiency: 100 * det(X'X)^(1/p) / N."""
    if ctx.is_singular:
        return {"d_efficiency": None, "note": ctx.no_fit_note}
    d_eff = 100.0 * np.exp(ctx.log_determinant() / ctx.p) / ctx.N
    return {"d_efficiency": float(d_eff)} | _scale_note(ctx)


def _scale_note(ctx: _EvalContext) -> dict[str, str]:
    """Return the note on a D-, A- or E-efficiency whose 100 is not the best there can be, when this is such a one."""
    reason = "a mixture model in proportions cannot come near it" if ctx.is_scheffe or ctx.blending_terms else ""
    numeric = ctx.design_df[ctx.factor_names].select_dtypes("number")
    if not reason and not numeric.empty and float(numeric.abs().to_numpy().max()) > 1 + _OUTSIDE:
        reason = "runs outside -1 to +1 raise it, past 100 too"
    return {"note": _SCALE_OF_100.format(reason)} if reason else {}


#: How far past 1 a coded setting is outside the cube, and not rounding.
_OUTSIDE = 1e-6
_SCALE_OF_100 = (
    "This efficiency is 100 for a design whose model columns are orthogonal with entries of size 1, and {}: "
    "use it to compare designs of the same model and coding, and not as a grade of this one."
)


def _prediction_variance_at_points(X_points: np.ndarray, XtX_inv: np.ndarray) -> np.ndarray:
    """Compute d(x) = x' (X'X)^-1 x for each row of X_points."""
    # (X_points @ XtX_inv) element-wise * X_points, summed per row
    return np.sum((X_points @ XtX_inv) * X_points, axis=1)


def _region_points(
    factor_names: list[str],
    region: str,
    n_samples: int,
    random_state: int | np.random.Generator | None,
) -> np.ndarray:
    """Sample raw factor-space points uniformly over the design region.

    Parameters
    ----------
    factor_names : list[str]
        Ordered factor names (only the count ``k`` matters here).
    region : {"cuboidal", "spherical"}
        ``"cuboidal"`` samples uniformly in ``[-1, 1]^k``; ``"spherical"``
        samples uniformly inside the ball of radius ``sqrt(k)`` (the sphere
        that circumscribes the unit cube).
    n_samples : int
        Number of random interior samples to draw.
    random_state : int, numpy.random.Generator or None
        Seed for the NumPy random generator (full reproducibility).

    Returns
    -------
    ndarray of shape (n_samples, k)
        The sampled points. The corners, where the worst-case prediction variance
        usually sits, are added by the caller, crossed with the categorical levels.
    """
    k = len(factor_names)
    rng = check_random_state(random_state)
    if region == "cuboidal":
        pts = rng.uniform(-1.0, 1.0, size=(n_samples, k))
    elif region == "spherical":
        # Uniform in the radius-sqrt(k) ball: direction * radius, radius ~ U^(1/k).
        directions = rng.normal(size=(n_samples, k))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        radii = np.sqrt(k) * rng.uniform(0.0, 1.0, size=(n_samples, 1)) ** (1.0 / k)
        pts = directions * radii
    else:
        raise ValueError(f"Unknown region={region!r}.  Choose 'cuboidal' or 'spherical'.")
    return pts


#: The ways of working out the region average and the region maximum of the prediction variance.
_INTEGRATIONS = ("sample", "exact")
_MAX_SEARCHES = ("sample", "optimize")
_ALIAS_TERMS = ("interactions", "quadratic")
#: The values each of evaluate_design's named options takes.
_OPTIONS = {"integration": _INTEGRATIONS, "max_search": _MAX_SEARCHES, "alias_terms": _ALIAS_TERMS}


def _check_options(max_alias_order: object, **options: str) -> None:
    """Refuse an option of :func:`evaluate_design` that is not one of its values, naming the option."""
    if isinstance(max_alias_order, bool) or not isinstance(max_alias_order, int | np.integer) or max_alias_order < 1:
        raise ValueError(f"max_alias_order must be a whole number of factors, 1 or more; got {max_alias_order!r}.")
    for name, value in options.items():
        if value not in _OPTIONS[name]:
            raise ValueError(f"{name} must be one of {_OPTIONS[name]}; got {name}={value!r}.")


#: Gauss-Legendre points per factor for the exact region average: exact for a model of degree up to
#: four in each factor, whose prediction variance is then a polynomial of degree up to eight.
_QUADRATURE_NODES = 5
#: The largest quadrature grid worked: five points per quantitative factor, times the categorical levels.
_QUADRATURE_MOST_POINTS = QUADRATURE_MOST_POINTS
#: The highest degree of a model whose average over a mixture or constrained region is exact: the
#: degree that five Gauss-Legendre points for each factor are exact for on the cube.
_MOST_DEGREE = 4
#: Starting points of the compass search for the region maximum, and the step it stops at.
_SEARCH_STARTS = 8
_SEARCH_TOLERANCE = 1e-6


def _categorical_levels(ctx: _EvalContext) -> dict[str, list[Any]]:
    """Return each categorical (label) factor's levels in the design."""
    return {
        f: list(ctx.design_df[f].unique())
        for f in ctx.factor_names
        if not pd.api.types.is_numeric_dtype(ctx.design_df[f])
    }


def _moments_of_rule(
    ctx: _EvalContext, names: list[str], points: np.ndarray, weights: np.ndarray, levels: dict[str, list[Any]]
) -> np.ndarray:
    """Return the average of ``f(x) f(x)'`` over a quadrature rule's points, at every combination of ``levels``.

    ``points`` hold the factors ``names`` and ``weights`` add up to 1. Each factor of ``levels``
    takes each of its values, every combination weighted equally.
    """
    values = {
        name: np.array(taken, dtype=float if pd.api.types.is_numeric_dtype(ctx.design_df[name]) else object)
        for name, taken in levels.items()
    }
    frame, weight = crossed_rule(names, points, weights, values)
    expanded = ctx.model_rows(frame)
    return (expanded * weight[:, None]).T @ expanded


def _cube_moment_matrix(ctx: _EvalContext) -> np.ndarray | None:
    """Return the cube's moment matrix ``W``, the average of ``f(x) f(x)'`` over ``[-1, 1]^k``.

    Worked by Gauss-Legendre quadrature on the tensor grid of the quantitative factors, crossed
    with every combination of categorical levels (each combination weighted equally). ``None``
    when that grid has more than ``_QUADRATURE_MOST_POINTS`` points.
    """
    categorical = _categorical_levels(ctx)
    continuous = [f for f in ctx.factor_names if f not in categorical]
    n_combinations = int(np.prod([len(v) for v in categorical.values()] or [1]))
    rule = box_rule(len(continuous), _QUADRATURE_NODES - 1, _QUADRATURE_MOST_POINTS // n_combinations)
    return None if rule is None else _moments_of_rule(ctx, continuous, *rule, categorical)


def _names_a_factor(node: ast.AST, names: set[str]) -> bool:
    """Return whether a node of an expression is one of ``names``: bare, or quoted as in patsy's ``Q("A")``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Q":
        return any(isinstance(quoted, ast.Constant) and quoted.value in names for quoted in node.args)
    return isinstance(node, ast.Name) and node.id in names


def _expression_degree(node: ast.expr, names: set[str]) -> int | None:
    """Return an upper bound on the degree of a Python expression as a polynomial in ``names``, or None.

    Sums, differences, products, whole powers, a division by something that holds none of the
    names, and patsy's ``I(...)`` and ``Q("name")`` are followed. Anything else that holds one of
    the names (a function call, a fractional power) gives None: the expression may be no polynomial.
    """
    if not any(_names_a_factor(part, names) for part in ast.walk(node)):
        return 0
    if isinstance(node, ast.Name):
        return 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        return _expression_degree(node.operand, names)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
        inside = node.args[0]
        if node.func.id == "I":
            return _expression_degree(inside, names)
        return 1 if node.func.id == "Q" and isinstance(inside, ast.Constant) else None
    return _operation_degree(node, names) if isinstance(node, ast.BinOp) else None


def _operation_degree(node: ast.BinOp, names: set[str]) -> int | None:
    """Return the degree bound of :func:`_expression_degree` for ``left <operator> right``."""
    left = _expression_degree(node.left, names)
    if isinstance(node.op, ast.Pow):
        power = node.right.value if isinstance(node.right, ast.Constant) else None
        if left is None or not isinstance(power, int) or isinstance(power, bool) or power < 0:
            return None
        return left * power
    right = _expression_degree(node.right, names)
    if left is None or right is None:
        return None
    if isinstance(node.op, ast.Add | ast.Sub):
        return max(left, right)
    if isinstance(node.op, ast.Mult):
        return left + right
    return left if isinstance(node.op, ast.Div) and right == 0 else None


def _term_degree(term: Term, names: set[str]) -> int | None:
    """Return an upper bound on a term's degree as a polynomial in the factors ``names``, or None if it may be none.

    The sum over the term's factors (``A:B`` has two), each factor's degree by :func:`_expression_degree`.
    That walk takes two frames of Python's stack a level, so an ``I(...)`` of more than about 450 terms in
    a row is refused, with the frames it needs and the limit.
    """
    degree = 0
    for factor in term.factors:
        code = getattr(factor, "code", None)
        if not isinstance(code, str):
            return None
        with refuse_unreadable(code, UnsafeFormulaError):  # the walk recurses once a level
            part = _expression_degree(ast.parse(code, mode="eval").body, names)
        if part is None:
            return None
        degree += part
    return degree


def _model_degree(design_info: DesignInfo, names: set[str]) -> int | None:
    """Return an upper bound on the model's degree as a polynomial in the factors ``names``, or None.

    Read from the model's formula, so it does not depend on the numbers: the highest :func:`_term_degree`.
    """
    degrees = [_term_degree(term, names) for term in design_info.terms]
    known = [degree for degree in degrees if degree is not None]
    return max(known, default=0) if len(known) == len(degrees) else None


def _model_names(design_info: DesignInfo) -> set[str]:
    """Return every name and quoted text in the model's formula: a factor that is not among them is in no column."""
    found: set[str] = set()
    for term in design_info.terms:
        for factor in term.factors:
            for part in ast.walk(ast.parse(factor.code, mode="eval")):
                if isinstance(part, ast.Name):
                    found.add(part.id)
                elif isinstance(part, ast.Constant) and isinstance(part.value, str):
                    found.add(part.value)
    return found


def _polytope_moment_matrix(ctx: _EvalContext, region: DesignRegion) -> tuple[np.ndarray | None, str | None]:
    """Return the moment matrix ``W`` of a mixture or constrained region, or None and what the exact average lacks.

    The model's degree ``d`` in the region's factors is read from its formula
    (:func:`_model_degree`), and the region's quadrature of index ``d`` is used
    (:meth:`DesignRegion.quadrature`): it is exact to degree ``2 d + 1``, and the prediction
    variance has degree ``2 d``. A factor of the model that the region does not hold takes each
    of its values in the design, as the sample does.
    """
    if any(name not in ctx.factor_names for name in region.names):
        return None, None  # the sample says which factors the design lacks
    degree = _model_degree(ctx.design_info, set(region.names))
    if degree is None or degree > _MOST_DEGREE:
        return None, (
            "The exact average needs a model whose formula is a polynomial of degree four or less "
            "(sums, products and whole powers of the factors): sampled."
        )
    in_model = _model_names(ctx.design_info)
    levels = {  # a factor in no column of the model needs one value only
        f: list(ctx.design_df[f].unique())[: None if f in in_model else 1]
        for f in ctx.factor_names
        if f not in region.names
    }
    most_points = _QUADRATURE_MOST_POINTS // int(np.prod([len(v) for v in levels.values()] or [1]))
    rule = region.quadrature(degree, most_points)
    if rule is None:
        return None, (
            "The exact average needs a region with straight limits only, no factor that can be left out, "
            "no rule on a categorical factor, a simplex or at most six dimensions (seven mixture components), "
            "a cut into simplices that fills it, and a quadrature of at most 250,000 points: sampled."
        )
    return _moments_of_rule(ctx, region.names, *rule, levels), None


def _region_average(ctx: _EvalContext) -> tuple[float, str | None]:
    """Return the prediction variance averaged over the region (the I-criterion), and a note when exactness fell back.

    With ``integration="exact"`` it is ``trace((X'X)^-1 W)``, ``W`` the region's moment matrix:
    of the cube (:func:`_cube_moment_matrix`), or of a mixture or constrained region
    (:func:`_polytope_moment_matrix`). Otherwise, and when that is not possible, it is the mean
    over the sample.
    """
    assert ctx.XtX_inv is not None
    note = None
    if ctx.integration == "exact" and not isinstance(ctx.region, pd.DataFrame):
        if isinstance(ctx.region, DesignRegion):
            moments, note = _polytope_moment_matrix(ctx, ctx.region)
        else:
            moments = _cube_moment_matrix(ctx) if _is_cube(ctx.region) else None
            note = (
                "The exact average needs the cuboidal region and a quadrature grid of at most 250,000 points: sampled."
            )
        if moments is not None:
            return float(np.trace(ctx.XtX_inv @ moments)), None
    interior, _boundary = _region_prediction_variance(ctx)
    return float(np.mean(interior)), note


def _region_maximum(ctx: _EvalContext) -> float:
    """Return the largest prediction variance over the region: over the sample and boundary points, then searched.

    With ``max_search="optimize"`` over the cuboidal or the spherical region, a compass search climbs from the
    best ``_SEARCH_STARTS`` points (each keeping its categorical levels), stepping each quantitative
    factor up and down inside the region and halving the step when no move helps.
    """
    categorical = _categorical_levels(ctx)
    continuous = [f for f in ctx.factor_names if f not in categorical]
    if ctx.max_search != "optimize" or not isinstance(ctx.region, str) or not continuous:
        return float(np.max(np.concatenate(_region_prediction_variance(ctx))))
    points = pd.concat(_points_in_box_region(ctx, ctx.region), ignore_index=True)
    values = _prediction_variance_of_frame(ctx, points)
    starts = points.iloc[np.argsort(values)[::-1][:_SEARCH_STARTS]].reset_index(drop=True)
    return max(float(values.max()), _compass_search(ctx, starts, continuous))


def _back_inside(points: np.ndarray, region: str) -> np.ndarray:
    """Put each point that left the region on its surface: of the cube, or of the ball of radius ``sqrt(k)``."""
    if region == "cuboidal":
        return np.clip(points, -1.0, 1.0)
    radius = np.sqrt(points.shape[1])
    return points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True) / radius, 1.0)


def _compass_search(ctx: _EvalContext, starts: pd.DataFrame, continuous: list[str]) -> float:
    """Climb the prediction variance from each starting point by a compass search inside the cube or the ball."""
    assert isinstance(ctx.region, str)
    current = starts.copy()
    best = _prediction_variance_of_frame(ctx, current)
    step = 0.5
    k = len(continuous)
    while step > _SEARCH_TOLERANCE:
        # every point's 2k neighbors: one quantitative factor moved up or down by the step
        moves = np.vstack([np.eye(k), -np.eye(k)]) * step
        neighbours = current.loc[current.index.repeat(2 * k)].reset_index(drop=True)
        shift = np.tile(moves, (len(current), 1))
        neighbours[continuous] = _back_inside(neighbours[continuous].to_numpy(dtype=float) + shift, ctx.region)
        values = _prediction_variance_of_frame(ctx, neighbours).reshape(len(current), 2 * k)
        choice = values.argmax(axis=1)
        better = values[np.arange(len(current)), choice] > best + 1e-12
        if not better.any():
            step /= 2.0
            continue
        rows = np.flatnonzero(better)
        current.loc[rows.tolist(), continuous] = neighbours.loc[rows * 2 * k + choice[rows], continuous].to_numpy(
            dtype=float
        )
        best[rows] = values[rows, choice[rows]]
    return float(best.max())


def _region_prediction_variance(ctx: _EvalContext) -> tuple[np.ndarray, np.ndarray]:
    """Prediction variance ``d(x) = x' (X'X)^-1 x`` over the design region.

    Single source of truth for the region-based metrics (I / G efficiency and
    the FDS curve), sampled with the region settings carried on *ctx*.

    Returns
    -------
    interior : ndarray
        ``d(x)`` at the uniform sample of the region. The region average (the
        I-criterion) and the FDS curve are read from this sample alone: the I-criterion
        is the integral over the region, which boundary points would bias upward.
    boundary : ndarray
        ``d(x)`` at the boundary points added when ``include_vertices`` is set (the cube
        vertices, crossed with every combination of categorical levels; for the spherical region
        a point of its surface for every point of the sample too; or the support
        points of a :class:`DesignRegion`), where the worst case usually sits. Used only
        for the maximum (G). Empty when ``include_vertices`` is off.
    """
    assert ctx.XtX_inv is not None  # callers guard on ``ctx.is_singular``
    if isinstance(ctx.region, pd.DataFrame):  # a candidate set: every point, each once
        return _prediction_variance_of_frame(ctx, ctx.region), np.empty(0)
    if isinstance(ctx.region, DesignRegion):
        interior_df, boundary_df = _points_in_design_region(ctx, ctx.region)
    else:
        interior_df, boundary_df = _points_in_box_region(ctx, ctx.region)
    return _prediction_variance_of_frame(ctx, interior_df), _prediction_variance_of_frame(ctx, boundary_df)


def _prediction_variance_of_frame(ctx: _EvalContext, points: pd.DataFrame) -> np.ndarray:
    """Expand factor-space points (one column per factor) through the fitted model and return ``d(x)``."""
    assert ctx.XtX_inv is not None
    if points.empty:
        return np.empty(0)
    return _prediction_variance_at_points(ctx.model_rows(points), ctx.XtX_inv)


#: The most points of the cube's three-level grid that are added to the sample: 8 factors.
_MOST_GRID_POINTS = 3**8


def _points_in_box_region(ctx: _EvalContext, region: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uniform sample and boundary points of the cuboidal or spherical region.

    The quantitative factors are sampled over *region* (which is validated); each
    categorical factor (a label column) uniformly over its observed levels. The corners
    are every cube vertex of the quantitative factors crossed with every combination of
    categorical levels, so no (vertex, level) pair is missed, and over the cube also the middles of its
    edges and faces, up to ``_MOST_GRID_POINTS`` points. The ball's surface holds the
    corners and far more, and its largest prediction variance is on that surface, so the sample is
    also pushed out to it, each point along its own direction.
    """
    cat_levels = {
        f: list(ctx.design_df[f].unique())
        for f in ctx.factor_names
        if not pd.api.types.is_numeric_dtype(ctx.design_df[f])
    }
    cont_names = [f for f in ctx.factor_names if f not in cat_levels]
    rng = check_random_state(ctx.random_state)
    points = _region_points(cont_names, region, ctx.n_samples, random_state=rng)
    interior: dict[str, Any] = {f: points[:, j] for j, f in enumerate(cont_names)}
    for f, levels in cat_levels.items():
        interior[f] = rng.choice(np.asarray(levels, dtype=object), size=ctx.n_samples)

    if not ctx.include_vertices:
        return pd.DataFrame(interior), pd.DataFrame()
    # Under a model with squares the largest variance over a cube is often on an edge or a face, at a middle setting.
    combinations = math.prod(len(levels) for levels in cat_levels.values())
    middles = region == "cuboidal" and combinations * 3 ** len(cont_names) <= _MOST_GRID_POINTS
    axes = [(-1.0, 0.0, 1.0) if middles else (-1.0, 1.0)] * len(cont_names) + list(cat_levels.values())
    boundary = pd.DataFrame(list(itertools.product(*axes)), columns=cont_names + list(cat_levels))
    if region == "spherical" and cont_names:
        surface = points / np.linalg.norm(points, axis=1, keepdims=True) * np.sqrt(len(cont_names))
        pushed_out = pd.DataFrame(interior | {f: surface[:, j] for j, f in enumerate(cont_names)})
        boundary = pd.concat([boundary, pushed_out], ignore_index=True)
    return pd.DataFrame(interior), boundary


def _points_in_design_region(ctx: _EvalContext, region: DesignRegion) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uniform sample and support points of a constrained or mixture region.

    The region's boundary points (extreme vertices and edge midpoints for a mixture;
    constraint crossings and feasible grid corners for a box) stand in for the cube
    vertices, since that is where the worst-case variance of a constrained design sits.
    Categorical factors are sampled uniformly over their observed levels. With rules on
    categorical factors, the factors they name take only allowed combinations, each in
    proportion to the volume of the settings it allows, and with those settings (see
    :meth:`DesignRegion.sample_frame`).
    """
    missing = [n for n in region.names if n not in ctx.factor_names]
    if missing:
        raise ValueError(f"The region names factors {missing} that are not columns of the design.")
    rng = check_random_state(ctx.random_state)
    frames: list[pd.DataFrame] = []
    if region.rules is None:
        frames.append(pd.DataFrame(region.sample(ctx.n_samples, rng), columns=region.names))
        if ctx.include_vertices:
            with contextlib.suppress(ValueError):  # a grid too large for support points: sample only
                frames.append(pd.DataFrame(region.support_points(), columns=region.names))
    else:
        named = region.names + region.rules.factors
        frames.append(region.sample_frame(ctx.n_samples, rng)[named])
        if ctx.include_vertices:
            with contextlib.suppress(ValueError):  # too many support points: sample only
                frames.append(region.support_frame())
    out: list[pd.DataFrame] = []
    for frame in frames:
        data: dict[str, Any] = {n: frame[n].to_numpy() for n in frame.columns}
        for f in ctx.factor_names:
            if f not in data:
                data[f] = rng.choice(ctx.design_df[f].unique(), size=len(frame))
        points = pd.DataFrame(data)
        # A level the design never ran has no column in the model's coding; its points cannot be predicted.
        seen = np.ones(len(points), dtype=bool)
        for f in region.rules.factors if region.rules is not None else []:
            if f in ctx.design_df.columns:
                seen &= points[f].isin(ctx.design_df[f].unique()).to_numpy()
        out.append(points[seen].reset_index(drop=True))
    return out[0], out[1] if len(out) > 1 else pd.DataFrame()


def _region_label(region: str | DesignRegion | pd.DataFrame) -> str:
    """Name the region in results: the string as given, its kind, ``"constrained"`` for a box, or ``"candidates"``."""
    if isinstance(region, str):
        return region
    if isinstance(region, pd.DataFrame):
        return "candidates"
    return region.kind if region.kind != "box" else "constrained"


def _region_note(ctx: _EvalContext, metrics: list[str]) -> dict[str, str]:
    """Return the note that gives the spherical region its radius, when a metric is taken over it."""
    if not isinstance(ctx.region, str) or ctx.region != "spherical" or not _REGION_METRICS.intersection(metrics):
        return {}
    k = len(ctx.factor_names) - len(_categorical_levels(ctx))
    return {
        "region": f"The spherical region is the ball of radius sqrt({k}) = {math.sqrt(k):.4g} about the center, in "
        "coded units: the ball through the corners of the cube. integrated_bias and region_moments take the ball of "
        "radius 1."
    }


def _is_cube(region: str | DesignRegion | pd.DataFrame) -> bool:
    """Say whether the region is the cube ``[-1, 1]^k``, where the exact average applies."""
    return isinstance(region, str) and region == "cuboidal"


def _candidate_points(points: pd.DataFrame, factor_names: list[str]) -> pd.DataFrame:
    """Return the candidate points as a region: a row per point, the design's factors as columns."""
    missing = [f for f in factor_names if f not in points.columns]
    if points.empty or missing:
        found = "no points" if points.empty else f"no column for {missing}"
        raise ValueError(f"A region of candidate points needs a row per point and a column per factor; it has {found}.")
    chosen = points[factor_names].reset_index(drop=True)
    if chosen.isna().to_numpy().any():
        raise ValueError("The candidate points have missing settings; give every factor's setting at every point.")
    return chosen


def _resolve_region(
    region: str | DesignRegion | pd.DataFrame | None,
    design_matrix: pd.DataFrame | DesignResult,
    factor_names: list[str],
) -> str | DesignRegion | pd.DataFrame:
    """Use the caller's region (candidate points checked against the factors), else the one recorded, else the cube."""
    if isinstance(region, pd.DataFrame):
        return _candidate_points(region, factor_names)
    if region is not None:
        return region
    spec = design_matrix.metadata.get("region") if isinstance(design_matrix, DesignResult) else None
    if spec:
        recorded = DesignRegion.from_dict(spec)
        if recorded.kind != "box" or recorded.is_constrained:
            return recorded
    return "cuboidal"


def _mixture_model(model: str | None, design_matrix: pd.DataFrame | DesignResult, region: DesignRegion) -> str:
    """Name the Scheffé model to evaluate a mixture design with.

    The process-model names that ``generate_design`` accepts for a mixture
    (``"quadratic"``, ``"special_cubic"``, ...) map to their Scheffé models, as they do
    there, and a crossed model of components in groups (``"scheffe_quadratic * scheffe_linear"``)
    becomes its formula; an explicit formula is kept. Without a model, the one the design
    was generated for is used, else the Scheffé quadratic model.
    """
    if model is None:
        recorded = design_matrix.metadata.get("model_type") if isinstance(design_matrix, DesignResult) else None
        model = recorded or "scheffe_quadratic"
    if names_crossed_model(model):
        return crossed_scheffe_model(region.factors, model).formula_rhs()
    with contextlib.suppress(ValueError):  # not a model name: an explicit formula
        return scheffe_model(model)
    return model


def _model_for_region(
    model: str | None,
    design_matrix: pd.DataFrame | DesignResult,
    region: str | DesignRegion | pd.DataFrame,
    design_df: pd.DataFrame,
    factor_names: list[str],
) -> str | None:
    """Return the model to evaluate the design with: a mixture's model by its Scheffé name or as its formula.

    A model name written out here as a formula (a mixture-process model) is held to ``settings.max_formula_terms``
    (SEC-19): the caller did not see its terms, so the ``evaluate_design`` tool's check of the model it was given
    cannot count them. A formula the caller wrote is the caller's: the tool checks it, and a library caller may
    evaluate a design under a larger model (the full second-order model of 19 factors has 196 terms).
    """
    given = model
    if isinstance(region, DesignRegion) and region.kind == "mixture":
        model = _mixture_model(model, design_matrix, region)
    elif isinstance(region, DesignRegion) and region.kind == "mixture_process":
        model = _mixture_process_formula(model, design_matrix, region)
    if given is not None and model != given and model not in _NAMED_MODELS:
        check_term_count(_model_rhs(design_df, model, factor_names))
    return model


def _mixture_process_formula(
    model: str | None, design_matrix: pd.DataFrame | DesignResult, region: DesignRegion
) -> str:
    """Return the formula to evaluate a mixture-process design with.

    A mixture-process model name (``"interactions"``, ``"scheffe_quadratic + main_effects"``,
    ...) becomes its formula, as :func:`generate_design` built it; an explicit formula is
    kept. Without a model, the one the design was generated for is used, else the
    ``"interactions"`` model.
    """
    if model is None:
        recorded = design_matrix.metadata.get("model_type") if isinstance(design_matrix, DesignResult) else None
        model = recorded or "interactions"
    mixture = [f.name for f in region.factors if f.type == FactorType.mixture]
    process = [f.name for f in region.factors if f.type != FactorType.mixture]
    try:
        return mixture_process_model(mixture, process, model, category_levels(region.factors)).formula_rhs()
    except ValueError:  # not a model name: an explicit formula
        return model


def _compute_g_efficiency(ctx: _EvalContext) -> dict[str, Any]:
    """G-efficiency: ``100 * p / (N * max d(x))``, the maximum taken over the design region.

    This is the definition of Atkinson, Donev and Tobias and of Montgomery: ``p`` over the
    maximum scaled prediction variance ``N d(x)``. Its square root,
    ``100 * sqrt(p / (N * max d(x)))``, is sometimes reported instead, and is larger below 100
    (91.0 against 82.8 for a 3^2 factorial under the quadratic model);
    ``max_prediction_variance`` is returned so either can be formed.
    """
    if ctx.is_singular:
        return {"g_efficiency": None, "note": ctx.no_fit_note}

    max_pv = _region_maximum(ctx)

    g_eff = 100.0 * ctx.p / (ctx.N * max_pv) if max_pv > 0 else None
    result: dict[str, Any] = {
        "g_efficiency": float(g_eff) if g_eff is not None else None,
        "max_prediction_variance": max_pv,
    }
    if ctx.max_search == "optimize" and isinstance(ctx.region, DesignRegion):
        result["note"] = (
            "max_search='optimize' climbs inside the cuboidal and the spherical region only; over this region the "
            "maximum is the largest value at the sample and the support points."
        )
    return result


def _compute_average_prediction_variance(ctx: _EvalContext) -> dict[str, Any]:
    """I-criterion: the prediction variance ``f(x)'(X'X)^-1 f(x)`` averaged over the design region.

    In units of the error variance, and lower is better. This is the average variance of
    prediction, which an I-optimal design minimizes.
    """
    if ctx.is_singular:
        return {"average_prediction_variance": None, "note": ctx.no_fit_note}
    average, note = _region_average(ctx)
    return {"average_prediction_variance": average, **({"note": note} if note else {})}


def _column_orders(ctx: _EvalContext) -> list[int]:
    """Return the polynomial order of each model column: the sum of the exponents of its term's factors.

    ``0`` for the intercept, ``1`` for a main effect (a label factor's and a block's columns too), ``2``
    for a square ``I(x ** 2)`` or a two-factor interaction ``x:y``, ``3`` for ``I(x ** 3)``,
    ``I(x ** 2):y`` or ``x:y:z``. A term that is no polynomial has no degree, and is given the number
    of factors it holds: ``I(1 / (x + 3))``, ``I(x ** 0.5)`` and ``C(x, Treatment(2))`` have order 1, since
    each is an effect of one factor on its own, as a main effect is. So they count among the main
    effects in ``alias_matrix`` (``max_abs_main_effect_rows``) and in ``column_correlation``.
    """
    names = {str(name) for name in ctx.design_df.columns}
    orders: list[int] = []
    for term, columns in ctx.design_info.term_slices.items():
        order = _term_degree(term, names)
        if order is None:
            nodes = [node for factor in term.factors for node in ast.walk(ast.parse(factor.code, mode="eval"))]
            order = len({ast.dump(node) for node in nodes if _names_a_factor(node, names)})
        orders += [order] * (columns.stop - columns.start)
    return orders if ctx.kept_columns is None else [orders[j] for j in ctx.kept_columns]


def _compute_a_optimality(ctx: _EvalContext) -> dict[str, Any]:
    """A-optimality: ``trace((X'X)^-1)`` (lower is better).

    The trace of the inverse information matrix is the sum (so, up to a
    constant, the average) of the coefficient variances.  ``a_efficiency`` is a
    normalized score in the same spirit as ``d_efficiency`` (higher is better).
    """
    if ctx.is_singular:
        return {"a_optimality": None, "note": ctx.no_fit_note}

    assert ctx.XtX_inv is not None
    trace = float(np.trace(ctx.XtX_inv))
    a_eff = 100.0 * ctx.p / (ctx.N * trace) if trace > 0 else None
    return {
        "a_optimality": trace,
        "a_efficiency": float(a_eff) if a_eff is not None else None,
    } | _scale_note(ctx)


def _compute_e_optimality(ctx: _EvalContext) -> dict[str, Any]:
    """E-optimality: smallest eigenvalue of ``X'X`` (higher is better).

    The minimum eigenvalue measures how well the worst-estimated direction in
    parameter space is supported by the design.  ``e_efficiency`` scales it by
    the run count for comparison across designs of different size.
    """
    if ctx.is_singular:
        return {
            "e_optimality": None,
            "e_efficiency": None,
            "note": ctx.no_fit_note,
        }
    min_eig = float(np.linalg.eigvalsh(ctx.XtX).min())
    return {
        "e_optimality": min_eig,
        "e_efficiency": 100.0 * min_eig / ctx.N if ctx.N > 0 else None,
    } | _scale_note(ctx)


#: The largest natural log whose exponential is a finite float.
_LARGEST_LOG = 709.0


def _compute_information_matrix(ctx: _EvalContext) -> dict[str, Any]:
    """Return the information matrix ``M = X'X``, and the criteria read from it.

    Returns the model's ``terms``, ``xtx`` (rows and columns in the order of ``terms``),
    its ``determinant`` and ``log_determinant`` (the determinant of a large design
    overflows), the D-criterion ``d_criterion``, ``|X'X|^(1/p)``, the ``eigenvalues`` and
    the E-criterion ``e_criterion`` (the smallest of them), the ``rank`` of ``X`` beside
    ``n_parameters`` and ``n_runs``, the ``residual_df``, ``N - rank``, and ``is_diagonal``
    (every term orthogonal to every other). For a model the design estimates it adds the
    ``inverse``, whose entries are the coefficients' variances and covariances in units of
    sigma^2, its trace, the A-criterion ``a_criterion``, that trace over ``p``
    (``a_criterion_per_parameter``), each term's ``coefficient_variances``, and the
    correlations of the estimates, ``estimate_correlations`` (term by term), with the largest in size off the diagonal,
    ``max_abs_estimate_correlation``, and the number of pairs of terms whose estimates are
    correlated at all, ``n_correlated_pairs``.
    """
    estimable = not ctx.is_singular
    logdet = ctx.log_determinant() if estimable else -np.inf
    eigenvalues = np.linalg.eigvalsh(ctx.XtX)
    off_diagonal = ctx.XtX - np.diag(np.diag(ctx.XtX))
    scale = max(float(np.abs(ctx.XtX).max()), 1.0)
    result: dict[str, Any] = {
        "terms": list(ctx.column_names),
        "xtx": ctx.XtX.tolist(),
        "determinant": float(np.exp(logdet)) if estimable and logdet < _LARGEST_LOG else (np.inf if estimable else 0.0),
        "log_determinant": float(logdet) if estimable else None,
        "d_criterion": float(np.exp(logdet / ctx.p)) if estimable else 0.0,
        "eigenvalues": eigenvalues.tolist(),
        "e_criterion": 0.0 if ctx.is_singular else float(eigenvalues.min()),  # not its rounding error
        "rank": ctx.rank,
        "n_parameters": ctx.p,
        "n_runs": ctx.N,
        "residual_df": ctx.N - ctx.rank,
        "is_diagonal": bool(np.all(np.abs(off_diagonal) <= 1e-9 * scale)),
    }
    if not ctx.is_singular:
        assert ctx.XtX_inv is not None
        trace = float(np.trace(ctx.XtX_inv))
        result |= {
            "inverse": ctx.XtX_inv.tolist(),
            "a_criterion": trace,
            "a_criterion_per_parameter": trace / ctx.p,
            "coefficient_variances": dict(zip(ctx.column_names, map(float, np.diag(ctx.XtX_inv)), strict=True)),
        }
        result |= _estimate_correlations(ctx.XtX_inv, ctx.column_names)
    return {"information_matrix": result}


#: Correlations of the estimates smaller than this in size count as zero: rounding, not dependence.
_CORRELATION_TOLERANCE = 1e-8


def _estimate_correlations(inverse: np.ndarray, names: list[str]) -> dict[str, Any]:
    """Return the correlations of the estimates, ``(X'X)^-1`` scaled to a unit diagonal, and their summary."""
    scale = np.sqrt(np.diag(inverse))
    correlation = inverse / np.outer(scale, scale)
    upper = np.abs(correlation[np.triu_indices(len(names), 1)])
    return {
        "estimate_correlations": {
            a: dict(zip(names, map(float, row), strict=True)) for a, row in zip(names, correlation, strict=True)
        },
        "max_abs_estimate_correlation": float(upper.max()) if upper.size else 0.0,
        "n_correlated_pairs": int(np.count_nonzero(upper > _CORRELATION_TOLERANCE)),
    }


def _compute_estimable_interactions(ctx: _EvalContext) -> dict[str, Any]:
    """How many two-factor interactions outside the model the design can estimate beside it.

    The rank the omitted interaction columns add to the model matrix,
    ``rank([X, X2]) - rank(X)``: so many of them can be estimated together with the
    model, though not every choice of that many need be. Returns ``n_estimable``,
    ``n_omitted`` and the omitted interactions' ``terms``.
    """
    X2, terms = _omitted_two_factor_interactions(ctx)
    if not terms:
        return {"estimable_interactions": {"n_estimable": 0, "n_omitted": 0, "terms": []}}
    both, _ = _unit_length_columns(np.hstack([ctx.X, X2]))
    added = int(np.linalg.matrix_rank(both)) - ctx.rank
    return {"estimable_interactions": {"n_estimable": added, "n_omitted": len(terms), "terms": terms}}


def _compute_correlation(ctx: _EvalContext) -> dict[str, Any]:
    """Pairwise correlation among the model's second-order terms, the main effects first taken out of each.

    Each second-order column is residualized against the intercept and the main effects, and the
    correlations are taken on the residuals: what two second-order terms have in common beyond the
    first-order model. That does not change when a factor's coding is shifted, which turns ``x^2``
    into a mix of ``x^2`` and ``x`` and so changes the plain correlation of two columns.

    The plain correlation is in ``column_correlation``, and it is the one that
    :func:`~process_improve.experiments.compare.compare_designs` gives as ``max_r``. The two agree when
    the second-order columns are orthogonal to the main effects, as in a definitive screening design; on
    four columns of a 12-run Plackett-Burman design they are 0.43 and 0.33. Terms beyond second
    order are left out, and the note names them.

    Returns ``max_abs_r``, ``mean_abs_r``, the full correlation ``matrix`` (as
    nested lists), the ordered ``terms``, and ``by_pair``, the sizes by kind of pair (see
    :func:`_by_pair`): Jones and Nachtsheim's (2011) Table 3 for a definitive screening design
    under the full quadratic model.

    A second-order term that the first-order model reproduces, such as a square at two levels, has no
    correlation: its row and column of ``matrix`` are ``None``, and the note names it. ``max_abs_r`` and
    ``mean_abs_r`` are over the other pairs, and ``None`` when there is none.
    """
    orders = _column_orders(ctx)
    second_idx = [i for i, order in enumerate(orders) if order == 2]
    base_idx = [i for i, order in enumerate(orders) if order in (0, 1)]
    left_out = _left_out_of_second_order(ctx, orders)
    if len(second_idx) < 2:
        return {
            "correlation": {
                "max_abs_r": 0.0,
                "mean_abs_r": 0.0,
                "matrix": [[1.0]] if second_idx else [],
                "terms": [ctx.column_names[i] for i in second_idx],
                "by_pair": {},
                "note": "Fewer than two second-order terms; no pairwise correlation.",
            },
            **_note(left_out),
        }

    terms = [ctx.column_names[i] for i in second_idx]
    second = ctx.X[:, second_idx]
    base = ctx.X[:, base_idx]
    # Residualize the second-order columns against [intercept, main effects].
    resid = second - base @ (np.linalg.pinv(base) @ second)

    # What is left of a column that the first-order model reproduces, a square at two levels say, is rounding.
    left = np.linalg.norm(resid - resid.mean(axis=0), axis=0)
    nothing_left = left <= _CORRELATION_TOLERANCE * np.linalg.norm(second, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(resid, rowvar=False)
    corr[nothing_left, :] = np.nan
    corr[:, nothing_left] = np.nan

    pairs = np.abs(corr[np.triu_indices(len(terms), k=1)])
    known = pairs[~np.isnan(pairs)]
    note = _without_a_correlation(
        [term for term, gone in zip(terms, nothing_left, strict=True) if gone],
        "in these runs the constant and the main effects reproduce the column",
    )
    return {
        "correlation": {
            "max_abs_r": _largest_abs(pairs),
            "mean_abs_r": float(known.mean()) if known.size else None,
            "matrix": _with_none(corr),
            "terms": terms,
            "by_pair": _by_pair(corr, terms),
        },
        **_note(note, left_out),
    }


def _left_out_of_second_order(ctx: _EvalContext, orders: list[int]) -> str | None:
    """Say which of the model's terms are beyond second order, so that a second-order metric does not hold them."""
    beyond = [name for name, order in zip(ctx.column_names, orders, strict=True) if order > 2]
    return f"Only second-order terms are compared; beyond second order: {', '.join(beyond)}." if beyond else None


def _note(*parts: str | None) -> dict[str, str]:
    """Return a metric's note made of the parts there are; empty when there is none."""
    given = [part for part in parts if part]
    return {"note": " ".join(given)} if given else {}


def _without_a_correlation(terms: list[str], why: str) -> str | None:
    """Say which terms have no correlation with another; None when every term has one."""
    return f"No correlation is given for {', '.join(terms)}: {why}." if terms else None


def _with_none(matrix: np.ndarray) -> list[list[float | None]]:
    """Return a matrix as nested lists, None for an entry that does not exist."""
    return [[None if np.isnan(value) else float(value) for value in row] for row in matrix]


def _largest_abs(r: np.ndarray) -> float | None:
    """Return the largest size among the correlations ``r`` of some pairs: 0.0 without a pair, None if none exists."""
    sizes = np.abs(r[~np.isnan(r)])
    return float(sizes.max()) if sizes.size else (None if r.size else 0.0)


#: The kinds of pair of second-order terms, in Jones and Nachtsheim's (2011) notation: two squares
#: (qq, ss), a square and an interaction in its factor (qq, qs), a square and an interaction without
#: it (qq, st), and two interactions (st, uv), with a factor in common or not.
SECOND_ORDER_PAIRS = ("two_squares", "square_and_own_interaction", "square_and_other_interaction", "two_interactions")


def _second_order_factors(name: str) -> tuple[str, str] | None:
    """Return the factors a square (``(A, A)``) or a two-factor interaction (``(A, B)``) multiplies; else ``None``.

    The term is read as the simulation reads one (``true_process._canonical``), once the level of a
    categorical factor's column (``A:C[S.y]``) is set aside.
    """
    try:
        _, factors = _canonical(re.sub(r"\[[^\]]*\]", "", name))
    except ValueError:
        return None
    return (factors[0], factors[1]) if len(factors) == 2 else None


def _second_order_pair(first: tuple[str, str], second: tuple[str, str]) -> str:
    """Name the kind of a pair of second-order terms (see :data:`SECOND_ORDER_PAIRS`)."""
    squares = [a == b for a, b in (first, second)]
    if all(squares):
        return "two_squares"
    if not any(squares):
        return "two_interactions"
    square, interaction = (first, second) if squares[0] else (second, first)
    return "square_and_own_interaction" if square[0] in interaction else "square_and_other_interaction"


def _by_pair(corr: np.ndarray, terms: list[str]) -> dict[str, dict[str, float | int]]:
    """Summarize the sizes of correlations between second-order terms by kind of pair.

    For each kind of :data:`SECOND_ORDER_PAIRS` that the terms make, ``max_abs_r``, ``mean_abs_r``
    and ``n_pairs``, as Jones and Nachtsheim (2011) tabulate them for definitive screening designs
    (their Tables 3 and 4). Two columns of one term, the levels of a categorical factor in an
    interaction, are not a pair: their correlation comes from the coding, not from the design.
    """
    factors = [_second_order_factors(t) for t in terms]
    sizes: dict[str, list[float]] = {}
    for i, j in itertools.combinations(range(len(terms)), 2):
        first, second = factors[i], factors[j]
        if first is None or second is None or set(first) == set(second):
            continue
        if not np.isnan(corr[i, j]):
            sizes.setdefault(_second_order_pair(first, second), []).append(abs(float(corr[i, j])))
    return {
        kind: {"max_abs_r": max(sizes[kind]), "mean_abs_r": float(np.mean(sizes[kind])), "n_pairs": len(sizes[kind])}
        for kind in SECOND_ORDER_PAIRS
        if kind in sizes
    }


def _compute_estimate_correlation(ctx: _EvalContext) -> dict[str, Any]:
    """Correlations between the estimates of the model's second-order terms, from ``(X'X)^-1``.

    Where ``correlation`` compares the second-order *columns* of the design, this compares the
    *estimates* the fit makes of them: ``r_ij = c_ij / sqrt(c_ii c_jj)`` with ``c = (X'X)^-1``,
    the correlations of the estimates. A large ``|r_ij|`` means the
    data cannot tell the two effects apart: an active square can show up as an interaction, or
    the reverse. ``by_pair`` summarizes them by kind of pair (see :func:`_by_pair`), as
    ``correlation`` does for the columns. A model of every main effect and every square gives
    Jones and Nachtsheim's (2011) Table 4 for two squares, and the full quadratic model of three of
    the factors gives its other columns.

    Returns ``terms``, ``matrix`` (the correlations, as nested lists) and ``by_pair``.
    """
    if ctx.is_singular:
        return {"estimate_correlation": None, "note": ctx.no_fit_note}
    assert ctx.XtX_inv is not None  # guaranteed by not is_singular
    orders = _column_orders(ctx)
    second_idx = [i for i, order in enumerate(orders) if order == 2]
    left_out = _left_out_of_second_order(ctx, orders)
    terms = [ctx.column_names[i] for i in second_idx]
    if len(second_idx) < 2:
        return {
            "estimate_correlation": {
                "terms": terms,
                "matrix": [[1.0]] if second_idx else [],
                "by_pair": {},
                "note": "Fewer than two second-order terms; no pairwise correlation.",
            },
            **_note(left_out),
        }
    inverse = ctx.XtX_inv[np.ix_(second_idx, second_idx)]
    scale = np.sqrt(np.diag(inverse))
    corr = inverse / np.outer(scale, scale)
    return {
        "estimate_correlation": {"terms": terms, "matrix": corr.tolist(), "by_pair": _by_pair(corr, terms)},
        **_note(left_out),
    }


def _omitted_two_factor_interactions(ctx: _EvalContext) -> tuple[np.ndarray, list[str]]:
    """Build the two-factor-interaction columns *not* already in the model.

    Returns the ``(N, q)`` matrix of the interaction columns and their names, for
    every factor pair whose interaction is absent from the fitted model. The columns
    are built by patsy next to the model's own terms, so a categorical factor is
    contrast-coded exactly as it is in ``X`` (``"A:C[S.y]"``), and a quantitative
    pair gives the product ``x_a * x_b`` (``"A:B"``).
    """
    present = {frozenset(f.name() for f in term.factors) for term in ctx.design_info.terms}
    omitted = [
        Term([EvalFactor(a), EvalFactor(b)])
        for a, b in itertools.combinations(ctx.factor_names, 2)
        if frozenset((a, b)) not in present
    ]
    if not omitted:
        return np.empty((ctx.N, 0)), []
    dm = dmatrix(ModelDesc([], [*ctx.design_info.terms, *omitted]), ctx.patsy_data, return_type="dataframe")
    slices = [dm.design_info.term_slices[term] for term in omitted]
    columns = [i for sl in slices for i in range(sl.start, sl.stop)]
    return np.asarray(dm, dtype=float)[:, columns], [dm.columns[i] for i in columns]


def _omitted_squares(ctx: _EvalContext) -> tuple[np.ndarray, list[str]]:
    """Build the squared columns of the numeric factors whose square the model leaves out (#797 R4).

    A first-order design run at two levels has every square equal to 1, so each square is
    aliased with the intercept: Davies (11.33) writes b0 -> b0 + b11 + b22 + ... This is what
    curvature does to the mean of such a design. A Scheffe mixture model has no squares.
    """
    if ctx.is_scheffe:
        return np.empty((ctx.N, 0)), []
    present = {factor.name() for term in ctx.design_info.terms for factor in term.factors}
    squares = [
        Term([EvalFactor(f"I({name} ** 2)")])
        for name in ctx.factor_names
        if name not in ctx.blending_terms  # a component's square is in its blending terms (x^2 = x - sum x x_j)
        and pd.api.types.is_numeric_dtype(ctx.design_df[name])
        and EvalFactor(f"I({name} ** 2)").name() not in present
    ]
    if not squares:
        return np.empty((ctx.N, 0)), []
    dm = dmatrix(ModelDesc([], [*ctx.design_info.terms, *squares]), ctx.patsy_data, return_type="dataframe")
    columns = [dm.design_info.term_slices[term].start for term in squares]
    return np.asarray(dm, dtype=float)[:, columns], [dm.columns[i] for i in columns]


def _alias_columns(ctx: _EvalContext) -> tuple[np.ndarray, list[str]]:
    """Build the columns of the terms outside the model that ``alias_terms`` names, and their names.

    The two-factor interactions the model leaves out, and with ``alias_terms="quadratic"`` the
    squares of the numeric factors it leaves out too.
    """
    X2, names = _omitted_two_factor_interactions(ctx)
    if ctx.alias_terms == "quadratic":
        squares, square_names = _omitted_squares(ctx)
        X2, names = np.hstack([X2, squares]), [*names, *square_names]
    return X2, names


def _compute_column_correlation(ctx: _EvalContext) -> dict[str, Any]:
    """Pearson correlation between every pair of columns: the model's terms, and the terms left out of it.

    The columns are those of the model matrix without the intercept, then those of the terms
    outside the model that ``alias_terms`` names (the two-factor interactions the model leaves
    out, and with ``"quadratic"`` the squares too): the rows and columns of a colour map of
    correlations. Where ``correlation`` first takes the main effects out of the second-order
    columns, this is the plain correlation of two columns over the runs, so it also covers two
    main effects, a main effect and an interaction left out of the model, a covariate and a
    block. It needs no inverse of ``X'X``, so it is there for a design with fewer runs than
    terms, where the alias matrix is not.

    A column that does not vary over the runs has no correlation: each square of a two-level
    design. Its row and column of the matrix are ``None``, and ``constant_terms`` and the note name it.

    Returns ``terms`` (the ``model_terms``, then the ``alias_terms``), the ``matrix`` of
    correlations from -1 to +1 (nested lists), and the largest size between two different
    terms: over every pair (``max_abs_r``), between two main-effect columns
    (``max_abs_r_main_effects``; a covariate's column and a block's count as such), and between
    a term of the model and a term outside it (``max_abs_r_model_and_alias``). Each is ``None`` when it
    has pairs and none of them has a correlation.
    """
    orders = _column_orders(ctx)
    kept = [i for i, order in enumerate(orders) if order != 0]
    X2, alias_terms = _alias_columns(ctx)
    model_terms = [ctx.column_names[i] for i in kept]
    terms = [*model_terms, *alias_terms]
    columns = np.hstack([ctx.X[:, kept], X2])
    centred = columns - columns.mean(axis=0)
    norms = np.linalg.norm(centred, axis=0)
    # A column varies when its spread is more than rounding error beside its own size.
    varies = norms > _CORRELATION_TOLERANCE * np.maximum(np.linalg.norm(columns, axis=0), 1.0)
    unit = np.divide(centred, norms, out=np.zeros_like(centred), where=varies)
    r = np.clip(unit.T @ unit, -1.0, 1.0)
    r[np.abs(r) < _CORRELATION_TOLERANCE] = 0.0  # rounding error on orthogonal columns
    np.fill_diagonal(r, 1.0)  # and on a column with itself
    r[~varies, :] = np.nan
    r[:, ~varies] = np.nan

    first, second = np.triu_indices(len(terms), 1)  # each pair of different terms, once
    main = [place for place, i in enumerate(kept) if orders[i] == 1]
    both_main = np.isin(first, main) & np.isin(second, main)
    n_model = len(model_terms)
    constant = [name for name, varying in zip(terms, varies, strict=True) if not varying]
    note = _without_a_correlation(constant, "the column does not vary over these runs")
    return {
        "column_correlation": {
            "terms": terms,
            "model_terms": model_terms,
            "alias_terms": alias_terms,
            "matrix": _with_none(r),
            "max_abs_r": _largest_abs(r[first, second]),
            "max_abs_r_main_effects": _largest_abs(r[first, second][both_main]),
            "max_abs_r_model_and_alias": _largest_abs(r[:n_model, n_model:]),
            "constant_terms": constant,
        },
        **_note(note),
    }


def _compute_alias_matrix(ctx: _EvalContext) -> dict[str, Any]:
    """General alias (bias) matrix ``A = (X1'X1)^-1 X1' X2``.

    With the fitted model ``X1`` and a set of potential extra terms ``X2``
    (the two-factor interactions not already in the model, and with
    ``alias_terms="quadratic"`` the squares of the numeric factors too), the least
    squares estimate of the fitted coefficients is biased by
    ``E[b1] = beta1 + A @ beta2``.  This generalizes :func:`alias_structure`
    (which only handles two-level fractional factorials) to any design / model.

    Returns the ``matrix`` (nested lists), the ``model_terms`` (rows) and
    ``alias_terms`` (columns), the worst single bias ``max_abs``, the maximum
    over the main-effect rows ``max_abs_main_effect_rows``, and the Frobenius
    norm ``frobenius_norm``.
    """
    if ctx.is_singular:
        return {"alias_matrix": None, "note": ctx.no_fit_note}

    assert ctx.XtX_inv is not None
    X2, alias_terms = _alias_columns(ctx)
    if X2.shape[1] == 0:
        outside = "second-order terms" if ctx.alias_terms == "quadratic" else "two-factor interactions"
        return {
            "alias_matrix": {
                "matrix": [],
                "model_terms": list(ctx.column_names),
                "alias_terms": [],
                "max_abs": 0.0,
                "max_abs_main_effect_rows": 0.0,
                "frobenius_norm": 0.0,
                "note": f"No {outside} outside the model to alias against.",
            }
        }

    alias = ctx.XtX_inv @ ctx.X.T @ X2
    main_rows = [i for i, order in enumerate(_column_orders(ctx)) if order == 1]
    max_abs = float(np.max(np.abs(alias)))
    max_main = float(np.max(np.abs(alias[main_rows, :]))) if main_rows else 0.0
    return {
        "alias_matrix": {
            "matrix": alias.tolist(),
            "model_terms": list(ctx.column_names),
            "alias_terms": alias_terms,
            "max_abs": max_abs,
            "max_abs_main_effect_rows": max_main,
            "frobenius_norm": float(np.linalg.norm(alias)),
        }
    }


_FDS_QUANTILES = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)


def _compute_fds(ctx: _EvalContext) -> dict[str, Any]:
    """Fraction-of-design-space (FDS) distribution of the prediction variance.

    Samples the scaled prediction variance ``d(x) = x' (X'X)^-1 x`` over the
    whole design region (not just the design points), returning quantiles of
    the curve together with the region average (I / V-optimality) and maximum
    (G-optimality) in ``sigma^2`` units, plus the run-count-scaled SPV variants
    (multiplied by ``N``).  The region settings are echoed back for
    reproducibility.

    When ``ctx.fds_resolution`` is set, a dense ``curve`` sub-dict is added with
    ``fraction``, ``prediction_variance``, and ``scaled_prediction_variance``
    arrays of that length, evaluated on evenly spaced fractions in ``[0, 1]``
    (the endpoints are the minimum and maximum prediction variance) - suitable
    for drawing a smooth FDS plot.  The coarse 11-point ``quantiles`` summary is
    always present for backward compatibility.

    The curve, the quantiles and the average come from the uniform sample of the
    region, since the FDS curve is the distribution over the region; boundary points
    would bias it upward. Its value at fraction 1 is the maximum over the region,
    which the boundary points added by ``include_vertices`` help locate, so the curve
    ends at ``max_prediction_variance``. That is the value ``g_efficiency`` uses with the default
    ``max_search="sample"``; with ``"optimize"`` it uses the larger one that its search finds.
    """
    if ctx.is_singular:
        return {"fds": None, "note": ctx.no_fit_note}

    pv, boundary = _region_prediction_variance(ctx)
    pv = np.sort(pv)
    avg = float(pv.mean())
    mx = float(np.max(np.concatenate([pv, boundary])))
    quantile_values = np.quantile(pv, _FDS_QUANTILES)
    quantile_values[-1] = mx  # fraction 1 is the maximum over the region
    quantiles = {f"{q:g}": float(v) for q, v in zip(_FDS_QUANTILES, quantile_values, strict=True)}
    payload: dict[str, Any] = {
        "region": _region_label(ctx.region),
        "n_samples": len(pv),
        "include_vertices": ctx.include_vertices,
        "random_seed": ctx.random_state if isinstance(ctx.random_state, int) else None,
        "fds_resolution": ctx.fds_resolution,
        "quantiles": quantiles,
        "average_prediction_variance": avg,
        "max_prediction_variance": mx,
        "scaled_average_prediction_variance": avg * ctx.N,
        "scaled_max_prediction_variance": mx * ctx.N,
    }
    if ctx.fds_resolution is not None:
        if ctx.fds_resolution < 2:
            raise ValueError(f"fds_resolution must be at least 2, got {ctx.fds_resolution}.")
        fractions = np.linspace(0.0, 1.0, ctx.fds_resolution)
        curve = np.quantile(pv, fractions)  # non-decreasing; endpoints are min and max
        curve[-1] = mx
        payload["curve"] = {
            "fraction": fractions.tolist(),
            "prediction_variance": curve.tolist(),
            "scaled_prediction_variance": (curve * ctx.N).tolist(),
        }
    return {"fds": payload}


def _compute_prediction_variance(ctx: _EvalContext) -> dict[str, Any]:
    """Prediction variance ``d(x) = x' (X'X)^-1 x`` at each point of a region given as points, else at each run."""
    if ctx.is_singular:
        return {"prediction_variance": None, "note": ctx.no_fit_note}

    # ``XtX_inv`` is non-None whenever the design is not singular (guarded above).
    assert ctx.XtX_inv is not None
    if isinstance(ctx.region, pd.DataFrame):
        pv = _prediction_variance_of_frame(ctx, ctx.region)
    else:
        pv = _prediction_variance_at_points(ctx.X, ctx.XtX_inv)
    pv_list = [float(v) for v in pv]
    return {
        "prediction_variance": pv_list,
        "mean": float(np.mean(pv)),
        "max": float(np.max(pv)),
        "min": float(np.min(pv)),
    }


def _compute_estimation_efficiency(ctx: _EvalContext) -> dict[str, Any]:
    """Each coefficient's relative standard error, and the increase in its confidence-interval length.

    The relative standard error is ``sqrt(c_jj)``, with ``c = (X'X)^-1``: the coefficient's
    standard error in units of sigma, known before any run is made. An ideal design of ``N``
    runs (orthogonal, every column at -1 or +1) has ``c_jj = 1 / N``; the increase in the
    length of the confidence interval over it is ``sqrt(N c_jj) - 1``, 0 for the ideal design.
    Unlike the VIF, which sees only the correlation between terms, it also counts a column
    that is not always at -1 or +1, such as a factor at its centre in some runs. With ``sigma``
    given, ``standard_error`` is the relative standard error times sigma. A label factor of three or
    more levels is in orthogonal contrasts unless ``categorical_coding`` says otherwise, so its standard
    errors are not those of the effect-coded coefficients a fit reports.
    """
    if ctx.is_singular:
        return {"estimation_efficiency": None, "note": ctx.no_fit_note}
    assert ctx.XtX_inv is not None
    variances = np.diag(ctx.XtX_inv)
    return {
        "estimation_efficiency": {
            name: {
                "relative_standard_error": float(np.sqrt(variance)),
                "ci_length_increase": float(np.sqrt(ctx.N * variance) - 1.0),
                **({"standard_error": float(np.sqrt(variance) * ctx.sigma)} if ctx.sigma is not None else {}),
            }
            for name, variance in zip(ctx.column_names, variances, strict=True)
        }
    }


def _compute_vif(ctx: _EvalContext) -> dict[str, Any]:
    """Variance inflation factor of each model term (excluding the intercept).

    ``VIF_j = c_jj * sum_i (x_ij - mean_j)^2`` with ``c = (X'X)^-1``. For a model with an
    intercept this is the classical ``1 / (1 - R_j^2)``, with ``R_j^2`` from regressing
    column ``j`` on the other columns. A Scheffé mixture model has no intercept, and its
    linear blending columns sum to one, so the classical form (which centers the columns)
    is undefined for them; the same expression is reported, as commercial software does: it is finite
    whenever the model is estimable, and the cross-product terms read as usual.

    With random effects ``c = (X' V^-1 X)^-1``, and the sum of squares is taken in the same metric,
    about the generalized least squares mean: ``z' V^-1 z``, with ``z`` the column less that mean. The VIF
    is then still the coefficient's variance over what it would be were its column orthogonal to the
    others in the same groups of runs, so it is 1 for every term of an orthogonal split-plot design.
    What setting a factor once for each whole plot costs its coefficient is no collinearity, and is in
    ``estimation_efficiency``.
    """
    if ctx.is_singular:
        return {"vif": None, "note": ctx.no_fit_note}

    assert ctx.XtX_inv is not None
    centred_ss = ((ctx.X - ctx.X.mean(axis=0)) ** 2).sum(axis=0)
    if ctx.random_effects:
        with_constant = ctx.information(np.column_stack([np.ones(ctx.N), ctx.X]))
        centred_ss = np.diag(ctx.information(ctx.X - with_constant[0, 1:] / with_constant[0, 0]))
    vif = np.diag(ctx.XtX_inv) * centred_ss
    return {"vif": {name: float(vif[i]) for i, name in enumerate(ctx.column_names) if not _is_intercept_col(name)}}


def _compute_condition_number(ctx: _EvalContext) -> dict[str, Any]:
    """Condition number of the model matrix X; None for a model the design cannot fit, whose X has no finite one.

    With fewer runs than terms ``np.linalg.cond`` compares the singular values of the runs only, and
    so passes over the directions the design says nothing of. A model of full rank with nearly collinear
    columns has its number, however large, also where ``X'X`` has no inverse in double precision.
    """
    if ctx.rank < ctx.p:
        return {"condition_number": None, "note": ctx.no_fit_note}
    cn = float(np.linalg.cond(ctx.X))
    return {"condition_number": cn}


def _compute_scaled_condition_number(ctx: _EvalContext) -> dict[str, Any]:
    """Condition number of the model matrix X with each column scaled to unit length.

    The scaling removes what the factors' units contribute, so the number measures only how
    nearly the columns are collinear: 1 for orthogonal columns, whatever their units. Belsley,
    Kuh and Welsch scale this way for their condition indexes; RS/Discover prints it as Cond. No.
    None for a model the design cannot fit, as for ``condition_number``.
    """
    if ctx.rank < ctx.p:
        return {"scaled_condition_number": None, "note": ctx.no_fit_note}
    return {"scaled_condition_number": float(np.linalg.cond(_unit_length_columns(ctx.X)[0]))}


def _test_power(ncp: float | np.ndarray, dfn: int, dfd: float | np.ndarray, alpha: float) -> float | np.ndarray:
    """Power of an F test on *dfn* and *dfd* degrees of freedom at noncentrality *ncp*, at level *alpha*.

    An infinite *dfd* is the test of a known sigma: ``dfn`` times the F statistic is then a
    chi-square on *dfn* degrees of freedom (a z test squared, for one column).
    """
    if np.all(np.isinf(dfd)):
        return 1.0 - stats.ncx2.cdf(stats.chi2.ppf(1.0 - alpha, dfn), dfn, ncp)
    return 1.0 - stats.ncf.cdf(stats.f.ppf(1.0 - alpha, dfn, dfd), dfn, dfd, ncp)


def _coefficient_power(
    coefficient_over_sigma: float | np.ndarray, c_jj: float, df_resid: float, alpha: float
) -> float | np.ndarray:
    """Power of the 1-df F-test of one coefficient, ``beta_j = 0``, at level *alpha*.

    The noncentrality is ``(beta_j / sigma)**2 / c_jj``, with ``c_jj`` the coefficient's
    diagonal element of ``(X'X)^-1``; *df_resid* is the error degrees of freedom (infinite when
    sigma is known).
    """
    return _test_power(np.asarray(coefficient_over_sigma, dtype=float) ** 2 / c_jj, 1, df_resid, alpha)


def _term_ncp(coefficient_over_sigma: float, c_block: np.ndarray) -> float:
    """Noncentrality ``b' c_block^-1 b`` of a term whose ``r`` columns each have *coefficient_over_sigma*."""
    b = np.full(c_block.shape[0], coefficient_over_sigma)
    return float(b @ np.linalg.solve(c_block, b))


def _term_power(coefficient_over_sigma: float, c_block: np.ndarray, df_resid: float, alpha: float) -> float | None:
    """Power of the F test that every column of a term is zero, at level *alpha*; None with no error to test against.

    Each of the term's ``r`` columns has the coefficient *coefficient_over_sigma* (in units of
    sigma), and ``c_block`` is the term's block of ``(X'X)^-1``: the test has ``r`` and
    *df_resid* degrees of freedom (infinite when sigma is known).
    """
    if df_resid <= 0:
        return None
    return float(_test_power(_term_ncp(coefficient_over_sigma, c_block), c_block.shape[0], df_resid, alpha))


def _multi_column_terms(ctx: _EvalContext) -> dict[str, list[int]]:
    """Each model term with two or more columns (a categorical factor of three or more levels), by column index."""
    position = {name: i for i, name in enumerate(ctx.column_names)}
    terms: dict[str, list[int]] = {}
    for term, columns in ctx.design_info.term_name_slices.items():
        index = [position[n] for n in ctx.design_info.column_names[columns] if n in position]
        if len(index) > 1 and not ctx.blending_terms.intersection(ctx.design_info.column_names[columns]):
            terms[term] = index
    return terms


def _compute_power(ctx: _EvalContext) -> dict[str, Any]:
    """Power of the t-test (an F-test on 1 df) of each model coefficient against zero.

    ``effect_size`` is the anticipated *coefficient* in coded units, not the high-minus-low
    effect: for a two-level factor coded -1 / +1 a high-minus-low effect of ``delta`` is a coefficient of ``delta / 2``.
    The noncentrality is ``effect_size**2 / (sigma**2 c_jj)``, with ``c = (X'X)^-1``. Runs that share
    random effects give each test its own degrees of freedom (:meth:`_EvalContext.test_df`).

    For a Scheffé mixture model the linear blending coefficients are left out: they are
    the expected responses of the pure components, and testing one against zero is not
    a meaningful hypothesis (the mixture analysis tests them jointly, for equality).

    A term with several columns (a categorical factor of three or more levels) is also
    tested whole, by the F test that all its columns are zero, each column's coefficient
    at ``effect_size``: ``effect_power`` (or ``effect_power_curves``), keyed by term. That is
    the ANOVA's test, on the residual degrees of freedom whether sigma is known or not (a
    known sigma changes only the test of each coefficient), so a model with none tests no
    term whole. ``effect_power_sigma_known`` says so beside it, and is always False.
    """
    if ctx.is_singular:
        return {
            "power": None,
            "note": ctx.no_fit_note,
            "power_sigma_known": bool(ctx.sigma_known),
        }

    sigma = ctx.sigma if ctx.sigma is not None else 1.0
    residual_df = ctx.N - ctx.p

    if ctx.error_df(residual_df) <= 0:
        return {
            "power": None,
            "note": "No residual degrees of freedom (saturated model); with sigma_known the tests need none.",
            "power_sigma_known": bool(ctx.sigma_known),
        }

    assert ctx.XtX_inv is not None  # guaranteed by not is_singular
    terms = _tested_columns(ctx)
    whole = _multi_column_terms(ctx) if residual_df > 0 else {}
    column_df = {i: ctx.error_df(float(ctx.test_df([i])[0])) for i, _ in terms}
    term_df = {term: float(ctx.test_df(index)[0]) for term, index in whole.items()}

    xtx_inv = ctx.XtX_inv

    def power_at(coefficient: float, i: int) -> float | None:
        return _term_power(coefficient / sigma, xtx_inv[np.ix_([i], [i])], column_df[i], ctx.alpha)

    def term_power_at(coefficient: float, term: str) -> float | None:
        index = whole[term]
        return _term_power(coefficient / sigma, xtx_inv[np.ix_(index, index)], term_df[term], ctx.alpha)

    result: dict[str, Any]
    if ctx.effect_size is not None:
        result = {"power": {name: power_at(ctx.effect_size, i) for i, name in terms}}
        if whole:
            result["effect_power"] = {term: term_power_at(ctx.effect_size, term) for term in whole}
    else:
        # No effect_size: power curves over a range of coefficients
        effect_sizes = np.linspace(0.5 * sigma, 3.0 * sigma, 20)
        result = {
            "power_curves": {
                name: [{"effect_size": float(es), "power": power_at(float(es), i)} for es in effect_sizes]
                for i, name in terms
            },
            "sigma": float(sigma),
        }
        if whole:
            result["effect_power_curves"] = {
                term: [{"effect_size": float(es), "power": term_power_at(float(es), term)} for es in effect_sizes]
                for term in whole
            }
    result["power_sigma_known"] = bool(ctx.sigma_known)  # which test the powers are of: the normal, or the t
    if whole:
        result["effect_power_sigma_known"] = False  # the ANOVA's F test, whose error is always the residual's
    result.update(_power_note(ctx, {name: column_df[i] for i, name in terms} | term_df))
    if not ctx.is_scheffe:
        result.update(_power_alias_exposure(ctx, [name for _, name in terms]))
    return result


def _power_note(ctx: _EvalContext, error_df: dict[str, float]) -> dict[str, str]:
    """Return the note on the tests that have no power here: the blending terms, and those with no error."""
    untested = [name for name, df in error_df.items() if df <= 0]
    notes = ([_BLENDING_NOTE] if ctx.blending_terms else []) + ([untested_note(untested)] if untested else [])
    return {"note": " ".join(notes)} if notes else {}


def untested_note(names: Sequence[str]) -> str:
    """Say which tests have no error to be made against, where the runs share random effects."""
    return (
        f"{', '.join(names)}: no power, as the model leaves no degrees of freedom for the error of "
        f"{'this test' if len(names) == 1 else 'these tests'}, the differences between the groups. Use more groups "
        "(more whole plots, for example), or a smaller model."
    )


#: The most copies of a design ``replicates_for_power`` looks through.
_MAX_REPLICATES = 1000

_BLENDING_NOTE = (
    "The linear blending terms are not tested against zero, so they have no power here; the "
    "mixture analysis tests them jointly for equality."
)


def _fixed_blocks(ctx: _EvalContext) -> int:
    """Count the fixed blocks the model fits (one more than its block columns): 0 when it fits none."""
    columns = sum(
        len(ctx.design_info.column_names[columns])
        for term, columns in ctx.design_info.term_name_slices.items()
        if term in {"Block", "C(Block)"}
    )
    return columns + 1 if columns else 0


def _tested_columns(ctx: _EvalContext) -> list[tuple[int, str]]:
    """Each model column whose coefficient is tested against zero, by index: not the intercept nor a blending term."""
    return [
        (i, name)
        for i, name in enumerate(ctx.column_names)
        if not _is_intercept_col(name) and name not in ctx.blending_terms
    ]


def _compute_replicates_for_power(ctx: _EvalContext) -> dict[str, Any]:
    """Find the copies of the design each test needs for its power to reach ``target_power``.

    A copy is every run of the design, its center runs too, and is run in blocks and whole plots
    of its own. The design run ``m`` times over has ``m`` times the information of one copy, so a
    test's noncentrality is ``m`` times its noncentrality in one copy, and its residual has
    ``m N - p - (m - 1) b`` degrees of freedom, with ``b`` the fixed blocks the model fits (0 when
    it fits none). Runs that share random effects give each test its own degrees of freedom instead
    (:meth:`_EvalContext.test_df`). A coefficient's test reads them, or none when ``sigma_known``; a term
    of several columns is tested whole on them either way, as in :func:`_compute_power`.
    Each tested coefficient, and each such term, gets the least ``m`` at which the power of its
    test, at a coefficient of ``effect_size``, reaches ``target_power``, with the ``m N`` runs that
    makes and the power reached. A test that needs more than :data:`_MAX_REPLICATES` copies gets None.
    """
    if ctx.effect_size is None or not np.isfinite(ctx.effect_size) or ctx.effect_size == 0:
        return {
            "replicates_for_power": None,
            "note": "replicates_for_power needs effect_size: the coefficient each test is to find, a finite "
            "number other than 0.",
        }
    if ctx.is_singular:
        return {"replicates_for_power": None, "note": ctx.no_fit_note}
    assert ctx.XtX_inv is not None  # guaranteed by not is_singular
    sigma = ctx.sigma if ctx.sigma is not None else 1.0
    copies = np.arange(1, _MAX_REPLICATES + 1)

    def error(i: int) -> np.ndarray:  # the degrees of freedom a coefficient's test reads
        return np.full(copies.shape, math.inf) if ctx.sigma_known else ctx.test_df([i], copies)

    def least(ncp: float, dfn: int, df: np.ndarray) -> dict[str, Any]:
        testable = df > 0
        power = np.where(testable, _test_power(copies * ncp, dfn, np.where(testable, df, 1.0), ctx.alpha), 0.0)
        reached = np.flatnonzero(power >= ctx.target_power)
        if not reached.size:
            return {"replicates": None, "runs": None, "power": None}
        m = int(copies[reached[0]])
        return {"replicates": m, "runs": m * ctx.N, "power": float(power[reached[0]])}

    coefficient = ctx.effect_size / sigma
    found: dict[str, Any] = {
        "target_power": ctx.target_power,
        "effect_size": ctx.effect_size,
        "sigma": float(sigma),
        "sigma_known": ctx.sigma_known,
        "coefficients": {
            name: least(coefficient**2 / ctx.XtX_inv[i, i], 1, error(i)) for i, name in _tested_columns(ctx)
        },
    }
    whole = _multi_column_terms(ctx)
    if whole:
        found["terms"] = {
            term: least(
                _term_ncp(coefficient, ctx.XtX_inv[np.ix_(index, index)]), len(index), ctx.test_df(index, copies)
            )
            for term, index in whole.items()
        }
    result: dict[str, Any] = {"replicates_for_power": found}
    out_of_reach = [
        name for part in ("coefficients", "terms") for name, m in found.get(part, {}).items() if m["replicates"] is None
    ]
    if not ctx.is_scheffe:  # copies of the design keep its aliases
        result.update(_power_alias_exposure(ctx, [name for _, name in _tested_columns(ctx)]))
    notes = [_BLENDING_NOTE] if ctx.blending_terms else []
    if out_of_reach:
        notes.append(
            f"{', '.join(out_of_reach)}: no power of {ctx.target_power} in {_MAX_REPLICATES} copies of the design."
        )
    if notes:
        result["note"] = " ".join(notes)
    return result


#: Jones and Nachtsheim's (2011) power study (their Table 6): each hypothesis the test of one kind
#: of term, in the model it is made in, averaged over every factor or pair of factors it can be asked of.
SCREENING_HYPOTHESES = (
    (1, "linear effect", "the constant and the factor"),
    (2, "quadratic effect", "main effects and the square"),
    (3, "interaction effect", "main effects and the interaction"),
    (4, "linear effect", "full quadratic model of the two factors"),
    (5, "quadratic effect", "full quadratic model of the two factors"),
    (6, "interaction effect", "full quadratic model of the two factors"),
)

#: Table 7's coefficients, in units of sigma, when no ``effect_size`` is given.
_SCREENING_EFFECT_SIZES = (1.0, 2.0, 3.0)


def _screening_tests(x: np.ndarray) -> dict[int, list[tuple[np.ndarray, list[int], set[tuple[int, ...]]]]]:
    """Return each hypothesis's tests: a model matrix, the columns tested, and the second-order terms it holds.

    A square is keyed by its factor ``(a,)``, an interaction by its two ``(a, b)``.
    """
    n, k = x.shape
    ones, pairs = np.ones((n, 1)), list(itertools.combinations(range(k), 2))
    tests: dict[int, list[tuple[np.ndarray, list[int], set[tuple[int, ...]]]]] = {
        h: [] for h, _, _ in SCREENING_HYPOTHESES
    }
    tests[1] = [(np.column_stack([ones, x[:, a]]), [1], set()) for a in range(k)]
    tests[2] = [(np.column_stack([ones, x, x[:, a] ** 2]), [k + 1], {(a,)}) for a in range(k)]
    tests[3] = [(np.column_stack([ones, x, x[:, a] * x[:, b]]), [k + 1], {(a, b)}) for a, b in pairs]
    for a, b in pairs:
        model = np.column_stack([ones, x[:, a], x[:, b], x[:, a] ** 2, x[:, b] ** 2, x[:, a] * x[:, b]])
        held = {(a,), (b,), (a, b)}
        tests[4].append((model, [1, 2], held))
        tests[5].append((model, [3, 4], held))
        tests[6].append((model, [5], held))
    return tests


def _is_aliased(model: np.ndarray, j: int, outside: np.ndarray) -> bool:
    """Say whether a second-order column outside the model is indistinguishable from model column ``j``.

    It is when it lies in the span of the model's columns but not of the others: the fit then
    cannot tell the two effects apart, which Jones and Nachtsheim (2011) call direct aliasing.
    """
    others = np.delete(model, j, axis=1)
    project = others @ np.linalg.pinv(others)
    tested = model[:, j] - project @ model[:, j]
    rest = outside - project @ outside
    tested_norm, rest_norms = np.linalg.norm(tested), np.linalg.norm(rest, axis=0)
    scale = np.linalg.norm(outside, axis=0) + 1.0
    live = rest_norms > 1e-8 * scale
    if not live.any() or tested_norm == 0:
        return False
    cosine = np.abs(tested @ rest[:, live]) / (tested_norm * rest_norms[live])
    return bool((cosine > 1 - 1e-9).any())


def _compute_screening_power(ctx: _EvalContext) -> dict[str, Any]:
    """Average power of the tests of a screening study, Jones and Nachtsheim's (2011) Tables 6 and 7.

    How likely the design is to detect one active term of each kind, in the model an analyst
    would fit to find it (their Table 6): (1) a linear effect, with the constant alone beside it; (2) a
    quadratic effect, the main effects and that square; (3) an interaction, the main effects and that interaction;
    and (4) to (6) a linear effect, a quadratic effect or the interaction in the full quadratic
    model of two factors. Each test is the t test of one coefficient against zero, its power as
    for the ``power`` metric (a coefficient of ``effect_size``, in units of ``sigma``, at level
    ``alpha``; Table 7's 1, 2 and 3 times sigma when no ``effect_size`` is given), and the powers
    are averaged over every factor or pair of factors the test can be asked of. The ``model``
    argument is not used: each hypothesis has its own models.

    A test is not estimable when its model is rank-deficient or, unless ``sigma_known``, leaves no
    residual degrees of freedom, and aliased when a second-order term outside its model cannot be told apart from the
    term tested (every square of a two-level design with center runs; an interaction of a
    resolution IV fraction). Neither has a power; the averages are over the other tests, and a
    hypothesis none of whose tests remains is reported as ``"aliased"`` or ``"not estimable"``,
    as Table 7 marks them; when no hypothesis has a power (a resolution III fraction), a note says
    so and points to the ``power`` metric. Only numeric factors can be studied this way.
    """
    if ctx.blending_terms or any(not pd.api.types.is_numeric_dtype(ctx.design_df[f]) for f in ctx.factor_names):
        return {
            "screening_power": None,
            "note": "The screening power study needs numeric factors only; it does not apply to mixture models "
            "or categorical factors.",
        }
    sigma = ctx.sigma if ctx.sigma is not None else 1.0
    sizes = [ctx.effect_size] if ctx.effect_size is not None else [e * sigma for e in _SCREENING_EFFECT_SIZES]
    x = ctx.design_df[ctx.factor_names].to_numpy(dtype=float)
    k = x.shape[1]
    every = {(a,): x[:, a] ** 2 for a in range(k)} | {
        (a, b): x[:, a] * x[:, b] for a, b in itertools.combinations(range(k), 2)
    }

    every_test, hypotheses = _screening_tests(x), []
    for number, effect, model in SCREENING_HYPOTHESES:
        powers, n_tests, n_aliased, n_not_estimable = [], 0, 0, 0
        for matrix, tested, held in every_test[number]:
            n_tests += len(tested)
            scaled, lengths = _unit_length_columns(matrix)
            error_df = ctx.column_df(scaled)
            information = ctx.information(scaled)
            if int(np.linalg.matrix_rank(scaled)) < matrix.shape[1] or error_df.max() <= 0 or is_singular(information):
                n_not_estimable += len(tested)
                continue
            inverse = np.linalg.inv(information) / np.outer(lengths, lengths)
            outside = np.column_stack([column for term, column in every.items() if term not in held] or [x[:, :0]])
            for j in tested:
                if _is_aliased(matrix, j, outside):
                    n_aliased += 1
                elif error_df[j] <= 0:
                    n_not_estimable += 1
                else:
                    power = _coefficient_power(np.array(sizes) / sigma, inverse[j, j], error_df[j], ctx.alpha)
                    powers.append(np.asarray(power).tolist())
        if not n_tests:
            continue
        status = "estimable" if powers else "aliased" if n_aliased else "not estimable"
        found = np.array(powers) if powers else None
        hypotheses.append(
            {
                "hypothesis": number,
                "effect": effect,
                "model": model,
                "status": status,
                "n_tests": n_tests,
                "n_aliased": n_aliased,
                "n_not_estimable": n_not_estimable,
                "average_power": None if found is None else found.mean(axis=0).tolist(),
                "min_power": None if found is None else found.min(axis=0).tolist(),
            }
        )
    result: dict[str, Any] = {
        "screening_power": {
            "effect_sizes": sizes,
            "sigma": float(sigma),
            "sigma_known": bool(ctx.sigma_known),
            "alpha": ctx.alpha,
            "hypotheses": hypotheses,
        }
    }
    if all(h["status"] != "estimable" for h in hypotheses):  # a resolution III fraction: every test aliased
        result["note"] = (
            "No test of the screening power study has a power: in each, the term tested cannot be told apart from a "
            "second-order term outside its model, or the model cannot be fitted (a main effect of a resolution III "
            "fraction is aliased with two-factor interactions). For the power of the coefficients of the model to "
            "be fitted, use the power metric."
        )
    return result


#: Smallest alias weight treated as a real bias rather than rounding noise.
_ALIAS_TOLERANCE = 1e-8


def _power_alias_exposure(ctx: _EvalContext, tested: list[str]) -> dict[str, Any]:
    """Say which tested coefficients the two-factor interactions outside the model would bias.

    The power assumes the fitted model holds. An active interaction outside it adds
    ``weight * beta`` to each coefficient it is aliased with (``weight`` from the alias
    matrix), which can shrink the effect the test sees below ``effect_size``, and its
    unfitted variation inflates the residual error. In a 12-run Plackett-Burman design
    every main effect carries a third of each interaction among the other factors, and
    the stated power can then be far above what the experiment delivers. Returns an
    empty dict when no tested coefficient is aliased.
    """
    X2, alias_terms = _omitted_two_factor_interactions(ctx)
    if X2.shape[1] == 0:
        return {}
    assert ctx.XtX_inv is not None  # guaranteed: _compute_power returned early for a singular design
    alias = np.abs(ctx.XtX_inv @ ctx.X.T @ X2)
    rows = {name: i for i, name in enumerate(ctx.column_names)}
    exposure = {
        name: {
            "aliased_interactions": int(np.sum(alias[rows[name]] > _ALIAS_TOLERANCE)),
            "max_abs_weight": float(alias[rows[name]].max()),
        }
        for name in tested
        if alias[rows[name]].max() > _ALIAS_TOLERANCE
    }
    if not exposure:
        return {}
    worst = max(v["max_abs_weight"] for v in exposure.values())
    return {
        "alias_exposure": exposure,
        "power_assumes": (
            f"No two-factor interaction outside the model is active. {len(exposure)} of the tested coefficients are "
            f"aliased with interactions among the {len(alias_terms)} left out (weights up to {worst:.3g}; see "
            "alias_matrix): an active one biases them, which can hide a real effect or show a false one"
            f"{'' if ctx.sigma_known else ', and inflates the residual error'}, so the real power can be much "
            "lower than stated. A design whose main "
            "effects are orthogonal to the interactions (a DSD, or resolution IV and above) avoids this."
        ),
    }


def _spans_constant(X: np.ndarray) -> bool:
    """Whether the constant column lies in the column space of *X*.

    True for a model with an intercept, and for a Scheffé mixture model, whose linear
    blending terms sum to one (so its ANOVA is corrected for the mean, as in Cornell).
    """
    ones = np.ones(X.shape[0])
    fitted = X @ np.linalg.lstsq(X, ones, rcond=None)[0]
    return bool(np.allclose(fitted, ones, atol=1e-8))


def _compute_degrees_of_freedom(ctx: _EvalContext) -> dict[str, Any]:
    """Degrees-of-freedom breakdown, from the rank of ``X``.

    ``model = rank - m``, ``residual = N - rank`` and ``total = N - m``, where ``m`` is
    1 when the model spans the constant (an intercept, or a Scheffé model) and 0
    otherwise. The residual splits into ``pure_error`` (replicated runs, ``N`` minus the
    number of distinct settings) and ``lack_of_fit``; both are always reported, as 0
    when there are no replicates. A rank-deficient model says so in a note.
    """
    rank = ctx.rank
    mean_df = int(_spans_constant(ctx.X))

    # Detect replicates by counting distinct factor-setting rows. Round the
    # quantitative columns to absorb floating-point noise; categorical (label)
    # columns are compared as-is (they cannot be rounded).
    design_sub = ctx.design_df[ctx.factor_names].copy()
    numeric_cols = [c for c in ctx.factor_names if pd.api.types.is_numeric_dtype(design_sub[c])]
    if numeric_cols:
        design_sub[numeric_cols] = design_sub[numeric_cols].round(10)
    n_distinct = len(design_sub.drop_duplicates())

    result: dict[str, Any] = {
        "degrees_of_freedom": {
            "model": rank - mean_df,
            "residual": ctx.N - rank,
            "total": ctx.N - mean_df,
            "pure_error": ctx.N - n_distinct,
            "lack_of_fit": n_distinct - rank,
        }
    }
    if rank < ctx.p:
        result["note"] = f"The model has {ctx.p} columns but rank {rank}; degrees of freedom are counted from the rank."
    return result


# ---------------------------------------------------------------------------
# Alias / confounding metrics (GF(2) arithmetic on generator words)
# ---------------------------------------------------------------------------


def _parse_word(word: str, factor_names: list[str]) -> frozenset[int]:
    """Parse a word like ``"ABCE"`` into a frozenset of factor indices.

    Also handles ``"I=ABCE"`` format (strips the ``I=`` prefix).
    """
    word = word.strip().removeprefix("I=")
    if word == "I":
        return frozenset()

    # a factor named twice cancels, as A * A = I: "AABC" is BC
    name_to_idx = {name: i for i, name in enumerate(factor_names)}
    if ":" in word or "*" in word:  # each part one factor's whole name, as _words.joined writes it
        parts = (part.strip().lstrip("+-") for part in re.split(r"[:*]", word))
        return _odd(name_to_idx[part] for part in parts if part in name_to_idx)

    # If all factor names are single chars, parse character-by-character
    if all(len(n) == 1 for n in factor_names):
        return _odd(name_to_idx[ch] for ch in word if ch in name_to_idx)

    # Multi-char names: try to match greedily (longest first)
    remaining = word
    indices = []
    sorted_names = sorted(name_to_idx.keys(), key=len, reverse=True)
    while remaining:
        matched = False
        for name in sorted_names:
            if remaining.startswith(name):
                indices.append(name_to_idx[name])
                remaining = remaining[len(name) :]
                matched = True
                break
        if not matched:
            remaining = remaining[1:]  # skip unrecognized character
    return _odd(indices)


def _odd(indices: Iterable[int]) -> frozenset[int]:
    """Return the factors named an odd number of times: the word their product is."""
    return frozenset(i for i, n in Counter(indices).items() if n % 2)


def _word_to_str(indices: frozenset[int], factor_names: list[str]) -> str:
    """Convert factor indices back to a word string: ``ABD``, or ``Temp:Feed`` for longer names."""
    if not indices:
        return "I"
    return joined((factor_names[i] for i in sorted(indices)), factor_names)


def _multiply_words(w1: frozenset[int], w2: frozenset[int]) -> frozenset[int]:
    """Multiply two words in GF(2) - symmetric difference of factor sets."""
    return w1.symmetric_difference(w2)


_SignedWord = tuple[frozenset[int], int]


def _generator_sign(lhs: str, rhs: str) -> int:
    """Return -1 when exactly one side of a generator is negated (``D=-ABC``), else +1."""
    return -1 if lhs.strip().startswith("-") != rhs.strip().startswith("-") else 1


def _signed_defining_relation(generators: list[str], factor_names: list[str]) -> list[_SignedWord]:
    """Compute the full defining relation, with the sign of every word.

    Each generator like ``"D=ABC"`` produces the word ``ABCD``; ``"D=-ABC"`` produces
    ``-ABCD``, since its runs satisfy ``ABCD = -1``.  The full defining relation is the
    closure under GF(2) multiplication of the generator words (all non-empty subsets);
    the sign of a product is the product of the signs.

    Raises
    ------
    ValueError
        If the relation has more than ``MAX_RELATION_WORDS`` words (24 generators), which would not fit in memory.
    """
    if (n_words := 2 ** len(generators) - 1) > MAX_RELATION_WORDS:
        msg = (
            f"The defining relation of these {len(generators)} generators has {n_words:,} words, more than the "
            f"{MAX_RELATION_WORDS:,} that can be listed."
        )
        raise ValueError(msg)
    base_words: list[_SignedWord] = []
    for gen in generators:
        lhs, _, rhs = gen.partition("=")
        word = _multiply_words(_parse_word(lhs, factor_names), _parse_word(rhs, factor_names))
        base_words.append((word, _generator_sign(lhs, rhs)))

    signed: dict[frozenset[int], int] = {}
    for r in range(1, len(base_words) + 1):
        for subset in itertools.combinations(base_words, r):
            product: frozenset[int] = frozenset()
            sign = 1
            for w, s in subset:
                product = _multiply_words(product, w)
                sign *= s
            if product:  # exclude identity
                signed[product] = sign

    return sorted(signed.items(), key=lambda ws: (len(ws[0]), sorted(ws[0])))


def _defining_relation_from_generators(generators: list[str], factor_names: list[str]) -> list[frozenset[int]]:
    """Compute the words of the full defining relation from generator strings, without their signs.

    See :func:`_signed_defining_relation`; the word lengths (resolution, wordlength
    pattern) do not depend on the signs.
    """
    return [word for word, _sign in _signed_defining_relation(generators, factor_names)]


def _signed_word_str(word: frozenset[int], sign: int, factor_names: list[str]) -> str:
    """Render a word with a leading ``-`` when its sign is negative."""
    return ("-" if sign < 0 else "") + _word_to_str(word, factor_names)


def _defining_relation_strings(generators: list[str], factor_names: list[str]) -> list[str]:
    """Return the defining relation as ``"I=ABCD"`` / ``"I=-ABCD"`` strings, signs included."""
    return [f"I={_signed_word_str(w, s, factor_names)}" for w, s in _signed_defining_relation(generators, factor_names)]


#: The most words a defining relation found from the runs may have: 2 to the power of the factors less the
#: runs' log 2. A saturated design of 31 factors in 32 runs has 2**26 words, which would not fit in memory.
_MOST_WORDS_FROM_RUNS = 2**16


def _gf2_reduced(vectors: list[int], n_bits: int) -> tuple[list[int], list[int]]:
    """Return the reduced row echelon form over GF(2) of bit vectors, and the bit of each row's pivot."""
    rows, pivots = list(vectors), list[int]()
    for bit in range(n_bits):
        pivot = next((i for i in range(len(pivots), len(rows)) if rows[i] >> bit & 1), None)
        if pivot is None:
            continue
        top = len(pivots)
        rows[top], rows[pivot] = rows[pivot], rows[top]
        rows = [row ^ rows[top] if i != top and row >> bit & 1 else row for i, row in enumerate(rows)]
        pivots.append(bit)
    return rows[: len(pivots)], pivots


def _coset_from_runs(ctx: _EvalContext) -> tuple[int, list[int], list[int]] | str:
    """Return the runs of a regular two-level fraction as a coset ``first + V``, or why they are not one.

    A run is a bit vector with a 1 where a factor is at its low level. The runs, the center runs
    aside (every numeric factor at the middle of its range), are a regular fraction when their
    distinct settings are a coset ``first + V`` of a subspace ``V`` of GF(2)^k. Returns ``first``,
    the reduced basis of ``V``, and the bit of each basis vector's pivot.
    """
    names = _treatment_names(ctx)
    numeric = np.array([pd.api.types.is_numeric_dtype(ctx.design_df[name]) for name in names])
    signs = []
    for name, is_numeric in zip(names, numeric, strict=True):
        values = ctx.design_df[name]
        if is_numeric:
            low, high = float(values.min()), float(values.max())
            signs.append(
                np.zeros(len(values)) if high == low else (2 * values.to_numpy(float) - low - high) / (high - low)
            )
        elif (column := _two_level_signs(values)) is not None:
            signs.append(column)
        else:
            n_levels = values.nunique()
            return f"The factor {name!r} has {n_levels} level{'' if n_levels == 1 else 's'}: not a two-level fraction."
    coded = np.column_stack(signs)
    center = np.all(np.isclose(coded[:, numeric], 0), axis=1) if numeric.any() else np.zeros(len(coded), dtype=bool)
    runs = coded[~center]  # the center runs take no part in the aliasing
    if len(runs) == 0 or not np.allclose(np.abs(runs), 1):
        return "The runs are not all at the two levels of each factor, besides center runs."
    settings = sorted({int(sum(1 << i for i in range(len(names)) if run[i] < 0)) for run in runs})
    first = settings[0]
    basis, pivots = _gf2_reduced([s ^ first for s in settings], len(names))
    if len(settings) != 2 ** len(basis):
        return "The runs are not a regular fraction: their settings are not a coset of a subspace of GF(2)."
    return first, basis, pivots


_FULL_FACTORIAL = "A full factorial, not a fractional factorial: no word of the factors is constant over the runs."


def _signed_words_from_runs(ctx: _EvalContext) -> tuple[list[_SignedWord] | None, str]:
    """Find the defining relation of a regular two-level fraction from its runs, with each word's sign.

    The words whose product column is constant over the runs are the dual of ``V`` (see
    :func:`_coset_from_runs`), and a word's sign is its product at any run. Returns the words,
    or None and why not.
    """
    found = _coset_from_runs(ctx)
    if isinstance(found, str):
        return None, found
    first, basis, pivots = found
    k = len(_treatment_names(ctx))
    if len(basis) == k:
        return [], _FULL_FACTORIAL
    if 2 ** (k - len(basis)) > _MOST_WORDS_FROM_RUNS:
        return None, f"The defining relation has 2^{k - len(basis)} words, more than are listed."
    dual = [
        1 << f | sum(1 << p for p, row in zip(pivots, basis, strict=True) if row >> f & 1)
        for f in range(k)
        if f not in pivots
    ]
    words = [0]
    for generator in dual:
        words += [word ^ generator for word in words]
    signed = [
        (frozenset(i for i in range(k) if word >> i & 1), -1 if (word & first).bit_count() % 2 else 1)
        for word in words[1:]
    ]
    return sorted(signed, key=lambda ws: (len(ws[0]), sorted(ws[0]))), ""


def _shortest_word_from_runs(ctx: _EvalContext) -> tuple[int | None, str]:
    """Return the length of the shortest word of the defining relation found from the runs, or None and why not.

    A word is in the relation when it has an even number of factors in each basis vector of ``V``:
    when its factors' columns of the basis, each an integer with a bit per basis vector, add to 0.
    Searching the words by length finds the resolution even when the relation is too long to list.
    """
    found = _coset_from_runs(ctx)
    if isinstance(found, str):
        return None, found
    _first, basis, _pivots = found
    k = len(_treatment_names(ctx))
    if len(basis) == k:
        return None, _FULL_FACTORIAL
    columns = [sum((row >> j & 1) << i for i, row in enumerate(basis)) for j in range(k)]
    return next(
        size
        for size in range(1, k + 1)
        for subset in itertools.combinations(columns, size)
        if not functools.reduce(operator.xor, subset)
    ), ""


def _compute_defining_relation(ctx: _EvalContext) -> dict[str, Any]:
    """Compute the defining relation from the generators, else return the recorded one, else find it from the runs."""
    if ctx.generators:
        return {"defining_relation": _defining_relation_strings(ctx.generators, ctx.factor_names)}
    if ctx.defining_relation:
        return {"defining_relation": ctx.defining_relation}
    words, why = _signed_words_from_runs(ctx)
    if not words:
        return {"defining_relation": None, "note": why}
    names = _treatment_names(ctx)
    return {"defining_relation": [f"I={_signed_word_str(w, s, names)}" for w, s in words]}


def _compute_resolution(ctx: _EvalContext) -> dict[str, Any]:
    """Design resolution = minimum word length in the defining relation, found from the runs without generators."""
    if ctx.resolution is not None:
        return {"resolution": ctx.resolution, "roman": _roman(ctx.resolution)}

    if not ctx.generators:
        shortest, why = _shortest_word_from_runs(ctx)
        if shortest is None:
            return {"resolution": None, "roman": None, "note": why}
        return {"resolution": shortest, "roman": _roman(shortest)}

    if _counted(ctx.generators, ctx.factor_names):
        counts = _word_length_counts(ctx.generators, ctx.factor_names)
        lengths = [length for length, n in enumerate(counts) if length and n]
    else:
        lengths = [len(w) for w in _defining_relation_from_generators(ctx.generators, ctx.factor_names)]
    if not lengths:
        return {"resolution": None, "roman": None, "note": "No defining relation words found."}

    res = min(lengths)
    return {"resolution": res, "roman": _roman(res)}


def _generator_chains_apply(ctx: _EvalContext) -> bool:
    """Whether the generators' alias chains describe the whole design.

    They do for a (fractional) factorial, center points included. The axial runs of a
    central composite design (or any other runs added to a fractional cube) break part
    of that aliasing, so for those designs the chains are found from the design itself.
    """
    return bool(ctx.generators) and (ctx.design_type is None or "factorial" in ctx.design_type)


def _cube_only_note(ctx: _EvalContext) -> str:
    return (
        f"The generators describe only the fractional cube of this {ctx.design_type!r} design; its other runs "
        "break part of the cube's aliasing, so the aliasing is found from the correlations of the whole design."
    )


def _compute_alias_structure(ctx: _EvalContext) -> dict[str, Any]:
    """Alias structure: which effects are aliased with which others.

    Uses GF(2) arithmetic when the generators describe the whole design; falls back to
    correlation-based detection otherwise. The chains list full aliases only. Outside the regular
    fractions two effects can also be aliased in part, as in a Plackett-Burman design; the note
    then counts those pairs and says where to read them (:func:`_note_beyond_full_aliases`).
    """
    if _generator_chains_apply(ctx):
        return _alias_structure_from_generators(ctx)
    return _alias_structure_from_correlation(ctx) | _note_beyond_full_aliases(ctx)


def _treatment_names(ctx: _EvalContext) -> list[str]:
    """Return the factors the generators speak of: a ``Block`` or ``RunOrder`` column named in the model is not one."""
    return [name for name in ctx.factor_names if name not in {"Block", "RunOrder"}]


#: Settings of a factor closer than this fraction of its range are one setting, and mirror each other.
_SAME_SETTING = 1e-9
#: Most distinct settings of a factor whose pairs are searched for its center.
_MOST_SETTINGS = 2000


def _center_of_symmetry(values: np.ndarray) -> float:
    """Return the setting about which the most runs have a mirrored setting: the center of a factor's settings.

    A run lost from a symmetric design, or one added to it, moves the middle of the range and not this
    center. It is the middle of the range for a symmetric design, and a tie goes to the center nearest that
    middle, as it does for the levels 0, 1 and 10 run equally often, which have no center of symmetry.
    """
    ordered = np.sort(values)
    middle = float(ordered[0] + ordered[-1]) / 2.0
    same = max(_SAME_SETTING * float(ordered[-1] - ordered[0]), relative_tolerance(ordered, rtol=1e-12))
    first = np.flatnonzero(np.diff(ordered, prepend=-np.inf) > same)
    if len(first) > _MOST_SETTINGS:
        # shortcut: the pairs of settings are too many to hold; group their sums in parts if such a design is met.
        return middle
    levels, runs = ordered[first], np.diff(first, append=len(ordered))
    # Two levels mirror each other about half their sum, and a level mirrors itself. So a center's runs are
    # those of every pair of levels with its sum.
    i, j = np.triu_indices(len(levels))
    sums = levels[i] + levels[j]
    order = np.argsort(sums)
    start = np.flatnonzero(np.diff(sums[order], prepend=-np.inf) > 2.0 * same)
    mirrored = np.add.reduceat(np.where(i == j, runs[i], runs[i] + runs[j])[order], start)
    centers = np.add.reduceat(sums[order], start) / np.diff(start, append=len(order)) / 2.0
    best = centers[mirrored == mirrored.max()]
    away = np.abs(best - middle)
    return float(best[away <= away.min() + same].mean())  # two at one distance, one on each side: the middle


def _mixture_components(ctx: _EvalContext) -> list[str]:
    """Return the factors that are the components of a mixture, whose proportions add to 1 in every run.

    Those the region or a Scheffe model declares; else every factor, when no setting is below 0 and each run adds
    to 1 within the rounding of written proportions (three of 0.333).
    """
    if isinstance(ctx.region, DesignRegion) and ctx.region.kind in ("mixture", "mixture_process"):
        return [f.name for f in ctx.region.factors if f.type == FactorType.mixture]
    names = _treatment_names(ctx)
    if ctx.is_scheffe:
        return names
    settings = ctx.design_df[names]
    if not all(pd.api.types.is_numeric_dtype(settings[name]) for name in names):
        return []
    proportions = settings.to_numpy(dtype=float)
    adds_to_one = np.allclose(proportions.sum(axis=1), 1.0, rtol=0, atol=BLEND_SUM_TOLERANCE)
    blends = len(names) > 1 and proportions.min() >= 0 and adds_to_one
    return names if blends else []


def _coded_about_center(ctx: _EvalContext) -> pd.DataFrame:
    """Return the design with each numeric factor measured from its center, in units of half its range.

    An effect is one of coded factors: with levels 150 and 170 the product of two factors is nearly a
    combination of the factors themselves, whatever the design. The center is
    :func:`_center_of_symmetry`. A factor that does not vary, one of labels, and the components of a
    mixture, which have no coded units, stay as they are.
    """
    design = ctx.design_df.copy()
    components = _mixture_components(ctx)
    for name in ctx.factor_names:
        if name in components or not pd.api.types.is_numeric_dtype(design[name]):
            continue
        values = design[name].astype(float)
        low, high = float(values.min()), float(values.max())
        if high - low > relative_tolerance([low, high], rtol=1e-12):  # else rounding in a constant setting
            design[name] = (values - _center_of_symmetry(values.to_numpy())) / ((high - low) / 2.0)
    return design


def _runs_off_center(ctx: _EvalContext) -> np.ndarray:
    """Mark the runs that are not center runs: those with a numeric factor away from its center.

    A center run has every numeric factor coded zero, so the column of an effect of those
    factors is zero there. It tells such an effect apart from the blocks only through its
    difference from the other runs of its block, which is the curvature, so the blocks are
    judged without it. A design with no numeric factor has no center runs.
    """
    numeric = [name for name in _treatment_names(ctx) if pd.api.types.is_numeric_dtype(ctx.design_df[name])]
    if not numeric:
        return np.ones(len(ctx.design_df), dtype=bool)
    return ~np.isclose(_coded_about_center(ctx)[numeric].to_numpy(dtype=float), 0.0).all(axis=1)


def _lost_to_blocks(columns: np.ndarray, ctx: _EvalContext) -> bool:
    """Whether a term cannot be told apart from the blocks, in whole or in part.

    A term confounded with the blocks has a direction among its columns that is one value
    in each block: an effect along it is a difference between blocks. That is so when the
    largest canonical correlation between the term's columns and the block indicators
    passes the threshold that calls two columns aliased. It does not depend on how a
    categorical factor is coded, and for one column it is the correlation of the column
    with its block means. Center runs are left out (:func:`_runs_off_center`).
    """
    labels = ctx.block_labels
    used = np.zeros(0, dtype=bool) if labels is None else _runs_off_center(ctx)
    if labels is None or not used.any():
        return False  # no blocks, or no run but center runs
    columns, labels = np.atleast_2d(columns.T).T[used], labels[used]
    centered = columns - columns.mean(axis=0)
    u, sizes, _ = np.linalg.svd(centered, full_matrices=False)
    basis = u[:, sizes > np.sqrt(np.finfo(float).eps) * max(1.0, float(np.abs(columns).max()))]
    if not basis.shape[1]:
        return False  # constant columns: no effect to lose
    block_means = np.zeros_like(basis)
    for block in pd.unique(labels):
        block_means[labels == block] = basis[labels == block].mean(axis=0)
    return bool(np.linalg.norm(block_means, 2) > _FULL_ALIAS_THRESHOLD)


def _two_level_signs(values: pd.Series) -> np.ndarray | None:
    """Return a two-level factor's column: numeric as it is, labels as -1 and +1 in sorted order."""
    if pd.api.types.is_numeric_dtype(values):
        return values.to_numpy(dtype=float)
    codes, levels = pd.factorize(values, sort=True)
    return 2.0 * codes - 1.0 if len(levels) == 2 else None


def _effects_lost_to_blocks(ctx: _EvalContext, effects: list[frozenset[int]]) -> set[frozenset[int]]:
    """Return the effects of a two-level design that are confounded with its blocks.

    Each effect's column is the product of its factors' columns.
    """
    if ctx.block_labels is None:
        return set()
    signs = [_two_level_signs(ctx.design_df[name]) for name in _treatment_names(ctx)]
    lost = set()
    for effect in effects:
        columns = [column for i in sorted(effect) if (column := signs[i]) is not None]
        if len(columns) == len(effect) and _lost_to_blocks(np.prod(columns, axis=0), ctx):
            lost.add(effect)
    return lost


def _reduced_generators(generators: list[str], factor_names: list[str]) -> list[tuple[int, int]]:
    """Return the generators' words as bit vectors over the factors, with signs, in reduced echelon form over GF(2).

    Each row's highest bit is its pivot, set in no other row, so a vector reduced against the
    rows (:func:`_reduced`) is the same whatever the order. No rows: the relation has no word.
    """
    rows: list[tuple[int, int]] = []
    for generator in generators:
        lhs, _, rhs = generator.partition("=")
        word = _multiply_words(_parse_word(lhs, factor_names), _parse_word(rhs, factor_names))
        vector, sign = _reduced(sum(1 << i for i in word), _generator_sign(lhs, rhs), rows)
        if vector:
            pivot = 1 << (vector.bit_length() - 1)
            rows = [(row ^ vector, row_sign * sign) if row & pivot else (row, row_sign) for row, row_sign in rows]
            rows.append((vector, sign))
    return rows


def _reduced(vector: int, sign: int, rows: list[tuple[int, int]]) -> tuple[int, int]:
    """Return ``vector`` less the rows its pivots hold, and ``sign`` times the signs of those rows."""
    for row, row_sign in rows:
        if vector >> (row.bit_length() - 1) & 1:
            vector, sign = vector ^ row, sign * row_sign
    return vector, sign


def _word_length_counts(generators: list[str], factor_names: list[str]) -> list[int]:
    """Return the number of defining words of each length ``0, 1, ..., k``, without listing them.

    The factors whose bit is no row's pivot (:func:`_reduced_generators`) are the base factors,
    and each factor's column is the product of the base factors its reduced vector holds. The
    words are then counted from the columns by the MacWilliams identities (:func:`words_of_length`).
    """
    rows = _reduced_generators(generators, factor_names)
    pivots = {row.bit_length() - 1 for row, _ in rows}
    base = [bit for bit in range(len(factor_names)) if bit not in pivots]
    reduced = [_reduced(1 << i, 1, rows)[0] for i in range(len(factor_names))]
    columns = [sum(1 << j for j, bit in enumerate(base) if vector >> bit & 1) for vector in reduced]
    weights = codeword_weights(columns, len(base))
    return [words_of_length(weights, len(factor_names), length) for length in range(len(factor_names) + 1)]


def _counted(generators: list[str], factor_names: list[str]) -> bool:
    """Whether the relation's words outnumber the runs, so counting them is cheaper than listing them."""
    return 2 * len(generators) > len(factor_names)


#: The most effects the alias chains group by coset: every main effect, two- and three-factor interaction of 228
#: factors. Past it a relation of up to 24 generators is listed, and a larger one refused.
_MOST_COSET_EFFECTS = 2_000_000


def _coset_alias_chains(
    generators: list[str], names: list[str], most: int
) -> list[tuple[frozenset[int], list[_SignedWord]]]:
    """Return :func:`_generator_alias_chains` without listing the relation: the aliases of up to ``most`` factors.

    Two effects are aliased when their product is a word of the relation: when they reduce to the
    same vector against its generators' words (:func:`_reduced_generators`). An effect's vector and
    sign are its factors' combined, as reduction is linear, and the sign of the word that aliases
    effects ``e`` and ``f`` is the product of theirs. So no word is listed, and 45 factors in 64
    runs (2**39 words) take a moment.

    The first effect of an alias set lists all its aliases of up to ``most`` factors; an effect
    after it lists those of up to two, which tell whether it is clear, as its set's chain is
    written from the first.
    """
    rows = _reduced_generators(generators, names)
    factors = [_reduced(1 << i, 1, rows) for i in range(len(names))]
    # the effects of each coset, in order of length and then of factors: the identity is an effect that is a word
    groups: dict[int, list[_SignedWord]] = {0: [(frozenset(), 1)]}
    keyed: list[tuple[frozenset[int], int, int]] = []  # the main effects and 2fis, each with its vector and sign
    short: dict[int, int] = {}  # how many effects of each coset have up to two factors: they come first
    for order in range(1, max(most, 2) + 1):
        for letters in itertools.combinations(range(len(names)), order):
            vector, sign = 0, 1
            for i in letters:
                vector, sign = vector ^ factors[i][0], sign * factors[i][1]
            groups.setdefault(vector, []).append((frozenset(letters), sign))
            if order <= 2:  # the chains are of the main effects and two-factor interactions
                keyed.append((frozenset(letters), vector, sign))
        if order == 2:
            short = {vector: len(members) for vector, members in groups.items()}
    chains: list[tuple[frozenset[int], list[_SignedWord]]] = []
    written: set[int] = set()
    for effect, vector, sign in keyed:
        members = groups[vector][: short[vector]] if vector in written else groups[vector]
        written.add(vector)
        chains.append((effect, [(f, sign * f_sign) for f, f_sign in members if f != effect and len(f) <= most]))
    return chains


def _generator_alias_chains(ctx: _EvalContext, most: int = 2) -> list[tuple[frozenset[int], list[_SignedWord]]]:
    """Alias chain (signed aliases) of every main effect and two-factor interaction.

    The aliases are every effect times a word of the relation, found by coset with up to ``most``
    factors (:func:`_coset_alias_chains`) where the effects are few enough, and otherwise from the
    listed relation.

    Raises
    ------
    ValueError
        If the effects of up to ``most`` factors are more than ``_MOST_COSET_EFFECTS`` and the
        relation has more than ``MAX_RELATION_WORDS`` words.
    """
    assert ctx.generators is not None  # callers check ``_generator_chains_apply``
    names = _treatment_names(ctx)
    n_effects = sum(math.comb(len(names), order) for order in range(1, max(most, 2) + 1))
    if n_effects <= _MOST_COSET_EFFECTS:
        return _coset_alias_chains(ctx.generators, names, most)
    if (n_words := 2 ** len(ctx.generators) - 1) > MAX_RELATION_WORDS:
        raise ValueError(
            f"The defining relation of these {len(ctx.generators)} generators has {n_words:,} words, more than the "
            f"{MAX_RELATION_WORDS:,} that can be listed, and the {len(names)} factors have {n_effects:,} effects of "
            f"up to max_alias_order={most} factors, more than the {_MOST_COSET_EFFECTS:,} that can be grouped "
            "without the words. Lower max_alias_order."
        )
    words = _signed_defining_relation(ctx.generators, names)
    effects = [frozenset([i]) for i in range(len(names))]
    effects += [frozenset(pair) for pair in itertools.combinations(range(len(names)), 2)]
    chains: list[tuple[frozenset[int], list[_SignedWord]]] = []
    for effect in effects:
        aliases = [(_multiply_words(effect, w), s) for w, s in words]
        aliases.sort(key=lambda a: (len(a[0]), sorted(a[0])))  # by order, then in factor order
        chains.append((effect, aliases))
    return chains


def _chain(effect: str, aliases: list[tuple[str, int]]) -> str:
    """Write an alias chain, each alias signed against the effect: ``A = BD - CE``, ``A = -BD``."""
    (first, sign), *rest = aliases
    return f"{effect} = {'-' if sign < 0 else ''}{first}" + "".join(f" {'-' if s < 0 else '+'} {w}" for w, s in rest)


def _alias_structure_from_generators(ctx: _EvalContext) -> dict[str, Any]:
    """Compute alias chains using GF(2) multiplication against the defining relation.

    One chain per alias set, keyed by its first main effect or two-factor interaction, with
    the aliases of up to ``max_alias_order`` factors; a set with none of them is left out.
    """
    assert ctx.generators is not None  # only reached when the generators apply
    if not _reduced_generators(ctx.generators, ctx.factor_names):
        return {"alias_structure": []}
    names = _treatment_names(ctx)
    chains = _generator_alias_chains(ctx, max(2, ctx.max_alias_order))
    lost = _effects_lost_to_blocks(ctx, [effect for effect, _ in chains])
    alias_chains: list[str] = []
    listed: set[frozenset[int]] = set()
    for effect, aliases in chains:
        if effect in listed or len(effect) > ctx.max_alias_order:
            continue
        listed.update(word for word, _ in aliases)
        shown = [(_word_to_str(w, names), s) for w, s in aliases if len(w) <= ctx.max_alias_order]
        shown += [("Block", 1)] if effect in lost else []
        if shown:
            alias_chains.append(_chain(_word_to_str(effect, names), shown))
    return {"alias_structure": alias_chains}


#: Correlation above which two columns are treated as fully aliased.
_FULL_ALIAS_THRESHOLD = 0.995


def _is_intercept_col(name: str) -> bool:
    """Check if a column name represents the intercept."""
    return name.lower() == "intercept" or name == "1"


def _find_correlated_aliases(
    standardized: np.ndarray, col_names: list[str], col_idx: int, threshold: float
) -> list[tuple[int, int]]:
    """Find the columns highly correlated with column *col_idx*, each with the sign of the correlation.

    ``standardized`` holds the columns centred and scaled to unit standard deviation (a constant column
    all zeros), so one product gives column *col_idx*'s correlation with every column: one call of
    ``np.corrcoef`` per pair took 7 s for the alias structure of 20 factors and their interactions (#1682).
    """
    corr = standardized[:, col_idx] @ standardized / len(standardized)
    return [
        (int(j), 1 if corr[j] > 0 else -1)
        for j in np.flatnonzero(np.abs(corr) > threshold)
        if j != col_idx and not _is_intercept_col(col_names[j])
    ]


def _term_word(column: str, factor_names: list[str]) -> str:
    """Write a model column of plain factors as a word (``A:B`` as ``AB`` for one-letter names); else as it is."""
    parts = column.split(":")
    return joined(parts, factor_names) if all(part in factor_names for part in parts) else column


def _alias_structure_from_correlation(ctx: _EvalContext) -> dict[str, Any]:
    """Detect aliasing via correlation of the columns of the coded factors' effects (:func:`_coded_about_center`).

    One chain per alias set, keyed by its first main effect or two-factor interaction, with
    the aliases of up to ``max_alias_order`` factors; a set with none of them is left out.
    """
    if ctx.p <= 1:
        return {"alias_structure": []}

    # Build an expanded model matrix with higher-order terms for alias detection
    factor_str = " + ".join(ctx.factor_names)
    order = min(len(ctx.factor_names), max(2, ctx.max_alias_order))
    data = _patsy_data(_coded_about_center(ctx), ctx.categorical_coding, ctx.reduced_rank)
    dm = dmatrix(f"({factor_str}) ** {order}", data, return_type="dataframe")
    X_full = np.asarray(dm, dtype=float)
    col_names = list(dm.columns)
    orders = [name.count(":") + 1 for name in col_names]

    stddevs = X_full.std(axis=0)
    nonzero = stddevs > np.sqrt(np.finfo(float).eps)
    standardized = np.where(nonzero, (X_full - X_full.mean(axis=0)) / np.where(nonzero, stddevs, 1.0), 0.0)

    alias_chains: list[str] = []
    listed: set[int] = set()
    for i in range(X_full.shape[1]):
        if _is_intercept_col(col_names[i]) or not nonzero[i] or i in listed or orders[i] > min(2, ctx.max_alias_order):
            continue
        aliases = _find_correlated_aliases(standardized, col_names, i, threshold=_FULL_ALIAS_THRESHOLD)
        listed.update(j for j, _ in aliases)
        shown = [
            (_term_word(col_names[j], ctx.factor_names), s) for j, s in aliases if orders[j] <= ctx.max_alias_order
        ]
        if "Block" not in col_names[i] and _lost_to_blocks(X_full[:, i], ctx):
            shown.append(("Block", 1))
        if shown:
            alias_chains.append(_chain(_term_word(col_names[i], ctx.factor_names), shown))

    return {"alias_structure": alias_chains}


def _compute_confounding(ctx: _EvalContext) -> dict[str, Any]:
    """Confounding structure: pairs of effects that cannot be distinguished."""
    alias_result = _compute_alias_structure(ctx)
    alias_chains = alias_result.get("alias_structure", [])
    note = {"note": alias_result["note"]} if "note" in alias_result else {}
    if not alias_chains:
        return {"confounding": [], "note": "No confounding detected."} | note

    confounding_list: list[dict[str, Any]] = []
    # Both alias-structure builders write every chain as "effect = alias + alias - alias ...".
    for chain in alias_chains:
        effect, aliases_str = (part.strip() for part in chain.split(" = ", 1))
        confounded = [a.strip().lstrip("-") for a in re.split(r" [+-] ", aliases_str)]
        confounding_list.append(
            {
                "effect": effect,
                "confounded_with": confounded,
            }
        )
    return {"confounding": confounding_list} | note


@dataclass
class _EffectColumns:
    """The columns of every main effect and two-factor interaction of a design, and what the runs say of them."""

    names: list[str]  # "A", "A:B"
    slices: list[slice]  # each effect's columns: one, or several for a factor of three or more labels
    columns: np.ndarray
    unit: np.ndarray  # the columns centred and scaled to unit length; a constant column is all zeros
    live: np.ndarray  # whether each column varies over the runs


def _effect_columns(ctx: _EvalContext) -> _EffectColumns:
    """Build the columns of every main effect and two-factor interaction, whatever the model.

    The numeric factors are coded about their centers first (:func:`_coded_about_center`).
    A label factor is in orthogonal contrasts whatever ``categorical_coding`` is: aliasing belongs to
    the design, and in 0/1 dummy columns a factor would correlate with its own interactions in a full
    factorial too.
    """
    names = [name for name in ctx.factor_names if name != "Block"]
    data = _patsy_data(_coded_about_center(ctx)[names], "orthogonal", ctx.reduced_rank)
    dm = dmatrix(pairwise_rhs(names), data, return_type="dataframe")
    X = np.asarray(dm, dtype=float)
    # A label factor with one label in every run has no column, so it has no effect to list.
    slices = dm.design_info.term_slices
    terms = {term: cols for term, cols in slices.items() if term.factors and cols.stop > cols.start}
    std = X.std(axis=0)
    live = std > np.sqrt(np.finfo(float).eps)
    unit = np.zeros_like(X)
    unit[:, live] = (X[:, live] - X[:, live].mean(axis=0)) / (std[live] * np.sqrt(len(X)))
    effects = [":".join(f.name() for f in term.factors) for term in terms]
    return _EffectColumns(effects, list(terms.values()), X, unit, live)


def _note_beyond_full_aliases(ctx: _EvalContext) -> dict[str, str]:
    """Return the note of an aliasing read from the columns: the cube's generators, and the partial aliases.

    Two effects are aliased in part when their columns are correlated and yet not full aliases of
    each other: each biases the other's estimate when it is left out of the model. Empty when there
    is nothing to say.
    """
    notes = [_cube_only_note(ctx)] if ctx.generators else []
    found = _effect_columns(ctx)
    first = [columns.start for columns in found.slices]  # the effects' columns follow each other
    r = np.abs(found.unit.T @ found.unit)
    between = np.maximum.reduceat(np.maximum.reduceat(r, first, axis=0), first, axis=1)
    pairs = between[np.triu_indices(len(first), 1)]
    partial = pairs[(pairs > _CORRELATION_TOLERANCE) & (pairs <= _FULL_ALIAS_THRESHOLD)]
    counted = f"{partial.size} of the {pairs.size} pairs of main effects and two-factor interactions"
    if partial.size and _mixture_components(ctx):
        notes.append(
            f"{counted} are partly aliased: their columns are correlated, |r| up to {partial.max():.3g}, as the "
            "components of a mixture add to 1. alias_structure and confounding list full aliases only."
        )
    elif partial.size:
        notes.append(
            f"{counted} are partly aliased: their columns, the factors coded about their centers, are correlated, "
            f"|r| up to {partial.max():.3g}. alias_structure and confounding list full aliases only. For the partial "
            "ones, evaluate the main-effects model of the coded design with the metrics alias_matrix (the bias of "
            "each main effect by each interaction) and column_correlation (the correlation of each pair)."
        )
    return {"note": " ".join(notes)} if notes else {}


def _multiple_correlations(found: _EffectColumns) -> np.ndarray:
    """Return each effect's multiple correlation with the other main effects and two-factor interactions.

    The largest correlation between a combination of the effect's columns and one of the others' (and the
    constant): 1 for an exact linear combination, which no analysis can separate. One singular
    value decomposition answers for every effect. An effect with weight in the null space of the columns is
    an exact combination of the others; for the rest, 1 less the squared multiple correlation is the inverse
    of the effect's generalized variance inflation factor, read from the pseudo-inverse of the
    information matrix.
    """
    _, sizes, right = np.linalg.svd(found.unit, full_matrices=False)
    held = sizes > relative_tolerance(sizes)
    right, sizes = right[held], sizes[held]
    weights = right.T / sizes
    in_null_space = 1.0 - (right**2).sum(axis=0) > DEFAULT_RTOL
    correlations = np.ones(len(found.slices))
    for place, columns in enumerate(found.slices):
        if not in_null_space[columns].any():
            variance = weights[columns] @ weights[columns].T
            own = found.unit[:, columns].T @ found.unit[:, columns]
            inflation = float(np.linalg.eigvals(variance @ own).real.max())
            correlations[place] = math.sqrt(max(1.0 - 1.0 / inflation, 0.0))
    return correlations


def _clear_effects_from_correlation(ctx: _EvalContext) -> tuple[list[str], list[str], list[str], list[str]]:
    """Clear main effects and 2FIs, those lost to the blocks, and those nearly reproduced, read from the columns.

    An effect is clear when the other main effects and two-factor interactions do not reproduce
    it (:func:`_multiple_correlations`), so that a model with all of them determines it. A term
    whose column is constant (aliased with the intercept) is not estimable, so not clear;
    nor is a term confounded with the blocks in whole or in part, which is returned third. Returned fourth
    are the terms that are not clear for a multiple correlation above the threshold and below 1.
    """
    found = _effect_columns(ctx)
    clear_main: list[str] = []
    clear_2fi: list[str] = []
    lost: list[str] = []
    nearly: list[str] = []
    for name, columns, correlation in zip(found.names, found.slices, _multiple_correlations(found), strict=True):
        if not found.live[columns].all():
            continue
        if _lost_to_blocks(found.columns[:, columns], ctx):
            lost.append(name)
        elif correlation <= _FULL_ALIAS_THRESHOLD:
            (clear_2fi if ":" in name else clear_main).append(name)
        elif correlation < 1.0:
            nearly.append(name)
    return clear_main, clear_2fi, lost, nearly


def _compute_clear_effects(ctx: _EvalContext) -> dict[str, Any]:
    """Identify clear effects per Wu & Hamada's definition (2009, Sec. 5.2).

    An effect (a main effect or a two-factor interaction) is *clear* when it is
    aliased with no other main effect and no two-factor interaction; an effect
    aliased with nothing (a full factorial) is clear. The effect orders are read
    from the sets of factors in each word, so the result does not depend on how
    long the factor names are. Two-factor interactions are named ``"A:B"``.

    In any design that is so when the model of the intercept, every main effect and every
    two-factor interaction determines the effect: its column is not a linear combination of the
    others. Each numeric factor is first measured from its center (:func:`_center_of_symmetry`), so the
    answer does not depend on the units or the origin of its settings. On a regular fraction this is
    Wu and Hamada's definition, and it gives no more than ``N - 1`` clear effects in ``N`` runs
    whatever the design. An effect may be clear and yet correlated with others, as in a full factorial
    with a run lost: it can be estimated free of them, by a model that holds them, with a larger
    variance. A column that the others reproduce with a multiple correlation above 0.995 (a variance
    inflation above 100) counts as a combination of them, the threshold ``alias_structure`` lists a full
    alias at.
    Squares and interactions of three or more factors are not looked at.

    With generators that describe the whole design, the aliases come from the
    defining relation; otherwise from the design's columns.

    In a design run in fixed blocks, an effect confounded with the blocks is not clear:
    it is a difference between blocks. Those effects are listed under
    ``confounded_with_blocks``, which is present whenever the design has blocks. A factor
    of three or more levels is listed when any part of its effect is confounded. Center
    runs are left out of that judgment: with center runs in every block, a confounded
    effect could be estimated only from how the curvature differs between blocks.
    """

    def named(effects: list[str]) -> dict[str, Any]:
        return {} if ctx.block_labels is None else {"confounded_with_blocks": effects}

    if _generator_chains_apply(ctx):
        names = _treatment_names(ctx)
        chains = _generator_alias_chains(ctx)
        lost = _effects_lost_to_blocks(ctx, [effect for effect, _ in chains])
        clear = [e for e, aliases in chains if all(len(w) >= 3 for w, _ in aliases) and e not in lost]
        clear_main = [names[next(iter(e))] for e in clear if len(e) == 1]
        clear_2fi = [":".join(names[i] for i in sorted(e)) for e in clear if len(e) == 2]
        lost_names = [":".join(names[i] for i in sorted(e)) for e, _ in chains if e in lost]
        return {
            "clear_effects": {"main_effects": clear_main, "two_factor_interactions": clear_2fi, **named(lost_names)}
        }

    clear_main, clear_2fi, lost_names, nearly = _clear_effects_from_correlation(ctx)
    result: dict[str, Any] = {
        "clear_effects": {"main_effects": clear_main, "two_factor_interactions": clear_2fi, **named(lost_names)}
    }
    by_threshold = (
        f"Not listed as clear, although the runs determine them: {', '.join(nearly)}. The other effects reproduce each "
        "with a multiple correlation above 0.995, so its variance is inflated more than 100 times."
        if nearly
        else None
    )
    return result | _note(by_threshold, _note_beyond_full_aliases(ctx).get("note"))


def _compute_minimum_aberration(ctx: _EvalContext) -> dict[str, Any]:
    """Wordlength pattern (A_3, A_4, ...) from the defining relation.

    The pattern starts at ``A_3``, or at the shortest word when a word is shorter
    than three letters (a resolution II or I design), so that word is not hidden.
    A relation of more words than runs is counted instead (:func:`_word_length_counts`).
    """
    if ctx.generators and _counted(ctx.generators, ctx.factor_names):
        counts = _word_length_counts(ctx.generators, ctx.factor_names)
        by_length, why = {length: n for length, n in enumerate(counts) if length and n}, ""
    else:
        if ctx.generators:
            words = _defining_relation_from_generators(ctx.generators, ctx.factor_names)
            why = "No defining relation words found."
        elif ctx.defining_relation:  # recorded, as for a three-level fraction, whose words this pattern does not count
            words, why = [], "Not a two-level fractional factorial design."
        else:
            signed, why = _signed_words_from_runs(ctx)
            words = [word for word, _sign in signed or []]
        by_length = Counter(len(w) for w in words)
    if not by_length:
        return {"minimum_aberration": {"wordlength_pattern": [], "note": why}}

    pattern_range = range(min(3, *by_length), max(by_length) + 1)
    return {
        "minimum_aberration": {
            "wordlength_pattern": [by_length.get(i, 0) for i in pattern_range],
            "wordlength_pattern_labels": [f"A_{i}" for i in pattern_range],
        }
    }


def _compute_moment_aberration(ctx: _EvalContext) -> dict[str, Any]:
    """Moment aberration pattern, strength and resolution (Xu, 2003).

    Unlike ``minimum_aberration``, this needs no generators: it reads the
    design matrix directly. That makes it the metric to reach for when
    checking a design this library did not construct.
    """
    try:
        result = moment_aberration(ctx.design_df[ctx.factor_names])
    except NotTwoLevelError as exc:
        return {"moment_aberration": {"pattern": [], "note": str(exc)}}
    except ValueError as exc:
        logger.debug("moment_aberration declined the design: %s", exc)
        return {"moment_aberration": {"pattern": [], "note": str(exc)}}

    payload = result.to_dict()
    # The design carries a declared resolution when it came from a
    # DesignResult. Disagreement means the matrix is not the design it claims
    # to be, which is exactly what this metric is here to surface.
    if ctx.resolution is not None and ctx.resolution != result.resolution:
        payload["declared_resolution"] = ctx.resolution
        payload["note"] = (
            f"Declared resolution {ctx.resolution} disagrees with the resolution "
            f"{result.resolution} implied by the design matrix."
        )
    return {"moment_aberration": payload}


# ---------------------------------------------------------------------------
# Metric dispatch registry
# ---------------------------------------------------------------------------

_METRIC_REGISTRY: dict[str, Callable[[_EvalContext], Any]] = {
    "d_efficiency": _compute_d_efficiency,
    "average_prediction_variance": _compute_average_prediction_variance,
    "g_efficiency": _compute_g_efficiency,
    "a_optimality": _compute_a_optimality,
    "e_optimality": _compute_e_optimality,
    "information_matrix": _compute_information_matrix,
    "estimable_interactions": _compute_estimable_interactions,
    "correlation": _compute_correlation,
    "column_correlation": _compute_column_correlation,
    "estimate_correlation": _compute_estimate_correlation,
    "alias_matrix": _compute_alias_matrix,
    "fds": _compute_fds,
    "prediction_variance": _compute_prediction_variance,
    "estimation_efficiency": _compute_estimation_efficiency,
    "vif": _compute_vif,
    "condition_number": _compute_condition_number,
    "scaled_condition_number": _compute_scaled_condition_number,
    "power": _compute_power,
    "replicates_for_power": _compute_replicates_for_power,
    "screening_power": _compute_screening_power,
    "degrees_of_freedom": _compute_degrees_of_freedom,
    "alias_structure": _compute_alias_structure,
    "confounding": _compute_confounding,
    "resolution": _compute_resolution,
    "defining_relation": _compute_defining_relation,
    "clear_effects": _compute_clear_effects,
    "minimum_aberration": _compute_minimum_aberration,
    "moment_aberration": _compute_moment_aberration,
}

#: Accepted spelling variants for the optimality-criterion metrics. The registry
#: mixes suffixes (``d_efficiency`` / ``g_efficiency`` versus ``a_optimality`` /
#: ``e_optimality``), so callers who reach for the "other" suffix (a natural guess,
#: e.g. ``d_optimality``) hit an "unknown metric" error. Each alias resolves to its
#: canonical registry key *before* validation, so both spellings work and the returned
#: dict still keys the result under the canonical name. Aliases are deliberately kept
#: out of ``_METRIC_REGISTRY`` so ``metric="all"`` does not compute anything twice.
_METRIC_ALIASES: dict[str, str] = {
    "d_optimality": "d_efficiency",
    "i_optimality": "average_prediction_variance",
    "i_criterion": "average_prediction_variance",
    "g_optimality": "g_efficiency",
    "a_efficiency": "a_optimality",
    "e_efficiency": "e_optimality",
}


def _resolve_metrics(metric: str | list[str]) -> list[str]:
    """Return the canonical metric names asked for; raise for an unknown one."""
    if metric == "all":
        return list(_METRIC_REGISTRY)
    # Resolve accepted spelling variants to their canonical registry keys.
    metrics = [_METRIC_ALIASES.get(m, m) for m in ([metric] if isinstance(metric, str) else metric)]
    unknown = [m for m in metrics if m not in _METRIC_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown metric(s): {unknown}. Available metrics: {sorted(_METRIC_REGISTRY)}")
    return metrics


def _random_effect_groups(
    design_df: pd.DataFrame, factor_names: list[str], random_effects: Mapping[str, float] | None
) -> tuple[pd.DataFrame, list[str], dict[str, tuple[np.ndarray, float]] | None, str | None]:
    """Take the columns that label the random effects' groups out of the design, with a note.

    Return the design and factor names without them, each random effect's labels and ratio,
    and the note; raise for a column the design does not have or a ratio below zero.
    """
    if not random_effects:
        return design_df, factor_names, None, None
    groups: dict[str, tuple[np.ndarray, float]] = {}
    for name, ratio in random_effects.items():
        if name not in design_df.columns:
            raise ValueError(f"random_effects names {name!r}, which is not a column of the design.")
        if isinstance(ratio, bool) or not isinstance(ratio, Real) or not np.isfinite(ratio) or ratio < 0:
            raise ValueError(
                f"The variance ratio of random effect {name!r} must be a finite number of at least 0; got {ratio!r}."
            )
        groups[name] = (design_df[name].to_numpy(), float(ratio))
    described = ", ".join(
        f"{name} ({len(pd.unique(labels))} groups, ratio {ratio:g})" for name, (labels, ratio) in groups.items()
    )
    note = (
        "The metrics use the generalized least squares information X' V^-1 X, with V = I + sum_k eta_k Z_k Z_k' "
        f"over the random effects {described}: variances are in units of the run variance. Unless sigma_known, each "
        "power is that of an F test against the error of its own term, on Satterthwaite's degrees of freedom at these "
        "ratios: few for a factor that is set once for a group. residual_df is that of the runs, N - p."
    )
    kept = [f for f in factor_names if f not in groups]
    return design_df.drop(columns=list(groups)), kept, groups, note


def _blocks_as_factor(blocks: pd.Series, model: str) -> pd.Categorical:
    """Return the blocks as a categorical factor, numbered blocks in numeric order: block 10 follows block 9 (#1129).

    A contrast names a numbered block by its number, ``C(Block, Treatment(1))``. Until 2.5.0 the
    blocks were text, and the number was read as a position; naming the block as text,
    ``C(Block, Treatment('1'))``, still reads it, with a ``DeprecationWarning``, until 3.0.
    """
    factor = pd.Categorical(blocks.to_numpy(), categories=block_levels(blocks))
    numbers = {str(level): level for level in factor.categories if not isinstance(level, str)}
    as_text = [(contrast, level) for contrast, level in named_levels(model, "Block") if level in numbers]
    if not as_text:
        return factor
    contrast, level = as_text[0]
    new = ", ".join(f"C(Block, {contrast}({numbers[str(level)]}))" for contrast, level in as_text)
    warnings.warn(
        f"process_improve.experiments.evaluate_design(model=...C(Block,{contrast}({level!r}))...) is deprecated "
        f"since 2.5.0 and will be removed in 3.0; use {new} instead: the blocks are read as numbers.",
        category=DeprecationWarning,
        stacklevel=user_stacklevel(),
    )
    return factor.rename_categories(str)


def _check_power_options(alpha: float, target_power: float, sigma_known: object) -> None:
    """Refuse a *target_power* a test reaches by its level alone or never reaches, and a *sigma_known* not a bool."""
    if not alpha < target_power < 1.0:
        raise ValueError(f"target_power must lie above alpha ({alpha}) and below 1; got target_power={target_power!r}.")
    if not isinstance(sigma_known, bool | np.bool_):
        raise TypeError(f"sigma_known must be True or False; got sigma_known={sigma_known!r}.")


def _fixed_block_labels(design_df: pd.DataFrame) -> np.ndarray | None:
    """Return each run's block from the ``Block`` column, or None for a design in one block or none.

    Blocks named as a random effect have been taken out of the design by then: a word
    confounded with random blocks is still estimated, between the blocks.
    """
    if "Block" not in design_df.columns:
        return None
    labels = design_df["Block"].to_numpy()
    return labels if len(pd.unique(labels)) > 1 else None


def _separate_run_columns(
    design_df: pd.DataFrame, factor_names: list[str], model: str | None
) -> tuple[pd.DataFrame, list[str], int]:
    """Drop ``WholePlot``, and keep ``RunOrder`` and ``Block`` only when the model formula names them.

    A formula that names ``RunOrder`` (``"A + B + RunOrder"``) gets a linear time trend: the run
    order, coded onto [-1, 1] as the factors are.

    A formula that names ``Block`` (``"A + B + Block"``) gets it as a categorical
    factor (see :func:`_blocks_as_factor`). Otherwise the block column is dropped, and the number of
    blocks is returned for :func:`_blocks_note`: leaving more than one out overstates the residual
    degrees of freedom by ``n_blocks - 1``.
    """
    factor_names = [f for f in factor_names if f not in RESERVED_COLUMN_NAMES]
    rhs = model.split("~", 1)[-1] if model is not None else ""  # a response named Block is not in the model
    trend = "RunOrder" in design_df.columns and re.search(r"\bRunOrder\b", rhs) is not None
    design_df = design_df.drop(columns=[WHOLE_PLOT_COL] if trend else ["RunOrder", WHOLE_PLOT_COL], errors="ignore")
    if trend:
        order = design_df["RunOrder"].astype(float)
        half_range = (order.max() - order.min()) / 2 or 1.0
        design_df = design_df.assign(RunOrder=(order - (order.max() + order.min()) / 2) / half_range)
        factor_names = [*factor_names, "RunOrder"]
    if "Block" not in design_df.columns:
        return design_df, factor_names, 0
    if model is not None and re.search(r"\bBlock\b", rhs):
        return design_df.assign(Block=_blocks_as_factor(design_df["Block"], model)), [*factor_names, "Block"], 0
    n_blocks = int(design_df["Block"].nunique())
    return design_df.drop(columns=["Block"]), factor_names, n_blocks


def _blocks_note(n_blocks: int, design_df: pd.DataFrame, model: str | None, factor_names: list[str]) -> str | None:
    """Say that the model leaves out the design's blocks, and give the formula that puts them in."""
    if n_blocks < 2:
        return None
    return (
        f"The design has {n_blocks} blocks, which the model leaves out, so the residual degrees of freedom, "
        f"power and efficiencies are those of an unblocked design. Give the model as "
        f"'{_model_rhs(design_df, model, factor_names)} + Block' to include them as a categorical factor."
    )


#: Coded settings beyond this many units are taken as a sign of actual (uncoded) units. A
#: rotatable or orthogonal central composite design stays inside it for any usual size.
_CODED_LIMIT_FLOOR = 3.0


def _validate_inputs(
    design_df: pd.DataFrame,
    factor_names: list[str],
    alpha: float,
    sigma: float | None,
    n_samples: int,
) -> None:
    """Reject inputs that would give NaN or silently wrong metrics; warn on uncoded settings."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1; got alpha={alpha!r}.")
    if sigma is not None and not sigma > 0:
        raise ValueError(f"sigma must be positive; got sigma={sigma!r}.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1; got n_samples={n_samples!r}.")

    missing = design_df[factor_names].isna()
    if missing.any().any():
        rows = list(design_df.index[missing.any(axis=1)])
        cols = [c for c in factor_names if missing[c].any()]
        raise ValueError(
            f"The design has missing factor settings in rows {rows} (columns {cols}). "
            "Fill them in or drop those runs before evaluating the design."
        )

    numeric = [f for f in factor_names if pd.api.types.is_numeric_dtype(design_df[f])]
    if numeric:
        limit = max(_CODED_LIMIT_FLOOR, 2 ** (len(numeric) / 4), np.sqrt(len(numeric)))
        largest = design_df[numeric].abs().max()
        uncoded = [f for f in numeric if largest[f] > limit]
        if uncoded:
            warnings.warn(
                f"evaluate_design expects factor settings in coded units (-1 and +1 at the low and high "
                f"levels), but columns {uncoded} reach |x| = {float(largest[uncoded].max()):g}. In actual "
                "units the efficiencies and the region-based metrics are on the wrong scale; pass the "
                "DesignResult, or code the columns first. (clear_effects, alias_structure and confounding code the "
                "factors themselves.)",
                category=UserWarning,
                stacklevel=user_stacklevel(),
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_design(  # noqa: PLR0913
    design_matrix: pd.DataFrame | DesignResult,
    model: str | None = None,
    metric: str | list[str] = "d_efficiency",
    effect_size: float | None = None,
    alpha: float = 0.05,
    sigma: float | None = None,
    region: str | DesignRegion | pd.DataFrame | None = None,
    n_samples: int = 100_000,
    include_vertices: bool = True,
    fds_resolution: int | None = None,
    random_state: int | np.random.Generator | None = 42,
    categorical_coding: str | None = None,
    integration: str = "sample",
    max_search: str = "sample",
    random_effects: Mapping[str, float] | None = None,
    alias_terms: str = "interactions",
    max_alias_order: int = 3,
    sigma_known: bool = False,
    target_power: float = 0.8,
) -> dict[str, Any]:
    """Compute quality metrics for an experimental design.

    Parameters
    ----------
    design_matrix : DataFrame or DesignResult
        The design to evaluate.  If a :class:`DesignResult` is passed, the
        coded design matrix and any generator / defining-relation metadata
        are extracted automatically.  A DataFrame must be in coded units (-1 and
        +1 at the low and high levels; proportions for mixture components), since
        the efficiencies and the region are defined on that scale; settings far
        outside it raise a ``UserWarning``.  Categorical factors are label columns.
        A run with a missing factor setting raises ``ValueError``.
    model : str or None
        Model type: ``"main_effects"``, ``"interactions"``, ``"quadratic"``, a
        Scheffé mixture model (``"scheffe_linear"``, ``"scheffe_quadratic"``,
        ``"scheffe_special_cubic"``, ``"scheffe_cubic"``), or an explicit patsy formula.  Over a
        mixture region the process-model names map to Scheffé models as in
        :func:`generate_design` (``"interactions"`` and ``"quadratic"`` to
        ``"scheffe_quadratic"``, ``"special_cubic"`` to
        ``"scheffe_special_cubic"``, ``"cubic"`` to ``"scheffe_cubic"``), and
        ``None`` means the model the design was generated for, else
        ``"scheffe_quadratic"``. Over a mixture-process region a mixture-process model
        name (``"interactions"``, ``"scheffe_quadratic + main_effects"``, ...; see
        :func:`~process_improve.experiments.designs_mixture_process.mixture_process_model`)
        becomes that model, and ``None`` means the model the design was generated for,
        else ``"interactions"``. Otherwise ``None`` means
        ``"interactions"``.  A formula may name a ``Block`` column (``"A + B +
        Block"``) to include the blocks as a categorical factor; otherwise the
        blocks are left out and a note says so. A formula may name a ``RunOrder``
        column for a linear time trend, the run order coded onto [-1, 1]; otherwise
        it is left out. Numbered blocks are then in numeric
        order, block 10 after block 9, and a contrast names one by its number:
        ``C(Block, Treatment(1))`` for block 1. Naming it as text,
        ``C(Block, Treatment('1'))``, is deprecated since 2.5.0 and will be removed in 3.0.
    metric : str or list[str]
        One or more metric names to compute, or the special value ``"all"`` to
        compute every metric.  Valid names: ``"d_efficiency"``,
        ``"average_prediction_variance"`` (the I-criterion), ``"g_efficiency"``, ``"a_optimality"``,
        ``"e_optimality"``, ``"correlation"``, ``"column_correlation"`` (the correlation
        between every pair of columns, of the model's terms and of the terms that
        *alias_terms* names outside it), ``"estimate_correlation"`` (the
        correlations between the estimated second-order effects, by kind of pair),
        ``"alias_matrix"``, ``"fds"``,
        ``"prediction_variance"`` (at each run, or at each point of a ``region`` given as
        points), ``"estimation_efficiency"`` (each coefficient's standard error in units of
        sigma, and at *sigma* when it is given, and how much longer its confidence interval
        is than in an ideal design of as many runs), ``"vif"``, ``"condition_number"``,
        ``"scaled_condition_number"`` (with each column of the model matrix scaled to
        unit length, so the factors' units do not count), ``"power"``, ``"replicates_for_power"``
        (the copies of the design each test needs for its power at *effect_size* to reach
        *target_power*, and the runs they make; a copy is every run, its center runs too, in blocks and
        whole plots of its own), ``"screening_power"`` (the
        average power of each kind of test of a screening study, Jones and Nachtsheim's Table 7;
        it ignores *model*), ``"degrees_of_freedom"``, ``"alias_structure"``,
        ``"confounding"``, ``"resolution"``, ``"defining_relation"``,
        ``"clear_effects"`` (the main effects and two-factor interactions that are not a linear
        combination of the others: a multiple correlation with them above 0.995, a variance
        inflation above 100, counts as one, and the note names the effects left out for that
        alone), ``"minimum_aberration"``, ``"moment_aberration"``.
        ``"clear_effects"``, ``"alias_structure"`` and ``"confounding"`` first code each numeric factor
        about its center, so they do not depend on the units of the settings; the components of a
        mixture stay proportions. The center is the
        setting about which the most runs have a mirrored setting, so a run lost from a symmetric
        design, or one added to it, does not move it; a tie goes to the center nearest the middle of
        the range. A factor whose settings have no center of symmetry (levels 0, 1 and 10; a
        constrained region) has an origin by that rule all the same, and in a design too small to
        fit every effect the clear effects depend on it.
        ``"g_efficiency"`` is ``100 * p / (N * max d(x))`` (Atkinson, Donev and
        Tobias; Montgomery), not its square root. ``"correlation"`` is between the model's
        second-order terms once the main effects are taken out of each; for the plain correlation of
        their columns, the one :func:`compare_designs` reports, use ``"column_correlation"``. The
        optimality-criterion metrics also accept the opposite suffix as an alias
        (e.g. ``"d_optimality"`` for ``"d_efficiency"``, ``"i_optimality"`` for
        ``"average_prediction_variance"``, ``"a_efficiency"`` for
        ``"a_optimality"``); the result is keyed under the canonical name.
    effect_size : float or None
        Anticipated size of a model *coefficient* in coded units, for the power
        calculation.  For a two-level factor
        coded -1 / +1 this is half the high-minus-low effect.  When *None*,
        ``"power"`` gives a power curve over coefficients from ``0.5 * sigma`` to
        ``3 * sigma`` instead, and ``"replicates_for_power"`` gives None with a note.
    alpha : float
        Significance level for power calculation (default 0.05).
    sigma : float or None
        Estimated noise standard deviation.  Defaults to 1.0 when needed
        but not provided.
    region : {"cuboidal", "spherical"}, DesignRegion, pandas.DataFrame, or None
        Design region over which the region-based metrics (``average_prediction_variance``,
        ``g_efficiency``, ``fds``) integrate the prediction variance.
        ``"cuboidal"`` is ``[-1, 1]^k``; ``"spherical"`` is the ball of radius
        ``sqrt(k)`` for ``k`` quantitative factors, the one through the cube's corners, and
        ``result["notes"]["region"]`` gives that radius. It is not the ball of radius 1 that
        :func:`~process_improve.experiments.design_bias.integrated_bias` calls spherical.
        A :class:`~process_improve.experiments.DesignRegion`
        restricts the average and the maximum to settings that satisfy its
        constraints (a box), lie on its constrained simplex (a mixture), or both (a
        mixture-process region): a constrained design should not be judged on corners
        it may not visit.
        A DataFrame is a discrete region, such as the candidate points an optimal
        design was chosen from, or the settings a prediction is wanted at: one row per
        point and a column per factor, in the design's units (coded, for a
        :class:`DesignResult`). The average and the maximum are then taken over exactly
        those points, each counted once, with no sampling, and ``prediction_variance``
        is reported at each of them rather than at the runs.
        ``None`` (default) uses the region a :class:`DesignResult` recorded when
        it was generated with constraints or mixture factors, and the cube
        otherwise.
    n_samples : int
        Number of random samples drawn uniformly over the region (default
        100,000; at least 1).  The region average and the FDS curve are taken
        over this sample.
    include_vertices : bool
        When *True* (default), boundary points are added for the maximum, so the
        worst-case (G) value is represented: for the cuboidal or spherical region
        the ``2**k`` cube vertices of the quantitative factors, crossed with every
        combination of categorical levels; for the cuboidal region also the middles of its edges
        and faces, with up to 8 factors; for the spherical region also *n_samples* points
        of its surface, where its largest prediction variance is; for a :class:`DesignRegion`, its
        support points (extreme vertices and edge midpoints for a mixture).  They
        are used only for the maximum, not for the region average.
    fds_resolution : int or None
        Resolution of the dense FDS curve.  When *None* (default) the ``fds``
        metric returns only the coarse 11-point ``quantiles`` summary.  When set
        (e.g. 200), a ``curve`` sub-dict with length-``fds_resolution``
        ``fraction`` / ``prediction_variance`` / ``scaled_prediction_variance``
        arrays is added for smooth plotting; the endpoints are the minimum and
        maximum prediction variance.
    random_state : int, numpy.random.Generator or None
        Seed for the region sampler (default 42, so repeated calls agree).
    categorical_coding : {"effect", "treatment", "orthogonal"} or None
        How a categorical (label) factor enters the model. ``"effect"`` is sum-to-zero
        effect coding, the coding ``analyze_experiment`` fits a model in: a two-level
        factor is -1 and +1 (first and second level in sorted order), and a factor with
        ``L > 2`` levels gets ``L - 1`` columns, the last level at -1 in every column (names
        such as ``"C[S.lo]"``). ``"orthogonal"`` makes those ``L - 1`` columns orthogonal and
        scales each so its squares over the levels sum to ``L`` (names ``"C[O.1]"``,
        ``"C[O.2]"``, ...), so a design that runs every level equally often is the ideal
        design the efficiencies are measured against, and scores 100; a two-level factor is
        coded as under ``"effect"``. ``"treatment"`` is patsy's 0/1 dummy coding against the
        first level (``"C[T.y]"``). ``None`` (default) uses ``"orthogonal"`` for the metrics
        that describe the design and ``"effect"`` for ``power`` and ``vif``, which describe
        the coefficients of the fitted model.
        The D-, A- and E-criteria, VIF, both condition numbers, power, estimation efficiency,
        the correlations and the alias matrix depend on the coding; the prediction-variance
        metrics, G-efficiency, D rankings and the degrees of freedom do not. A ``Block``
        column named in the formula is coded as a categorical factor; under ``"effect"``
        with plain sum coding, as ``analyze_experiment`` codes blocks.
    integration : {"sample", "exact"}
        How the region average of the prediction variance (the I-criterion, in
        ``average_prediction_variance``) is worked out. ``"sample"``
        (default) averages it over the uniform sample. ``"exact"`` integrates it by
        quadrature, ``trace((X'X)^-1 W)`` with ``W`` the region's moment matrix, a
        categorical factor averaged over its levels. Over the cuboidal region the
        quadrature is Gauss-Legendre: exact for a model of degree up to four in each
        factor. Over a ``DesignRegion`` with straight limits (a mixture, a box with linear
        constraints, or a mixture with process factors) the region is cut into simplices,
        each with the rule of Grundmann and Moeller (1978): exact for a model of degree up
        to four. The degree is read from the model's formula: sums, products and whole
        powers of the factors. It falls back to the sample, with a note, for a spherical
        region, a region with a curved constraint, a rule on a categorical factor or a
        factor that can be left out, a formula that is no polynomial of degree four or
        less, a region of seven or more dimensions that is no simplex (a mixture of eight
        or more components with upper bounds), or a quadrature of more than 250,000
        points.
    max_search : {"sample", "optimize"}
        How the region maximum of the prediction variance (in ``g_efficiency``) is found.
        ``"sample"`` (default) takes the largest value over the sample and the boundary
        points, so it falls short of the maximum, by more with more factors and fewer samples, and
        the G-efficiency reads high. ``"optimize"`` then climbs from the best of those points by a
        compass search inside the cube or the ball, so a maximum between the vertices is found
        rather than missed: the variance of a design's projection often peaks inside a face or an
        edge. Over a :class:`DesignRegion` it is the sample's maximum, and a note says so. The
        maximum of ``fds`` is always that of ``"sample"``.
    random_effects : mapping of str to float, or None
        For runs that share random effects: each key a column of the design that labels a
        run's group (the ``WholePlot`` of a split-plot design; the rows and the columns of a
        two-way split-plot, or strip-plot, design; random blocks), each value that effect's
        variance over the run variance, at least 0 (1 is a common assumption). The columns
        are not factors. Every metric then uses the generalized least squares information
        ``X' V^-1 X``, with ``V = I + sum_k eta_k Z_k Z_k'`` and ``Z_k`` the indicators of
        effect ``k``'s groups, in place of ``X'X``: the variances are in units of the run
        variance, as commercial software reports them for split-plot and two-way split-plot designs, and
        ratios of 0 give back the ordinary least squares metrics. The power of each test is that
        of an F test against the error of its own term. Its degrees of freedom are
        Satterthwaite's at these ratios, which in a balanced design are those between the groups for a
        factor set once for a group, and those within them for the others. A test left none has a power
        of ``None``. With 4 groups or fewer, ``analyze_experiment`` finds an effect between them less
        often than that, as its REML fit often puts their variance at zero. ``residual_df`` is that of
        the runs, ``N - p``. ``None`` (default) treats the runs as independent.
    alias_terms : {"interactions", "quadratic"}
        The terms outside the model that ``alias_matrix`` works out the biases of, and that
        ``column_correlation`` lists after the model's own.
        ``"interactions"`` (default): the two-factor interactions the model leaves out.
        ``"quadratic"``: those and the squares of the numeric factors, the terms of the full
        second-order model, so the matrix shows how curvature biases a first-order design's
        intercept (Davies, 11.33: b0 -> b0 + b11 + b22 + ...).
    max_alias_order : int
        The most factors in an interaction that ``alias_structure`` and ``confounding`` list
        (default 3). Each alias set is written once, as the chain of its first main effect or
        two-factor interaction: ``A = BD + CE`` for a fraction with ``D=AB`` and ``E=AC``. A
        set with no member of that order or lower is left out. The words are written as the
        factor names call for: side by side when every name is one character (``BD``), else
        joined with ``:`` (``Flow:Time``), the form a model formula uses.
    sigma_known : bool
        Whether the analysis will be given sigma, as :func:`analyze_experiment`'s *sigma* is,
        rather than estimate it from the runs (default False). The test of each coefficient in
        ``"power"``, ``"replicates_for_power"`` and ``"screening_power"`` then reads the normal,
        not the t: its error has infinite degrees of freedom, and a saturated design has a power
        too. A term of several columns is still tested whole on the residual, as the ANOVA tests it.
        The result records it, so a stored result says which test its powers are of:
        ``"power_sigma_known"`` beside ``"power"``, and ``"sigma_known"`` in ``"screening_power"``
        and ``"replicates_for_power"``.
    target_power : float
        The power ``"replicates_for_power"`` asks each test to reach (default 0.8), above
        *alpha* and below 1.

    Returns
    -------
    dict[str, Any]
        Results keyed by metric name.  The structure of each value depends
        on the metric - see individual metric documentation.  A metric that
        needs to explain its result (for example a rank-deficient model) adds
        its note to ``result["notes"][metric_name]``.  When the region's
        constraints leave model columns that no design over it can estimate
        (a combination of levels the rules do not allow, two factors that a
        ``count_nonzero`` rule keeps from being used together, a group of
        mixture components held to a fixed total), the metrics are for the
        model without those columns, and
        ``result["notes"]["inestimable_columns"]`` names them.

    Raises
    ------
    ValueError
        If *alpha* is not in (0, 1), *target_power* is not above *alpha* and below 1, *sigma* is
        not positive, *n_samples* is
        below 1, a factor setting is missing, *categorical_coding* is unknown, or
        *random_effects* names a column the design lacks or has a negative ratio.

    Examples
    --------
    >>> from process_improve.experiments import evaluate_design, generate_design, Factor
    >>> factors = [Factor(name="A", low=0, high=10), Factor(name="B", low=0, high=10)]
    >>> result = generate_design(factors, design_type="full_factorial", n_center_points=0)
    >>> metrics = evaluate_design(result, model="main_effects", metric="d_efficiency")
    >>> metrics["d_efficiency"]  # doctest: +SKIP
    100.0
    """
    # --- Unpack input ---
    generators: list[str] | None = None
    defining_relation: list[str] | None = None
    resolution: int | None = None
    design_type: str | None = None

    if isinstance(design_matrix, DesignResult):
        design_type = design_matrix.design_type
        # A three-level fraction's generators work modulo 3, and the relation and alias metrics below
        # modulo 2, so they read its recorded relation and resolution instead.
        generators = None if design_matrix.metadata.get("modulus") == MODULUS else design_matrix.generators
        defining_relation = design_matrix.defining_relation
        resolution = design_matrix.resolution
        factor_names = list(design_matrix.factor_names)
        design_df = pd.DataFrame(design_matrix.design)
    else:
        design_df = pd.DataFrame(design_matrix)
        factor_names = list(design_df.columns)

    design_df, factor_names, groups, groups_note = _random_effect_groups(design_df, factor_names, random_effects)
    block_labels = _fixed_block_labels(design_df)
    model = None if model is None else one_line(model)
    design_df, factor_names, blocks_left_out = _separate_run_columns(design_df, factor_names, model)
    _validate_inputs(design_df, factor_names, alpha, sigma, n_samples)
    _check_power_options(alpha, target_power, sigma_known)
    _check_options(max_alias_order, integration=integration, max_search=max_search, alias_terms=alias_terms)
    metrics = _resolve_metrics(metric)
    logger.debug("evaluate_design: model=%r, metrics=%s", model, metrics)

    # --- Region, and the Scheffé default for mixtures (an intercept is redundant there) ---
    region = _resolve_region(region, design_matrix, factor_names)
    model = _model_for_region(model, design_matrix, region, design_df, factor_names)
    block_note = _blocks_note(blocks_left_out, design_df, model, factor_names)

    # --- A factor named like a function the model calls (I, C, ...) is evaluated under a stand-in name ---
    words = [*(generators or []), *(defining_relation or [])]
    design_df, factor_names, model, region, stand_ins = _stand_in_factors(design_df, factor_names, model, region, words)

    # --- Build context ---
    request = _EvalRequest(
        design_df=design_df,
        factor_names=factor_names,
        model=model,
        generators=generators,
        defining_relation=defining_relation,
        resolution=resolution,
        effect_size=effect_size,
        alpha=alpha,
        sigma=sigma,
        region=region,
        n_samples=n_samples,
        include_vertices=include_vertices,
        random_state=random_state,
        fds_resolution=fds_resolution,
        design_type=design_type,
        categorical_coding=categorical_coding or "orthogonal",
        integration=integration,
        max_search=max_search,
        random_effects=groups,
        alias_terms=alias_terms,
        max_alias_order=int(max_alias_order),
        block_labels=block_labels,
        sigma_known=sigma_known,
        target_power=target_power,
    )
    ctx = _build_context(request)
    # By default the coefficients of the fitted model (power, VIF) keep the coding the model is fitted in.
    fitted = (
        _build_context(replace(request, categorical_coding="effect"))
        if categorical_coding is None and _FITTED_CODING_METRICS.intersection(metrics)
        else ctx
    )

    # --- Compute requested metrics; each metric's note is kept under its own name ---
    results: dict[str, Any] = {}
    notes: dict[str, str] = {}
    for m in metrics:
        result = dict(_METRIC_REGISTRY[m](fitted if m in _FITTED_CODING_METRICS else ctx))
        note = result.pop("note", None)
        if note:
            notes[m] = note
        results.update(result)
    notes |= _region_note(ctx, metrics)
    if block_note:
        notes["blocks"] = block_note
    if groups_note:
        notes["random_effects"] = groups_note
    if ctx.lost_columns:
        on_levels = isinstance(ctx.region, DesignRegion) and ctx.region.rules is not None
        by_term = _lost_by_term(ctx)
        notes["inestimable_columns"] = (
            f"The region's constraints {'on categorical factors ' if on_levels else ''}leave "
            f"{by_term or f'the column(s) {ctx.lost_columns}'} inestimable over every "
            f"{'allowed combination of levels' if on_levels else 'setting they allow'}; the metrics are for the "
            f"model without {f'the column(s) {ctx.lost_columns}' if by_term else 'them'}."
        )
    if notes:
        results["notes"] = notes

    return real_names(results, stand_ins)


def evaluate_all(  # noqa: PLR0913
    design_matrix: pd.DataFrame | DesignResult,
    model: str | None = None,
    effect_size: float | None = None,
    alpha: float = 0.05,
    sigma: float | None = None,
    region: str | DesignRegion | pd.DataFrame | None = None,
    n_samples: int = 100_000,
    include_vertices: bool = True,
    fds_resolution: int | None = None,
    random_state: int | np.random.Generator | None = 42,
    categorical_coding: str | None = None,
    integration: str = "sample",
    max_search: str = "sample",
    random_effects: Mapping[str, float] | None = None,
    sigma_known: bool = False,
    target_power: float = 0.8,
) -> dict[str, Any]:
    """Compute *every* available metric for a design in one call.

    Thin convenience wrapper around :func:`evaluate_design` with
    ``metric="all"`` so callers need not enumerate the metric list.  All
    parameters have the same meaning as in :func:`evaluate_design`.

    Returns
    -------
    dict[str, Any]
        Results keyed by metric name (the union of every registered metric).

    See Also
    --------
    evaluate_design : Compute one or more named metrics.
    """
    return evaluate_design(
        design_matrix,
        model=model,
        metric="all",
        effect_size=effect_size,
        alpha=alpha,
        sigma=sigma,
        region=region,
        n_samples=n_samples,
        include_vertices=include_vertices,
        fds_resolution=fds_resolution,
        random_state=random_state,
        categorical_coding=categorical_coding,
        integration=integration,
        max_search=max_search,
        random_effects=random_effects,
        sigma_known=sigma_known,
        target_power=target_power,
    )
