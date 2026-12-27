# (c) Kevin Dunn, 2010-2026. MIT License. Based on own private work over the years.
"""ANOVA-Simultaneous Component Analysis (#372).

ASCA joins the two halves of this package that otherwise never meet: the designed
experiments in :mod:`process_improve.experiments` and the latent-variable models in
:mod:`process_improve.multivariate`. A response matrix is partitioned by its design
terms the way classical ANOVA partitions a single response, and each term's effect
matrix is then given its own PCA. The result answers what a plain PCA of the same
matrix cannot: which *factor* is responsible for which direction of variation, whether
that factor's effect is larger than chance, and which variables carry it.

Two variants ride on the same decomposition:

* ``add_residuals=True`` puts the residual matrix back on each effect before the PCA
  (APCA), so a score plot shows the scatter around each factor level rather
  than the handful of coincident points a pure effect matrix produces.
* :meth:`ASCA.vasca` ranks the variables by their contribution to a term and walks
  down the ranking, which is a far more powerful test when the effect lives in a few
  variables out of many.
"""

from __future__ import annotations

import numbers
import typing
import warnings

import numpy as np
import pandas as pd
from patsy import dmatrix
from sklearn.base import BaseEstimator
from sklearn.utils import Bunch

from process_improve._linalg import DEFAULT_RTOL, relative_tolerance
from process_improve._random import check_random_state
from process_improve.experiments._formula import (
    one_line,
    pairwise_rhs,
    real_names,
    stand_ins_for,
    validate_contrast_levels,
    validate_formula_is_safe,
    validate_identifiers_are_safe,
    with_stand_ins,
)
from process_improve.univariate.metrics import benjamini_hochberg

from ._common import (
    DataMatrix,
    SpecificationWarning,
    _model_method,
    check_whole,
    epsqrt,
    refuse_empty_block,
    user_stacklevel,
)
from ._pca import PCA
from ._preprocessing import MCUVScaler
from .plots import effect_summary_plot as _effect_summary_plot

#: Name used for the residual term wherever the design terms are keyed.
RESIDUAL = "residual"


def _sum_coded_rhs(factors: list[str], model: str) -> tuple[str, dict[str, str]]:
    """Build a patsy right-hand side with sum-to-zero coding for every factor.

    Sum coding (``C(name, Sum)``) is what makes the decomposition an ANOVA rather than
    a regression against an arbitrary reference level: the coefficients for a factor sum
    to zero, so each effect matrix has zero column mean and the terms are mutually
    orthogonal whenever the design is balanced. Treatment coding would put the reference
    level's mean into the intercept and leave the effect matrices neither centered nor
    orthogonal.

    Parameters
    ----------
    factors : list[str]
        Column names in the design frame. Each is validated before it can reach patsy
        (SEC-14), since the name is interpolated into a formula string.
    model : str
        ``"main_effects"``, ``"interactions"`` (every two-way interaction as well), or a
        right-hand side to use verbatim. The right-hand side goes through
        :func:`~process_improve.experiments._formula.validate_formula_is_safe` either way.

    Returns
    -------
    rhs : str
        A patsy right-hand side, without the leading ``~``, with each factor whose name it
        calls (``C``, ``Sum``, ...) under a stand-in name (#986).
    stand_ins : dict[str, str]
        Each such factor's name, mapped to its stand-in.
    """
    validate_identifiers_are_safe(factors)
    coded = [f"C({name}, Sum)" for name in factors]
    joined = " + ".join(coded)
    if model == "main_effects":
        rhs = joined
    elif model == "interactions":
        rhs = pairwise_rhs(coded)
    else:
        rhs = one_line(model)
    stand_ins = stand_ins_for(rhs, factors)
    rhs = with_stand_ins(rhs, stand_ins)
    validate_formula_is_safe(
        rhs, [stand_ins.get(name, name) for name in factors], allow_transforms=True, stand_ins=stand_ins
    )
    return rhs, stand_ins


def _pretty(term_name: str) -> str:
    """Strip patsy's coding wrapper, so ``C(A, Sum):C(B, Sum)`` reads as ``A:B``."""
    import re  # noqa: PLC0415 - local, used only for this one cosmetic substitution

    return re.sub(r"C\(([^,()]+), Sum\)", r"\1", term_name)


def _directions(columns: np.ndarray, sized_as: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis of the span of ``columns``, each judged at the length of its column in ``sized_as``.

    A direction that is only rounding error beside the columns it comes from is not one. ``columns`` are those of
    ``sized_as``, or what is left of them, so a design column that the others span leaves nothing here.
    """
    lengths = np.linalg.norm(sized_as, axis=0)
    lengths = np.where(
        lengths > 0,
        lengths,
        1.0,  # pragma: no mutate - a column whose length is 0 is dropped whatever divides it
    )
    left, sizes, _ = np.linalg.svd(
        columns / lengths,
        full_matrices=False,  # pragma: no mutate - svd reads full_matrices=None as False
    )
    return left[:, sizes > DEFAULT_RTOL]  # pragma: no mutate - >= differs only at a size of exactly DEFAULT_RTOL


def _upper_tail(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    """Return ``(1 + #{null >= observed}) / (1 + draws)`` over the draws (rows) of ``null``; a tie is to rounding."""
    ties = null >= observed - relative_tolerance(observed)
    return (1 + ties.sum(axis=0)) / (1 + len(null))


class ASCA(BaseEstimator):
    r"""ANOVA-Simultaneous Component Analysis: PCA of each design term's effect.

    The response matrix is written as

    .. math::

        X = \mathbf{1} m^T + \sum_f X_f + E

    with :math:`m` the grand mean, one effect matrix :math:`X_f` per design term, and
    :math:`E` the residual. Each :math:`X_f` then gets its own PCA, so a term's scores
    and loadings describe the multivariate structure of that factor's effect alone.

    Parameters
    ----------
    n_components : int, optional
        Components to extract per term. Capped per term at the rank its design columns
        can support, because an effect matrix for a two-level factor has rank 1 and
        asking for two components of it is asking for a component that does not exist.
        Default 2.
    model : str, optional
        ``"interactions"`` (the default) adds every two-way interaction to the main
        effects; ``"main_effects"`` fits main effects only. Anything else is taken as a
        patsy right-hand side and used verbatim, in which case the caller is responsible
        for the coding.
    add_residuals : bool, optional
        If True, add the residual matrix back onto each effect matrix before its PCA
        (APCA; APCA+ on an unbalanced design). The effect matrix alone has one distinct row per factor-level
        combination, so a score plot of it is a handful of points; adding the residuals
        back restores the scatter and shows whether the levels actually separate.
        Default False.
    scale : bool, optional
        If True, unit-variance scale the columns of ``X`` after centering, so a variable
        measured in large units does not dominate the decomposition. Default False,
        which is the right choice when the columns are already on one scale (a spectrum,
        say) and the wrong one when they are not.

    Attributes
    ----------
    terms_ : list[str]
        Design term names, in the order patsy resolved them, with the coding wrapper
        stripped: ``["A", "B", "A:B"]``.
    grand_mean_ : pd.Series
        The intercept removed before the decomposition: the column means on a balanced
        design, and on an unbalanced one the intercept of the sum-coded least-squares fit,
        which is not the column mean.
    column_scale_ : pd.Series
        Column scaling applied, all ones when ``scale=False``.
    effect_matrices_ : dict[str, pd.DataFrame]
        One ``N x K`` effect matrix per term.
    residuals_ : pd.DataFrame
        What no term explains.
    ssq_ : pd.Series
        Sum of squares per term, plus ``"residual"`` and ``"total"``.
    ssq_percent_ : pd.Series
        The same as a percentage of the total, which is the "factor effect" summary
        worth reading first.
    models_ : dict[str, PCA]
        The fitted per-term PCA, keyed by term.
    pvalues_ : pd.Series
        P-values per term, from random rotations. Absent until :meth:`permutation_test` is called.
    is_balanced_ : bool
        Whether every factor-level combination occurs, and equally often: a combination no
        row takes leaves the design unbalanced.

    Notes
    -----
    **Balance matters, and the model says so rather than assuming it.** On a balanced
    design the terms are orthogonal, the per-term sums of squares add up to the model
    sum of squares, and the decomposition is unique. On an unbalanced design they are
    not orthogonal: the split of the shared variation between correlated terms depends
    on how you choose to attribute it, which is the Type I / II / III question. This
    implementation fits every term simultaneously by least squares and reads each term's
    fitted contribution off that single fit, as ASCA+ does (Thiel et al., 2017). It warns
    when :attr:`ssq_` does not partition the total, to rounding; the gap is reported as
    ``ssq_["total"]`` minus the sum of the parts. A design whose terms are
    orthogonal without being balanced, such as a fraction fitted for its main effects,
    partitions the total and does not warn.

    Examples
    --------
    >>> model = ASCA(n_components=2).fit(X, design)            # doctest: +SKIP
    >>> model.ssq_percent_                                      # doctest: +SKIP
    >>> model.permutation_test(n_permutations=999, random_state=0)   # doctest: +SKIP
    >>> model.models_["A"].scores_                              # doctest: +SKIP

    References
    ----------
    Smilde, A. K., Jansen, J. J., Hoefsloot, H. C. J., Lamers, R.-J. A. N.,
    van der Greef, J., & Timmerman, M. E. (2005). ANOVA-simultaneous component
    analysis (ASCA): a new tool for analyzing designed metabolomics data.
    *Bioinformatics*, 21(13), 3043-3048.

    Zwanenburg, G., Hoefsloot, H. C. J., Westerhuis, J. A., Jansen, J. J., &
    Smilde, A. K. (2011). ANOVA-principal component analysis and
    ANOVA-simultaneous component analysis: a comparison. *J. Chemometrics*,
    25(10), 561-567.

    Thiel, M., Féraud, B., & Govaerts, B. (2017). ASCA+ and APCA+: Extensions of ASCA
    and APCA in the analysis of unbalanced multifactorial designs. *J. Chemometrics*,
    31(6), e2895.

    Camacho, J., Vitale, R., Morales-Jiménez, D., & Gómez-Llorente, C. (2023).
    Variable-selection ANOVA Simultaneous Component Analysis (VASCA).
    *Bioinformatics*, 39(1), btac795.
    """

    # Bound like the PCA / PLS plot methods (ENG-05): a real method on the class, so
    # `help` and `inspect.signature` stay accurate and a subclass can override it.
    effect_summary_plot = _model_method(_effect_summary_plot)

    _parameter_constraints: typing.ClassVar = {"n_components": [numbers.Integral]}

    def __init__(
        self,
        n_components: int = 2,
        *,
        model: str = "interactions",
        add_residuals: bool = False,
        scale: bool = False,
    ):
        self.n_components = n_components
        self.model = model
        self.add_residuals = add_residuals
        self.scale = scale

    def fit(self, X: DataMatrix, design: pd.DataFrame, y: object = None) -> ASCA:  # noqa: ARG002
        """Decompose ``X`` by the design terms and fit a PCA to each term's effect.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The multivariate response. Must be complete: ASCA solves a least-squares
            problem over every column at once and has no missing-data path.
        design : pd.DataFrame
            One row per sample and one column per experimental factor, holding that
            factor's level for each row. Values may be strings or numbers; they are
            treated as categorical.
        y : object, optional
            Ignored, for sklearn API compatibility.

        Returns
        -------
        self : ASCA

        Raises
        ------
        ValueError
            If ``X`` and ``design`` disagree on the number of rows, if either holds
            missing values, or if a factor has only one level (it can carry no effect).
        """
        self._validate_params()
        refuse_empty_block(X, "X")
        X, design = self._validated(X, design)
        self.feature_names_in_ = np.asarray(X.columns)
        # MCUVScaler's center and scale: a column is constant when its values are all
        # equal, whatever its units, and is then centered to exactly 0 and left unscaled.
        scaler = MCUVScaler().fit(X)
        self.grand_mean_ = scaler.center_
        self.column_scale_ = scaler.scale_ if self.scale else pd.Series(1.0, index=X.columns)
        centred = (X - self.grand_mean_) / self.column_scale_

        rhs, stand_ins = _sum_coded_rhs(list(design.columns), self.model)
        fitted_design = design.rename(columns=stand_ins)
        validate_contrast_levels(rhs, fitted_design)
        design_matrix = dmatrix(rhs, fitted_design, return_type="dataframe")
        slices = design_matrix.design_info.term_slices
        self.is_balanced_ = self._check_balance(design)

        design_array = design_matrix.to_numpy()
        coefficients, *_ = np.linalg.lstsq(design_array, centred.to_numpy())
        # Kept for the tests of each term, which split the rows' space by this same design.
        self._design_array = design_array
        self._term_columns: dict[str, slice] = {}

        self.terms_ = []
        self.effect_matrices_ = {}
        term_ranks: dict[str, int] = {}
        explained = np.zeros_like(centred.to_numpy())
        for term, columns in slices.items():
            name = real_names(_pretty(term.name()), stand_ins)
            block = design_array[:, columns]
            effect = block @ coefficients[columns, :]
            explained += effect
            if name == "Intercept":
                # X is centered at its column means, which are the intercept on a balanced
                # design only: on an unbalanced one, sum coding puts it elsewhere (at the mean
                # of the cell means, for a full model). What it fits joins the grand mean, so
                # the residuals are what no term explains; it is not a term anyone wants a
                # PCA of.
                self.grand_mean_ = self.grand_mean_ + coefficients[columns][0] * self.column_scale_
                continue
            self._term_columns[name] = columns
            self.terms_.append(name)
            self.effect_matrices_[name] = pd.DataFrame(effect, index=X.index, columns=X.columns)
            term_ranks[name] = int(np.linalg.matrix_rank(block))

        self.residuals_ = centred - pd.DataFrame(explained, index=X.index, columns=X.columns)
        self._term_ranks = term_ranks

        self._warn_of_shared_terms()
        self._summarise_sums_of_squares(float((centred.to_numpy() ** 2).sum()))
        self.models_ = {name: self._fit_term_pca(name) for name in self.terms_}
        self.is_fitted_ = True
        return self

    @staticmethod
    def _validated(X: DataMatrix, design: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Coerce both inputs to frames and reject what the decomposition cannot use."""
        X, design = pd.DataFrame(X), pd.DataFrame(design)
        if X.shape[0] != design.shape[0]:
            msg = f"X has {X.shape[0]} rows but design has {design.shape[0]}."
            raise ValueError(msg)
        if X.isna().to_numpy().any():
            msg = "ASCA needs a complete X: it solves one least-squares problem over every column."
            raise ValueError(msg)
        if design.isna().to_numpy().any():
            msg = "The design frame holds missing values; every row must carry a level for every factor."
            raise ValueError(msg)
        # `is_unique`/`nunique` on the column itself is the readable test; ruff prefers the
        # comparison form, and a factor with one level genuinely cannot carry an effect.
        single_level = [name for name in design.columns if (design[name] == design[name].iloc[0]).all()]
        if single_level:
            msg = (
                f"These factors have a single level and can carry no effect: {single_level}. Drop them from the design."
            )
            raise ValueError(msg)
        # A category no row takes would be coded as a level of its own, so sum coding would no
        # longer center the factor's effect: only the levels the rows take are levels.
        return X, design.apply(
            lambda column: (
                column.cat.remove_unused_categories() if isinstance(column.dtype, pd.CategoricalDtype) else column
            )
        )

    @staticmethod
    def _check_balance(design: pd.DataFrame) -> bool:
        """Report whether every combination of the factors' levels occurs, and equally often."""
        # A combination no row takes is missing from the counts, or counted 0 times (pandas 3
        # counts the combinations of a categorical's categories): as often as no other, either way.
        counts = design.value_counts().to_numpy()
        return bool(counts.size == np.prod(design.nunique().to_numpy()) and counts.min() == counts.max())

    def _summarise_sums_of_squares(self, total: float) -> None:
        """Build `ssq_` / `ssq_percent_`, and say so when the design does not partition."""
        parts = {name: float((matrix.to_numpy() ** 2).sum()) for name, matrix in self.effect_matrices_.items()}
        parts[RESIDUAL] = float((self.residuals_.to_numpy() ** 2).sum())
        parts["total"] = total
        self.ssq_ = pd.Series(parts, name="sum of squares")
        self.ssq_percent_ = (self.ssq_ / total * 100.0).rename("percent of total")
        accounted = sum(parts[name] for name in [*self.terms_, RESIDUAL])
        # The parts add to the total, to rounding, on a balanced design, and on any other whose
        # terms are orthogonal, such as a fraction fitted for its main effects.
        if abs(accounted - total) <= epsqrt * total:
            return
        warnings.warn(  # a UserWarning
            f"The design is unbalanced, so the terms are not orthogonal and the sums of squares do not "
            f"partition the total exactly: the parts add to {accounted:.6g} against a total of {total:.6g}. "
            "Every term is still fitted simultaneously by least squares, which is the usual ASCA treatment, "
            "but a term's fraction depends on how the shared variation is attributed (the Type I / II / III "
            "question). Read the percentages as indicative rather than as a partition.",
            stacklevel=user_stacklevel(),
        )

    def _own_directions(self, term: str) -> tuple[np.ndarray, np.ndarray]:
        """Return a basis of what the mean and the other terms span, and one of what this term adds to it."""
        others = [self._design_array[:, columns] for name, columns in self._term_columns.items() if name != term]
        nuisance = np.column_stack([np.ones(len(self._design_array)), *others])
        basis = _directions(nuisance, nuisance)
        block = self._design_array[:, self._term_columns[term]]
        return basis, _directions(block - basis @ (basis.T @ block), block)

    def _warn_of_shared_terms(self) -> None:
        """Say which terms the design cannot tell apart: a combination of levels never run leaves some."""
        widths = {name: columns.stop - columns.start for name, columns in self._term_columns.items()}
        own = {name: self._own_directions(name)[1].shape[1] for name in self.terms_}
        shared = [f"{name} ({own[name]} of {widths[name]})" for name in self.terms_ if own[name] < widths[name]]
        if shared:
            warnings.warn(
                "The design cannot tell its terms apart, as when a combination of levels was never run. Degrees of "
                f"freedom that are a term's own, of those it has: {', '.join(shared)}. What these terms share is "
                "split between their effect matrices, sums of squares and PCA models in one of many ways that fit "
                "equally well. Fit fewer terms, such as model='main_effects', or run the missing combination.",
                SpecificationWarning,
                stacklevel=user_stacklevel(),
            )

    def _is_testable(self, term: str) -> bool:
        """Say whether the term has a direction of its own to be tested on, with a warning when it has none."""
        if self._own_directions(term)[1].shape[1]:
            return True
        warnings.warn(
            f"Term {term!r} cannot be tested: the other terms of the model already span it, so nothing in the "
            "response is its own, and its p-value is NaN. Fit the model without the terms that contain it, such as "
            "the interactions (model='main_effects'), to test it.",
            SpecificationWarning,
            stacklevel=user_stacklevel(),
        )
        return False

    def _fit_term_pca(self, term: str) -> PCA:
        """PCA of one term's effect matrix, with the component count capped at its rank.

        An effect matrix for a two-level factor has rank 1: there is one direction in
        which the two levels differ and nothing else. Asking `PCA` for more components
        than that raises, so the cap is applied here rather than left to the caller.
        """
        block = self.effect_matrices_[term]
        if self.add_residuals:
            block = block + self.residuals_
        # With residuals added the matrix is full rank again, so only the pure effect
        # matrix needs its rank ceiling; neither has more components than X has columns.
        ceiling = block.shape[1] if self.add_residuals else min(max(1, self._term_ranks[term]), block.shape[1])
        return PCA(n_components=min(self.n_components, ceiling)).fit(block)

    def permutation_test(
        self,
        *,
        n_permutations: int = 999,
        random_state: int | np.random.Generator | None = None,
    ) -> pd.Series:
        """Test each term's effect against random rotations of what the other terms leave of the response.

        For every term the response is freed of all the other terms. The term's sum of squares is
        what is left of it along the term's own directions, and its null is the same sum along as
        many directions drawn at random. A term whose observed sum of squares sits in the upper
        tail of that null carries more variation than chance alone would give it.

        Parameters
        ----------
        n_permutations : int, optional
            Number of random rotations drawn for each term. Default 999, which puts the smallest
            attainable p-value at ``1 / 1000``.
        random_state : int, np.random.Generator, or None, optional
            Seeds the rotations, per the reproducibility contract. The same table and seed give the
            same p-values, whatever the order of its rows.

        Returns
        -------
        pvalues : pd.Series
            One p-value per term, also stored as :attr:`pvalues_`. Each is
            ``(1 + #{null >= observed}) / (1 + n_permutations)``: the observed statistic
            counts itself among the draws, because no finite set of them
            licenses a claim of exactly zero. The same convention is used by the Van der
            Voet test, the multiblock randomization test and `PLSDA.permutation_test`.

        Notes
        -----
        This is a rotation test (Langsrud, 2005), and not a permutation of the rows, whatever its name:
        with several terms in the model the rows cannot be exchanged. The other terms and the mean leave
        ``N - p`` directions of the ``N`` rows free, and errors that are independent and normal
        have no preferred direction among those.

        - For normal errors the test is exact: a term with no effect is called real at the rate stated,
          whatever the size of the other terms, the number of responses and the correlation
          between them. With one response it is the F test of dropping the term from the model.
        - With heavy-tailed errors it rejects too seldom.
        - Where the errors have a different spread in different groups **and** the groups differ in
          size, do not use it: with the wide spread in the small group it can call a term of noise
          real up to half of the time at a stated 5%, and with the wide spread in the large group
          it finds almost nothing. With groups of one size it nearly holds its level.

        On an unbalanced design the sum of squares tested is the one the term adds to all the others (Type
        III), which is not the one in :attr:`ssq_`. With no degrees of freedom left for the residual
        there is nothing to compare a term with, and every p-value is 1.

        Where a combination of levels was never run, some terms share directions. A term is tested on
        those that are its own, so on fewer than its degrees of freedom, and one that has none, because
        the other terms span it, has a p-value of NaN, with a :class:`SpecificationWarning`. In a 2 x 3
        design with one combination missing, that is the two-level factor when the interaction is in
        the model; the main-effects model tests it.

        References
        ----------
        Langsrud, Ø. (2005). Rotation tests. *Statistics and Computing*, 15(1), 53-60.
        """
        check_whole("n_permutations", n_permutations)
        rng = check_random_state(random_state)
        pvalues = {}
        for name in self.terms_:
            observed, null = self._null_ssq(name, int(n_permutations), rng)
            tail = float(_upper_tail(observed.sum(), null.sum(axis=1)))
            pvalues[name] = tail if self._is_testable(name) else np.nan
        self.pvalues_ = pd.Series(pvalues, name="p-value")
        return self.pvalues_

    def _null_ssq(self, term: str, n_permutations: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return a term's sum of squares per variable, as observed and in each random rotation (one row each).

        See the Notes of :meth:`permutation_test`. Permuting the rows of the whole response instead leaves
        the other terms' variation in the data: on a two-factor fixture where A carries 84 percent of
        the variation and B a real 11 percent, that null put B at p = 0.13. Permuting the term's effect
        plus the residuals called a term of noise real 20% of the time at a stated 5%.
        """
        response = sum(part.to_numpy() for part in [*self.effect_matrices_.values(), self.residuals_])
        basis, own = self._own_directions(term)
        left = response - basis @ (basis.T @ response)
        # What rounding leaves of a response that the other terms explain exactly is no evidence for this one.
        rounding = DEFAULT_RTOL * np.abs(response).max(axis=0)
        is_rounding = np.abs(left) <= rounding  # pragma: no mutate - < differs only at exactly that size
        left[is_rounding] = 0.0
        observed = ((own.T @ left) ** 2).sum(axis=0)

        # The null depends on what is left only through its cross-product, so it is drawn in the coordinates of
        # its own singular vectors, with their signs fixed: those are the same in any order of the rows.
        n_free = len(left) - basis.shape[1]
        _, sizes, axes = np.linalg.svd(
            left,
            full_matrices=False,  # pragma: no mutate - svd reads full_matrices=None as False
        )
        largest = axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)]
        coordinates = (np.copysign(sizes, largest)[:, np.newaxis] * axes)[:n_free]
        null = np.empty((n_permutations, observed.size))
        for draw in null:
            random_directions = np.linalg.qr(rng.standard_normal((n_free, own.shape[1])))[0]
            draw[:] = ((random_directions[: len(coordinates)].T @ coordinates) ** 2).sum(axis=0)
        return observed, null

    def vasca(
        self,
        term: str,
        *,
        n_permutations: int = 999,
        alpha: float = 0.05,
        random_state: int | np.random.Generator | None = None,
    ) -> Bunch:
        """Variable-selection ASCA: which variables carry this term's effect.

        :meth:`permutation_test` asks one question of the whole response matrix, so an
        effect that lives in three variables out of two hundred is diluted by the other
        hundred and ninety-seven and can fail to register at all. VASCA ranks the
        variables by their contribution to the term, then tests each nested subset of the
        top-ranked ones. A subset that contains the effect and little else gives a far
        smaller p-value than the whole matrix does.

        Parameters
        ----------
        term : str
            Which design term to examine; one of :attr:`terms_`.
        n_permutations : int, optional
            Random rotations drawn to build the null for every subset at once, as in
            :meth:`permutation_test`. Default 999.
        alpha : float, optional
            Target false-discovery rate for the Benjamini-Hochberg step. Default 0.05.
        random_state : int, np.random.Generator, or None, optional
            Seeds the rotations.

        Returns
        -------
        result : sklearn.utils.Bunch
            ``table`` (pd.DataFrame, one row per subset size: the variable added at that
            step, the subset's cumulative sum of squares, how many standard deviations it
            sits above its own null, and its raw and FDR-corrected p-values),
            ``selected`` (list of variable names), ``ranking`` (the variables in
            contribution order) and ``p_value`` (the smallest corrected p-value found).

            ``selected`` is the subset that clears ``alpha`` and stands furthest above its
            own null. The second half of that matters: with a few hundred draws the
            smallest attainable p-value is ``1 / (1 + n_permutations)`` and many subset
            sizes reach it at once, so choosing by p-value alone would return every
            variable that happened to tie at the floor. The z-score does not tie, and it
            peaks where the effect is concentrated.

            ``selected`` is empty when no subset clears ``alpha``, which is the honest
            answer for a term that carries nothing. A term that the other terms span cannot be
            tested: its p-values are NaN, with a :class:`SpecificationWarning`.

        Raises
        ------
        ValueError
            If ``term`` is not one of the fitted terms.

        Notes
        -----
        The null is that of :meth:`permutation_test`, and so are its assumptions. The rotations are
        shared across subset sizes: one rotation produces a per-variable sum of squares vector, and
        every subset's null statistic is a partial sum of it. The whole walk therefore costs the same
        ``n_permutations`` draws as the single-term test, rather than one run per subset size.

        The published procedure (Camacho et al., 2023) ranks the variables by sum of squares too, on
        autoscaled data, or by F ratio. Here the data are autoscaled only with ``scale=True``:
        without it, a variable in large units ranks high whatever its effect. The published one also
        selects the largest subset that is significant, with no correction across the subset sizes.

        The sums of squares are those tested. On an unbalanced design they are what the term adds to
        all the others, and not those of :attr:`effect_matrices_`.

        Because one test is made per subset size, the raw p-values are corrected across
        those tests with :func:`~process_improve.univariate.metrics.benjamini_hochberg`,
        which controls the false-discovery rate rather than the family-wise error rate.
        """
        if term not in self.terms_:
            msg = f"{term!r} is not a fitted term; choose one of {self.terms_}."
            raise ValueError(msg)
        check_whole("n_permutations", n_permutations)

        rng = check_random_state(random_state)
        # The null subset is the top-m of each draw, not of the observed ranking: taking the observed
        # ordering would let the null inherit it and rig the comparison in the observed statistic's favor.
        per_variable, null = self._null_ssq(term, int(n_permutations), rng)
        order = np.argsort(per_variable)[::-1]
        names = [str(self.feature_names_in_[index]) for index in order]
        observed = np.cumsum(per_variable[order])
        draws = np.cumsum(np.sort(null)[:, ::-1], axis=1)
        if self._is_testable(term):
            raw = _upper_tail(observed, draws)
            corrected = benjamini_hochberg(raw).p_adjusted  # alpha sets which are rejected, not these
        else:
            raw = corrected = np.full(observed.size, np.nan)
        # How far above its own null each subset sits. With a few hundred draws the
        # smallest attainable p-value is reached by many subset sizes at once, so the
        # p-value alone cannot say which subset is best; this can, and it is the quantity
        # the p-value is a coarse rounding of. A null with no spread, to rounding against its
        # own size, puts no subset above it; 0 / 0 is such a null's at a term with no effect.
        centre, spread = draws.mean(axis=0), draws.std(axis=0, ddof=1)
        with np.errstate(invalid="ignore"):
            z_score = np.where(spread > epsqrt * centre, (observed - centre) / spread, 0.0)

        passing = np.flatnonzero(corrected <= alpha)
        if passing.size:
            # Among the subsets that clear alpha, take the one standing furthest above its
            # own null. On ties at the p-value floor that is what separates "the effect is
            # in these two variables" from "the effect is in these two plus six passengers".
            best = int(passing[np.argmax(z_score[passing])])
            selected = names[: best + 1]
        else:
            selected = []

        table = pd.DataFrame(
            {
                "variable": names,
                "ssq_cumulative": observed,
                "z_score": z_score,
                "p_value": raw,
                "p_value_fdr": corrected,
            },
            index=pd.RangeIndex(1, observed.size + 1, name="n_variables"),
        )
        return Bunch(
            table=table,
            selected=selected,
            ranking=names,
            p_value=float(np.min(corrected)),
        )
