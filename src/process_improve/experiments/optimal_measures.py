# (c) Kevin Dunn, 2010-2026. MIT License.
r"""The D-optimal design measure: the fraction of the runs at each candidate setting that maximises the information.

An exact design puts whole runs at its settings. A *design measure* puts a fraction :math:`w_i` of
the runs at each candidate setting :math:`x_i`, with the fractions adding up to 1, so it is the
limit of designs of many runs. Its moment matrix is

.. math::

    M(w) = \sum_i w_i f(x_i) f(x_i)^{\mathsf T},

with :math:`f(x)` the model's terms at :math:`x`, and the D-optimal measure maximises
:math:`\log \det M`. By the equivalence theorem of Kiefer and Wolfowitz (1960) a measure is
D-optimal exactly when the standardized prediction variance :math:`d(x) = f(x)^{\mathsf T}
M^{-1} f(x)`, which is :math:`N \operatorname{var}(\hat y(x)) / \sigma^2` for a design of
:math:`N` runs in those fractions, is at most :math:`p`, the number of terms, over the whole
region. It then equals :math:`p` at every setting that carries a run, and :math:`p / \max_x d(x)`
bounds the D-efficiency of any measure from below.

The fractions are found by the multiplicative algorithm, :math:`w_i \leftarrow w_i d(x_i) / p`,
which raises :math:`\log \det M` at every step. Each step also moves the best amount of run from
the setting of least variance to the setting of most (the vertex exchange of Böhning, 1986), which
gathers runs spread over neighbouring settings, and drops the candidates that the rule of Harman
and Pronzato (2007) shows can carry no run of the optimum. It converges in some hundreds to some
thousands of steps on a grid of thousands of settings.

References
----------
Böhning, D. (1986), "A vertex-exchange-method in D-optimal design theory", *Metrika* 33, 337-347.
Box, G. E. P. and Draper, N. R. (2007), *Response Surfaces, Mixtures, and Ridge Analyses*, 2nd
edition, Wiley, Section 14.4.
Harman, R. and Pronzato, L. (2007), "Improvements on removing nonoptimal support points in
D-optimum design algorithms", *Statistics & Probability Letters* 77(1), 90-94.
Kiefer, J. and Wolfowitz, J. (1960), "The equivalence of two extremum problems", *Canadian
Journal of Mathematics* 12, 363-366.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from patsy import DesignInfo, PatsyError, build_design_matrices

from process_improve._warnings import user_stacklevel
from process_improve.experiments.evaluate import _build_model_matrix

#: The algorithm stops once no candidate's standardized prediction variance exceeds the number of terms by more
#: than this fraction of it: the measure's D-efficiency is then at least ``1 / (1 + _TOLERANCE)``.
_TOLERANCE = 1e-9
_MAX_STEPS = 20_000


def optimal_measure(
    candidates: pd.DataFrame | Mapping[str, Sequence[float]],
    model: str = "quadratic",
    design: pd.DataFrame | None = None,
) -> dict[str, Any]:
    r"""Find the D-optimal design measure over the candidate settings: the fraction of the runs at each.

    Parameters
    ----------
    candidates : pandas.DataFrame or mapping of str to sequence of float
        The settings the runs may take, in coded units, one column per factor: a ``DataFrame`` of
        settings, one row each, or each factor's levels, of which every combination is a
        candidate. A grid of three levels per factor holds the D-optimal measure of the full
        quadratic over the cube.
    model : str
        ``"main_effects"``, ``"interactions"``, ``"quadratic"``, a Scheffé model's name or a
        formula, as for :func:`evaluate_design`.
    design : pandas.DataFrame, optional
        An exact design, in coded units with a column per factor, to compare with the measure.

    Returns
    -------
    dict
        ``support_points``
            The settings that carry runs, one row each, with the fraction of the runs at each in
            ``fraction``. The fractions add up to 1.
        ``determinant``
            :math:`\det M`, the determinant of the measure's moment matrix: the information per run.
        ``max_variance``
            The largest standardized prediction variance :math:`d(x)` over the candidates. It
            equals ``n_parameters`` at the optimum, and the algorithm stops within a fraction
            ``1e-9`` of it; ``n_parameters / max_variance`` bounds the D-efficiency of the
            fractions found.
        ``n_parameters``
            The number of terms in the model, :math:`p`.
        ``d_efficiency``
            With ``design``, its D-efficiency against the measure,
            :math:`(\det(X^{\mathsf T} X / N) / \det M)^{1/p}`; else ``None``. It is at most 1
            for a design whose settings are among the candidates, and can exceed 1 for one that
            leaves them, such as the axial runs of a central composite design.

    Raises
    ------
    ValueError
        For no candidates, a setting that is missing, not finite or given twice, a factor named
        ``fraction``, candidates that cannot estimate the model, or a ``design`` that is empty,
        has a setting that is missing or not finite, lacks a column for a factor, or has a level
        of a categorical factor that no candidate has.

    Warns
    -----
    RuntimeWarning
        When the algorithm has not converged after 20,000 steps; ``max_variance`` then says how
        far from the optimum the fractions are.

    Notes
    -----
    The optimum is over the candidates only: a setting between them can carry no run. The
    algorithm runs on an orthonormal basis of the model's terms over the candidates, which gives
    the same fractions and keeps factors far from 0 (in units that are not coded) as accurate as
    coded ones.

    Examples
    --------
    Fedorov's measure for the second-order model on the square (Box and Draper, Section 14.4)
    puts 14.6% of the runs at each vertex, 8.0% at each midpoint of an edge and 9.6% at the
    centre:

    >>> from process_improve.experiments import optimal_measure
    >>> measure = optimal_measure({"x1": [-1, 0, 1], "x2": [-1, 0, 1]})
    >>> (100 * measure["support_points"]["fraction"]).round(2).tolist()
    [14.58, 8.02, 14.58, 8.02, 9.62, 8.02, 14.58, 8.02, 14.58]
    >>> round(measure["determinant"], 6), round(measure["max_variance"], 6)
    (0.011427, 6.0)
    """
    settings = _candidates(candidates, "candidates")
    names = [str(name) for name in settings.columns]
    terms, _, design_info = _build_model_matrix(settings, model, names)
    n_candidates, n_parameters = terms.shape
    if np.linalg.matrix_rank(terms) < n_parameters:
        raise ValueError(
            f"The {n_candidates} candidate settings cannot estimate the {n_parameters} terms of the model; give "
            "more levels or more settings."
        )
    # The D-optimal fractions are the same for any basis of the terms' span; an orthonormal one is well conditioned,
    # and det(F' W F) = det(Q' W Q) det(R)^2.
    basis, triangle = np.linalg.qr(terms)
    kept, fractions, variances = _fractions(basis)
    log_det = (
        np.linalg.slogdet(basis[kept].T @ (fractions[:, None] * basis[kept]))[1]
        + 2 * np.log(np.abs(np.diag(triangle))).sum()
    )
    efficiency = None if design is None else _efficiency(design, names, design_info, log_det)
    carried = fractions > 0  # an exchange can leave a candidate kept with no run
    return {
        "support_points": settings.iloc[kept[carried]].reset_index(drop=True).assign(fraction=fractions[carried]),
        "determinant": math.exp(log_det),
        "max_variance": float(variances.max()),
        "n_parameters": n_parameters,
        "d_efficiency": efficiency,
    }


def _efficiency(design: pd.DataFrame, names: list[str], design_info: DesignInfo, log_det: float) -> float:
    """Return the design's D-efficiency against the measure of log-determinant ``log_det``; 0 for a singular design."""
    if not isinstance(design, pd.DataFrame):
        raise TypeError("design is a DataFrame of runs, with a column per factor.")
    missing = [name for name in names if name not in design.columns]
    if missing:
        raise ValueError(f"design has no column for {', '.join(map(repr, missing))}.")
    runs = _candidates(design[names], "design")
    try:
        matrix = build_design_matrices([design_info], runs, NA_action="raise")[0]
    except PatsyError as error:
        raise ValueError(f"design has a level that no candidate has: {error.message}") from error
    matrix = np.asarray(matrix, dtype=float)
    sign, per_run = np.linalg.slogdet(matrix.T @ matrix / len(matrix))
    return math.exp((per_run - log_det) / matrix.shape[1]) if sign > 0 else 0.0


def _candidates(candidates: pd.DataFrame | Mapping[str, Sequence[float]], label: str) -> pd.DataFrame:
    """Return the settings as a table, one row each: a grid of all combinations of a mapping's levels."""
    if isinstance(candidates, pd.DataFrame):
        settings = candidates
    elif isinstance(candidates, Mapping) and candidates:
        levels = {str(name): list(values) for name, values in candidates.items()}
        settings = pd.DataFrame(list(itertools.product(*levels.values())), columns=list(levels))
    else:
        raise ValueError("candidates is a DataFrame of settings or a mapping from each factor to its levels.")
    if settings.empty or settings.isna().to_numpy().any():
        raise ValueError(f"{label} needs at least one setting and one factor, with no setting missing.")
    numeric = settings.select_dtypes("number").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{label} holds a setting that is not finite.")
    if label == "candidates" and "fraction" in settings.columns:
        raise ValueError("'fraction' names the column of the fractions in support_points; rename that factor.")
    if label == "candidates" and settings.duplicated().any():
        raise ValueError("candidates holds a setting more than once; give each setting once.")

    # A category no candidate has makes the model's columns linearly dependent, so no measure could be estimated.
    # A design's categories are read as values instead, which the model checks against the candidates' levels.
    def kept(column: pd.Series) -> pd.Series:
        if column.dtype != "category":
            return column
        return column.cat.remove_unused_categories() if label == "candidates" else column.astype(object)

    return settings.apply(kept)


def _fractions(basis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the candidates kept, their fractions and every candidate's prediction variance at the optimum.

    A candidate whose variance is below the bound of Harman and Pronzato (2007) carries no run of the optimum and is
    dropped for good, so the optimum over the candidates kept is the optimum over all, and the stop needs only theirs.
    """
    n_candidates, n_parameters = basis.shape
    kept = np.arange(n_candidates)
    fractions = np.full(n_candidates, 1.0 / n_candidates)
    for _ in range(_MAX_STEPS):
        inverse, variances = _variances(basis[kept], fractions)
        if variances.max() <= n_parameters * (1 + _TOLERANCE):
            break
        fractions = _exchanged(basis[kept], fractions, variances, inverse)
        inverse, variances = _variances(basis[kept], fractions)
        # In units of variance, not a fraction of p. Rounding can leave it at 0 with a support point's variance a hair
        # below p, where the bound is p itself; the floor keeps the bound below such a point.
        excess = max(variances.max() - n_parameters, n_parameters * _TOLERANCE)
        bound = n_parameters * (1 + excess / 2 - math.sqrt(excess * (4 + excess - 4 / n_parameters)) / 2)
        # Near the optimum the bound reaches p, and a support point's variance, p in exact arithmetic, can round
        # below it: the slack keeps that point, and keeping a candidate only costs a step.
        alive = variances >= bound * (1 - _TOLERANCE)
        fractions = fractions[alive] * variances[alive] / n_parameters
        kept, fractions = kept[alive], fractions / fractions.sum()
    else:
        warnings.warn(
            f"The fractions have not converged after {_MAX_STEPS:,} steps: max_variance says how far from the optimum "
            "they are.",
            RuntimeWarning,
            stacklevel=user_stacklevel(),
        )
    inverse = np.linalg.inv(basis[kept].T @ (fractions[:, None] * basis[kept]))
    return kept, fractions, ((basis @ inverse) * basis).sum(axis=1)


def _variances(basis: np.ndarray, fractions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the inverse of the moment matrix and each setting's standardized prediction variance."""
    inverse = np.linalg.inv(basis.T @ (fractions[:, None] * basis))
    return inverse, ((basis @ inverse) * basis).sum(axis=1)


def _exchanged(basis: np.ndarray, fractions: np.ndarray, variances: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    """Move run from the setting of least variance that has some to the setting of most, as far as raises det M most.

    With ``d_j``, ``d_k`` and ``d_jk = f_j' M^-1 f_k``, moving ``a`` from ``k`` to ``j`` multiplies ``det M`` by
    ``(1 + a d_j)(1 - a d_k) + a^2 d_jk^2``, largest at ``a = (d_j - d_k) / (2 (d_j d_k - d_jk^2))``, and at most
    the fraction ``k`` has (Böhning 1986).
    """
    most = int(variances.argmax())
    least = int(np.where(fractions > 0, variances, np.inf).argmin())
    cross = basis[most] @ inverse @ basis[least]
    curvature = 2 * (variances[most] * variances[least] - cross**2)
    moved = (
        fractions[least] if curvature <= 0 else min(fractions[least], (variances[most] - variances[least]) / curvature)
    )
    fractions = fractions.copy()
    fractions[most] += moved
    fractions[least] -= moved
    return fractions
