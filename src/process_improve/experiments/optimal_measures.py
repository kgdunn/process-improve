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
which raises :math:`\log \det M` at every step. Before each step it drops the candidates that the
rule of Harman and Pronzato (2007) shows can carry no run of the optimum, and that makes it
converge in tens of steps on a grid of hundreds of settings.

References
----------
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
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from patsy import build_design_matrices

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
            equals ``n_parameters`` at the optimum, within a fraction of ``1e-9``, and
            ``n_parameters / max_variance`` bounds the D-efficiency of the fractions found.
        ``n_parameters``
            The number of terms in the model, :math:`p`.
        ``d_efficiency``
            With ``design``, its D-efficiency against the measure,
            :math:`(\det(X^{\mathsf T} X / N) / \det M)^{1/p}`; else ``None``.

    Raises
    ------
    ValueError
        For no candidates, a setting that is missing or not finite, candidates that cannot
        estimate the model, or a ``design`` without a column for each factor.

    Notes
    -----
    The optimum is over the candidates only: a setting between them can carry no run. The
    multiplicative algorithm stops after 20,000 steps if it has not converged, and
    ``max_variance`` then says how far from the optimum the fractions are.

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
    settings = _candidates(candidates)
    names = [str(name) for name in settings.columns]
    terms, _, design_info = _build_model_matrix(settings, model, names)
    n_candidates, n_parameters = terms.shape
    if np.linalg.matrix_rank(terms) < n_parameters:
        raise ValueError(
            f"The {n_candidates} candidate settings cannot estimate the {n_parameters} terms of the model; give "
            "more levels or more settings."
        )
    kept, fractions, moments, variances = _multiplicative(terms)
    efficiency = None
    if design is not None:
        missing = [name for name in names if name not in design.columns]
        if missing:
            raise ValueError(f"design has no column for {', '.join(map(repr, missing))}.")
        runs = np.asarray(build_design_matrices([design_info], design[names])[0], dtype=float)
        sign, per_run = np.linalg.slogdet(runs.T @ runs / len(runs))
        log_ratio = per_run - np.linalg.slogdet(moments)[1]
        efficiency = math.exp(log_ratio / n_parameters) if sign > 0 else 0.0
    return {
        "support_points": settings.iloc[kept].reset_index(drop=True).assign(fraction=fractions),
        "determinant": float(np.linalg.det(moments)),
        "max_variance": float(variances.max()),
        "n_parameters": n_parameters,
        "d_efficiency": efficiency,
    }


def _candidates(candidates: pd.DataFrame | Mapping[str, Sequence[float]]) -> pd.DataFrame:
    """Return the candidate settings as a table, one row each: a grid of all combinations of a mapping's levels."""
    if isinstance(candidates, pd.DataFrame):
        settings = candidates
    elif isinstance(candidates, Mapping) and candidates:
        levels = {str(name): list(values) for name, values in candidates.items()}
        settings = pd.DataFrame(list(itertools.product(*levels.values())), columns=list(levels))
    else:
        raise ValueError("candidates is a DataFrame of settings or a mapping from each factor to its levels.")
    if settings.empty or settings.isna().to_numpy().any():
        raise ValueError("candidates needs at least one setting and one factor, with no setting missing.")
    numeric = settings.select_dtypes("number").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("candidates holds a setting that is not finite.")
    return settings


def _multiplicative(terms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the candidates kept, their fractions, the moment matrix and every candidate's prediction variance.

    Each step multiplies a candidate's fraction by its prediction variance over ``p``. A candidate whose variance is
    below the bound of Harman and Pronzato (2007) carries no run of the optimum, and is dropped for good.
    """
    n_candidates, n_parameters = terms.shape
    kept = np.arange(n_candidates)
    fractions = np.full(n_candidates, 1.0 / n_candidates)
    step = 0
    while True:
        moments = terms[kept].T @ (fractions[:, None] * terms[kept])
        variances = np.einsum("ij,jk,ik->i", terms, np.linalg.inv(moments), terms)
        excess = variances.max() / n_parameters - 1.0
        if excess <= _TOLERANCE or step == _MAX_STEPS:
            return kept, fractions, moments, variances
        fractions = fractions * variances[kept] / n_parameters
        bound = n_parameters * (1 + excess / 2 - math.sqrt(excess * (4 + excess - 4 / n_parameters)) / 2)
        alive = variances[kept] >= bound
        kept, fractions, step = kept[alive], fractions[alive] / fractions[alive].sum(), step + 1
