# (c) Kevin Dunn, 2010-2026. MIT License.
"""Fold exactly aliased model terms into one estimable effect per alias chain (#16).

In a fractional factorial some model columns are identical, or identical up to sign:
with D = ABC, the A:B column *is* the C:D column. Least squares cannot split their
joint effect, so the pseudo-inverse fit behind a rank-deficient model shares it out
evenly, and every aliased term reports half of it. A Pareto chart of those numbers
shows two half-size bars where the design measured one effect, and Lenth's method,
which assumes its effects are separate estimates, sees duplicates. What the design
does determine is the chain's combined coefficient, so that is what is reported,
under a name that says what it contains: ``"A:B + C:D"``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.utils import Bunch
from statsmodels.regression.linear_model import RegressionResultsWrapper

from ._shared import fit_weights, has_error_variance, least_squares

#: Two model columns whose cosine is within this of plus or minus one are aliased.
_ALIASED = 1e-9
#: The same limit as a sine, for terms of several columns: the largest angle between two spaces that are aliased.
ALIASED_SINE = float(np.sqrt(1 - (1 - _ALIASED) ** 2))


def _word_length(term: str) -> int:
    """Return how many factors a term multiplies: 0 for the intercept, 1 for ``A``, 2 for ``A:B``."""
    return 0 if term == "Intercept" else term.count(":") + 1


def alias_chains(ols_result: RegressionResultsWrapper) -> list[list[tuple[str, float]]]:
    """Group the model's columns into chains of exact aliases, each led by its shortest term.

    Parameters
    ----------
    ols_result : RegressionResultsWrapper
        A fitted statsmodels OLS result.

    Returns
    -------
    list[list[tuple[str, float]]]
        One list per chain, in model order: ``(term, factor)`` pairs, the leader first,
        where each term's column is ``factor`` times the leader's (``-1`` for an
        anti-alias in a coded design). A term aliased with nothing is a chain of one.
    """
    return alias_chains_of(
        np.asarray(ols_result.model.exog, dtype=float), [str(n) for n in ols_result.model.exog_names]
    )


def alias_chains_of(exog: np.ndarray, names: list[str]) -> list[list[tuple[str, float]]]:
    """Group the columns of a model matrix into chains of exact aliases, as :func:`alias_chains` does for a fit."""
    norms = np.linalg.norm(exog, axis=0)
    usable = norms > 0
    unit = np.divide(exog, norms, out=np.zeros_like(exog), where=usable)
    aliased = (np.abs(unit.T @ unit) >= 1 - _ALIASED) & np.outer(usable, usable)
    assigned = np.zeros(len(names), dtype=bool)
    chains = []
    for column in range(len(names)):
        if assigned[column]:
            continue
        members = [k for k in range(len(names)) if not assigned[k] and (k == column or aliased[column, k])]
        assigned[members] = True
        leader = min(members, key=lambda k: (_word_length(names[k]), k))
        ordered = sorted(members, key=lambda k: (k != leader, _word_length(names[k]), k))
        scale = float(exog[:, leader] @ exog[:, leader])
        chains.append(
            [(names[k], float(exog[:, k] @ exog[:, leader]) / scale if len(members) > 1 else 1.0) for k in ordered]
        )
    return chains


def _chain_label(chain: list[tuple[str, float]]) -> str:
    """Name a chain by its members, signed: ``"A:B + C:D"``, or ``"A:B - C:D"`` for an anti-alias."""
    (leader, _), *rest = chain
    return leader + "".join(f" {'+' if factor > 0 else '-'} {term}" for term, factor in rest)


def chain_reduced_fit(ols_result: RegressionResultsWrapper) -> tuple[RegressionResultsWrapper, dict[str, str]]:
    """Refit on one column per alias chain, so each chain is tested once, under its chain name.

    The pseudo-inverse fit of a model with exactly aliased terms lists every member of
    a chain as a separate term with the same test, so an ANOVA counts the chain's sum of
    squares and degrees of freedom once per member. Dropping all but each chain's
    leader (and every term aliased with the intercept) leaves a full-rank fit with the
    same residuals, whose leader coefficient is the chain's coefficient.

    Parameters
    ----------
    ols_result : RegressionResultsWrapper
        A statsmodels OLS result fitted from a formula.

    Returns
    -------
    tuple[RegressionResultsWrapper, dict[str, str]]
        The reduced fit (``ols_result`` itself when nothing is aliased) and a map from each
        retained leader's column name to its chain name.
    """
    chains = alias_chains(ols_result)
    drop = [term for chain in chains for term, _ in chain[1:]]
    if not drop:
        return ols_result, {}
    labels = {chain[0][0]: _chain_label(chain) for chain in chains if len(chain) > 1 and chain[0][0] != "Intercept"}
    model = ols_result.model
    # A mixture's constant, which the fit was told of for blends that sum to 1 only after rounding (``hasconst``).
    hasconst = True if ols_result.k_constant else None
    reduced = least_squares(model.formula, model.data.frame, fit_weights(ols_result), drop_cols=drop, hasconst=hasconst)
    return reduced, labels


def estimable_effects(ols_result: RegressionResultsWrapper) -> Bunch:
    """Return one coefficient per alias chain, the part of the fit the design determines.

    A chain's coefficient is the sum of its members' coefficients, each weighted by
    its column's factor, and so does not depend on how the fit split it. Its
    standard error follows from the same weights. Without aliasing, this is exactly
    the fitted coefficients and their standard errors.

    Parameters
    ----------
    ols_result : RegressionResultsWrapper
        A fitted statsmodels OLS result.

    Returns
    -------
    Bunch
        ``coefficients`` (a Series, one entry per chain, the intercept excluded),
        ``std_errors`` (the same, or None without residual degrees of freedom or a prior sigma),
        ``chains`` (chain name to its member terms, for chains of two or more),
        ``confounded_with_mean`` (terms aliased with the intercept, which no
        effect can be estimated for) and ``spans`` (the range of each chain's leading
        column over the runs: 2 for a -1/+1 term, 1 for the square of one; an effect is
        the coefficient times its span).
    """
    exog = np.asarray(ols_result.model.exog, dtype=float)
    params = ols_result.params.to_numpy(dtype=float)
    position = {str(name): k for k, name in enumerate(ols_result.model.exog_names)}
    covariance = ols_result.cov_params().to_numpy() if has_error_variance(ols_result) else None
    labels: list[str] = []
    coefficients: list[float] = []
    errors: list[float] = []
    chains: dict[str, list[str]] = {}
    confounded: list[str] = []
    spans: list[float] = []
    for chain in alias_chains(ols_result):
        (leader, _), *rest = chain
        if leader == "Intercept":
            confounded.extend(term for term, _ in rest)
            continue
        label = _chain_label(chain)
        members = [position[term] for term, _ in chain]
        weights = np.array([factor for _, factor in chain])
        labels.append(label)
        coefficients.append(float(weights @ params[members]))
        spans.append(float(np.ptp(exog[:, members[0]])))
        if covariance is not None:
            errors.append(float(np.sqrt(weights @ covariance[np.ix_(members, members)] @ weights)))
        if rest:
            chains[label] = [term for term, _ in chain]
    return Bunch(
        coefficients=pd.Series(coefficients, index=labels, dtype=float),
        std_errors=pd.Series(errors, index=labels, dtype=float) if covariance is not None else None,
        chains=chains,
        confounded_with_mean=confounded,
        spans=pd.Series(spans, index=labels, dtype=float),
    )
