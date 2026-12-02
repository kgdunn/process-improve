# (c) Kevin Dunn, 2010-2026. MIT License.
"""Lenth's method (PSE) for unreplicated factorials (ENG-02).

Lenth (1989), "Quick and easy analysis of unreplicated factorials", Technometrics
31(4), 469-473: with ``m`` effects ``c_j``,

- ``s0 = 1.5 median |c_j|``,
- ``PSE = 1.5 median { |c_j| : |c_j| < 2.5 s0 }``,
- ``ME = t(1 - alpha/2; m/3) PSE`` and ``SME = t(gamma; m/3) PSE`` with
  ``gamma = (1 + (1 - alpha)**(1/m)) / 2``.

The method takes the effects as separate estimates of one variance. That holds when the
model's columns are orthogonal. When they are not (a Plackett-Burman design fitted with
interactions, a supersaturated design, a design that lost a run), the columns are first
rotated to orthogonal contrasts (:func:`_orthogonal_contrasts`).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper

from ._shared import is_block_term
from .aliasing import _chain_label, alias_chains, estimable_effects

#: A column whose share left after the earlier ones is below this fraction of it adds no contrast.
_ADDS_NOTHING = 1e-8


def _factors_of(term: str) -> list[str]:
    """Return the factors a term multiplies, a squared factor twice (``["A", "B"]`` for ``A:B``)."""
    factors: list[str] = []
    for part in term.split(":"):
        power = re.fullmatch(r"I\((.+?) \*\* (\d+)\)", part)
        factors += [power.group(1)] * int(power.group(2)) if power else [part.split("[", 1)[0]]
    return factors


def _entry_order(leaders: list[str], marginal: np.ndarray) -> list[int]:
    """Order the terms for entry: by effect hierarchy, then by the size of their parents' main effects.

    Main effects enter first, the largest marginal contrast first. A term of higher order
    follows the terms of lower order, and among its equals the one whose factors' main
    effects entered earliest goes first (effect heredity: the interactions of the largest
    main effects are the likeliest to matter). Ties keep the model's order.
    """
    factors = [_factors_of(leader) for leader in leaders]
    mains = sorted((j for j, f in enumerate(factors) if len(f) == 1), key=lambda j: (-marginal[j], j))
    rank: dict[str, int] = {}
    for position, j in enumerate(mains):
        rank.setdefault(factors[j][0], position)
    later = len(leaders)  # a factor with no main effect in the model ranks after those with one
    higher = sorted(
        (j for j, f in enumerate(factors) if len(f) > 1),
        key=lambda j: (len(factors[j]), sorted((rank.get(f, later) for f in factors[j]), reverse=True), j),
    )
    return mains + higher


def _orthogonal_contrasts(
    ols_result: RegressionResultsWrapper, blocks: tuple[str, ...]
) -> tuple[list[str], np.ndarray, list[bool], list[str]] | None:
    """Rotate a non-orthogonal model's columns to orthogonal contrasts, or return None when they are orthogonal.

    The columns are judged beside the intercept and the blocks: the squares of a three-level
    factorial are orthogonal to its other terms once centred, so its coefficients stand.

    The columns enter one at a time, in the order of :func:`_entry_order`, after the
    intercept and the blocks. Each is made orthogonal to those already entered (Gram-Schmidt)
    and scaled to unit length, ``q_j``; its contrast is ``q_j' y / sqrt(N)``, which for a
    -1/+1 column orthogonal to the others is its regression coefficient. Every contrast
    then has the variance ``sigma^2 / N`` and is uncorrelated with the others, as Lenth's
    method needs. A column that lies in the span of those already entered adds no contrast
    and is left out, so at most ``N - 1`` contrasts are made.

    Returns
    -------
    tuple or None
        The labels of the terms entered, in entry order; their effects, twice the
        contrasts (the scale of a two-level effect); whether each was changed by the terms
        entered before it; and the labels of the terms left out.
    """
    exog = np.asarray(ols_result.model.exog, dtype=float)
    y = np.asarray(ols_result.model.endog, dtype=float)
    position = {str(name): k for k, name in enumerate(ols_result.model.exog_names)}
    nuisance, labels, leaders, columns = [], [], [], []
    for chain in alias_chains(ols_result):
        leader, label = chain[0][0], _chain_label(chain)
        if leader == "Intercept" or is_block_term(label, blocks):
            nuisance.append(exog[:, position[leader]])
        else:
            labels.append(label)
            leaders.append(leader)
            columns.append(exog[:, position[leader]])
    if not columns or any(not column.any() for column in columns):
        return None
    terms = np.column_stack(columns)
    basis = np.linalg.qr(np.column_stack(nuisance))[0] if nuisance else np.empty((len(y), 0))

    def beside(column: np.ndarray, basis: np.ndarray) -> np.ndarray:
        """Return what is left of a column beside the basis (projected out twice, for accuracy)."""
        left = column - basis @ (basis.T @ column)
        return left - basis @ (basis.T @ left)

    alone = np.column_stack([beside(column, basis) for column in terms.T])  # beside the intercept and blocks only
    lengths = np.linalg.norm(alone, axis=0)
    unit = np.divide(alone, lengths, out=np.zeros_like(alone), where=lengths > 0)
    gram = unit.T @ unit
    if lengths.all() and np.abs(gram - np.diag(np.diag(gram))).max() < _ADDS_NOTHING:
        return None  # orthogonal to each other beside the intercept and the blocks: the coefficients are separate

    entered: list[str] = []
    effects: list[float] = []
    changed: list[bool] = []
    left_out: list[str] = []
    for j in _entry_order(leaders, np.abs(unit.T @ y)):
        left = beside(terms[:, j], basis)
        length = float(np.linalg.norm(left))
        if length <= _ADDS_NOTHING * float(np.linalg.norm(terms[:, j])):
            left_out.append(labels[j])
            continue
        direction = left / length
        basis = np.column_stack([basis, direction])
        entered.append(labels[j])
        effects.append(2.0 * float(direction @ y) / np.sqrt(len(y)))
        changed.append(bool(length < (1 - _ADDS_NOTHING) * lengths[j]))
    return entered, np.array(effects), changed, left_out


def _run_lenth_method(
    ols_result: RegressionResultsWrapper,
    alpha: float = 0.05,
    blocks: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Lenth's method (PSE) for unreplicated factorials.

    ``ols_result`` must be fitted on factors coded to -1/+1. An effect is the coefficient
    times the span of its model column: twice the coefficient for a main effect or an
    interaction, the coefficient itself for a square. The method assumes each effect is a separate estimate, so exactly
    aliased terms enter once, as their alias chain (#16), not once per term with the
    chain's effect shared out between them. The ``blocks`` contrasts are not factor
    effects and are left out.

    When the columns are not orthogonal to each other beside the intercept and the blocks,
    the coefficients are correlated and, with more terms than the runs can estimate, not
    unique. The effects are then the orthogonal contrasts of
    :func:`_orthogonal_contrasts`, in their order of entry; the result says so with
    ``contrasts="orthogonal"``, flags each effect that the earlier terms changed, lists the
    terms ``left_out``, and carries a ``lenth_note``.
    """
    rotated = _orthogonal_contrasts(ols_result, blocks)
    if rotated is None:
        estimable = estimable_effects(ols_result)
        term_names = [label for label in estimable.coefficients.index if not is_block_term(label, blocks)]
        effects = (estimable.spans[term_names] * estimable.coefficients[term_names]).to_numpy()
    else:
        term_names, effects = rotated[0], rotated[1]
    abs_effects = np.abs(effects)

    # Step 1: initial median
    s0 = 1.5 * np.median(abs_effects)

    # Step 2: pseudo standard error - median of |effects| strictly below 2.5 * s0
    trimmed = abs_effects[abs_effects < 2.5 * s0]
    pse = s0 if len(trimmed) == 0 else 1.5 * np.median(trimmed)

    # Margin of error and simultaneous margin of error (Lenth's gamma, a Sidak quantile)
    m = len(effects)
    t_val = stats.t.ppf(1 - alpha / 2, df=m / 3)
    t_val_sim = stats.t.ppf((1 + (1 - alpha) ** (1 / m)) / 2, df=m / 3)
    me = t_val * pse
    sme = t_val_sim * pse

    effect_list: list[dict[str, Any]] = [
        {
            "term": str(name),
            "effect": float(effects[i]),
            "active_ME": bool(abs(effects[i]) > me),
            "active_SME": bool(abs(effects[i]) > sme),
        }
        for i, name in enumerate(term_names)
    ]
    result: dict[str, Any] = {
        "lenth_method": {
            "PSE": float(pse),
            "ME": float(me),
            "SME": float(sme),
            "significance_level": alpha,
            "effects": effect_list,
        }
    }
    if rotated is not None:
        _, _, changed, left_out = rotated
        for entry, was_changed in zip(effect_list, changed, strict=True):
            entry["adjusted_for_earlier_terms"] = was_changed
        result["lenth_method"]["contrasts"] = "orthogonal"
        result["lenth_method"]["left_out"] = left_out
        result["lenth_note"] = (
            "The model's columns are not orthogonal in this design, so its coefficients are not separate "
            "estimates and Lenth's method cannot judge them. The columns were rotated to orthogonal contrasts "
            "instead, entered in the order listed: main effects first, the largest first, then the interactions "
            "of the largest main effects. Each effect is what its term adds beside the terms entered before it, "
            "on the scale of a two-level effect; those marked adjusted_for_earlier_terms differ from the term's "
            "own contrast."
            + (
                f" Left out, as they add nothing beside the terms entered before them: {', '.join(left_out)}."
                if left_out
                else ""
            )
        )
    return result
