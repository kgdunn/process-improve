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
rotated to orthogonal contrasts (:func:`_contrasts`).

The order in which the main effects enter the rotation is chosen from the data. When the
main effects are orthogonal to each other that choice changes none of their contrasts and
is independent of the later ones, so the contrasts are still independent draws of one
variance when nothing is active, and Lenth's margins stand. When they are not (a
supersaturated design), the choice is a forward selection, which makes the largest
contrasts larger than chance alone would (Westfall, Young and Lin, 1998, "Forward selection
error control in the analysis of supersaturated designs", Statistica Sinica 8, 101-117).
The margins are then the quantiles of the same analysis over responses of pure noise on
the same runs (:func:`_selected_null`), so the false-alarm rates are what they say.

Each effect also has a t-ratio, its contrast over the pseudo standard error, with an
individual and a simultaneous p-value: the fraction of analyses of pure noise in which one
ratio, or the largest ratio, is at least as large (Ye and Hamada, 2000, "Critical values
of the Lenth method for unreplicated factorial designs", Journal of Quality Technology
32(1), 57-66). Lenth's t quantiles on ``m / 3`` degrees of freedom are approximate and too
wide: with 15 contrasts they are 2.57 and 5.22 where the simulated values are 2.16 and
4.24. ``ME`` and ``SME`` stay Lenth's, as published; the t-ratios are judged by the
simulated null. For the t-ratio every contrast is put on one variance, its coefficient
times the length of its column, which the effects of a design with squares do not have.
"""

from __future__ import annotations

import functools
import re
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from statsmodels.regression.linear_model import RegressionResultsWrapper

from process_improve._linalg import is_negligible

from ._shared import fits_exactly, is_block_term, residual_is_rounding
from .aliasing import _chain_label, alias_chains, estimable_effects

#: A column whose fraction left after the earlier ones is below this fraction of it adds no contrast.
_ADDS_NOTHING = 1e-8

#: Responses of pure noise behind the simulated margins, and how many are rotated at once.
_NULL_DRAWS = 20_000
_BATCH_CELLS = 2_000_000


def _factors_of(term: str) -> list[str]:
    """Return the factors a term multiplies, a squared factor twice (``["A", "B"]`` for ``A:B``)."""
    factors: list[str] = []
    for part in term.split(":"):
        power = re.fullmatch(r"I\((.+?) \*\* (\d+)\)", part)
        factors += [power.group(1)] * int(power.group(2)) if power else [part.split("[", 1)[0]]
    return factors


def _pseudo_standard_error(sizes: np.ndarray) -> np.ndarray:
    """Return Lenth's pseudo standard error of each row of absolute effects."""
    s0 = 1.5 * np.median(sizes, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a row with nothing below the cut-off: its s0 stands
        trimmed = 1.5 * np.nanmedian(np.where(sizes < 2.5 * s0[:, None], sizes, np.nan), axis=1)
    return np.where(np.isnan(trimmed), s0, trimmed)


def pseudo_standard_error(effects: ArrayLike, response: ArrayLike | None = None) -> float:
    """Return Lenth's pseudo standard error of an analysis: 0.0 when it is no more than rounding.

    More than half of the effects are then zero, as when one factor alone moves a response written in whole
    numbers, and there is no noise to judge the others by: no margin and no t-ratio. Rounding is told beside
    the ``response`` the effects were worked from, as for the residuals of a fit, or beside the effects themselves.
    """
    sizes = np.abs(np.asarray(effects, dtype=float))
    found = float(_pseudo_standard_error(sizes[np.newaxis, :])[0])
    rounding = is_negligible(found, sizes) if response is None else fits_exactly([found], response)
    return 0.0 if rounding else found


#: What both forms of Lenth's method say where :func:`pseudo_standard_error` is 0.
NO_NOISE = (
    "Lenth's pseudo standard error is 0, so it sets no margin: the median size of the effects, or of those left after "
    "trimming the large ones, is 0, as when many of them are exactly 0. No effect can be judged."
)
#: With this many effects or fewer the median size that sets the pseudo standard error is that of an active effect as
#: soon as one or two are active.
FEW_EFFECTS = 3


def few_effects_note(n_effects: int, df_residual: int = 0) -> str | None:
    """Say what Lenth's method cannot do with one, two or three effects, or None when there are more."""
    if n_effects > FEW_EFFECTS:
        return None
    named = ("one effect", "two effects", "three effects")[n_effects - 1]
    said = (
        f"Lenth's method estimates the noise from the effects themselves, taking most of them to be noise, and here "
        f"there {'is' if n_effects == 1 else 'are'} only {named}. An active effect then counts as noise, or widens the "
        "margins so far that a large one stays inside them, so an effect that is not called active here may well be "
        "real."
    )
    if df_residual > 0:
        said += (
            f" The model leaves {df_residual} residual degrees of freedom, which this method does not use: they "
            "estimate the noise itself, and analysis_type='coefficients' tests each term against it."
        )
    return said


@dataclass(frozen=True)
class _Rotation:
    """What the rotation needs of a design and its model."""

    labels: list[str]  # each term, as its alias chain
    alone: np.ndarray  # (N, m): each term's column beside the intercept and the blocks
    lengths: np.ndarray  # (m,): those columns' lengths
    factors: list[list[int]]  # each term's factors by number, a squared factor twice
    mains: np.ndarray  # the main effects among the terms
    higher: np.ndarray  # the terms of higher order
    most: int  # the most contrasts the runs can give
    mains_orthogonal: bool  # whether the main effects are orthogonal to each other
    orthogonal: bool  # whether every column is orthogonal to every other: nothing to rotate


def _rotation(ols_result: RegressionResultsWrapper, blocks: tuple[str, ...]) -> _Rotation | None:
    """Describe a fit's terms beside the intercept and the blocks, and whether they need rotating; None for no terms.

    The columns are judged beside the intercept and the blocks: the squares of a three-level
    factorial are orthogonal to its other terms once centered, so its coefficients stand
    (``orthogonal``), and the rotation is not made.
    """
    exog = np.asarray(ols_result.model.exog, dtype=float)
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
    if not columns:
        return None
    terms = np.column_stack(columns)
    basis = np.linalg.qr(np.column_stack(nuisance))[0] if nuisance else np.empty((len(exog), 0))
    alone = terms - basis @ (basis.T @ terms)
    alone -= basis @ (basis.T @ alone)  # projected out twice, for accuracy
    lengths = np.linalg.norm(alone, axis=0)
    unit = np.divide(alone, lengths, out=np.zeros_like(alone), where=lengths > 0)
    related = np.abs(unit.T @ unit - np.eye(len(labels))) >= _ADDS_NOTHING

    names = [_factors_of(leader) for leader in leaders]
    number = {name: k for k, name in enumerate(dict.fromkeys(name for term in names for name in term))}
    mains = np.array([j for j, term in enumerate(names) if len(term) == 1], dtype=int)
    return _Rotation(
        labels=labels,
        alone=alone,
        lengths=lengths,
        factors=[[number[name] for name in term] for term in names],
        mains=mains,
        higher=np.array([j for j, term in enumerate(names) if len(term) > 1], dtype=int),
        most=min(len(labels), len(exog) - basis.shape[1]),
        mains_orthogonal=not related[np.ix_(mains, mains)].any(),
        # orthogonal to each other beside the intercept and the blocks: the coefficients are separate estimates
        orthogonal=bool(lengths.all() and not related.any()),
    )


def _contrasts(rotation: _Rotation, responses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate a model's columns to orthogonal contrasts, for each response (one per row).

    The columns enter one at a time, after the intercept and the blocks. Each is made
    orthogonal to those already entered (Gram-Schmidt) and scaled to unit length, ``q``; its
    contrast is ``q'y``, which has the variance ``sigma^2`` whatever the design and is
    uncorrelated with the others, as Lenth's method needs. A column that lies in the span of
    those already entered adds no contrast and is left out, so at most ``N - 1`` are made.

    The order of entry follows effect hierarchy and heredity:

    - Main effects first. Each time, the one enters whose contrast beside those already
      entered is the largest (forward selection). With main effects orthogonal to each
      other that is the largest first, and their contrasts do not depend on the order.
    - Then the terms of second order, then of third. Among terms of one order, the one whose
      factors' main effects entered earliest goes first: the interactions of the largest
      main effects are the likeliest to matter. Ties keep the model's order.

    The effects returned are the contrasts on the scale of a two-level effect: twice ``q'y``
    over the root mean square of the columns' lengths. In a two-level design, with or
    without center runs, a term that the earlier ones did not change has its usual effect.

    Returns
    -------
    tuple
        For each response: the terms in their order of entry (their positions among the
        labels), their effects, and whether each was changed by the terms before it.
    """
    count, n_terms = len(responses), len(rotation.labels)
    rows = np.arange(count)
    left = np.broadcast_to(rotation.alone, (count, *rotation.alone.shape)).copy()  # what is left of each column
    order = np.full((count, rotation.most), -1)
    effects = np.zeros((count, rotation.most))
    changed = np.zeros((count, rotation.most), dtype=bool)
    made = np.zeros(count, dtype=int)  # contrasts made so far, per response
    scale = 2.0 / float(np.sqrt(np.mean(rotation.lengths**2)))

    def enter(which: np.ndarray, terms: np.ndarray) -> None:
        """Enter one term for each of the responses ``which``, and take it out of the columns still to come."""
        direction = left[which, :, terms]
        length = np.linalg.norm(direction, axis=1)
        direction = direction / length[:, None]
        left[which] -= direction[:, :, None] * np.einsum("sn,snm->sm", direction, left[which])[:, None, :]
        at = made[which]
        order[which, at] = terms
        effects[which, at] = scale * np.einsum("sn,sn->s", direction, responses[which])
        changed[which, at] = length < (1 - _ADDS_NOTHING) * rotation.lengths[terms]
        made[which] += 1

    mains = rotation.mains
    for _ in range(len(mains)):
        lengths = np.linalg.norm(left[:, :, mains], axis=1)
        adds = lengths > _ADDS_NOTHING * rotation.lengths[mains]  # false once entered: nothing of it is left
        size = np.abs(np.einsum("sn,snm->sm", responses, left[:, :, mains])) / np.where(adds, lengths, 1.0)
        best = np.where(adds, size, -1.0).argmax(axis=1)  # the first of equals: the model's order
        which = rows[adds[rows, best]]
        if not len(which):
            break
        enter(which, mains[best[which]])

    higher = rotation.higher
    if len(higher):
        later = len(mains)  # a factor with no main effect in the model ranks after those with one
        entered_at = np.full((count, 1 + max(max(term) for term in rotation.factors)), later)
        for at in range(made.max(initial=0)):
            done = rows[made > at]
            factor = np.array([rotation.factors[term][0] for term in order[done, at]], dtype=int)
            np.minimum.at(entered_at, (done, factor), at)
        base, deepest = later + 1, max(len(rotation.factors[term]) for term in higher)
        keys = np.empty((count, len(higher)), dtype=np.int64)
        for k, term in enumerate(higher):
            parents = np.sort(entered_at[:, rotation.factors[term]], axis=1)[:, ::-1]  # the latest parent first
            packed = np.zeros(count, dtype=np.int64)
            for parent in parents.T:
                packed = packed * base + parent
            keys[:, k] = (len(rotation.factors[term]) * base**deepest + packed) * n_terms + k
        for terms in higher[np.argsort(keys, axis=1)].T:  # each response's next term
            adds = np.linalg.norm(left[rows, :, terms], axis=1) > _ADDS_NOTHING * rotation.lengths[terms]
            if adds.any():
                enter(rows[adds], terms[adds])

    width = int(made.min())  # the rank of the terms beside the intercept and blocks: the same for every response
    return order[:, :width], effects[:, :width], changed[:, :width]


def _selected_null(rotation: _Rotation) -> np.ndarray:
    """Return ``|effect| / PSE`` when nothing is active, for this design and this order of entry: ``(draws, m)``.

    The same rotation is made of ``_NULL_DRAWS`` responses of pure noise on the same runs. A
    quantile of every ratio is the margin of one contrast, averaged over the contrasts; a
    quantile of each row's largest ratio is the margin of a whole analysis.

    The draws are a fixed table for the design's size, so one design always has the same
    margins: the null distribution is a property of the design, not of the data. With
    ``_NULL_DRAWS`` of them, the false-alarm rate of a margin at ``alpha = 0.05`` is within
    about 0.003 of it (two standard errors of the simulated quantile).
    """
    n_runs, n_terms = rotation.alone.shape
    # Fixed draw: the reference distribution of the margins and p-values.
    rng = np.random.default_rng([n_runs, n_terms])
    batch = max(1, _BATCH_CELLS // (n_runs * n_terms))
    ratios = []
    for start in range(0, _NULL_DRAWS, batch):
        sizes = np.abs(_contrasts(rotation, rng.standard_normal((min(batch, _NULL_DRAWS - start), n_runs)))[1])
        ratios.append(sizes / _pseudo_standard_error(sizes)[:, None])
    return np.concatenate(ratios)


@functools.lru_cache(maxsize=16)
def independent_null(m: int) -> np.ndarray:
    """Return ``|contrast| / PSE`` for ``m`` independent contrasts of pure noise: ``(draws, m)``, fixed for ``m``.

    The null distribution of Lenth's t-ratios in an orthogonal design, as Ye and Hamada (2000)
    tabulate its quantiles. The contrasts are exchangeable, so any column is a sample of one ratio.
    """
    # Fixed draw: the reference distribution of the margins and p-values.
    sizes = np.abs(np.random.default_rng(m).standard_normal((_NULL_DRAWS, m)))
    return sizes / _pseudo_standard_error(sizes)[:, None]


def lenth_margins(pse: float, m: int, alpha: float) -> tuple[float, float]:
    """Return Lenth's margin of error and simultaneous margin of error for ``m`` effects at level ``alpha``.

    ``ME = t(1 - alpha/2; m/3) PSE``, and ``SME`` is the same with Lenth's ``gamma``, a Sidak
    quantile, in place of ``1 - alpha/2``.
    """
    gamma = (1 + (1 - alpha) ** (1 / m)) / 2
    return float(stats.t.ppf(1 - alpha / 2, df=m / 3) * pse), float(stats.t.ppf(gamma, df=m / 3) * pse)


def beyond(null: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Return each value's simulated p-value: the fraction at or beyond it of a sorted null sample and the value itself.

    The value counts as one of the sample, ``(b + 1) / (m + 1)`` for ``b`` of ``m`` at or beyond it, so that the
    p-value is never 0, which no number of draws can show.
    """
    return (len(null) - np.searchsorted(null, values) + 1) / (len(null) + 1)


def _sorted_samples(null: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a null's ratios as two sorted samples: of one ratio (every contrast's), and of an analysis's largest."""
    return np.sort(null, axis=None), np.sort(null.max(axis=1))


@functools.lru_cache(maxsize=16)
def _independent_samples(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return :func:`_sorted_samples` of :func:`independent_null`, kept for the next analysis of ``m`` contrasts."""
    return _sorted_samples(independent_null(m))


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
    unique. The effects are then the orthogonal contrasts of :func:`_contrasts`, in their
    order of entry; the result says so with ``contrasts="orthogonal"``, flags each effect
    that the earlier terms changed, lists the terms ``left_out``, and carries a
    ``lenth_note``. Its ``margins`` are ``"lenth"``, the t quantiles above, when the main
    effects are orthogonal to each other, and ``"simulated"`` when they are not: the
    quantiles of the same analysis of pure noise (:func:`_selected_null`).

    Each effect carries its ``t_ratio``, the contrast over its pseudo standard error, with
    the ``p_value`` of one ratio that large and the ``p_value_simultaneous`` of the largest
    ratio of an analysis that large, both from the simulated null; ``t_ratio_margins`` holds
    that null's quantiles at ``alpha``. For the t-ratio each contrast is put on one
    variance (the coefficient times the length of its column). The effects of a design
    with squares do not have one variance, so one margin does not judge them all alike:
    the result then says so in ``lenth_note``, and the t-ratios are the ones to read.

    Where the pseudo standard error is no more than rounding ``PSE`` is 0, and the margins, the t-ratios, their
    p-values and ``active_ME`` and ``active_SME`` are None; ``lenth_note`` says why, and also what the method cannot
    do with three effects or fewer.
    """
    rotation = _rotation(ols_result, blocks)
    rotated = rotation is not None and not rotation.orthogonal
    simulated = rotation is not None and rotated and not rotation.mains_orthogonal
    one_variance = True
    if rotation is None or not rotated:
        estimable = estimable_effects(ols_result)
        term_names = [label for label in estimable.coefficients.index if not is_block_term(label, blocks)]
        effects = (estimable.spans[term_names] * estimable.coefficients[term_names]).to_numpy()
        changed: list[bool] = []
        contrasts = effects
        if rotation is not None:  # each coefficient times the length of its column: contrasts of one variance
            length = dict(zip(rotation.labels, rotation.lengths, strict=True))
            lengths = np.array([length[name] for name in term_names])
            contrasts = estimable.coefficients[term_names].to_numpy() * lengths
            spread = estimable.spans[term_names].to_numpy() / lengths  # each effect's standard deviation, per sigma
            one_variance = bool(np.allclose(spread, spread[0], rtol=1e-8))
    else:
        y = np.asarray(ols_result.model.endog, dtype=float)
        entered, in_order, was_changed = _contrasts(rotation, y[None, :])
        term_names = [rotation.labels[j] for j in entered[0]]
        effects, changed = in_order[0], [bool(flag) for flag in was_changed[0]]
        contrasts = effects
    m = len(effects)
    pse = pseudo_standard_error(effects, ols_result.model.endog)
    contrast_pse = pseudo_standard_error(contrasts, ols_result.model.endog)
    judged = pse > 0 and contrast_pse > 0
    t_ratios = contrasts / contrast_pse if judged else np.full(m, np.nan)

    # The null of the t-ratios: of this same analysis when its order of entry was chosen from the data, else
    # of m independent contrasts.
    one, largest = _sorted_samples(_selected_null(rotation)) if simulated and rotation else _independent_samples(m)
    t_margin, t_margin_simultaneous = float(np.quantile(one, 1 - alpha)), float(np.quantile(largest, 1 - alpha))
    if simulated:  # Lenth's t quantiles do not allow for the order of entry: the margins of the same null
        me, sme = t_margin * pse, t_margin_simultaneous * pse
    else:
        me, sme = lenth_margins(pse, m, alpha)

    effect_list: list[dict[str, Any]] = [
        {
            "term": str(name),
            "effect": float(effects[i]),
        }
        | (
            {
                "active_ME": bool(abs(effects[i]) > me),
                "active_SME": bool(abs(effects[i]) > sme),
                "t_ratio": float(t_ratios[i]),
                "p_value": float(beyond(one, abs(t_ratios[i]))),
                "p_value_simultaneous": float(beyond(largest, abs(t_ratios[i]))),
            }
            if judged
            else dict.fromkeys(("active_ME", "active_SME", "t_ratio", "p_value", "p_value_simultaneous"))
        )
        for i, name in enumerate(term_names)
    ]
    result: dict[str, Any] = {
        "lenth_method": {
            "PSE": pse if judged else 0.0,
            "ME": float(me) if judged else None,
            "SME": float(sme) if judged else None,
            "significance_level": alpha,
            "effects": effect_list,
            "t_ratio_margins": {
                "individual": t_margin,
                "simultaneous": t_margin_simultaneous,
                "draws": _NULL_DRAWS,
            },
        }
    }
    df_residual = 0 if residual_is_rounding(ols_result) else int(ols_result.df_resid)
    notes = [None if judged else NO_NOISE, few_effects_note(m, df_residual)]
    if not one_variance:
        notes.append(
            "The effects of this design do not have one variance: its columns differ in length, as a square's does "
            "from a main effect's. ME and SME compare every effect with one margin, so they do not hold their level "
            "for all of them alike. Read t_ratio and its p-values, for which each contrast is put on one variance."
        )
    if rotation is not None and rotated:
        left_out = [label for label in rotation.labels if label not in term_names]
        for entry, was in zip(effect_list, changed, strict=True):
            entry["adjusted_for_earlier_terms"] = was
        result["lenth_method"]["contrasts"] = "orthogonal"
        result["lenth_method"]["margins"] = "simulated" if simulated else "lenth"
        result["lenth_method"]["left_out"] = left_out
        notes.append(
            "The model's columns are not orthogonal in this design, so its coefficients are not separate "
            "estimates and Lenth's method cannot judge them. The columns were rotated to orthogonal contrasts "
            "instead, entered in the order listed: main effects first, each time the one with the largest "
            "contrast beside those already entered, then the interactions of the main effects that entered "
            "first. Each effect is what its term adds beside the terms entered before it, on the scale of a "
            "two-level effect; those marked adjusted_for_earlier_terms differ from the term's own contrast."
            + (
                " The main effects are not orthogonal to each other, so their order of entry was chosen from "
                "the data, which makes the largest contrasts larger than chance alone would. ME and SME allow "
                f"for that: they are the margins of this same analysis over {_NULL_DRAWS} responses of pure "
                "noise on these runs."
                if simulated
                else ""
            )
            + (
                f" Left out, as they add nothing beside the terms entered before them: {', '.join(left_out)}."
                if left_out
                else ""
            )
        )
    if any(notes):
        result["lenth_note"] = " ".join(filter(None, notes))
    return result
