# (c) Kevin Dunn, 2010-2026. MIT License.

"""Design augmentation: extend or modify an existing experimental design.

Provides :func:`augment_design`, which takes an existing design matrix and
augments it by adding runs (foldover, semifold, center points, axial points,
D-optimal runs), upgrading to a response surface design, adding n_blocks, or
replicating.

Example
-------
>>> import pandas as pd
>>> from process_improve.experiments.augment import augment_design
>>> design = pd.DataFrame({"A": [-1, 1, -1, 1], "B": [-1, -1, 1, 1]})
>>> result = augment_design(design, augmentation_type="add_center_points", n_additional_runs=3)
>>> pd.DataFrame(result["augmented_design"]).shape
(7, 2)
"""

from __future__ import annotations

import itertools
import logging
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from patsy import dmatrix

from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.experiments._blocking import exchange_blocks, two_level_blocks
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
from process_improve.experiments.designs_response_surface import blocking_alpha, orthogonal_alpha
from process_improve.experiments.designs_utils import RESERVED_COLUMN_NAMES, few_names
from process_improve.experiments.evaluate import (
    _defining_relation_from_generators,
    _roman,
    _signed_defining_relation,
    _signed_word_str,
    evaluate_design,
)
from process_improve.experiments.factor import Factor, FactorType
from process_improve.experiments.region import DesignRegion

if TYPE_CHECKING:
    from process_improve.experiments.designs_constrained import _Region

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal context shared across augmentation handlers
# ---------------------------------------------------------------------------


@dataclass
class _AugmentContext:
    """Input context for all augmentation handlers."""

    existing_design: pd.DataFrame
    factor_names: list[str]
    augmentation_type: str
    target_model: str | None
    n_additional_runs: int | None
    fold_on: tuple[str, ...] | None
    alpha: str | float | None
    generators: list[str] | None
    random_state: int | np.random.Generator | None = 42
    hard_limits: tuple[str, ...] = ()
    region: DesignRegion | None = None
    axial_distance: float | None = None
    new_runs_block: bool = False
    method: str | None = None


# ---------------------------------------------------------------------------
# "What changed" explainer
# ---------------------------------------------------------------------------


def _safe_evaluate(design: pd.DataFrame, model: str | None = None) -> dict[str, Any]:
    """Evaluate D-efficiency and degrees of freedom, returning an empty dict (with a warning) on failure."""
    try:
        return evaluate_design(design, model=model, metric=["d_efficiency", "degrees_of_freedom"])
    except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
        # Evaluation may not apply to every design; return no metrics, say so, and let
        # unexpected error types propagate.
        logger.warning("Design evaluation skipped: %s", exc)
        warnings.warn(f"Design metrics were not computed: {exc}", UserWarning, stacklevel=user_stacklevel())
        return {}


#: Below this, two effect columns count as uncorrelated; above 1 minus it, as fully aliased.
_ALIAS_TOL = 1e-9


def _categorical(design: pd.DataFrame, factor_names: list[str]) -> list[str]:
    """Return the categorical factors: those whose levels are labels, not numbers."""
    return [name for name in factor_names if not pd.api.types.is_numeric_dtype(design[name])]


def _levels(column: pd.Series) -> list[Any]:
    """Return the levels a categorical factor takes, the low one first: in category order, else sorted."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        return list(column.cat.remove_unused_categories().cat.categories)
    return sorted(column.unique())


def _numbers(design: pd.DataFrame, factor_names: list[str]) -> pd.DataFrame:
    """Return the factors as numbers, a two-level categorical factor coded -1 at its low level and +1 at the other.

    A categorical factor of more levels has no single column of numbers, and is left out.
    """
    columns = {}
    for name in factor_names:
        column = design[name]
        if pd.api.types.is_numeric_dtype(column):
            columns[name] = column.to_numpy(dtype=float)
        elif len(levels := _levels(column)) == 2:
            columns[name] = np.where(column == levels[1], 1.0, -1.0)
    return pd.DataFrame(columns, index=design.index)


def _switched(runs: pd.DataFrame, fold: list[str]) -> pd.DataFrame:
    """Return *runs* with the signs of the *fold* factors switched: a two-level categorical factor swaps its levels.

    Raises
    ------
    ValueError
        If a *fold* factor is categorical with other than two levels: it has no sign to switch.
    """
    switched = runs.copy()
    for name in fold:
        column = runs[name]
        if pd.api.types.is_numeric_dtype(column):
            switched[name] = -column
            continue
        levels = _levels(column)
        if len(levels) != 2:
            msg = (
                f"{name} is categorical with {len(levels)} levels, so it has no sign to switch: fold on other factors "
                "with fold_on, or pass the runs to generate_design(..., design_type='d_optimal', fixed_runs=...) "
                "for new runs chosen for a model."
            )
            raise ValueError(msg)
        switched[name] = column.map({levels[0]: levels[1], levels[1]: levels[0]})
    return switched


def _effect_columns(design: pd.DataFrame, factor_names: list[str]) -> dict[str, np.ndarray]:
    """Centered, unit-length columns of every main effect and two-factor interaction.

    A column that is constant (an effect aliased with the intercept) is left out,
    since it has no correlation to report. A categorical factor of three levels or
    more is left out too (see :func:`_numbers`).
    """
    numbers = _numbers(design, factor_names)
    factor_names = list(numbers.columns)
    x = numbers.to_numpy(dtype=float)
    raw = {name: x[:, i] for i, name in enumerate(factor_names)}
    for (i, a), (j, b) in itertools.combinations(enumerate(factor_names), 2):
        raw[f"{a}:{b}"] = x[:, i] * x[:, j]
    columns = {}
    for name, column in raw.items():
        centred = column - column.mean()
        norm = float(np.linalg.norm(centred))
        if norm > _ALIAS_TOL:
            columns[name] = centred / norm
    return columns


def _estimable(columns: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Say which of these centered, unit-length columns a model of them all estimates, and their variance inflation.

    A term is estimable when no combination of the other columns gives its column. The variance inflation factor is
    the variance of its coefficient over what it would be with the column uncorrelated with the others.
    """
    x = np.column_stack(columns)
    inverse = np.linalg.pinv(x, rcond=1e-10)
    return np.abs(np.diag(inverse @ x) - 1) < 1e-6, (inverse**2).sum(axis=1)


def _separated_pairs(
    columns: dict[str, np.ndarray],
    pairs: dict[tuple[str, str], float],
    factor_names: list[str],
    block: list[np.ndarray],
) -> list[str]:
    """Say what the combined design gives of each pair of effects that were aliased and are now correlated.

    ``pairs`` holds each pair's correlation. A pair is looked for in the model of every main effect and two-factor
    interaction, and, where the runs do not estimate both effects there, in the model of the main effects and the pair.
    ``block`` holds the contrast of the new runs' own block, or nothing: a shift between the two blocks is a term of
    both models, and the last line then says so.
    """
    everywhere = dict(zip(columns, zip(*_estimable([*columns.values(), *block]), strict=True), strict=False))
    groups: dict[str, list[str]] = {
        "Now estimable together, in the model of every main effect and two-factor interaction": [],
        "Now estimable together, in a model of the main effects and the pair, not of every interaction": [],
        "Now correlated, no longer aliased in full, but not estimable together beside the main effects": [],
    }
    in_full, alone, neither = groups.values()
    for (a, b), r in pairs.items():
        found, group = [everywhere[a], everywhere[b]], in_full
        if not all(estimable for estimable, _ in found):
            terms = list(dict.fromkeys([a, b, *(n for n in factor_names if n in columns)]))
            fits, inflation = _estimable([*(columns[n] for n in terms), *block])
            found, group = list(zip(fits[:2], inflation[:2], strict=True)), alone if fits[:2].all() else neither
        # rounded first, so that rounding error does not write one value, 1.875, as 1.87 and as 1.88
        factors = list(dict.fromkeys(f"{round(inflation, 9):.2f}" for _, inflation in found))
        precision = "" if group is neither else f", variance inflation {' and '.join(factors)}"
        group.append(f"{a} with {b} (|r| = {r:.2f}{precision})")
    lines = [f"  {words}: {'; '.join(group)}." for words, group in groups.items() if group]
    if block:
        lines.append("  Each of these models holds the shift between the existing runs and the block of the new runs.")
    return lines


def _alias_changes(
    before: pd.DataFrame, after: pd.DataFrame, factor_names: list[str], *, blocked: bool = False
) -> list[str]:
    """Describe how the aliasing among main effects and two-factor interactions changed.

    Pairs of effects whose columns are identical (up to sign) in the existing design
    are aliased; each pair is then looked up in the augmented design. A pair is only
    reported as uncorrelated when the two columns are so there. A pair that is
    correlated (a semifold leaves ``|r| = 1/3``) is reported with the model in which the
    runs estimate both effects, and their variance inflation (see
    :func:`_separated_pairs`); a pair the new runs do not touch stays fully aliased.
    Interactions of three or more factors are not considered, and mixture blends get no
    lines: their proportions sum to 1, so they have no main effects to alias.
    """
    if _are_blends(after[factor_names]):
        return []
    cols_before = _effect_columns(before, factor_names)
    cols_after = _effect_columns(after, factor_names)
    names = [n for n in cols_before if n in cols_after]
    pairs = [
        (a, b)
        for a, b in itertools.combinations(names, 2)
        if abs(float(cols_before[a] @ cols_before[b])) > 1 - _ALIAS_TOL
    ]
    if not pairs:
        return []

    r_after = {(a, b): abs(float(cols_after[a] @ cols_after[b])) for a, b in pairs}
    still = [f"{a} = {b}" for (a, b), r in r_after.items() if r > 1 - _ALIAS_TOL]
    partial = {pair: r for pair, r in r_after.items() if _ALIAS_TOL < r <= 1 - _ALIAS_TOL}
    involved = {name for pair in pairs for name in pair}
    cleared = [n for n in names if n in involved and all(r <= _ALIAS_TOL for pair, r in r_after.items() if n in pair)]

    lines = ["Aliasing among main effects and two-factor interactions (higher-order interactions not considered):"]
    if cleared:
        lines.append(f"  Now uncorrelated with every effect they were aliased with: {', '.join(cleared)}.")
    if partial:
        new = np.arange(len(after)) >= len(before)
        contrast = (new - new.mean()) / np.linalg.norm(new - new.mean())
        lines.extend(_separated_pairs(cols_after, partial, factor_names, [contrast] if blocked else []))
    if still:
        lines.append(f"  Still fully aliased: {'; '.join(still)}.")
    return lines


def _resolution_lines(resolution_before: int | None, resolution_after: int | str | None) -> list[str]:
    """Report the resolution change; *resolution_after* is an int, ``"full"``, or None when not regular."""
    if resolution_before is None:
        return []
    before = _roman(resolution_before)
    if resolution_after == "full":
        return [f"Resolution {before} -> no defining words remain: the augmented design is a full factorial."]
    if not isinstance(resolution_after, int):
        return []
    if resolution_after == resolution_before:
        return [f"Resolution unchanged at {before}."]
    return [f"Resolution changed from {before} to {_roman(resolution_after)}."]


def _explain_changes(
    before: pd.DataFrame,
    after: pd.DataFrame,
    factor_names: list[str],
    generators: list[str] | None = None,
    extra_notes: list[str] | None = None,
    resolution_after: int | str | None = None,
    *,
    blocked: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Generate before/after comparison narrative.

    Parameters
    ----------
    before, after : DataFrame
        The existing and the augmented design.
    factor_names : list[str]
        Factor columns.
    generators : list[str] or None
        The existing design's generators, from which its resolution is read.
    extra_notes : list[str] or None
        Handler-specific lines.
    resolution_after : int, "full" or None
        The augmented design's resolution, ``"full"`` for a full factorial, or
        None when it is not a regular fraction (or not known).
    blocked : bool
        Whether the new runs are a block of their own, whose effect is then in each model.

    Returns
    -------
    tuple[str, dict, dict]
        (explanation_text, before_metrics, after_metrics)
    """
    before_metrics = _safe_evaluate(before[factor_names])
    after_metrics = _safe_evaluate(after[factor_names])
    resolution_before = _resolution(generators, factor_names)
    if resolution_before is not None:
        before_metrics["resolution"] = resolution_before
        after_metrics["resolution"] = resolution_after if isinstance(resolution_after, int) else None

    lines: list[str] = []

    # Run count
    n_before = len(before)
    n_after = len(after)
    lines.append(f"Design grew from {n_before} to {n_after} runs (+{n_after - n_before} added).")

    # D-efficiency
    d_before = before_metrics.get("d_efficiency")
    d_after = after_metrics.get("d_efficiency")
    if d_before is not None and d_after is not None:
        lines.append(f"D-efficiency: {d_before:.1f}% -> {d_after:.1f}%.")

    lines.extend(_resolution_lines(resolution_before, resolution_after))

    # Degrees of freedom
    dof_before = before_metrics.get("degrees_of_freedom", {})
    dof_after = after_metrics.get("degrees_of_freedom", {})
    if "residual" in dof_before and "residual" in dof_after:
        lines.append(f"Residual degrees of freedom: {dof_before['residual']} -> {dof_after['residual']}.")

    alias_lines = _alias_changes(before, after, factor_names, blocked=blocked)
    lines.extend(alias_lines)

    # Extra notes from the handler
    if extra_notes:
        lines.extend(extra_notes)

    explanation = " ".join(lines) if not alias_lines and not extra_notes else "\n".join(lines)
    return explanation, before_metrics, after_metrics


def _resolution(generators: list[str] | None, factor_names: list[str]) -> int | None:
    """Resolution of the regular fraction *generators* define: its shortest defining word."""
    if not generators:
        return None
    words = _defining_relation_from_generators(generators, factor_names)
    return min((len(w) for w in words), default=None)


# ---------------------------------------------------------------------------
# Augmentation handlers
# ---------------------------------------------------------------------------


def _augment_foldover(ctx: _AugmentContext) -> dict[str, Any]:
    """Foldover: append the runs again with the signs of the ``fold_on`` factors switched (every factor by default)."""
    df = ctx.existing_design[ctx.factor_names].copy()
    fold = list(ctx.fold_on or ctx.factor_names)
    folded = _switched(df, fold)
    augmented = pd.concat([df, folded], ignore_index=True)

    # Compute new defining relation after foldover
    notes: list[str] = []
    if len(fold) < len(ctx.factor_names):
        notes.append(f"Folded on {', '.join(fold)}: the new runs switch the signs of these factors only.")
    generators_after = None
    resolution_after: int | str | None = None
    if ctx.generators:
        words = _signed_defining_relation(ctx.generators, ctx.factor_names)
        positions = {ctx.factor_names.index(name) for name in fold}
        # A word that holds an odd number of the folded factors changes sign in the new
        # runs, so it no longer holds in the combined design (it is now confounded with
        # the contrast between the two halves). A word that holds an even number keeps
        # its sign in both halves and survives. Folding every factor keeps the even-length
        # words, so the 2FI chains they create are still aliased.
        surviving = [(w, s) for w, s in words if len(positions.intersection(w)) % 2 == 0]
        if surviving:
            generators_after = [f"I={_signed_word_str(w, s, ctx.factor_names)}" for w, s in surviving]
            notes.append(f"New defining relation: {', '.join(generators_after)}.")
            resolution_after = min(len(w) for w, _ in surviving)
        else:
            resolution_after = "full"

        eliminated = [(w, s) for w, s in words if len(positions.intersection(w)) % 2 != 0]
        if eliminated:
            eliminated_strs = [_signed_word_str(w, s, ctx.factor_names) for w, s in eliminated]
            notes.append(f"Eliminated defining words: {', '.join(eliminated_strs)}.")
            if ctx.new_runs_block:
                notes.append(_confounded_words_note(eliminated_strs))

    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design, augmented, ctx.factor_names, ctx.generators, notes, resolution_after
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": folded.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "fold_on": fold,
        "defining_relation": generators_after,
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _confounded_words_note(words: list[str]) -> str:
    """Say that the new runs' block is confounded with the defining *words* that change sign in them."""
    return (
        f"With the new runs in a block of their own, the block effect is confounded with {', '.join(words)}: "
        "each of these interactions changes sign exactly where the block does."
    )


def _augment_semifold(ctx: _AugmentContext) -> dict[str, Any]:
    """Semifold: negate one factor in a selected half of runs."""
    df = ctx.existing_design[ctx.factor_names].copy()
    fold_factor = ctx.fold_on[0] if ctx.fold_on else _auto_select_fold_factor(ctx)
    fold_idx = ctx.factor_names.index(fold_factor)

    # Repeat the runs at the fold factor's low level, at its high level: -1, every level below 0 of a factor with no
    # run at -1 (a design at -2 and +2), or a categorical factor's low level
    column = df[fold_factor]
    low = column == (-1 if pd.api.types.is_numeric_dtype(column) else _levels(column)[0])
    if not low.any():
        low = column < 0
    fold_half = _switched(df, [fold_factor])[low]  # the levels are read from every run
    augmented = pd.concat([df, fold_half], ignore_index=True)

    # Compute new defining relation after semifold
    notes: list[str] = [f"Folded on factor: {fold_factor}."]
    generators_after = None
    if ctx.generators:
        words = _signed_defining_relation(ctx.generators, ctx.factor_names)
        # The added half repeats half of the runs with the fold factor's sign switched.
        # A word without it holds, with its sign, in every run and survives. A word
        # containing it holds in the original runs and is reversed in the added ones, so
        # it no longer holds anywhere: effects aliased through it become partially aliased
        # (Mee and Peralta, 2000), correlated rather than independent, and the combined
        # design is not a regular fraction.
        surviving = [(w, s) for w, s in words if fold_idx not in w]
        broken = [(w, s) for w, s in words if fold_idx in w]
        if surviving:
            generators_after = [f"I={_signed_word_str(w, s, ctx.factor_names)}" for w, s in surviving]
            notes.append(f"Defining words that still hold in every run: {', '.join(generators_after)}.")
        if broken:
            broken_strs = [_signed_word_str(w, s, ctx.factor_names) for w, s in broken]
            notes.append(
                f"Words containing {fold_factor} ({', '.join(broken_strs)}) now hold in only part of the runs: "
                "effects aliased through them are now correlated, no longer aliased in full. The combined design is "
                "not a regular fraction, so it has no resolution in the usual sense."
            )
            if ctx.new_runs_block:
                notes.append(_confounded_words_note(broken_strs))

    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design, augmented, ctx.factor_names, ctx.generators, notes, blocked=ctx.new_runs_block
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": fold_half.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "fold_on": fold_factor,
        "defining_relation": generators_after,
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _auto_select_fold_factor(ctx: _AugmentContext) -> str:
    """Pick the factor whose semifold de-aliases the most short defining words.

    For each candidate factor, count how many minimum-length words in the
    defining relation contain that factor.  The factor that eliminates the
    most short words is the best choice.
    """
    if not ctx.generators:
        # No generators - just pick the first factor
        return ctx.factor_names[0]

    words = _defining_relation_from_generators(ctx.generators, ctx.factor_names)
    if not words:
        return ctx.factor_names[0]

    min_len = min(len(w) for w in words)
    short_words = [w for w in words if len(w) == min_len]

    best_factor = ctx.factor_names[0]
    best_count = 0
    for i, name in enumerate(ctx.factor_names):
        count = sum(1 for w in short_words if i in w)
        if count > best_count:
            best_count = count
            best_factor = name

    return best_factor


#: Within this of 1, the proportions of a run sum to 1. Proportions printed to four decimals stay inside it.
_BLEND_TOL = 1e-3

#: The augmentations a mixture design takes. The others would add runs that are not blends.
_FOR_BLENDS = frozenset({"add_axial_points", "add_center_points", "add_runs_space_filling", "replicate"})


def _are_blends(design: pd.DataFrame) -> bool:
    """Return True when every run is a mixture blend: two or more proportions in [0, 1] that sum to 1."""
    if design.shape[1] < 2 or not all(pd.api.types.is_numeric_dtype(t) for t in design.dtypes):
        return False
    values = design.to_numpy(dtype=float)
    inside = bool(((values >= -_BLEND_TOL) & (values <= 1 + _BLEND_TOL)).all())
    return inside and bool(np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=_BLEND_TOL))


def _simplex(design: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Return the lowest proportions L of the blends and the span 1 - sum(L) of the simplex they span.

    The simplex has the vertices L + (1 - sum(L)) e_i: the whole simplex when every L is 0, and
    an L-pseudocomponent simplex otherwise.

    Raises
    ------
    ValueError
        If a vertex of that simplex is not among the runs. The runs then come from a region that
        is not a simplex (a component has an upper bound), and a point placed on the simplex
        could fall outside it.
    """
    values = design.to_numpy(dtype=float)
    low = values.min(axis=0)
    span = 1.0 - float(low.sum())
    vertices = low + span * np.eye(values.shape[1])
    missing = [
        name
        for name, vertex in zip(design.columns, vertices, strict=True)
        if not (np.abs(values - vertex) <= _BLEND_TOL).all(axis=1).any()
    ]
    if missing:
        msg = (
            f"The blends do not reach every vertex of the simplex they span: none is the vertex richest in "
            f"{missing}. Their region is not a simplex, so its axial check blends and centroid are not known "
            "from the runs."
        )
        raise ValueError(msg)
    return low, span


def _blend_text(blend: np.ndarray) -> str:
    """Write a blend as its proportions to four significant figures."""
    return "(" + ", ".join(f"{v:.4g}" for v in blend) + ")"


def _augment_axial_check_blends(ctx: _AugmentContext, df: pd.DataFrame) -> dict[str, Any]:
    """Add a mixture design's axial check blends: one on each axis, between the centroid and a vertex.

    On the simplex of the runs, the blend on the axis of component i has 1 - (k - 1) r of component i
    and r of each other component (Box and Draper 2007, Section 16.5). By default r = 1 / (2k), midway
    between the centroid and the vertex (Cornell 2002); ``ctx.axial_distance`` gives r, between 0 (the
    vertex) and 1 / k (the centroid).
    """
    if ctx.alpha is not None:
        msg = (
            "alpha sets the distance of a star point. The runs are mixture blends, and their axial points are "
            "the axial check blends between the centroid and each vertex: leave alpha unset, and give "
            "axial_distance for another distance."
        )
        raise ValueError(msg)
    k = len(ctx.factor_names)
    r = 1.0 / (2 * k) if ctx.axial_distance is None else ctx.axial_distance
    if not 0 < r < 1.0 / k:
        msg = (
            f"axial_distance is the proportion r of each other component in an axial check blend, between 0 "
            f"(the vertex) and 1/{k} (the centroid); got {r!r}."
        )
        raise ValueError(msg)
    low, span = _simplex(df)
    blends = low + span * (r + (1.0 - k * r) * np.eye(k))
    axial_df = pd.DataFrame(blends, columns=ctx.factor_names)
    augmented = pd.concat([df, axial_df], ignore_index=True)

    notes = [
        (
            f"The runs are mixture blends, so the axial points are the {k} axial check blends, each between "
            f"the centroid of the simplex and one vertex, such as {_blend_text(blends[0])}."
        ),
        "They put runs inside the simplex, where the fit of the model can be checked.",
    ]
    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design, augmented, ctx.factor_names, ctx.generators, notes, blocked=ctx.new_runs_block
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": axial_df.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _augment_add_center_points(ctx: _AugmentContext) -> dict[str, Any]:
    """Append center point rows (all zeros in coded units).

    With a region whose limits rule out the center of the box, the runs go to the region's
    central setting instead (:meth:`DesignRegion.centroid`). A categorical factor has no
    center: see :func:`_center_points_over_labels`.
    """
    df = ctx.existing_design[ctx.factor_names].copy()
    if _categorical(df, ctx.factor_names):
        return _center_points_over_labels(ctx, df)
    n_center = ctx.n_additional_runs if ctx.n_additional_runs is not None else 3
    if _are_blends(df):
        low, span = _simplex(df)
        centre = low + span / len(ctx.factor_names)
        notes = [
            (
                "The runs are mixture blends, so the center point is the centroid of the simplex, "
                f"{_blend_text(centre)}: added {n_center} run(s) there."
            ),
            "Repeated, the centroid gives an estimate of the pure error.",
        ]
    else:
        centre = np.zeros(len(ctx.factor_names))
        notes = [
            f"Added {n_center} center point(s) at the midpoint of all factors.",
            "Center points enable testing for curvature (quadratic effects).",
        ]
    if ctx.region is not None and not ctx.region.feasible(centre[None, :])[0]:
        broken = ", ".join(ctx.region.broken_limits(centre[None, :])[0])
        centre = _coded_centre(ctx.region)
        notes = [
            (
                f"Added {n_center} run(s) at the region's central setting, {_settings_text(ctx.region, centre)}: "
                f"the center of the box breaks {broken}."
            ),
            (
                "Repeated runs there give pure error. The curvature test that compares center runs with the "
                "factorial runs needs them at the center of the box, so fit a model with squared terms instead."
            ),
        ]

    center_rows = pd.DataFrame(np.tile(centre, (n_center, 1)), columns=ctx.factor_names)
    return _center_points_result(ctx, df, center_rows, notes)


def _center_points_over_labels(ctx: _AugmentContext, df: pd.DataFrame) -> dict[str, Any]:
    """Append center runs of the numeric factors, as many at each setting of the categorical factors in the design.

    Balanced over those settings, the center runs leave the categorical factors' effects
    uncorrelated with the curvature they test. The default is the fewest that balance and
    number at least 3.

    Raises
    ------
    ValueError
        If every factor is categorical, so there is no center to run, or if *n_additional_runs*
        is not a multiple of the number of settings of the categorical factors.
    """
    categorical = _categorical(df, ctx.factor_names)
    numeric = [name for name in ctx.factor_names if name not in categorical]
    if not numeric:
        raise ValueError("Every factor is categorical, so there is no center to run; use 'replicate' instead.")
    settings = df[categorical].drop_duplicates()
    n_settings = len(settings)
    n_center = ctx.n_additional_runs if ctx.n_additional_runs is not None else -(-3 // n_settings) * n_settings
    if n_center % n_settings:
        msg = (
            f"{n_center} center run(s) cannot be spread evenly over the {n_settings} settings of {categorical} in "
            f"the design: give a multiple of {n_settings}."
        )
        raise ValueError(msg)
    center_rows = pd.concat([settings] * (n_center // n_settings), ignore_index=True)
    for name in numeric:
        center_rows[name] = 0.0
    notes = [
        (
            f"Added {n_center} center point(s) at the midpoint of {', '.join(numeric)}: {n_center // n_settings} at "
            f"each of the {n_settings} settings of {', '.join(categorical)}, which have no midpoint."
        ),
        "Center points enable testing for curvature (quadratic effects) in the numeric factors.",
    ]
    return _center_points_result(ctx, df, center_rows[ctx.factor_names], notes)


def _center_points_result(
    ctx: _AugmentContext, df: pd.DataFrame, center_rows: pd.DataFrame, notes: list[str]
) -> dict[str, Any]:
    """Return the result of adding *center_rows* to the runs *df*."""
    augmented = pd.concat([df, center_rows], ignore_index=True)
    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design,
        augmented,
        ctx.factor_names,
        ctx.generators,
        notes,
        _resolution(ctx.generators, ctx.factor_names),
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": center_rows.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _augment_replicate(ctx: _AugmentContext) -> dict[str, Any]:
    """Append one or more complete copies of the existing design.

    The number of copies is ``ctx.n_additional_runs`` (default 1 when
    ``ctx.n_additional_runs`` is ``None``); :func:`augment_design` refuses 0.
    """
    df = ctx.existing_design[ctx.factor_names].copy()
    n_copies = ctx.n_additional_runs if ctx.n_additional_runs is not None else 1

    replicated = pd.concat([df] * n_copies, ignore_index=True)
    augmented = pd.concat([df, replicated], ignore_index=True)

    notes = [
        f"Added {n_copies} complete replicate(s) of the original {len(df)}-run design.",
        "Replication provides pure error degrees of freedom for lack-of-fit testing.",
    ]
    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design,
        augmented,
        ctx.factor_names,
        ctx.generators,
        notes,
        _resolution(ctx.generators, ctx.factor_names),
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": replicated.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _augment_add_axial_points(ctx: _AugmentContext) -> dict[str, Any]:
    """Add 2k axial (star) points to create a CCD structure, or a mixture design's axial check blends."""
    df = ctx.existing_design[ctx.factor_names].copy()
    if _are_blends(df):
        return _augment_axial_check_blends(ctx, df)
    if ctx.axial_distance is not None:
        msg = "axial_distance places a mixture design's axial check blends; the runs are not blends, so use alpha."
        raise ValueError(msg)
    k = len(ctx.factor_names)

    alpha_value = _axial_distance(ctx, df)

    # Generate 2k axial points
    axial = np.zeros((2 * k, k))
    for i in range(k):
        axial[2 * i, i] = alpha_value
        axial[2 * i + 1, i] = -alpha_value
    axial_df = pd.DataFrame(axial, columns=ctx.factor_names)

    augmented = pd.concat([df, axial_df], ignore_index=True)

    notes = [
        f"Added {2 * k} axial (star) points with alpha = {alpha_value:.4f}.",
        *_hard_limit_notes(ctx),
    ]
    n_coefficients, rank, aliased = _model_support(augmented, ctx.factor_names, "quadratic")
    if rank == n_coefficients:
        notes.append(f"The design now supports the quadratic model: all {n_coefficients} coefficients are estimable.")
    else:
        message = (
            f"The quadratic model has {n_coefficients} coefficients but the design supports only {rank}: "
            f"{', '.join(aliased)} cannot all be estimated. "
        )
        if any(":" in term for term in aliased):
            message += (
                "Axial runs are zero on every interaction column, so interactions aliased in the cube stay aliased: "
                "separate them first, or use 'add_runs_optimal' with target_model='quadratic'."
            )
        else:  # every run is as far from the center, as at alpha = sqrt(k), so the squares sum to a constant
            message += "Add center points, which separate the squares from the intercept."
        notes.append(message)
        warnings.warn(message, UserWarning, stacklevel=user_stacklevel())
    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design, augmented, ctx.factor_names, ctx.generators, notes, blocked=ctx.new_runs_block
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": axial_df.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "alpha": float(alpha_value),
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _axial_distance(ctx: _AugmentContext, design: pd.DataFrame, n_new_centers: int = 0) -> float:
    """Return the axial distance for *ctx*: face-centered by default when a factor has hard limits.

    A region makes every factor's range a hard limit, since its runs stay inside the box.

    Raises
    ------
    ValueError
        If the axial distance asked for is above 1 while a factor has hard limits: those axial
        runs would set it past them.
    """
    default = "face_centered" if ctx.hard_limits else "rotatable"
    alpha = _compute_alpha(design, ctx.factor_names, ctx.alpha if ctx.alpha is not None else default, n_new_centers)
    if ctx.hard_limits and alpha > 1 + _ALIAS_TOL:
        limits = "the region's ranges" if ctx.region is not None else f"the hard limits of {', '.join(ctx.hard_limits)}"
        msg = (
            f"alpha = {alpha:.4g} puts axial runs past {limits}; "
            "use alpha='face_centered' (alpha = 1) to keep them on the faces of the cube."
        )
        raise ValueError(msg)
    return alpha


def _hard_limit_notes(ctx: _AugmentContext) -> list[str]:
    """Say why the axial runs sit on the faces of the cube, when hard limits put them there."""
    if not ctx.hard_limits or ctx.alpha is not None:
        return []
    if ctx.region is not None:
        return ["The axial runs sit on the faces of the cube: the region's ranges are limits."]
    return [f"The axial runs sit on the faces of the cube: the ranges of {', '.join(ctx.hard_limits)} are hard limits."]


def _compute_alpha(
    design: pd.DataFrame,
    factor_names: list[str],
    alpha: str | float | None,
    n_new_centers: int = 0,
) -> float:
    """Compute the axial distance alpha.

    Parameters
    ----------
    design : DataFrame
        Existing design matrix.
    factor_names : list[str]
        Factor column names.
    alpha : str, float, or None
        ``"rotatable"``, ``"face_centered"``, ``"orthogonal"``, or numeric.
    n_new_centers : int
        Center runs added alongside the axial runs, which the orthogonal
        distance has to count.
    """
    if isinstance(alpha, (int, float)):
        return float(alpha)

    # Count factorial points (non-center rows)
    center_mask = (design[factor_names].abs() < 1e-10).all(axis=1)
    n_factorial = int((~center_mask).sum())
    k = len(factor_names)

    if alpha is None or alpha == "rotatable":
        # Rotatable: alpha = n_factorial^(1/4)
        return float(n_factorial**0.25)
    elif alpha == "face_centered":
        return 1.0
    elif alpha == "orthogonal":
        # Quadratic columns mutually orthogonal, counting every existing run and the 2k new axial runs.
        return orthogonal_alpha(n_factorial, len(design) + 2 * k + n_new_centers)
    else:
        raise ValueError(f"Unknown alpha type: {alpha!r}. Use 'rotatable', 'face_centered', 'orthogonal', or numeric.")


def _build_model_rhs(factor_names: list[str], model: str, squared: list[str] | None = None) -> str:
    """Build a patsy right-hand-side formula string for the given model type.

    The quadratic model squares the *squared* factors, every factor by default. The returned
    RHS is validated before it can reach ``patsy.dmatrix`` so a custom ``model`` string cannot
    smuggle in arbitrary Python (SEC-14).
    """
    validate_identifiers_are_safe(factor_names)

    joined = " + ".join(factor_names)
    if model == "main_effects":
        rhs = joined
    elif model == "interactions":
        rhs = pairwise_rhs(factor_names)
    elif model == "quadratic":
        squares = factor_names if squared is None else squared
        rhs = pairwise_rhs(factor_names) + "".join(f" + I({f} ** 2)" for f in squares)
    else:
        rhs = one_line(model)

    stand_ins = stand_ins_for(rhs, factor_names)  # as _model_matrix fits it
    validate_formula_is_safe(
        with_stand_ins(rhs, stand_ins),
        [stand_ins.get(name, name) for name in factor_names],
        allow_transforms=True,
        stand_ins=stand_ins,
    )
    return rhs


def _model_matrix(rhs: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Return patsy's model matrix of ``rhs`` over ``frame``, with the terms under the factors' own names.

    A factor whose name the formula calls, as ``I`` in a square term, is fitted under a stand-in
    name (see :func:`~process_improve.experiments._formula.stand_ins_for`, #986).
    """
    validate_contrast_levels(rhs, frame)
    stand_ins = stand_ins_for(rhs, frame.columns)
    matrix = dmatrix(with_stand_ins(rhs, stand_ins), frame.rename(columns=stand_ins), return_type="dataframe")
    return matrix.set_axis(real_names(list(matrix.columns), stand_ins), axis=1)


def _model_rows(rhs: str, factor_names: list[str], existing: pd.DataFrame, candidates: np.ndarray) -> tuple:
    """Model-matrix rows for the existing runs and the candidates, from one patsy build.

    Building both from one frame keeps any stateful transform in a custom formula
    (``center(A)``, say) on a single scale.
    """
    stacked = pd.concat([existing, pd.DataFrame(candidates, columns=factor_names)], ignore_index=True)
    rows = np.asarray(_model_matrix(rhs, stacked), dtype=float)
    return rows[: len(existing)], rows[len(existing) :]


#: A square in a custom formula, as ``I(A ** 2)``.
_SQUARE_TERM = re.compile(r"I\(\s*(\w+)\s*\*\*\s*2\s*\)")


def _polynomial_terms(rhs: str, factor_names: list[str]) -> list[tuple[int, ...]] | None:
    """Read a custom formula written term by term as main effects, ``A:B`` products and ``I(A ** 2)`` squares.

    Returns each term as the positions of the factors it multiplies, or None for any other
    formula, which then goes through patsy.
    """
    position = {name: i for i, name in enumerate(factor_names)}
    terms: dict[tuple[int, ...], None] = {}
    for text in (t.strip() for t in rhs.split("+")):
        square = _SQUARE_TERM.fullmatch(text)
        names = [square.group(1)] * 2 if square else [part.strip() for part in text.split(":")]
        if not names or any(n not in position for n in names) or len(names) > 2:
            return None
        terms[tuple(sorted(position[n] for n in names))] = None
    return list(terms)


def _polynomial_rows(points: np.ndarray, terms: list[tuple[int, ...]]) -> np.ndarray:
    """Return the model rows of coded points: the intercept, then each term's product of factor columns."""
    columns = [np.ones(len(points))] + [np.prod(points[:, list(term)], axis=1) for term in terms]
    return np.column_stack(columns)


#: Target models whose columns ``designs_constrained.model_matrix`` builds directly, without patsy.
_NAMED_MODELS = ("main_effects", "interactions", "quadratic")


def _exchange_rows(
    region: _Region, model: str, rhs: str, factor_names: list[str], existing: pd.DataFrame
) -> tuple[np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Return the existing runs' model rows, and a function giving the model rows of coded candidate points.

    A named model is expanded with numpy (the same columns as its patsy formula, in
    another order, which no criterion depends on), which keeps the exchange's polish
    cheap; a custom formula goes through patsy, built together with the existing runs
    so stateful transforms share their scale.
    """
    from process_improve.experiments.designs_constrained import model_matrix  # noqa: PLC0415

    if model in _NAMED_MODELS:
        coded = existing[factor_names].to_numpy(dtype=float)
        fixed = model_matrix(region, coded, np.empty((len(coded), 0), dtype=int), model)
        return fixed, lambda points, cats: model_matrix(region, points, cats, model)
    terms = _polynomial_terms(rhs, factor_names)
    if terms is not None:
        coded = existing[factor_names].to_numpy(dtype=float)
        return _polynomial_rows(coded, terms), lambda points, _cats: _polynomial_rows(points, terms)
    fixed = _model_rows(rhs, factor_names, existing, np.empty((0, len(factor_names))))[0]
    return fixed, lambda points, _cats: _model_rows(rhs, factor_names, existing, points)[1]


def _with_block_effects(
    existing: pd.DataFrame, f_fixed: np.ndarray, rows_of: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> tuple[np.ndarray, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Add a column for each block but the first to the model rows: the existing blocks, then the new runs' block.

    New runs made as a block of their own sit at a shift of their own, which the model then
    estimates; runs chosen without that column can leave the shift confounded with a term.
    """
    first, _ = _second_stage_blocks(existing)
    old = pd.get_dummies(pd.Series(first)).to_numpy(dtype=float)[:, 1:]  # the intercept carries the first block

    def rows(points: np.ndarray, cats: np.ndarray) -> np.ndarray:
        return np.column_stack([rows_of(points, cats), np.zeros((len(points), old.shape[1])), np.ones(len(points))])

    return np.column_stack([f_fixed, old, np.zeros(len(f_fixed))]), rows


def _engine_region(ctx: _AugmentContext) -> _Region:
    """Return the constrained engine's region: the box of coded factors, cut by the limits of *ctx*'s region."""
    from process_improve.experiments._count_rules import without_count_rules  # noqa: PLC0415
    from process_improve.experiments.designs_constrained import _Region, parse_constraint  # noqa: PLC0415
    from process_improve.experiments.factor import Factor  # noqa: PLC0415

    if ctx.region is None:
        return _Region([Factor(name=n, low=-1, high=1) for n in ctx.factor_names], [], [])
    names = set(ctx.region.names)
    ordinary = without_count_rules(ctx.region.constraints)
    limits = [g for c in ordinary for g in parse_constraint(c.expression, names)]
    return _Region(list(ctx.region.factors), [], limits, counts=ctx.region.counts)


def _augment_add_runs_optimal(ctx: _AugmentContext) -> dict[str, Any]:
    """Add D-optimal runs to the existing design, which stays fixed.

    The runs come from a Fedorov exchange over a candidate grid in coded units, with
    the existing runs as fixed rows. For a quadratic model on a 3-level or sampled grid,
    a coordinate exchange on a 5-level lattice then polishes the design from each start
    (see ``select_runs``). Unlike a one-run-at-a-time greedy search, the exchange can
    start from a design that cannot yet estimate the target model, as every screening
    design aimed at a quadratic model is. When the requested runs cannot supply the
    rank the existing runs lack, a ``ValueError`` says how many are needed.
    Candidates may repeat, which replicates a run where the criterion wants it.
    With a region, the candidates and the polish keep to its limits, as for a design
    ``generate_design`` makes inside them.
    """
    from process_improve.experiments.designs_constrained import (  # noqa: PLC0415
        _FEASIBILITY_TOL,
        CandidatePool,
        Criterion,
        PolishLattice,
        _missing_rank,
        build_candidates,
        polish_levels,
        select_runs,
    )

    if ctx.n_additional_runs is None:
        raise ValueError("n_additional_runs is required for add_runs_optimal.")

    df = ctx.existing_design[ctx.factor_names].astype(float)
    model = ctx.target_model or "interactions"
    rhs = _build_model_rhs(ctx.factor_names, model)  # validated before patsy sees it (SEC-14)

    region = _engine_region(ctx)
    grid_model = model if model in ("main_effects", "interactions") else "quadratic"
    coded, cats, counts = build_candidates(region, None, grid_model)
    f_fixed, rows_of = _exchange_rows(region, model, rhs, ctx.factor_names, df)
    if ctx.new_runs_block:
        f_fixed, rows_of = _with_block_effects(ctx.existing_design, f_fixed, rows_of)
    f_cand = rows_of(coded, cats)
    n_parameters = f_cand.shape[1]
    if np.linalg.matrix_rank(np.vstack([f_fixed, f_cand])) < n_parameters:
        where = "settings the region allows" if region.inequalities else "candidate grid"
        raise ValueError(f"The {where} cannot support the {model!r} model; use a simpler target_model.")

    missing = _missing_rank(f_fixed, n_parameters)
    if ctx.n_additional_runs < missing:
        blocks = " and the block effects" if ctx.new_runs_block else ""
        raise ValueError(
            f"The {len(df)} existing run(s) span only {n_parameters - missing} of the {n_parameters} coefficients of "
            f"the {model} model{blocks}, so at least {missing} new run(s) are needed; n_additional_runs="
            f"{ctx.n_additional_runs} is too few. Use n_additional_runs >= {missing} or a simpler target_model."
        )
    n_new = ctx.n_additional_runs
    levels = polish_levels(counts)
    lattice = None
    if levels is not None and (grid_model == "quadratic" or region.inequalities):  # the box's corners need no polish
        inside = (lambda points, _cats: region.slack(points) <= _FEASIBILITY_TOL) if region.inequalities else None
        lattice = PolishLattice(levels, rows_of, inside)
    pool = CandidatePool(coded, cats, f_cand, lattice)
    _rows, new_coded, _cats, _value = select_runs(
        pool, n_new, f_fixed, check_random_state(ctx.random_state), Criterion.d()
    )
    new_runs_df = pd.DataFrame(new_coded, columns=ctx.factor_names)
    augmented = pd.concat([df, new_runs_df], ignore_index=True)

    notes = [
        f"Added {n_new} D-optimal run(s) to maximize information for the {model} model.",
        "Existing runs were preserved; only new runs were optimized.",
    ]
    if ctx.new_runs_block:
        notes.append("They were chosen with a block effect in the model, as they are run as a block of their own.")
    if ctx.region is not None and ctx.region.constraints:
        limits = "; ".join(c.expression for c in ctx.region.constraints)
        notes.append(f"The new runs keep to the region's limits: {limits}.")
    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design, augmented, ctx.factor_names, ctx.generators, notes, blocked=ctx.new_runs_block
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": new_runs_df.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _augment_add_runs_space_filling(ctx: _AugmentContext) -> dict[str, Any]:
    """Add runs that fill the gaps the existing runs leave, with no model in mind.

    The new runs lie in the box of coded factors, in ``ctx.region`` when one is given, or
    for mixture blends in the simplex the blends span. ``ctx.method`` is ``"maximin"`` (the
    default) or ``"maxpro"``: see
    :func:`~process_improve.experiments.designs_space_filling.space_filling_runs`.
    """
    from process_improve.experiments.designs_space_filling import space_filling_runs  # noqa: PLC0415

    if ctx.n_additional_runs is None:
        raise ValueError("n_additional_runs is required for add_runs_space_filling.")
    df = ctx.existing_design[ctx.factor_names].astype(float)
    blends = _are_blends(df)
    if blends:
        low, span = _simplex(df)
        bounds = zip(ctx.factor_names, low.tolist(), (low + span).tolist(), strict=True)
        region = DesignRegion([Factor(name=n, type=FactorType.mixture, low=lo, high=hi) for n, lo, hi in bounds])
    else:
        region = ctx.region or DesignRegion([Factor(name=n, low=-1, high=1) for n in ctx.factor_names])
    new, measures = space_filling_runs(
        region, df.to_numpy(), ctx.n_additional_runs, ctx.method or "maximin", ctx.random_state
    )
    new_runs_df = pd.DataFrame(new, columns=ctx.factor_names)
    augmented = pd.concat([df, new_runs_df], ignore_index=True)

    units = "proportions" if blends else "coded units"
    criterion = {
        "maximin": "making the smallest distance from a new run to any other run as large as possible",
        "maxpro": "keeping the runs apart in every projection onto a subset of the factors (maximum projection)",
    }[measures["method"]]
    notes = [
        f"Added {len(new)} run(s) that fill the gaps the existing runs leave, {criterion}.",
        f"The smallest distance from a new run to any other run is {measures['min_distance']:.3g}, in {units}.",
        "Existing runs were preserved; the new runs assume no model.",
    ]
    if ctx.region is not None and ctx.region.constraints:
        limits = "; ".join(c.expression for c in ctx.region.constraints)
        notes.append(f"The new runs keep to the region's limits: {limits}.")
    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design, augmented, ctx.factor_names, ctx.generators, notes, blocked=ctx.new_runs_block
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": new_runs_df.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
        **measures,
    }


#: upgrade_to_rsm tops the center runs up to this many, the usual three to five for a CCD, unless
#: n_additional_runs sets the second stage's center runs.
_RSM_CENTER_RUNS = 5


def _second_stage_blocks(existing: pd.DataFrame) -> tuple[list[Any], Any]:
    """Return the block of every existing run and the one block of the second stage's runs.

    An existing ``Block`` column keeps its labels, and the second stage is the next whole
    number after them (or after the count of blocks, for labels that are not whole numbers);
    without one, the existing runs are block 1 and the new runs block 2.
    """
    if "Block" not in existing.columns:
        return [1] * len(existing), 2
    labels = existing["Block"]
    if pd.api.types.is_integer_dtype(labels):
        return labels.tolist(), int(labels.max()) + 1
    return labels.tolist(), int(labels.nunique()) + 1


def _model_support(design: pd.DataFrame, factor_names: list[str], model: str) -> tuple[int, int, list[str]]:
    """Return the model's coefficient count, the rank the design gives it, and the terms that cannot all be estimated.

    The terms are those with weight in the null space of the model matrix: some
    combination of their columns is zero on every run, so they are aliased.
    """
    rhs = _build_model_rhs(factor_names, model)
    frame = _model_matrix(rhs, design[factor_names].astype(float))
    null_space = _null_space(frame.to_numpy(dtype=float))
    return frame.shape[1], frame.shape[1] - null_space.shape[1], _weighted_terms(frame.columns, null_space)


def _null_space(matrix: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis of the null space of *matrix*, a column each."""
    _u, singular, vt = np.linalg.svd(matrix, full_matrices=True)
    rank = int((singular > singular.max() * max(matrix.shape) * np.finfo(float).eps).sum())
    return vt[rank:].T


def _weighted_terms(terms: pd.Index, vectors: np.ndarray) -> list[str]:
    """Return the terms with weight in any of the *vectors* (one a column, a row a term)."""
    return [str(term) for term, w in zip(terms, np.abs(vectors).max(axis=1, initial=0.0), strict=True) if w > 1e-8]


def _model_for_blocks(
    settings: pd.DataFrame, target_model: str | None, categorical: list[str]
) -> tuple[str, pd.DataFrame]:
    """Return the model the blocks are checked against, and its model matrix over *settings*.

    That is *target_model*, or else the largest of the full quadratic (when a numeric factor takes
    three or more levels), the two-factor interactions and the main effects that leaves the runs a
    degree of freedom: a model that spans every run takes any block with it, whatever the runs.
    The *categorical* factors are not squared. Those still given as labels, of three levels or
    more, take effects coding (``D[a]`` is the effect of level ``a``), which a two-level factor's
    -1 and +1 already are: an interaction column then holds no part of a main effect, as one
    coded 0 and 1 would, and its correlation with the blocks is the interaction's own.
    """
    names = list(settings.columns)
    numeric = [name for name in names if name not in categorical]
    labels = [name for name in names if not pd.api.types.is_numeric_dtype(settings[name])]

    def matrix(model: str) -> pd.DataFrame:
        rhs = _build_model_rhs(names, model, numeric)
        for name in labels if model in _NAMED_MODELS else ():
            rhs = re.sub(rf"\b{name}\b", f"C({name}, Sum)", rhs)
        frame = _model_matrix(rhs, settings)
        return frame.set_axis([re.sub(r"C\((\w+), Sum\)\[S\.(.*?)\]", r"\1[\2]", c) for c in frame.columns], axis=1)

    if target_model:
        models = [target_model]
    else:
        models = (["quadratic"] if settings[numeric].nunique().max() > 2 else []) + ["interactions"]
    for model in models:
        frame = matrix(model)
        if target_model or np.linalg.matrix_rank(frame.to_numpy(dtype=float)) < len(settings):
            return model, frame
    return "main_effects", matrix("main_effects")


def _block_confounding(augmented: pd.DataFrame, factor_names: list[str], target_model: str | None) -> list[str]:
    """Say which terms of the model the blocks of *augmented* are confounded with, in full or in part.

    The model is the one :func:`_model_for_blocks` gives. A term is confounded when the model loses
    rank once the blocks join it: some combination of the term with others changes exactly where
    the blocks do, so it cannot be told apart from a shift between them. That is warned. Any other
    term correlated with the blocks is estimated less precisely; its |r| is the multiple correlation
    of its column with the blocks. A two-level categorical factor is coded -1 and +1, as a numeric one.
    """
    categorical = _categorical(augmented, factor_names)
    labels = [name for name in categorical if len(_levels(augmented[name])) > 2]
    settings = _numbers(augmented, factor_names).join(augmented[labels])[factor_names]
    model, frame = _model_for_blocks(settings, target_model, categorical)
    x = frame.to_numpy(dtype=float)
    blocks = pd.get_dummies(augmented["Block"]).to_numpy(dtype=float)[:, 1:]  # the intercept carries the first
    own, joint = _null_space(x), _null_space(np.column_stack([x, blocks]))[: x.shape[1]]
    # A dependency that involves no block lies in the model's own null space: take that part away.
    confounded = [t for t in _weighted_terms(frame.columns, joint - own @ (own.T @ joint)) if t != "Intercept"]
    contrasts, _ = np.linalg.qr(blocks - blocks.mean(axis=0))
    partial = []
    for term, column in zip(frame.columns, x.T, strict=True):
        centred = column - column.mean()
        norm = float(np.linalg.norm(centred))
        r = float(np.linalg.norm(contrasts.T @ centred)) / norm if norm > _ALIAS_TOL else 0.0
        if term not in confounded and r > _ALIAS_TOL:
            partial.append(f"{term} (|r| = {r:.2f})")
    lines = []
    if confounded:
        message = (
            f"The blocks are confounded with {', '.join(confounded)} of the {model} model: a combination of these "
            "terms changes exactly where the blocks do, so it cannot be told apart from a shift between them."
        )
        warnings.warn(message, UserWarning, stacklevel=user_stacklevel())
        lines.append(message)
    if partial:
        lines.append(f"Correlated with the blocks, and so estimated less precisely: {', '.join(partial)}.")
    if not lines:
        lines.append(f"The blocks are orthogonal to every term of the {model} model.")
    return lines


def _block_new_runs(ctx: _AugmentContext, result: dict[str, Any]) -> None:
    """Put the new runs of *result* in a block of their own, and explain what the blocks are confounded with."""
    first, second = _second_stage_blocks(ctx.existing_design)
    for run, label in zip(result["augmented_design"], [*first, *[second] * len(result["new_runs"])], strict=True):
        run["Block"] = label
    for run in result["new_runs"]:
        run["Block"] = second
    augmented = pd.DataFrame(result["augmented_design"])
    lines = _block_confounding(augmented, ctx.factor_names, ctx.target_model)
    result["explanation"] = "\n".join([result["explanation"], f"The new runs are block {second}.", *lines])


def _augment_upgrade_to_rsm(ctx: _AugmentContext) -> dict[str, Any]:
    """Upgrade a screening/factorial design to an RSM (CCD) design.

    Adds 2k axial runs and ``n_additional_runs`` center runs as a second stage (by
    default, enough to bring the center runs to five), then checks that the target
    model (default quadratic) can be estimated. It cannot when the cube is a
    resolution III or IV fraction, whose aliased two-factor interactions are zero on
    every axial and center run; that is reported, with a warning, rather than claimed
    away. A ``Block`` column marks the two stages, which are run at different times,
    and the result gives the axial distance at which they block orthogonally.
    """
    df = ctx.existing_design[ctx.factor_names].copy()
    k = len(ctx.factor_names)
    model = ctx.target_model or "quadratic"

    # Detect existing center points; the second stage adds the center runs asked for, or tops them up to five
    center_mask = (df.abs() < 1e-10).all(axis=1)
    n_existing_centers = int(center_mask.sum())
    if ctx.n_additional_runs is not None:
        n_new_centers = ctx.n_additional_runs
    else:
        n_new_centers = max(0, _RSM_CENTER_RUNS - n_existing_centers)

    alpha_numeric = _axial_distance(ctx, df, n_new_centers)

    axial = np.zeros((2 * k, k))
    for i in range(k):
        axial[2 * i, i] = alpha_numeric
        axial[2 * i + 1, i] = -alpha_numeric
    axial_df = pd.DataFrame(axial, columns=ctx.factor_names)
    center_df = pd.DataFrame(np.zeros((n_new_centers, k)), columns=ctx.factor_names)

    new_runs = pd.concat([axial_df, center_df], ignore_index=True)
    augmented = pd.concat([df, new_runs], ignore_index=True)

    notes = [
        f"Upgraded to Central Composite Design (CCD) with alpha = {alpha_numeric:.4f}.",
        f"Added {2 * k} axial points and {n_new_centers} center point(s).",
        *_hard_limit_notes(ctx),
    ]
    if n_existing_centers > 0:
        notes.append(f"Existing {n_existing_centers} center point(s) were preserved.")
    n_cube = int((~center_mask).sum())
    orthogonal = blocking_alpha(n_cube, n_existing_centers, k, n_new_centers)
    if ctx.new_runs_block and abs(alpha_numeric - orthogonal) <= 1e-6 * orthogonal:
        notes.append(f"At alpha = {alpha_numeric:.4f} the two stages block orthogonally.")
    elif ctx.new_runs_block:
        notes.append(
            f"The two stages block orthogonally at alpha = {orthogonal:.4f} with these center runs; at "
            f"alpha = {alpha_numeric:.4f} the block effect is correlated with the estimates of the squared terms."
        )
    n_coefficients, rank, aliased = _model_support(augmented, ctx.factor_names, model)
    if rank == n_coefficients:
        notes.append(f"The design now supports the {model} model: all {n_coefficients} coefficients are estimable.")
    else:
        message = (
            f"The {model} model has {n_coefficients} coefficients but the upgraded design supports only {rank}: "
            f"{', '.join(aliased)} cannot all be estimated. Axial and center runs are zero on every interaction "
            "column, so interactions aliased in the cube stay aliased; a central composite design needs a "
            "resolution V cube. Add runs that separate those interactions first (for a half fraction, its "
            "other half), or use 'add_runs_optimal' with this target_model."
        )
        notes.append(message)
        warnings.warn(message, UserWarning, stacklevel=user_stacklevel())

    explanation, before_m, after_m = _explain_changes(
        ctx.existing_design, augmented, ctx.factor_names, ctx.generators, notes, blocked=ctx.new_runs_block
    )

    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": new_runs.to_dict(orient="records"),
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "alpha": float(alpha_numeric),
        "orthogonal_blocking_alpha": orthogonal,
        "n_estimable": rank,
        "n_coefficients": n_coefficients,
        "explanation": explanation,
        "before_metrics": before_m,
        "after_metrics": after_m,
    }


def _augment_add_blocks(ctx: _AugmentContext) -> dict[str, Any]:
    """Assign existing runs to blocks: by confounding interaction words in a regular two-level design, else by exchange.

    See :mod:`process_improve.experiments._blocking`. A replicated two-level factorial gives whole
    replicates to the blocks where it can. In a two-level factorial the block
    contrasts are chosen so that no main effect is confounded with blocks (and as few
    two-factor interactions as possible); every block contrast, including the products
    of the generators, is reported.
    """
    df = ctx.existing_design[ctx.factor_names].copy()
    n_blocks = ctx.n_additional_runs if ctx.n_additional_runs is not None else 2
    if n_blocks < 2:
        raise ValueError("Number of blocks must be at least 2.")
    numeric = df.to_numpy(dtype=float)
    rng = check_random_state(ctx.random_state)
    if np.isin(numeric[~np.all(numeric == 0, axis=1)], (-1.0, 1.0)).all():
        blocking = two_level_blocks(numeric, n_blocks, ctx.factor_names, rng)
    else:
        blocking = exchange_blocks(numeric, n_blocks, rng)
    if blocking.method == "whole_replicates":
        notes = [f"Assigned {n_blocks} blocks of whole replicates: no effect is confounded with blocks."]
    elif blocking.method == "confounding":
        notes = [
            f"Assigned {n_blocks} blocks with generators {', '.join(blocking.generators)}.",
            f"Confounded with blocks: {', '.join(blocking.confounded_with)} (no main effect).",
        ]
        if blocking.aliases:  # a fraction: the blocks take each word's aliases with it
            chains = "; ".join(f"{word} = {' = '.join(chain)}" for word, chain in blocking.aliases.items())
            notes.append(f"In this fraction the blocks also take the words aliased with them: {chains}.")
    else:
        notes = [
            (
                f"Assigned {n_blocks} blocks by exchange, keeping the {blocking.model} model estimable with a "
                "separate mean in every block."
            ),
        ]
    augmented = df.copy()
    augmented["Block"] = blocking.labels.tolist()
    return {
        "augmented_design": augmented.to_dict(orient="records"),
        "new_runs": [],
        "n_runs_before": len(ctx.existing_design),
        "n_runs_after": len(augmented),
        "n_blocks": n_blocks,
        "confounded_with": blocking.confounded_with,
        **({"partly_confounded_with": blocking.partly_confounded_with} if blocking.partly_confounded_with else {}),
        "explanation": "\n".join(notes),
    }


# ---------------------------------------------------------------------------
# Augmentation dispatch registry
# ---------------------------------------------------------------------------

_AUGMENT_REGISTRY: dict[str, Callable[[_AugmentContext], dict[str, Any]]] = {
    "foldover": _augment_foldover,
    "semifold": _augment_semifold,
    "add_center_points": _augment_add_center_points,
    "add_axial_points": _augment_add_axial_points,
    "add_runs_optimal": _augment_add_runs_optimal,
    "add_runs_space_filling": _augment_add_runs_space_filling,
    "upgrade_to_rsm": _augment_upgrade_to_rsm,
    "add_blocks": _augment_add_blocks,
    "replicate": _augment_replicate,
}


# ---------------------------------------------------------------------------
# Limits on the settings: a region the new runs keep to
# ---------------------------------------------------------------------------


def _checked_region(region: DesignRegion | dict[str, Any] | None, factor_names: list[str]) -> DesignRegion | None:
    """Return *region* over the design's factors, in their order; None without a region.

    Raises
    ------
    ValueError
        If the region holds mixture components or a categorical factor, does not hold exactly
        the design's factors, or leaves no setting to run.
    """
    if region is None:
        return None
    region = DesignRegion.from_dict(region) if isinstance(region, dict) else region
    if region.kind != "box":
        raise ValueError("augment_design takes a region of process factors; this region holds mixture components.")
    categorical = [f.name for f in region.factors if f.type == FactorType.categorical]
    if categorical:
        msg = f"augment_design works on numeric factors in coded units; the region's {categorical} are categorical."
        if region.rules is not None:
            msg += f" Augment the runs at one level, over {region._given_example()}."
        raise ValueError(msg)
    missing = [n for n in factor_names if n not in region.names]
    extra = [n for n in region.names if n not in factor_names]
    if missing or extra:
        parts = [f"lacks {missing}"] * bool(missing) + [f"also holds {extra}"] * bool(extra)
        raise ValueError(f"The region must hold exactly the design's factors {factor_names}: it {' and '.join(parts)}.")
    if region.is_empty():
        limits = "; ".join(c.expression for c in region.constraints)
        raise ValueError(f"The region's limits leave no setting to run: {limits}.")
    by_name = {f.name: f for f in region.factors}
    return DesignRegion([by_name[n] for n in factor_names], region.constraints)


def _actual_settings(region: DesignRegion, coded: np.ndarray) -> np.ndarray:
    """Return coded runs in the region's actual units."""
    low = np.array([f.low for f in region.factors], dtype=float)
    high = np.array([f.high for f in region.factors], dtype=float)
    return (low + high) / 2 + np.asarray(coded, dtype=float) * (high - low) / 2


def _settings_text(region: DesignRegion, coded: np.ndarray) -> str:
    """Describe one coded run in the region's actual units, as ``"T = 150, D = 60"``."""
    values = _actual_settings(region, coded)
    return ", ".join(f"{name} = {value:.6g}" for name, value in zip(region.names, values, strict=True))


def _coded_centre(region: DesignRegion) -> np.ndarray:
    """Return the region's central setting (:meth:`DesignRegion.centroid`) in coded units.

    Raises
    ------
    ValueError
        If no setting of the region is found to average, which a region too thin for its sample gives.
    """
    middle = region.centroid()
    if middle is None:
        raise ValueError("No setting of the region was found to place the center runs at; the region is too thin.")
    low = np.array([f.low for f in region.factors], dtype=float)
    high = np.array([f.high for f in region.factors], dtype=float)
    actual = np.array([middle[name] for name in region.names], dtype=float)
    return (actual - (low + high) / 2) / ((high - low) / 2)


def _existing_outside(ctx: _AugmentContext) -> list[Any]:
    """Return the index labels of the existing runs outside the region, warning when there are any."""
    if ctx.region is None:
        return []
    coded = ctx.existing_design[ctx.factor_names].to_numpy(dtype=float)
    outside = ~ctx.region.feasible(coded)
    labels = ctx.existing_design.index[outside].tolist()
    if labels:
        broken = dict.fromkeys(limit for limits in ctx.region.broken_limits(coded[outside]) for limit in limits)
        warnings.warn(
            f"{len(labels)} run(s) of the existing design lie outside the region (index {labels}), breaking "
            f"{'; '.join(broken)}. They are kept as given, and no new run is placed outside the region.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return labels


def _refuse_runs_outside(ctx: _AugmentContext, new_runs: list[dict[str, Any]]) -> None:
    """Raise when a new run breaks a limit of the region, naming each such setting and the limits it breaks.

    Raises
    ------
    ValueError
        If any new run lies outside the region.
    """
    if ctx.region is None or not new_runs:
        return
    coded = pd.DataFrame(new_runs)[ctx.factor_names].to_numpy(dtype=float)
    broken = ctx.region.broken_limits(coded)
    n_outside = sum(1 for limits in broken if limits)
    if not n_outside:
        return
    settings: dict[str, list[str]] = {}
    for run, limits in zip(coded, broken, strict=True):
        if limits:
            settings.setdefault(_settings_text(ctx.region, run), limits)
    shown = "; ".join(f"({text}) breaks {', '.join(limits)}" for text, limits in list(settings.items())[:5])
    more = f"; and {len(settings) - 5} more setting(s)" if len(settings) > 5 else ""
    advice = ""
    if ctx.augmentation_type != "add_runs_optimal":
        advice = " Use augmentation_type='add_runs_optimal', which chooses every new run inside the region."
    msg = f"{ctx.augmentation_type} would add {n_outside} run(s) outside the region: {shown}{more}.{advice}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _resolve_factor_names(design: pd.DataFrame, factor_names: list[str] | None) -> list[str]:
    """Return the factor columns of *design*, refusing columns that are not coded factors.

    Raises
    ------
    ValueError
        If *factor_names* names a missing column or repeats one, or, when it is
        None, if a numeric candidate column lies wholly on one side of 0 while
        reaching beyond [-1, 1], or a column of labels gives every run its own.
        A coded factor is either spread across 0 or held at a level within
        [-1, 1]; a measured response such as a yield of 10 to 16 is neither. A
        categorical factor repeats its levels; labels of the runs do not.
    """
    if factor_names is not None:
        missing = [n for n in factor_names if n not in design.columns]
        if missing or len(set(factor_names)) != len(factor_names) or not factor_names:
            msg = f"factor_names must name distinct columns of the design; got {factor_names}, missing {missing}."
            raise ValueError(msg)
        return list(factor_names)

    names = [c for c in design.columns if c not in RESERVED_COLUMN_NAMES]

    def looks_coded(column: pd.Series) -> bool:
        if not pd.api.types.is_numeric_dtype(column):
            return column.nunique() < len(column)
        low, high = float(column.min()), float(column.max())
        return low < 0 < high or max(abs(low), abs(high)) <= 1.0

    not_coded = [c for c in names if not looks_coded(design[c])]
    if not_coded:
        msg = (
            f"Column(s) {not_coded} do not look like factors: in coded units (numeric, and either spread across 0 "
            "or within [-1, 1]), or categorical (labels that repeat). A response column would be augmented as if it "
            "were a factor. Pass "
            "factor_names=[...] naming the factor columns, or drop the other columns."
        )
        raise ValueError(msg)
    return names


#: The augmentations that take 0 as the middle of every numeric factor: they place runs there, or about it.
_ABOUT_ZERO = frozenset({"add_axial_points", "add_center_points", "foldover", "semifold", "upgrade_to_rsm"})

#: The augmentations that choose runs between -1 and +1. The runs they are given need not reach both ends.
_WITHIN_ONE = frozenset({"add_runs_optimal", "add_runs_space_filling"})

#: A two-level column whose middle is within this fraction of its range from 0 is centered: settings read off a
#: plant's instruments miss the planned ones by a little.
_OFF_CENTER = 0.1


def _refuse_off_center(design: pd.DataFrame, augmentation_type: str, folded: tuple[str, ...] | None) -> None:
    """Refuse numeric factors whose levels are not centered on 0, for an augmentation that places runs about 0.

    Levels of 0 and 1, say, put the middle of the factor at 0.5: a run at 0 repeats its low level, axial runs
    around 0 are not around the design, and a change of sign is not a change of level. A fold on named factors
    (``folded``) changes the sign of those alone, so only they are judged. The augmentations that choose runs from -1
    to +1 (:data:`_WITHIN_ONE`) can be given runs that fill one side of a factor, so they are refused only when every
    factor has all its levels at 0 or above.

    Raises
    ------
    ValueError
        If a numeric column has two levels whose middle is not 0, or more levels all on one side of 0. For an
        augmentation of :data:`_WITHIN_ONE`, if no numeric column that varies has a level below 0. Mixture blends
        are proportions, and are placed on their simplex instead.
    """
    within_one = augmentation_type in _WITHIN_ONE
    if not (within_one or augmentation_type in _ABOUT_ZERO) or _are_blends(design):
        return
    found = []
    n_varying = 0
    for name in folded or design.columns:  # the factors that are not folded on keep their levels, whatever they are
        if not pd.api.types.is_numeric_dtype(design[name]):
            continue
        levels = np.unique(design[name].dropna().to_numpy(dtype=float).round(9)).tolist()
        if len(levels) < 2:
            continue
        n_varying += 1
        low, high = levels[0], levels[-1]
        uneven = len(levels) == 2 and abs(low + high) / 2 > _OFF_CENTER * (high - low)
        off_center = low >= 0 if within_one else (uneven or low >= 0 or high <= 0)
        if off_center:
            found.append(f"{name} ({', '.join(f'{v:g}' for v in levels[:5])}{', ...' if len(levels) > 5 else ''})")
    if found and not (within_one and len(found) < n_varying):
        places = "chooses runs from -1 to +1" if within_one else "places runs about 0"
        msg = (
            f"{augmentation_type!r} {places}, with 0 the middle of a factor in coded units (-1 to +1), and the "
            f"levels of these columns are not centered on 0: {few_names(found)}. Pass each factor coded as "
            "(value - middle of its range) / (half its range), so that a low of 0 and a high of 1 become -1 and +1. "
            "If the columns are coded so already, and the runs do not reach both ends, pass region= with the "
            "factors' ranges."
        )
        raise ValueError(msg)


#: The augmentations that take a categorical factor. The others place runs between or beyond its levels.
_FOR_LABELS = frozenset({"add_center_points", "foldover", "replicate", "semifold"})

#: The augmentations that fold runs over, and so read ``fold_on``.
_FOLDS = ("foldover", "semifold")


def _fold_factors(
    fold_on: str | list[str] | None, augmentation_type: str, factor_names: list[str]
) -> tuple[str, ...] | None:
    """Return the factors *fold_on* names, None when it names none.

    Raises
    ------
    ValueError
        If *fold_on* is given for an augmentation that folds no runs, names a factor that
        is not in the design or one twice, or names more than one for ``"semifold"``.
    """
    if fold_on is None:
        return None
    if augmentation_type not in _FOLDS:
        raise ValueError(f"fold_on is for 'foldover' and 'semifold' only; got augmentation_type={augmentation_type!r}.")
    names = (fold_on,) if isinstance(fold_on, str) else tuple(fold_on)
    for name in names:
        if name not in factor_names:
            raise ValueError(f"fold_on={name!r} not in factor names: {factor_names}")
    if not names or len(set(names)) != len(names):
        raise ValueError(f"fold_on must name one or more distinct factors; got {fold_on!r}.")
    if augmentation_type == "semifold" and len(names) > 1:
        raise ValueError(f"A semifold folds on one factor; fold_on names {len(names)}: {list(names)}.")
    return names


def _blocks_new_runs(new_runs_block: bool | None, augmentation_type: str, factor_names: list[str]) -> bool:
    """Return whether the new runs go in a block of their own; None means so for ``"upgrade_to_rsm"`` only.

    Raises
    ------
    ValueError
        If *new_runs_block* is True for ``"add_blocks"``, which adds no runs, or for a design
        with a factor named ``Block``, whose column the block would overwrite.
    """
    if new_runs_block is None:
        return augmentation_type == "upgrade_to_rsm" and "Block" not in factor_names
    if new_runs_block and augmentation_type == "add_blocks":
        raise ValueError("add_blocks adds no runs to put in a block; new_runs_block is for the augmentations that do.")
    if new_runs_block and "Block" in factor_names:
        raise ValueError("new_runs_block adds a Block column, and the design has a factor named 'Block'.")
    return bool(new_runs_block)


def _space_filling_method(method: str | None, augmentation_type: str) -> str | None:
    """Return *method*, refusing one given to an augmentation that is not space-filling.

    Raises
    ------
    ValueError
        If *method* is given and *augmentation_type* is not ``"add_runs_space_filling"``.
    """
    if method is not None and augmentation_type != "add_runs_space_filling":
        msg = f"method is for 'add_runs_space_filling' only; got augmentation_type={augmentation_type!r}."
        raise ValueError(msg)
    return method


def augment_design(  # noqa: PLR0913
    existing_design: pd.DataFrame,
    augmentation_type: str,
    target_model: str | None = None,
    n_additional_runs: int | None = None,
    fold_on: str | list[str] | None = None,
    alpha: str | float | None = None,
    generators: list[str] | None = None,
    random_state: int | np.random.Generator | None = 42,
    factor_names: list[str] | None = None,
    hard_limits: list[str] | None = None,
    region: DesignRegion | dict[str, Any] | None = None,
    axial_distance: float | None = None,
    new_runs_block: bool | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    """Extend or modify an existing experimental design.

    Parameters
    ----------
    existing_design : DataFrame
        The current design matrix with factor columns in coded units (-1/+1).
        Levels not centered on 0, such as 0 and 1, are refused by the augmentations that
        place runs about 0 (``"foldover"``, ``"semifold"``, ``"add_center_points"``,
        ``"add_axial_points"`` and ``"upgrade_to_rsm"``), unless *region* gives the ranges.
        A fold with *fold_on* judges the factors it names, and no other. ``"add_runs_optimal"``
        and ``"add_runs_space_filling"``, which choose runs from -1 to +1, refuse a design in
        which no factor has a level below 0.
        Only the factor columns are augmented and returned; see *factor_names*.
        A categorical factor, whose levels are labels, is taken by
        ``"replicate"``, ``"add_center_points"`` (the center runs are spread
        evenly over the settings of the categorical factors in the design, a
        label having no midpoint), ``"foldover"`` and ``"semifold"`` (a fold
        swaps a two-level factor's labels, its low level being the first
        category, or else the first in sorted order); the other augmentations
        raise.
    augmentation_type : str
        One of ``"foldover"``, ``"semifold"``, ``"add_center_points"``,
        ``"add_axial_points"``, ``"add_runs_optimal"``, ``"add_runs_space_filling"``,
        ``"upgrade_to_rsm"``, ``"add_blocks"``, ``"replicate"``.
        ``"add_runs_space_filling"`` adds runs that fill the gaps the existing runs
        leave, with no model in mind (see *method*): for example after a factorial,
        before a Gaussian-process model is fitted. A mixture design, whose runs are
        blends (proportions that sum to 1), takes four of them: ``"add_axial_points"``
        adds its axial check blends, each midway between the centroid of the simplex
        and a vertex, ``"add_center_points"`` adds runs at the centroid,
        ``"add_runs_space_filling"`` fills the simplex the blends span, and
        ``"replicate"`` copies the runs.
    target_model : str or None
        Desired model after augmentation: ``"main_effects"``,
        ``"interactions"``, ``"quadratic"``. ``"add_runs_optimal"`` chooses
        runs for it (default ``"interactions"``); ``"upgrade_to_rsm"`` checks
        that the upgraded design can estimate it (default ``"quadratic"``),
        warning and listing the aliased terms when it cannot.
    n_additional_runs : int or None
        Budget for additional runs, a positive whole number. Interpretation
        depends on the augmentation type (number of center points, number of
        D-optimal or space-filling runs, number of blocks, ...). For ``"upgrade_to_rsm"`` it is
        the number of center runs in the second stage, beside the axial runs;
        the default of ``None`` brings the center runs to five. A regular two-level design
        splits into 2, 4, 8, ... blocks; another count raises. For ``"replicate"``, this is the
        number of complete copies of the existing design that are appended
        (each copy adds ``len(existing_design)`` runs); the default of
        ``None`` becomes 1 complete copy. With a categorical factor, the center runs
        must be a multiple of the settings of the categorical factors, and the default
        is the fewest such that number 3 or more.
    fold_on : str, list[str] or None
        For ``"foldover"``: the factors whose signs the new runs switch; ``None`` folds
        every factor. A defining word with an odd number of them changes sign in the new
        runs and no longer holds; one with an even number survives. Folding one factor of
        a resolution III design separates its main effect and its two-factor interactions
        from the other main effects and two-factor interactions. For ``"semifold"``: the
        one factor to fold on; ``None`` picks the factor in the most of the shortest
        defining words. Any other augmentation raises.
    alpha : str, float, or None
        Axial distance for ``"add_axial_points"`` and ``"upgrade_to_rsm"``.
        String values: ``"rotatable"``, ``"face_centered"``,
        ``"orthogonal"``.  Or a numeric value.
    generators : list[str] or None
        Generator strings from the original design (e.g. ``["D=ABC"]``).
        Needed for meaningful alias analysis in foldover/semifold.
    random_state : int, numpy.random.Generator or None, default 42
        Seeds the exchange's random starts for ``"add_runs_optimal"``, and the sample of
        the region that ``"add_runs_space_filling"`` chooses from; the default keeps the
        result reproducible, and ``None`` draws afresh.
    factor_names : list[str] or None
        The factor columns. ``None`` takes every column except ``RunOrder`` and
        ``Block``, and then refuses a column that does not look like a factor:
        a numeric one all on one side of 0 and beyond [-1, 1], such as a response
        measured on the runs (augmenting it as a factor would add axial runs on it
        or negate it in a foldover), or labels that no two runs share. Name the
        factors to keep other columns out.
    hard_limits : list[str] or None
        The factors whose coded -1 and +1 are limits of the process (see
        ``Factor.hard_limits``): no new run may set them past those levels. With any
        named, ``"add_axial_points"`` and ``"upgrade_to_rsm"`` put their axial runs on
        the faces of the cube (alpha = 1) unless *alpha* is given, and refuse an alpha
        above 1. Every other augmentation keeps its new runs inside -1 to +1 anyway.
    region : DesignRegion, dict or None
        Limits on the settings that every new run keeps to: a region of the design's
        factors (see :class:`~process_improve.experiments.region.DesignRegion`), or its
        dict form, such as ``metadata["region"]`` of the design ``generate_design`` made.
        The region's factors give the coding: their ``low`` and ``high`` are the design's
        -1 and +1. ``"add_runs_optimal"`` and ``"add_runs_space_filling"`` then choose their
        runs among the settings the limits allow, and ``"add_center_points"`` puts the center runs at the region's
        central setting when the center of the box breaks a limit. The ranges are limits
        too, so axial runs sit on the faces of the cube, as with *hard_limits*. Any other
        new run that breaks a limit (a folded run, an axial or center run, a copy) is
        refused, and the message names it and the limit. Existing runs outside the region
        are kept, with a ``UserWarning``.
    axial_distance : float or None
        For ``"add_axial_points"`` on a mixture design only: the proportion r of each other
        component in an axial check blend, which has 1 - (k - 1) r of its own component (Box
        and Draper 2007, Section 16.5). Between 0 (the vertex) and 1/k (the centroid); ``None``
        is 1/(2k), midway. Any other design raises ``ValueError``.
    new_runs_block : bool or None
        True puts the new runs in a block of their own, as runs made later usually are: the
        result gains a ``Block`` column, the existing runs keeping their blocks (block 1
        without one). The explanation then names the terms of the model (``target_model``, or
        else the largest of the full quadratic, when a factor takes three or more levels, the
        two-factor interactions and the main effects that leaves the runs a degree of freedom)
        that the blocks are confounded with, warning when one cannot be told apart
        from a shift between blocks: center runs alone in a block, for instance, take the
        curvature with them. For ``"foldover"`` and ``"semifold"`` with *generators*, it also
        names the defining words confounded with the block. ``"add_runs_optimal"`` then
        chooses its runs with the block effects in the model. ``None`` is True for
        ``"upgrade_to_rsm"``, whose two stages are run at different times, and False for the
        others. ``"add_blocks"``, which adds no runs, refuses True.
    method : str or None
        For ``"add_runs_space_filling"`` only: how the new runs are placed. ``"maximin"``
        (the default) makes the smallest distance from a new run to any other run, new or
        existing, as large as it can (Johnson, Moore and Ylvisaker 1990). ``"maxpro"``
        minimizes the maximum projection criterion of Joseph, Gul and Ba (2015) over the
        pairs of runs that hold a new one: the new runs then avoid the levels the existing
        runs use, in every factor, so the runs stay apart when only some factors matter.
        Distances are in coded units, or proportions for blends. The runs lie in the box
        of coded -1 to +1, in *region* when one is given, or for blends in the simplex they
        span. Any other augmentation raises.

    Returns
    -------
    dict[str, Any]
        Keys include ``"augmented_design"`` (list of dicts),
        ``"new_runs"`` (list of dicts), ``"n_runs_before"``,
        ``"n_runs_after"``, ``"explanation"`` (narrative),
        ``"before_metrics"``, ``"after_metrics"``, and
        augmentation-specific keys (a foldover's ``"fold_on"`` lists the factors
        folded). With a *region*, ``"existing_runs_outside_region"`` lists the index
        labels of the existing runs outside it. With *new_runs_block*, every run
        carries its ``"Block"``. ``"add_runs_space_filling"`` adds ``"method"``,
        ``"min_distance"`` (the smallest distance from a new run to any other run) and,
        for ``"maxpro"``, ``"maxpro_criterion"`` (over the pairs that hold a new run).

    Raises
    ------
    ValueError
        If *augmentation_type* is unknown, if required parameters are missing
        for the requested augmentation, if a column would be treated as a
        factor without looking like one (see *factor_names*), if a factor's levels
        are not centered on 0 (see *existing_design*), if *hard_limits*
        names a column that is not a factor, if *fold_on* is given for an
        augmentation that folds no runs, names a factor twice or one that is not in
        the design, or names more than one for ``"semifold"``, if *new_runs_block*
        is True for ``"add_blocks"`` or for a design with a factor named ``Block``,
        if *method* is given for an augmentation other than ``"add_runs_space_filling"``
        or is not one of its two,
        if a categorical factor is given to an augmentation that does not take one,
        is folded with other than two levels, or has center runs that do not spread
        evenly over its levels, if axial runs would pass a hard
        limit, if *region* does not hold exactly the design's numeric factors or
        leaves no setting, or if a new run would break one of its limits. For a
        mixture design, also if the augmentation is not one of the four it takes,
        if *alpha* is given for its axial points, or if its blends do not reach
        every vertex of the simplex they span (the region is then not a simplex).

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments.augment import augment_design
    >>> design = pd.DataFrame({
    ...     "A": [-1, 1, -1, 1, -1, 1, -1, 1],
    ...     "B": [-1, -1, 1, 1, -1, -1, 1, 1],
    ...     "C": [-1, -1, -1, -1, 1, 1, 1, 1],
    ... })
    >>> result = augment_design(design, "add_center_points", n_additional_runs=3)
    >>> result["n_runs_after"]
    11
    """
    if augmentation_type not in _AUGMENT_REGISTRY:
        available = sorted(_AUGMENT_REGISTRY.keys())
        raise ValueError(f"Unknown augmentation_type={augmentation_type!r}. Choose from: {', '.join(available)}.")

    if n_additional_runs is not None and (
        isinstance(n_additional_runs, bool) or int(n_additional_runs) != n_additional_runs or n_additional_runs < 1
    ):
        msg = (
            f"n_additional_runs must be a positive whole number (runs, center points, copies or blocks); "
            f"got {n_additional_runs!r}."
        )
        raise ValueError(msg)
    factor_names = _resolve_factor_names(existing_design, factor_names)
    if augmentation_type not in _FOR_BLENDS and _are_blends(existing_design[factor_names]):
        msg = (
            f"augmentation_type={augmentation_type!r} is for factors in coded units, and the runs are mixture "
            "blends (the proportions of each run sum to 1). A mixture design takes 'add_axial_points' (its axial "
            "check blends), 'add_center_points' (its centroid), 'add_runs_space_filling' (blends that fill the "
            "gaps) or 'replicate'. For more blends chosen for a model "
            "beside these, pass them to generate_design(..., design_type='d_optimal', fixed_runs=...)."
        )
        raise ValueError(msg)
    categorical = _categorical(existing_design, factor_names)
    if categorical and augmentation_type not in _FOR_LABELS:
        msg = (
            f"augmentation_type={augmentation_type!r} needs numeric factors, and {categorical} are categorical. "
            f"{', '.join(map(repr, sorted(_FOR_LABELS)))} take categorical factors; for new runs chosen for a model, "
            "pass the runs to generate_design(..., design_type='d_optimal', fixed_runs=...)."
        )
        raise ValueError(msg)
    folded = _fold_factors(fold_on, augmentation_type, factor_names)
    if region is None:  # a region's ranges say what the design's -1 and +1 are
        _refuse_off_center(existing_design[factor_names], augmentation_type, folded)
    if axial_distance is not None and augmentation_type != "add_axial_points":
        msg = f"axial_distance is for 'add_axial_points' only; got augmentation_type={augmentation_type!r}."
        raise ValueError(msg)
    unknown = sorted(set(hard_limits or []) - set(factor_names))
    if unknown:
        raise ValueError(
            f"hard_limits names {few_names(unknown)}, which are not factors of the design: {few_names(factor_names)}."
        )
    checked = _checked_region(region, factor_names)
    limited = set(hard_limits or []) | (set(factor_names) if checked is not None else set())  # the region's box

    ctx = _AugmentContext(
        existing_design=existing_design,
        factor_names=factor_names,
        augmentation_type=augmentation_type,
        target_model=target_model,
        n_additional_runs=n_additional_runs,
        fold_on=folded,
        alpha=alpha,
        generators=generators,
        random_state=random_state,
        hard_limits=tuple(n for n in factor_names if n in limited),
        region=checked,
        axial_distance=axial_distance,
        new_runs_block=_blocks_new_runs(new_runs_block, augmentation_type, factor_names),
        method=_space_filling_method(method, augmentation_type),
    )

    outside = _existing_outside(ctx)
    result = _AUGMENT_REGISTRY[augmentation_type](ctx)
    _refuse_runs_outside(ctx, result.get("new_runs") or [])
    if ctx.new_runs_block:
        _block_new_runs(ctx, result)
    if checked is not None:
        result["existing_runs_outside_region"] = outside
    return result
