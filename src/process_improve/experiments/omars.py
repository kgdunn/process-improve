# (c) Kevin Dunn, 2010-2026. MIT License.

"""Analysis of data from OMARS designs (orthogonal minimally aliased response surface).

OMARS designs are three-level response surface designs in which the main
effects are mutually orthogonal and orthogonal to the second-order effects,
while the second-order effects (two-factor interactions and quadratic terms)
are only *minimally* aliased with one another.  This orthogonality structure
permits a staged analysis that first resolves the main effects and then,
using a pooled estimate of the error variance, searches the second-order
space for the small number of active interaction and quadratic terms.

:func:`analyze_omars` implements that staged protocol.  It does not require
the design to have been produced by any particular generator, but the protocol
is valid only for a design with the OMARS structure: main effects that are
balanced, mutually orthogonal, and orthogonal to every second-order term. The
main effects are estimated without adjusting for the second-order terms, and
the pooled error and the second-order projection both rely on that
orthogonality, so on any other design (a three-level design with runs missing,
a Plackett-Burman design) a pure quadratic effect leaks into the main-effect
tests. :func:`analyze_omars` checks the structure and warns when it is absent.

The procedure, summarized:

1. Code each factor to the ``[-1, +1]`` range and center the response.
2. Estimate the error variance from the residuals of the full second-order
   model (intercept + main effects + all quadratics and interactions).
3. Test the main effects with t-tests at ``alpha_main`` and split them into
   active and inactive sets. A design that leaves step 2 no degrees of freedom
   is analysed by the size of its main effects instead (see below).
4. Pool the inactive main effects back into the error estimate, increasing
   the error degrees of freedom and (usually) sharpening the variance.
5. Gate the second-order space with an overall F-test at
   ``alpha_second_overall``.
6. If the gate passes, build a candidate set of second-order terms subject to
   the requested heredity rules, then run a best-subset search, adding terms
   until the residual second-order variation is no longer significant at
   ``alpha_second_subset``. The search is exhaustive at every subset size with
   at most 200,000 subsets; past that it continues by a beam search refined by
   sequential replacement, so a design with many factors finishes in seconds
   rather than hours.

The F-tests of steps 5 and 6 hold their level in the analyses where every main
effect kept out of the pooled error is real: given that every other main effect
was pooled, the pooled sum of squares is independent of what was pooled (Basu's
theorem), so it is the error estimate it is taken for. A main effect found
active by chance is different. It is found when the error estimate of step 2
happens to be too small, and then the second-order tests, which divide by that
estimate, reject several times more often than their level. Over all analyses
of pure noise the tests therefore reject more often than their level: in 11%,
17% and 27% at levels of 0.05, 0.10 and 0.20, for a 17-run definitive screening
design of six factors with ``alpha_main=0.05``, and in 22%, 31% and 44% with
``alpha_main=0.20``. ``second_order_p_values="simulated"`` replaces each
p-value by the fraction of analyses of pure noise, run in the same stages, whose
p-value is at most the one found. Those tests reject pure noise at their level,
and reject less often than their level when main effects are active.

A design can leave no degrees of freedom for error: a definitive screening
design with no fake factor and one center run, which is the default for an even
number of factors. Step 2 then has nothing to estimate, and two things stand in
for the error (Jones and Nachtsheim, 2017, Section 3.2, with the changes named
below). The smaller main effects do, when few main effects are active. The
second-order space does, when no second-order effect is active; one that is
active makes its mean square too large, so a test against it rejects less often
than its level, never more. Steps 2 to 4 become:

a. A test that no main effect is active, at ``alpha_main``: the main effects
   together against the second-order space by an F-test, and the smallest
   p-value of rule c against what it is in analyses of pure noise, each at half
   the level. When neither rejects, no main effect is active. The paper has no
   such test: its rule c finds at least one main effect in every analysis, and
   about half of them in pure noise.
b. A test that every main effect is active: the smallest main effect against the
   mean square that forward selection of half of the second-order space's
   degrees of freedom leaves. The paper refers the ratio to an F distribution.
   The selection fits noise, so that mean square is far below the error
   variance, and at a level of 0.05 the F distribution rejects in 34%, 61%, 71%
   and 77% of the analyses in which one main effect is not active (designs of 9,
   13, 17 and 21 runs). Here the ratio is referred to analyses of pure noise on
   the design itself.
c. Otherwise the main effects are put in order of size, and two rules each say
   how many of the largest are active; the larger count is taken. The paper's
   rule tests the ``i`` largest against the others by an F-test, for every
   ``i``, and takes the count with the smallest p-value. It cannot tell main
   effects of one size from noise, so each main effect is also tested against
   the second-order space, with Holm's correction for their number.
d. The main effects not found active are the error estimate of steps 5 and 6.
   When every main effect is active, nothing is left to estimate the error, and
   the second-order terms are not tested.

Test b and the tests against the second-order space of rule c can each find the
one main effect that is not active, so each runs at half of ``alpha_main``.

What this analysis does, with ``alpha_main=0.05``, on designs of 13 and 17 runs
with active effects of two standard deviations and more: pure noise gives a main
effect in 5% of its analyses; a main effect that is not active is found in 3% to
6% of analyses when others are active; an active main effect is found in 94% or
more when no second-order effect is active, and less often when some are (45%
with three main effects and two second-order effects at 13 runs, 92% at 17
runs). The error estimate of rule d is made of the main effects found the
smallest, so it is too small on average, and no simulated p-value corrects it:
with no second-order effect active, steps 5 and 6 find one in 17% to 35% of
analyses at their default level of 20%. A design with error degrees of freedom
gives each main effect a t-test that second-order effects do not weaken; add
center runs or fake factors where the budget allows.

A design run in blocks carries a difference between its blocks, which is neither
error nor a second-order effect. The blocks are fitted as a fixed effect: they
are part of the full model of step 2, so a block difference is not counted as
error, and the second-order space of steps 5 and 6 is what the second-order terms
add beside the blocks, so a block difference is not found as an interaction or a
square. That needs main effects orthogonal to the blocks, as a blocked definitive
screening design has (Jones and Nachtsheim, 2016).

References
----------
The staged analysis generalizes the design-based model-selection approach for
definitive screening designs to the wider OMARS family.  This is an independent
implementation of that published methodology.

* Jones, B. and Nachtsheim, C. J. (2016). "Blocking Schemes for Definitive
  Screening Designs." Technometrics 58(1), 74-83.
* Jones, B. and Nachtsheim, C. J. (2017). "Effective Design-Based Model
  Selection for Definitive Screening Designs." Technometrics 59(3), 319-329.
* Ismail Hameed, M. S., Nunez Ares, J. and Goos, P. (2023). "Analysis of data
  from orthogonal minimally aliased response surface designs." Journal of
  Quality Technology 55(3).
* Nunez Ares, J. and Goos, P. (2020). "Enumeration and Multicriteria Selection
  of Orthogonal Minimally Aliased Response Surface Designs." Technometrics
  62(1), 21-36.
"""

from __future__ import annotations

import functools
import heapq
import itertools
import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from process_improve._linalg import DEFAULT_RTOL
from process_improve._warnings import user_stacklevel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

# Quadratic-heredity options.
_Q_HEREDITY = ("none", "strong")
# Interaction-heredity options.
_I_HEREDITY = ("none", "weak", "strong")
#: The column of a design that holds each run's block, as the rest of the package names it.
_BLOCK = "Block"
#: Most subsets the exhaustive search fits, counted over all the sizes it searches that way (a few seconds of
#: least squares); the beam then fits its own subsets at each larger size.
#: A 10-factor design with no heredity has 55 candidates and C(55, 6) = 29 million subsets of six, which is
#: hours; 20 candidates have about a million subsets of all sizes, though no size alone has more than 200,000.
_EXHAUSTIVE_SUBSETS = 200_000
#: How many of the best subsets of one size the search extends to the next, once it is past exhaustive.
_BEAM = 100
#: Where the p-values of the second-order tests come from: the F distribution, or analyses of noise.
_SECOND_ORDER_P_VALUES = ("f", "simulated")
#: Analyses of noise behind a simulated p-value.
_NULL_DRAWS = 100_000
#: Analyses of noise behind the test that every main effect is active, each with a forward selection; and
#: how many of them are run at a time.
_EVERY_ACTIVE_DRAWS, _EVERY_ACTIVE_CHUNK = 20_000, 2_000
#: A sum of squares below this fraction of the response's is rounding error: it holds no estimate of the error.
_NO_VARIATION = 1e-12


@dataclass
class OmarsResult:
    """Container returned by :func:`analyze_omars`.

    Attributes
    ----------
    success : bool
        ``False`` when the design cannot support the analysis, and
        ``details["reason"]`` says why: the full second-order model fits the
        response exactly; or it leaves no error degrees of freedom and the
        design lacks the OMARS structure, has one factor, or
        ``second_order_p_values="simulated"`` was asked for.  All other fields
        are only meaningful when ``success`` is ``True``.
    initial_error_df : int
        Error degrees of freedom from the full second-order model (step 2).
        Zero for a design analysed by the size of its main effects.
    initial_rmse : float
        Square root of the initial error-variance estimate (step 2).  ``nan``
        when ``initial_error_df`` is zero.
    active_main_effects : list[str]
        Factor names declared active by the main-effect t-tests (step 3),
        including any forced in via ``force_main_effects``.
    forced_main_effects : list[str]
        Factor names that were forced active despite being statistically
        inactive.
    main_effect_p_values : dict[str, float]
        Two-sided p-value for each factor's main effect.  When
        ``initial_error_df`` is zero it is the p-value of the main effect
        against the second-order space, with Holm's correction, doubled, and
        not below ``details["no_main_effect_p_value"]``: a main effect at or
        below ``alpha_main`` is active.  One found by its size alone, or by the
        test that every main effect is active, is active with a larger value.
    updated_error_df : int
        Error degrees of freedom after pooling inactive main effects (step 4).
        Zero when ``initial_error_df`` is zero and the second-order terms were
        not tested.
    updated_rmse : float
        Square root of the pooled error-variance estimate (step 4).
    second_order_overall_p_value : float
        p-value of the overall second-order F-gate (step 5), from the F
        distribution or simulated, as ``details["second_order_p_values"]``
        says.  ``nan`` when the analysis was main-effects only.
    active_interactions : list[str]
        Two-factor interaction terms declared active, labeled ``"A:B"``.
    active_quadratics : list[str]
        Quadratic terms declared active, labeled ``"A^2"``.
    final_p_value : float
        p-value of the final (failed) F-test that terminated the subset search,
        of the same kind as ``second_order_overall_p_value``.  ``nan`` when the
        second-order gate did not open.
    subset_limit : int
        Maximum number of second-order terms the subset search was allowed to
        consider.
    subset_limit_reason : str
        Human-readable explanation of how ``subset_limit`` was chosen.
    details : dict[str, Any]
        Additional diagnostic values (term ranks, candidate counts, ...).
        ``details["subset_search"]`` says whether every subset size the search
        reached was searched exhaustively, or from which size it continued by
        a beam search refined by sequential replacement.
        When ``initial_error_df`` is zero, ``details`` also holds
        ``main_effect_test`` (which analysis was run),
        ``no_main_effect_p_value`` (the test that no main effect is active),
        ``largest_first_p_values`` (the F-test of the ``i`` largest main effects
        against the others, for each ``i``) and, when that test rejected,
        ``found_by_size`` and ``found_against_second_order`` (the main effects
        each rule found) and ``every_main_effect_p_value`` (the test that every
        main effect is active, doubled).  ``details["second_order"]`` says why
        the second-order terms were not tested, when they were not.
    """

    success: bool = False
    initial_error_df: int = 0
    initial_rmse: float = float("nan")
    active_main_effects: list[str] = field(default_factory=list)
    forced_main_effects: list[str] = field(default_factory=list)
    main_effect_p_values: dict[str, float] = field(default_factory=dict)
    updated_error_df: int = 0
    updated_rmse: float = float("nan")
    second_order_overall_p_value: float = float("nan")
    active_interactions: list[str] = field(default_factory=list)
    active_quadratics: list[str] = field(default_factory=list)
    final_p_value: float = float("nan")
    subset_limit: int = 0
    subset_limit_reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _code_design(matrix: np.ndarray) -> np.ndarray:
    """Code each column to the ``[-1, +1]`` range from its own min and max.

    A column with levels ``{lo, mid, hi}`` is mapped with center
    ``(hi + lo) / 2`` and half-range ``(hi - lo) / 2`` so that the extreme
    levels become ``-1`` and ``+1`` and any symmetric middle level becomes
    ``0``. A value that is one of the three but for rounding is made it: the arithmetic
    leaves most pairs of levels in real units, 1.2 and 1.4 say, a last digit away from
    ``-1`` or ``+1``, and a factor of two levels was then taken for one with a middle level.
    """
    coded = np.empty_like(matrix, dtype=float)
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        hi, lo = col.max(), col.min()
        half = (hi - lo) / 2.0
        if half == 0:
            msg = f"Factor column {j} is constant; it has no range to code."
            raise ValueError(msg)
        values = (col - (hi + lo) / 2.0) / half
        nearest = np.round(values)
        # Rounding beside the range, which is 2 here, or in the last digits of the levels as they were given.
        tolerance = max(2 * DEFAULT_RTOL, 8 * np.finfo(float).eps * max(abs(hi), abs(lo)) / half)
        coded[:, j] = np.where(np.abs(values - nearest) <= tolerance, nearest, values)
    return coded


def _orthogonality(
    coded: np.ndarray, full_so: np.ndarray, block_columns: np.ndarray | None = None, tol: float = 1e-8
) -> dict[str, bool]:
    """Check the structure the staged analysis relies on, for the coded design.

    Returns whether the main effects are balanced (each column sums to zero), mutually
    orthogonal, and orthogonal to every (centered) second-order column; and, for a design
    in blocks, whether they are orthogonal to the (centered) block columns.
    """
    n_runs = coded.shape[0]
    scale = tol * n_runs
    cross = coded.T @ coded
    structure = {
        "main_effects_balanced": bool(np.all(np.abs(coded.sum(axis=0)) <= scale)),
        "main_effects_orthogonal": bool(np.all(np.abs(cross - np.diag(np.diag(cross))) <= scale)),
        "main_effects_clear_of_second_order": bool(np.all(np.abs(coded.T @ full_so) <= scale))
        if full_so.shape[1]
        else True,
    }
    if block_columns is not None and block_columns.shape[1]:
        structure["main_effects_clear_of_blocks"] = bool(np.all(np.abs(coded.T @ block_columns) <= scale))
    return structure


def _block_columns(blocks: object, n_runs: int) -> np.ndarray:
    """Return the centered indicator columns of the blocks, all but the first block's.

    One block, like no blocks, gives no column.
    """
    labels = np.asarray(blocks).reshape(-1)
    if labels.shape[0] != n_runs:
        msg = f"blocks has {labels.shape[0]} values but the design has {n_runs} runs."
        raise ValueError(msg)
    if pd.isna(labels).any():
        msg = "blocks must not contain missing values."
        raise ValueError(msg)
    levels = pd.unique(labels)
    if len(levels) < 2:
        return np.empty((n_runs, 0))
    columns = np.column_stack([labels == level for level in levels[1:]]).astype(float)
    return columns - columns.mean(axis=0)


def _validate_options(
    alphas: dict[str, float],
    max_subset_terms: int | None,
    quadratic_heredity: str,
    interaction_heredity: str,
    second_order_p_values: str,
) -> None:
    """Raise ``ValueError`` for an option outside its range."""
    for name, value in alphas.items():
        if not 0.0 < value < 1.0:
            msg = f"{name} must lie strictly between 0 and 1 (for 5% pass 0.05), got {value!r}."
            raise ValueError(msg)
    if max_subset_terms is not None and max_subset_terms < 0:
        msg = f"max_subset_terms must be zero or more, or None to let the routine choose; got {max_subset_terms!r}."
        raise ValueError(msg)
    if quadratic_heredity not in _Q_HEREDITY:
        msg = f"quadratic_heredity must be one of {_Q_HEREDITY}, got {quadratic_heredity!r}."
        raise ValueError(msg)
    if interaction_heredity not in _I_HEREDITY:
        msg = f"interaction_heredity must be one of {_I_HEREDITY}, got {interaction_heredity!r}."
        raise ValueError(msg)
    if second_order_p_values not in _SECOND_ORDER_P_VALUES:
        msg = f"second_order_p_values must be one of {_SECOND_ORDER_P_VALUES}, got {second_order_p_values!r}."
        raise ValueError(msg)


def _canonical_drop_labels(effects_to_drop: list[str], names: list[str]) -> set[str]:
    """Check ``effects_to_drop`` against every second-order label of the design's factors.

    Quadratics are ``"A^2"``; an interaction may be given in either order (``"B:A"`` is
    ``"A:B"``) and is returned in the design's column order. A label naming no
    second-order term of these factors raises ``ValueError``, whatever the data.
    """
    position = {name: j for j, name in enumerate(names)}
    canonical: set[str] = set()
    unknown: list[str] = []
    for label in effects_to_drop:
        if label.endswith("^2") and label[:-2] in position:
            canonical.add(label)
            continue
        parts = label.split(":")
        if len(parts) == 2 and all(p in position for p in parts) and parts[0] != parts[1]:
            first, second = sorted(parts, key=position.__getitem__)
            canonical.add(f"{first}:{second}")
            continue
        unknown.append(label)
    if unknown:
        msg = (
            f"effects_to_drop names unknown second-order terms {unknown}; use 'A^2' for a quadratic and "
            f"'A:B' for an interaction, over the factors {names}."
        )
        raise ValueError(msg)
    return canonical


def _hat(matrix: np.ndarray) -> np.ndarray:
    """Orthogonal projection (hat) matrix onto the column space of ``matrix``."""
    return matrix @ np.linalg.pinv(matrix.T @ matrix) @ matrix.T


def _quadratic_columns(coded: np.ndarray) -> list[int]:
    """Return indices of columns carrying a third (middle) level, i.e. quadratic-capable."""
    return [j for j in range(coded.shape[1]) if np.any(np.abs(coded[:, j]) != 1)]


def _full_second_order(coded: np.ndarray, quad_cols: list[int]) -> np.ndarray:
    """Return the centered matrix of all quadratic and two-factor interaction columns."""
    n_runs, n_factors = coded.shape
    quad_blocks = [(coded[:, j] ** 2).reshape(n_runs, 1) for j in quad_cols]
    inter_blocks = [
        (coded[:, a] * coded[:, b]).reshape(n_runs, 1) for a, b in itertools.combinations(range(n_factors), 2)
    ]
    blocks = quad_blocks + inter_blocks
    if not blocks:
        return np.empty((n_runs, 0))
    full = np.hstack(blocks)
    return full - full.mean(axis=0)


def _has_omars_structure(matrix: np.ndarray) -> bool:
    """Say whether a design (one column per factor) has every part of the structure the staged analysis needs."""
    coded = _code_design(matrix)
    return all(_orthogonality(coded, _full_second_order(coded, _quadratic_columns(coded))).values())


def _heredity_candidates(
    coded: np.ndarray,
    names: list[str],
    quad_cols: list[int],
    active_idx: list[int],
    inactive_idx: list[int],
    q_heredity: str,
    i_heredity: str,
) -> tuple[np.ndarray, list[str]]:
    """Build the centered candidate second-order matrix under heredity rules.

    Returns the matrix of candidate columns and the matching list of effect
    labels (``"A^2"`` for quadratics, ``"A:B"`` for interactions).
    """
    n_runs, n_factors = coded.shape
    columns: list[np.ndarray] = []
    labels: list[str] = []

    quad_set = set(quad_cols)
    # When no main effects are active the heredity rules cannot bite.
    if not active_idx:
        q_heredity, i_heredity = "none", "none"

    # Quadratic candidates.
    quad_candidates = [j for j in active_idx if j in quad_set] if q_heredity == "strong" else list(quad_cols)
    for j in quad_candidates:
        columns.append((coded[:, j] ** 2).reshape(n_runs, 1))
        labels.append(f"{names[j]}^2")

    # Interaction candidates.
    if i_heredity == "strong":
        pairs = list(itertools.combinations(sorted(active_idx), 2))
    elif i_heredity == "weak":
        pairs = list(itertools.combinations(sorted(active_idx), 2))
        pairs += [(min(a, b), max(a, b)) for a in active_idx for b in inactive_idx]
    else:
        pairs = list(itertools.combinations(range(n_factors), 2))
    for a, b in pairs:
        columns.append((coded[:, a] * coded[:, b]).reshape(n_runs, 1))
        labels.append(f"{names[a]}:{names[b]}")

    if not columns:
        return np.empty((n_runs, 0)), []

    candidate = np.hstack(columns)
    candidate = candidate - candidate.mean(axis=0)
    return candidate, labels


def _subset_limit(
    n_runs: int,
    n_factors: int,
    full_so_rank: int,
    candidate_rank: int,
    n_candidates: int,
    user_limit: int | None,
) -> tuple[int, str]:
    """Decide how many second-order terms the subset search may consider."""
    total_so_terms = n_factors * (n_factors + 1) // 2
    if user_limit is not None:
        limit = min(user_limit, candidate_rank)
        return limit, f"user specified ({user_limit})"
    if total_so_terms == full_so_rank:
        return full_so_rank, "all second-order terms are jointly estimable"
    n_by_4 = n_runs // 4
    if n_candidates <= full_so_rank or candidate_rank <= n_by_4:
        return candidate_rank, "maximum jointly estimable second-order terms"
    return n_by_4, "run size divided by four"


@functools.lru_cache(maxsize=64)
def _noise_p_values(error_df: int, n_tested: int, alpha_main: float, numerator_df: int) -> np.ndarray:
    """Return, sorted, the F-test p-value of a second-order test in each of many analyses of pure noise.

    In a design with the OMARS structure the pieces of an analysis are independent: the error sum
    of squares, the contrast of each main effect, and the sum of squares of the second-order
    space. So each analysis is run on its pieces, not on responses: the ``n_tested`` main effects
    are tested at ``alpha_main`` against the error, the ones found inactive are pooled into it,
    and ``numerator_df`` degrees of freedom of noise are compared with the pooled variance.
    """
    from scipy.stats import f as f_dist  # noqa: PLC0415 - local import keeps scipy optional
    from scipy.stats import t as t_dist  # noqa: PLC0415

    # Fixed draw: the reference distribution of the p-value of a second-order test.
    rng = np.random.default_rng([error_df, n_tested, numerator_df])
    error_ss = rng.chisquare(error_df, _NULL_DRAWS)
    contrasts = rng.standard_normal((_NULL_DRAWS, n_tested))
    t_crit = t_dist.ppf(1 - alpha_main / 2, error_df)
    pooled = np.abs(contrasts) < t_crit * np.sqrt(error_ss / error_df)[:, None]
    pooled_df = error_df + pooled.sum(axis=1)
    pooled_variance = (error_ss + (contrasts**2 * pooled).sum(axis=1)) / pooled_df
    f_stat = rng.chisquare(numerator_df, _NULL_DRAWS) / numerator_df / pooled_variance
    return np.sort(f_dist.sf(f_stat, numerator_df, pooled_df))


def _residual_ss(design: np.ndarray, response: np.ndarray) -> float:
    """Residual sum of squares of ``response`` regressed on ``design``."""
    beta, _, _, _ = np.linalg.lstsq(design, response, rcond=None)
    residual = response - design @ beta
    return float((residual.T @ residual).item())


def _best_subset_search(
    candidate: np.ndarray,
    labels: list[str],
    cy_second: np.ndarray,
    p_value: Callable[[float, int], float],
    full_so_rank: int,
    limit: int,
    alpha: float,
) -> tuple[list[str], float, int]:
    """Best-subset search over the second-order candidates.

    Grows the subset one term at a time, keeping the lowest-RSS subset of the
    current size, and stops once the residual second-order variation is no
    longer significant at ``alpha`` (or the candidates are exhausted);
    ``p_value`` tests a residual sum of squares on its degrees of freedom. A size
    is searched exhaustively while the subsets of it and of every smaller size
    number at most :data:`_EXHAUSTIVE_SUBSETS`. A larger size is searched by a
    beam: every one-term extension of the :data:`_BEAM` best subsets of the size
    before, the best of which is then refined by :func:`_swap_terms`. Returns
    the active labels, the p-value of the terminating F-test, and the largest
    size searched exhaustively.
    """
    n_runs, n_candidates = candidate.shape
    intercept = np.ones((n_runs, 1))

    def rss(combo: tuple[int, ...]) -> float:
        return _residual_ss(np.hstack((intercept, candidate[:, combo])), cy_second)

    beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    best_combo: tuple[int, ...] = ()
    final_p_value = float("nan")
    exhaustive_to = 0
    subsets_so_far = 0

    for size in range(1, limit + 1):
        subsets_so_far += math.comb(n_candidates, size)
        if subsets_so_far <= _EXHAUSTIVE_SUBSETS:
            exhaustive_to = size
            subsets: Iterable[tuple[int, ...]] = itertools.combinations(range(n_candidates), size)
        else:
            subsets = sorted({tuple(sorted((*s, j))) for _, s in beam for j in range(n_candidates) if j not in s})
        # Ties go to the subset first in lexicographic order, the one a plain scan would keep.
        beam = heapq.nsmallest(_BEAM, ((rss(combo), combo) for combo in subsets))
        best_rss, best_combo = beam[0]
        if size > exhaustive_to:
            best_rss, best_combo = _swap_terms(rss, n_candidates, best_rss, best_combo)
            beam.insert(0, (best_rss, best_combo))

        df_left = full_so_rank - size
        if df_left <= 0:
            break
        final_p_value = p_value(best_rss, df_left)
        if size == n_candidates or final_p_value > alpha:
            break

    active = [labels[i] for i in best_combo]
    return active, final_p_value, exhaustive_to


def _swap_terms(
    rss: Callable[[tuple[int, ...]], float], n_candidates: int, best_rss: float, best: tuple[int, ...]
) -> tuple[float, tuple[int, ...]]:
    """Refine a subset by sequential replacement, and return its RSS and the subset.

    Makes the best single swap of a term in the subset for one outside it, until
    no swap lowers the RSS (Miller, *Subset Selection in Regression*).
    """
    while True:
        swaps = [(*best[:i], j, *best[i + 1 :]) for i in range(len(best)) for j in range(n_candidates) if j not in best]
        trial_rss, trial = min(((rss(t), tuple(sorted(t))) for t in swaps), default=(np.inf, best))
        if not trial_rss < best_rss * (1 - 1e-12):  # only a strict drop counts, so ties cannot cycle
            return best_rss, best
        best_rss, best = trial_rss, trial


def _basis(columns: np.ndarray, nothing: float) -> np.ndarray:
    """Return an orthonormal basis of the columns' space, one vector in each column.

    Built from the columns in their order (Gram-Schmidt, each vector cleared twice), not from a
    decomposition that is free to turn the basis: the analyses of noise drawn in it are then the same
    on every platform. What is left of a column once it is cleared of the columns before it adds a
    vector when it is longer than ``nothing``.
    """
    vectors: list[np.ndarray] = []
    for column in columns.T:
        rest = column.astype(float)
        for _ in range(2):
            for vector in vectors:
                rest = rest - (vector @ rest) * vector
        if np.linalg.norm(rest) > nothing:
            vectors.append(rest / np.linalg.norm(rest))
    return np.column_stack(vectors) if vectors else np.empty((columns.shape[0], 0))


def _largest_first_log_p_values(squares: np.ndarray) -> np.ndarray:
    """Test the largest main effects against the others, for each count of them.

    ``squares`` holds the sum of squares of each main effect, the largest first, one analysis in each
    row. Entry ``i - 1`` of the result is the logarithm of the p-value of the F-test of the ``i``
    largest against the ``m - i`` others, for ``i`` from 1 to ``m - 1`` (Jones and Nachtsheim, 2017,
    Section 3.2). The effects were put in order of size first, so none of these is the p-value of a
    test at its level; :func:`_noise_smallest_p_values` gives what the smallest of them is in noise.
    The logarithm keeps apart the p-values of very large effects, which are all zero as numbers.
    """
    from scipy.stats import f as f_dist  # noqa: PLC0415 - local import keeps scipy optional

    n_main = squares.shape[-1]
    count = np.arange(1, n_main)
    larger = np.cumsum(squares, axis=-1)[..., :-1]
    smaller = np.cumsum(squares[..., ::-1], axis=-1)[..., ::-1][..., 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (larger / count) / (smaller / (n_main - count))
    return np.nan_to_num(f_dist.logsf(ratio, count, n_main - count), nan=0.0, neginf=-np.inf)


@functools.lru_cache(maxsize=32)
def _noise_smallest_p_values(n_main: int) -> np.ndarray:
    """Return, sorted, the smallest of :func:`_largest_first_log_p_values` in each of many analyses of pure noise.

    It depends on the number of main effects alone: they are independent and have one variance.
    """
    # Fixed draw: the reference distribution of the smallest p-value.
    rng = np.random.default_rng([n_main, _NULL_DRAWS])
    squares = -np.sort(-(rng.standard_normal((_NULL_DRAWS, n_main)) ** 2), axis=1)
    return np.sort(_largest_first_log_p_values(squares).min(axis=1))


def _forward_residual_ss(terms: np.ndarray, responses: np.ndarray, n_terms: int) -> np.ndarray:
    """Return the residual sum of squares of each response after ``n_terms`` steps of forward selection.

    ``terms`` holds one second-order term in each row and ``responses`` one response in each row, both
    as coordinates in an orthonormal basis of the second-order space. Each step takes the term that
    lowers the residual sum of squares the most.
    """
    rows = np.arange(responses.shape[0])
    left = np.broadcast_to(terms, (len(rows), *terms.shape)).copy()
    residual = responses.astype(float)
    used_up = 1e-10 * float((terms**2).sum(axis=1).max(initial=0.0))
    for _ in range(n_terms):
        length = (left**2).sum(axis=2)
        gain = np.einsum("npc,nc->np", left, residual) ** 2 / np.maximum(length, used_up)
        best = np.where(length > used_up, gain, -1.0).argmax(axis=1)
        unit = left[rows, best] / np.sqrt(np.maximum(length[rows, best], used_up))[:, None]
        residual -= (residual * unit).sum(axis=1, keepdims=True) * unit
        left -= np.einsum("npc,nc->np", left, unit)[:, :, None] * unit[:, None, :]
    return (residual**2).sum(axis=1)


@functools.lru_cache(maxsize=8)
def _noise_every_active(terms: bytes, n_dims: int, n_terms: int) -> np.ndarray:
    """Return, sorted, the statistic of the test that every main effect is active, in analyses of pure noise.

    The statistic is one main effect's sum of squares over the mean square that ``n_terms`` steps of
    forward selection leave in the second-order space (:func:`_main_effects_without_error`). The
    selection fits noise, so that mean square is far below the error variance (a twenty-fifth of it
    for a 13-run definitive screening design) and the statistic is nowhere near an F. The analyses
    are run on the design's own second-order terms, ``terms``, as :func:`_forward_residual_ss` takes
    them.
    """
    coordinates = np.frombuffer(terms).reshape(-1, n_dims)
    # Fixed draw: the reference distribution of the test that every main effect is active.
    rng = np.random.default_rng([n_dims, n_terms, coordinates.shape[0]])
    statistics = []
    for _ in range(_EVERY_ACTIVE_DRAWS // _EVERY_ACTIVE_CHUNK):
        noise = rng.standard_normal((_EVERY_ACTIVE_CHUNK, n_dims))
        mean_square = _forward_residual_ss(coordinates, noise, n_terms) / (n_dims - n_terms)
        statistics.append(rng.chisquare(1, _EVERY_ACTIVE_CHUNK) / mean_square)
    return np.sort(np.concatenate(statistics))


def _main_effects_without_error(
    squares: np.ndarray, second: np.ndarray, terms: np.ndarray, alpha: float
) -> tuple[list[int], np.ndarray, dict[str, Any]]:
    """Find the active main effects of a design that leaves no degrees of freedom for error.

    Two things stand in for the error estimate. The smaller main effects do, when few main effects
    are active: that is the procedure of Jones and Nachtsheim (2017, Section 3.2). The second-order
    space does, when no second-order effect is active; one that is active makes its mean square too
    large, so a test against it then rejects less often than its level, never more.

    1. *Is any main effect active?* Two tests of "no main effect is active", each at half of
       ``alpha``: the main effects together against the second-order space, by an F-test; and the
       smallest p-value of step 3 against what it is in analyses of pure noise
       (:func:`_noise_smallest_p_values`). When neither rejects, no main effect is active, so pure
       noise gives one in at most ``alpha`` of its analyses. The paper has no such test: its rule
       takes at least one main effect in every analysis, and about half of them in pure noise.
    2. *Is every main effect active?* Forward selection takes half of the second-order space's
       degrees of freedom, and the smallest main effect is tested against the mean square of the
       rest. The paper refers the ratio to an F distribution; here it is referred to the same ratio
       in analyses of pure noise on this design (:func:`_noise_every_active`), because the selection
       makes the mean square far too small.
    3. *Otherwise, which are?* The main effects are put in order of size, and two rules each give a
       count of the largest; the larger count is taken. The paper's rule tests the ``i`` largest
       against the others for every ``i`` (:func:`_largest_first_log_p_values`) and takes the count with
       the smallest p-value. It cannot tell main effects of one size apart from noise, so each main
       effect is also tested against the second-order space, with Holm's correction for their number.

    The test of step 2 and the tests against the second-order space of step 3 can each find the one
    main effect that is not active when all the others are, so each runs at half of ``alpha``. Their
    p-values are doubled, so that every p-value returned is compared with ``alpha`` itself.

    ``squares`` holds each main effect's sum of squares; ``second`` and ``terms`` hold the response
    and the second-order terms as :func:`_forward_residual_ss` takes them. Returns the indices of the
    active main effects, a p-value for each main effect (the one of step 3 against the second-order
    space, and not below the p-value of step 1), and what was found on the way.
    """
    from scipy.stats import f as f_dist  # noqa: PLC0415 - local import keeps scipy optional

    n_main, n_dims = len(squares), len(second)
    # A sum of squares that is rounding error is none: an exact fit is not read as a small error.
    nothing = _NO_VARIATION * float(squares.sum() + second @ second)
    squares = np.where(squares > nothing, squares, 0.0)
    second_ss = float(second @ second) if second @ second > nothing else 0.0
    order = np.argsort(-squares, kind="stable")
    largest_first = _largest_first_log_p_values(squares[order])
    by_size = int(largest_first.argmin()) + 1
    null = _noise_smallest_p_values(n_main)
    size_p_value = (1 + int(np.searchsorted(null, largest_first[by_size - 1], side="right"))) / (1 + null.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_square = second_ss / n_dims if n_dims else np.nan
        together = float(np.nan_to_num(f_dist.sf(squares.sum() / n_main / mean_square, n_main, n_dims), nan=1.0))
        each = np.nan_to_num(f_dist.sf(squares[order] / mean_square, 1, n_dims), nan=1.0)
    none_active = min(1.0, 2 * min(size_p_value, together))
    holm = np.minimum(1.0, 2 * np.maximum.accumulate((n_main - np.arange(n_main)) * each))
    p_values = np.empty(n_main)
    p_values[order] = np.maximum(holm, none_active)
    report: dict[str, Any] = {
        "main_effect_test": "largest first: the design leaves no degrees of freedom for error",
        "no_main_effect_p_value": round(none_active, 6),
        "largest_first_p_values": [float(round(p, 6)) for p in np.exp(largest_first)],
    }
    if none_active > alpha:
        return [], p_values, report

    against_second_order = int((holm <= alpha).sum())  # they rise with the order, so these are the largest
    report["found_by_size"] = order[:by_size].tolist()
    report["found_against_second_order"] = order[:against_second_order].tolist()
    n_terms = n_dims // 2
    left = float(_forward_residual_ss(terms, second[None, :], n_terms)[0]) if n_terms and len(terms) else 0.0
    if left > nothing:
        null = _noise_every_active(terms.tobytes(), n_dims, n_terms)
        statistic = float(squares.min()) / (left / (n_dims - n_terms))
        as_large = null.size - int(np.searchsorted(null, statistic, side="left"))
        report["every_main_effect_p_value"] = round(min(1.0, 2 * (1 + as_large) / (1 + null.size)), 6)
        if report["every_main_effect_p_value"] <= alpha:
            return sorted(order.tolist()), p_values, report
    return sorted(order[: max(by_size, against_second_order)].tolist()), p_values, report


def analyze_omars(  # noqa: C901, PLR0911, PLR0912, PLR0913, PLR0915
    design_matrix: pd.DataFrame,
    response: pd.Series | pd.DataFrame | np.ndarray,
    *,
    alpha_main: float = 0.05,
    alpha_second_overall: float = 0.20,
    alpha_second_subset: float = 0.20,
    quadratic_heredity: str = "none",
    interaction_heredity: str = "none",
    effects_to_drop: list[str] | None = None,
    force_main_effects: list[str] | None = None,
    second_order: bool = True,
    max_subset_terms: int | None = None,
    blocks: pd.Series | np.ndarray | list | None = None,
    second_order_p_values: str = "f",
) -> OmarsResult:
    """Analyze data from an OMARS design with the staged main-then-second-order protocol.

    Parameters
    ----------
    design_matrix : DataFrame
        One column per factor, one row per run.  Factors must be quantitative
        with two or three levels; they are coded internally to ``[-1, +1]``.
        Do not include second-order columns; they are constructed internally.
        A column named ``Block`` is not a factor: it is read as the ``blocks``,
        as :func:`analyze_experiment` reads it.
    response : Series, DataFrame, or ndarray
        The (single) response, one value per run.
    alpha_main : float, optional
        Significance level for the main-effect t-tests (step 3).  Default 0.05.
        This and the other two levels must lie strictly between 0 and 1.
        For a design that leaves no degrees of freedom for error it is the
        level of the test that no main effect is active (see Notes).
    alpha_second_overall : float, optional
        Significance level for the overall second-order F-gate (step 5).
        Default 0.20.
    alpha_second_subset : float, optional
        Significance level for the subset-search F-tests (step 6).
        Default 0.20.
    quadratic_heredity : {"none", "strong"}, optional
        Heredity rule for quadratic terms.  ``"strong"`` only considers the
        quadratic of a factor whose main effect is active.  Default ``"none"``.
    interaction_heredity : {"none", "weak", "strong"}, optional
        Heredity rule for two-factor interactions.  ``"strong"`` requires both
        parent main effects to be active; ``"weak"`` requires at least one;
        ``"none"`` considers all interactions.  Default ``"none"``.
    effects_to_drop : list of str, optional
        Second-order effect labels to exclude from the candidate set, e.g.
        ``["A^2", "B:C"]`` (``"C:B"`` means the same). Every label is checked
        against the design's factors before the analysis starts.
    force_main_effects : list of str, optional
        Factor names to force into the active set even if statistically
        inactive.  Useful for borderline effects.
    second_order : bool, optional
        When ``False`` the analysis stops after the main effects (step 3).
        Default ``True``.
    max_subset_terms : int, optional
        Hard cap on the number of second-order terms the subset search may
        consider, zero or more.  ``None`` (default) lets the routine choose a
        cap from the design's estimability.
    blocks : Series, ndarray or list, optional
        The block of each run, for a design run in blocks; default: the
        ``Block`` column of ``design_matrix``, when it has one. The blocks are
        fitted as a fixed effect, so the difference between blocks is neither
        counted as error nor found as a second-order effect, and no result
        changes when every response of one block is shifted by a constant.
        The main effects must be orthogonal to the blocks, which is checked
        with the rest of the structure. A design whose only repeated runs are
        one center run in each block then has no degrees of freedom for
        error, and is analysed by the size of its main effects (see Notes).
    second_order_p_values : {"f", "simulated"}, optional
        Where the p-values of the second-order tests (steps 5 and 6) come
        from.  ``"f"`` (default) reads them from the F distribution, as the
        published analysis does.  Such a test holds its level when every main
        effect found active is real; a main effect found active by chance
        comes with an error estimate that is too small, so over all analyses
        of pure noise the test rejects more often than its level (27% for
        20%, for a 17-run definitive screening design of six factors).
        ``"simulated"`` gives each test the fraction of 100,000 analyses of pure
        noise, run in the same stages with the same degrees of freedom, whose
        F-test p-value is at most the one found.  It rejects pure noise at
        its level, and rejects less often than its level when main effects
        are active.  The main-effect tests are exact and do not change.
        Not for a design that leaves no degrees of freedom for error:
        ``success`` is then ``False``.

    Returns
    -------
    OmarsResult
        Structured analysis result.  See the class documentation for fields.

    Raises
    ------
    ValueError
        If inputs are malformed (non-numeric, contain missing values,
        mismatched lengths, unknown heredity option, unknown effect label, a
        significance level outside (0, 1), a negative ``max_subset_terms``, or
        an unknown ``second_order_p_values``), or if ``blocks`` is given for a
        design that has a ``Block`` column.

    Warns
    -----
    RuntimeWarning
        When the design's main effects are not balanced, mutually orthogonal
        and orthogonal to the second-order terms and to the blocks, which the
        staged protocol needs. ``details["design_structure"]`` records each check.

    Notes
    -----
    A design can leave no degrees of freedom for error once the full
    second-order model is fitted: a definitive screening design with no fake
    factor and one center run. There is then no t-test of each main effect. The
    main effects are judged by their size, as Jones and Nachtsheim (2017,
    Section 3.2) do, and against the second-order space; the module's
    documentation gives the steps, how they differ from the paper, and how
    often they are right. The result then has ``initial_error_df`` of zero, and
    its ``details`` hold each test. The analysis needs the OMARS structure and
    two or more factors; without them ``success`` is ``False``.

    Examples
    --------
    >>> import pandas as pd
    >>> from process_improve.experiments import analyze_omars
    >>> result = analyze_omars(design, y, quadratic_heredity="strong")  # doctest: +SKIP
    >>> result.active_main_effects                                      # doctest: +SKIP
    ['A', 'C']
    """
    _validate_options(
        {
            "alpha_main": alpha_main,
            "alpha_second_overall": alpha_second_overall,
            "alpha_second_subset": alpha_second_subset,
        },
        max_subset_terms,
        quadratic_heredity,
        interaction_heredity,
        second_order_p_values,
    )

    from scipy.stats import f as f_dist  # noqa: PLC0415
    from scipy.stats import t as t_dist  # noqa: PLC0415

    effects_to_drop = list(effects_to_drop or [])
    force_main_effects = list(force_main_effects or [])

    if _BLOCK in design_matrix.columns:
        if blocks is not None:
            msg = f"Give the blocks once: as the {_BLOCK!r} column of design_matrix, or as blocks."
            raise ValueError(msg)
        blocks = design_matrix[_BLOCK]
        design_matrix = design_matrix.drop(columns=_BLOCK)
    names = [str(c) for c in design_matrix.columns]
    raw = np.asarray(design_matrix.to_numpy(), dtype=float)
    y = np.asarray(response).reshape(-1)
    if raw.shape[0] != y.shape[0]:
        msg = f"design_matrix has {raw.shape[0]} rows but response has {y.shape[0]} values."
        raise ValueError(msg)
    if not np.isfinite(raw).all() or not np.isfinite(y).all():
        msg = "design_matrix and response must not contain missing or infinite values."
        raise ValueError(msg)
    block_columns = np.empty((raw.shape[0], 0)) if blocks is None else _block_columns(blocks, raw.shape[0])

    drop_labels = _canonical_drop_labels(effects_to_drop, names)
    coded = _code_design(raw)
    n_runs, n_factors = coded.shape
    cy = (y - y.mean()).reshape(n_runs, 1)

    quad_cols = _quadratic_columns(coded)
    full_so = _full_second_order(coded, quad_cols)
    structure = _orthogonality(coded, full_so, block_columns)
    if not all(structure.values()):
        failed = ", ".join(key.replace("_", " ") for key, ok in structure.items() if not ok)
        warnings.warn(
            f"The design does not have the OMARS structure the staged analysis needs (not: {failed}). The "
            "main-effect tests and the second-order search are then not valid: second-order effects leak "
            "into the main effects. Fit the full second-order model by least squares instead.",
            category=RuntimeWarning,
            stacklevel=user_stacklevel(),
        )
    intercept = np.ones((n_runs, 1))
    # The blocks are fitted with the full model, so a difference between blocks is not error.
    total = np.hstack((intercept, block_columns, coded, full_so))

    error_projection = np.identity(n_runs) - _hat(total)
    error_df = n_runs - np.linalg.matrix_rank(total)

    result = OmarsResult()
    result.details["design_structure"] = structure
    result.details["n_blocks"] = block_columns.shape[1] + 1
    # No error at all: a design with the structure is analysed by the size of its main effects (step 3).
    without_error = error_df <= 0
    simulated = second_order_p_values == "simulated"
    if without_error and (n_factors < 2 or simulated or not all(structure.values())):
        result.success = False
        result.details["reason"] = (
            "full second-order model leaves no error degrees of freedom"
            + (", with the blocks fitted" if block_columns.shape[1] else "")
            + (", which second_order_p_values='simulated' needs" if simulated else "")
        )
        return result

    variance = math.nan if without_error else float((cy.T @ error_projection @ cy).item()) / error_df
    if variance <= 0:
        result.success = False
        result.details["reason"] = (
            "error variance is zero; the full model fits perfectly so no significance tests are possible"
        )
        return result

    result.success = True
    result.initial_error_df = int(error_df)
    s = float(np.sqrt(variance))
    result.initial_rmse = round(s, 6)

    # --- Step 3: main-effect t-tests -------------------------------------
    xtx_inv = np.linalg.pinv(coded.T @ coded)
    beta_me = (xtx_inv @ coded.T @ cy).reshape(n_factors)
    # The second-order space is what the second-order terms add beside the blocks: the response is
    # cleared of the blocks with the main effects, and the terms' degrees of freedom are counted after them.
    second_projection = np.identity(n_runs) - _hat(np.hstack((block_columns, coded))) - error_projection
    if without_error:
        every_term, every_label = _heredity_candidates(coded, names, quad_cols, [], [], "none", "none")
        basis = _basis(second_projection @ every_term, 1e-8 * math.sqrt(n_runs))
        searched = [i for i, label in enumerate(every_label) if label not in drop_labels]
        active_idx, p_values, report = _main_effects_without_error(
            beta_me**2 / np.diag(xtx_inv), (basis.T @ cy).ravel(), (basis.T @ every_term[:, searched]).T, alpha_main
        )
        for found in ("found_by_size", "found_against_second_order"):
            if found in report:
                report[found] = [names[j] for j in report[found]]
        result.details.update(report)
    else:
        se_me = np.sqrt(np.diag(xtx_inv))
        t_values = np.abs(beta_me / (s * se_me))
        t_crit = t_dist.ppf(1 - alpha_main / 2, df=error_df)
        p_values = 2 * (1 - t_dist.cdf(t_values, error_df))
        active_idx = [j for j in range(n_factors) if t_values[j] >= t_crit]
    result.main_effect_p_values = {names[j]: float(round(p_values[j], 6)) for j in range(n_factors)}

    # Force requested main effects active.
    forced: list[str] = []
    name_to_idx = {names[j]: j for j in range(n_factors)}
    for fname in force_main_effects:
        if fname not in name_to_idx:
            msg = f"force_main_effects names unknown factor {fname!r}."
            raise ValueError(msg)
        j = name_to_idx[fname]
        if j not in active_idx:
            active_idx.append(j)
            forced.append(fname)
    active_idx.sort()
    inactive_idx = [j for j in range(n_factors) if j not in active_idx]
    result.active_main_effects = [names[j] for j in active_idx]
    result.forced_main_effects = forced

    if not second_order:
        result.updated_error_df = int(error_df)
        result.updated_rmse = result.initial_rmse
        return result

    # --- Step 4: pool inactive main effects into the error estimate ------
    inactive_projection = _hat(coded[:, inactive_idx]) if inactive_idx else np.zeros((n_runs, n_runs))
    pooled_projection = error_projection + inactive_projection
    pooled_df = error_df + len(inactive_idx)
    pooled_ss = float((cy.T @ pooled_projection @ cy).item())
    if without_error and (pooled_df == 0 or pooled_ss <= _NO_VARIATION * float((cy.T @ cy).item())):
        nothing_left = "every main effect is active" if pooled_df == 0 else "the inactive main effects do not vary"
        result.details["second_order"] = f"not tested: {nothing_left}, so there is no estimate of the error"
        return result
    pooled_variance = pooled_ss / pooled_df
    result.updated_error_df = int(pooled_df)
    result.updated_rmse = round(float(np.sqrt(pooled_variance)), 6)
    result.details["second_order_p_values"] = second_order_p_values
    n_tested = n_factors - len(set(force_main_effects))  # a forced main effect is never pooled

    def p_value(sum_of_squares: float, df: int) -> float:
        """Test ``df`` degrees of freedom of the second-order space against the pooled variance."""
        from_f = float(1 - f_dist.cdf(sum_of_squares / df / pooled_variance, df, pooled_df))
        if second_order_p_values == "f":
            return from_f
        null = _noise_p_values(int(error_df), n_tested, alpha_main, df)
        return float((1 + np.searchsorted(null, from_f, side="right")) / (1 + null.size))  # never 0

    # --- Step 5: overall second-order F-gate -----------------------------
    cy_second = (second_projection @ cy).reshape(n_runs, 1)
    tss = float((cy_second.T @ cy_second).item())
    beside_blocks = np.hstack((block_columns, full_so))
    full_so_rank = int(np.linalg.matrix_rank(beside_blocks)) - block_columns.shape[1] if full_so.shape[1] else 0
    result.details["full_second_order_rank"] = full_so_rank
    result.details["full_second_order_terms"] = int(full_so.shape[1])

    if full_so_rank == 0:
        result.second_order_overall_p_value = float("nan")
        return result

    overall_p_value = p_value(tss, full_so_rank)
    result.second_order_overall_p_value = round(overall_p_value, 6)

    if overall_p_value > alpha_second_overall:
        # Gate stays shut: no active second-order effects.
        return result

    # --- Step 6: heredity-constrained best-subset search -----------------
    candidate, labels = _heredity_candidates(
        coded, names, quad_cols, active_idx, inactive_idx, quadratic_heredity, interaction_heredity
    )
    if drop_labels:
        keep = [i for i, lbl in enumerate(labels) if lbl not in drop_labels]
        candidate = candidate[:, keep]
        labels = [labels[i] for i in keep]

    if block_columns.shape[1] and candidate.shape[1]:
        # Each candidate beside the blocks, as the response above is. A term the blocks take whole
        # (one value in each block) has nothing left to be found by, so it is not searched for.
        candidate = candidate - _hat(block_columns) @ candidate
        left = np.linalg.norm(candidate, axis=0) > 1e-8 * math.sqrt(n_runs)
        candidate, labels = candidate[:, left], [label for label, keep in zip(labels, left, strict=True) if keep]

    if candidate.shape[1] == 0:
        return result

    candidate_rank = int(np.linalg.matrix_rank(candidate))
    limit, reason = _subset_limit(n_runs, n_factors, full_so_rank, candidate_rank, candidate.shape[1], max_subset_terms)
    result.subset_limit = int(limit)
    result.subset_limit_reason = reason
    result.details["candidate_terms"] = int(candidate.shape[1])
    result.details["candidate_rank"] = candidate_rank

    if limit <= 0:
        return result

    active, final_p, exhaustive_to = _best_subset_search(
        candidate,
        labels,
        cy_second,
        p_value,
        full_so_rank,
        limit,
        alpha_second_subset,
    )
    result.details["subset_search"] = (
        "exhaustive"
        if exhaustive_to >= len(active)
        else f"exhaustive up to {exhaustive_to} terms, then a beam search refined by sequential replacement (too "
        "many subsets to fit each)"
    )
    result.final_p_value = round(final_p, 6) if np.isfinite(final_p) else float("nan")
    result.active_interactions = [lbl for lbl in active if ":" in lbl]
    result.active_quadratics = [lbl for lbl in active if lbl.endswith("^2")]
    return result
