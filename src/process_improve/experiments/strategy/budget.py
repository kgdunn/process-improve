# (c) Kevin Dunn, 2010-2026. MIT License.

"""Budget allocation logic for multi-stage DOE strategies.

The fractions of the budget are this library's own rule of thumb, not a textbook's. The
confirmation stage takes its fraction first (never under its minimum number of runs), and
the screening and optimization stages split what is left in the ratio of their weights:

    - Screening:     34 % of the budget (30 to 39 % with the weights of a domain template)
    - Optimization:  56 % (51 to 56 %)
    - Confirmation:  10 % (10 to 15 %), and at least 3 runs

A stage never gets less than the smallest design planned for it, which moves the split of a
small budget.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from process_improve.experiments.designs_response_surface import dsd_run_count
from process_improve.experiments.designs_screening import plackett_burman_runs

# ---------------------------------------------------------------------------
# Run estimation look-up tables
# ---------------------------------------------------------------------------

# Box-Behnken run counts (excluding center points)
_BBD_RUNS: dict[int, int] = {
    3: 12,
    4: 24,
    5: 40,
    6: 48,
    7: 56,
}

#: Factors from which a CCD's cube is the resolution V half fraction, ``generate_design(...,
#: cube="fractional")``, which is what ``recommend_strategy`` asks for; fewer take the full 2^k cube.
CCD_HALF_FRACTION_FROM = 6

#: Fewest confirmation runs a plan keeps, whatever its budget.
_FEWEST_CONFIRMATION = 3

#: Weights of the stages in the budget when no domain template gives them (see :func:`_stage_fractions`).
_DEFAULT_WEIGHTS = {"screening": 0.30, "optimization": 0.50, "confirmation": 0.10}


def _ccd_factorial_runs(n_factors: int) -> int:
    """Return the runs in a CCD's cube: 2^k up to five factors, the 2^(k-1) half fraction from six."""
    return 2 ** (n_factors - 1) if n_factors >= CCD_HALF_FRACTION_FROM else 2**n_factors


def _quadratic_terms(n_factors: int) -> int:
    """Return the coefficients of the full quadratic model: ``(k + 1)(k + 2) / 2``."""
    return (n_factors + 1) * (n_factors + 2) // 2


# ---------------------------------------------------------------------------
# Run estimation functions
# ---------------------------------------------------------------------------


def _fractional_factorial_runs(n_factors: int) -> int:
    """Return the runs in the smallest two-level design of resolution IV or more, as ``generate_design`` builds.

    A resolution IV fraction needs at least ``2k`` runs, and a regular fraction reaches
    that bound: 8 runs for four factors, 16 for five to eight, 32 for nine to sixteen, and
    so on. Three or fewer factors have no resolution IV fraction, so they take the full
    factorial.
    """
    if n_factors <= 3:
        return 2**n_factors
    return 2 ** math.ceil(math.log2(2 * n_factors))


def _plackett_burman_runs(n_factors: int) -> int:
    """Smallest multiple of 4 above ``k`` with a Hadamard matrix (what ``generate_design`` builds)."""
    return plackett_burman_runs(n_factors)


def _dsd_runs(n_factors: int) -> int:
    """Return the runs in the DSD ``generate_design`` builds (it needs at least 3 factors)."""
    return dsd_run_count(max(n_factors, 3))


#: Run-count estimate per screening design, keyed by generate_design type (and the old DSD name).
_SCREENING_RUNS: dict[str, Callable[[int], int]] = {
    "plackett_burman": _plackett_burman_runs,
    "dsd": _dsd_runs,
    "definitive_screening": _dsd_runs,
    "fractional_factorial": _fractional_factorial_runs,
    "full_factorial": lambda k: 2**k,
    # Lin's half-fraction of the smallest Hadamard order N with N - 2 >= k: N / 2 runs
    "supersaturated": lambda k: int(math.ceil((k + 2) / 4) * 2),
}


def estimate_screening_runs(n_factors: int, design_type: str) -> int:
    """Estimate the number of runs for a screening design.

    Parameters
    ----------
    n_factors : int
        Number of factors to screen.
    design_type : str
        One of ``"plackett_burman"``, ``"dsd"`` (or ``"definitive_screening"``),
        ``"fractional_factorial"``, ``"full_factorial"``, ``"supersaturated"``.
        Any other value gets the Plackett-Burman estimate.

    Returns
    -------
    int
        Estimated run count including center points.
    """
    return _SCREENING_RUNS.get(design_type, _plackett_burman_runs)(n_factors)


def estimate_rsm_runs(n_factors: int, design_type: str, n_center_points: int = 3) -> int:
    """Estimate the number of runs for an RSM design.

    Parameters
    ----------
    n_factors : int
        Number of factors (typically 2-5 after screening).
    design_type : str
        One of ``"ccd"``, ``"box_behnken"``, ``"ccd_face_centered"``,
        ``"d_optimal"``.
    n_center_points : int
        Number of center point replicates (default 3).

    Returns
    -------
    int
        Estimated run count. For a CCD it is the size ``generate_design`` builds with
        ``cube="full"`` up to five factors and ``cube="fractional"`` (a half-fraction
        cube) from six, which is what ``recommend_strategy`` passes.
    """
    if design_type in ("ccd", "ccd_face_centered"):
        return _ccd_factorial_runs(n_factors) + 2 * n_factors + n_center_points

    if design_type == "box_behnken":
        base = _BBD_RUNS.get(n_factors, 0)
        if base == 0:
            # BBD not defined for this factor count; fall back to CCD estimate
            return _ccd_factorial_runs(n_factors) + 2 * n_factors + n_center_points
        return base + n_center_points

    if design_type == "d_optimal":
        # Rough estimate: 1.5x the number of model terms for a quadratic model
        return math.ceil(1.5 * _quadratic_terms(n_factors))

    # Fallback: CCD estimate
    return _ccd_factorial_runs(n_factors) + 2 * n_factors + n_center_points


def estimate_confirmation_runs(min_runs: int = 3) -> int:
    """Return the number of confirmation runs.

    Parameters
    ----------
    min_runs : int
        Minimum confirmation runs (default 3).

    Returns
    -------
    int
        Confirmation run count (always at least 3).
    """
    return max(_FEWEST_CONFIRMATION, min_runs)


# ---------------------------------------------------------------------------
# Budget allocation
# ---------------------------------------------------------------------------


def _stage_fractions(weights: dict[str, float] | None = None) -> dict[str, float]:
    """Return the fraction of a budget each stage of a three-stage plan gets; the fractions add up to 1.

    Parameters
    ----------
    weights : dict or None
        Stage-to-weight mapping, as a domain template's ``budget_weights``; None takes the default weights.

    Returns
    -------
    dict[str, float]
        ``"confirmation"`` is its weight, and ``"screening"`` and ``"optimization"`` split the rest in the
        ratio of theirs.
    """
    w = {**_DEFAULT_WEIGHTS, **(weights or {})}
    rest = (1.0 - w["confirmation"]) / (w["screening"] + w["optimization"])
    return {
        "screening": w["screening"] * rest,
        "optimization": w["optimization"] * rest,
        "confirmation": w["confirmation"],
    }


def _split_budget(
    total_budget: int, smallest: dict[str, int], fractions: dict[str, float], min_confirmation: int
) -> dict[str, int]:
    """Split a budget that holds the ``smallest`` runs of every stage (0 for a stage that is not planned)."""
    screening, optimization = smallest["screening"], smallest["optimization"]
    spare_for_confirmation = total_budget - screening - optimization
    if not screening and not optimization:
        return {"screening": 0, "optimization": 0, "confirmation": total_budget}
    if not screening or not optimization:
        confirmation = min(min_confirmation, spare_for_confirmation)
        stage = total_budget - confirmation
        return {
            "screening": stage if screening else 0,
            "optimization": stage if optimization else 0,
            "confirmation": confirmation,
        }
    confirmation = min(max(min_confirmation, int(total_budget * fractions["confirmation"])), spare_for_confirmation)
    remaining = total_budget - confirmation
    ratio = fractions["screening"] / (fractions["screening"] + fractions["optimization"])
    given = min(max(screening, int(remaining * ratio)), remaining - optimization)
    return {"screening": given, "optimization": remaining - given, "confirmation": confirmation}


def allocate_budget(  # noqa: PLR0913
    total_budget: int | None,
    n_factors: int,
    needs_screening: bool,
    needs_rsm: bool,
    screening_design: str = "plackett_burman",
    rsm_design: str = "box_behnken",
    domain_weights: dict[str, float] | None = None,
    min_confirmation: int = 3,
    n_center_points: int = 3,
) -> dict[str, Any]:
    """Allocate a total run budget across experimental stages.

    A budget that cannot hold the smallest plan gets that plan, with ``"over_budget"`` True and a
    warning that says by how many runs it passes the budget. The smallest plan has, for the screening
    stage, the smallest design that estimates every main effect, a Plackett-Burman design (a
    supersaturated design keeps its own, smaller size); for the optimization stage, one run more than the
    quadratic model has coefficients, as an optimal design can have; and three confirmation runs. A
    screening at that size is saturated when the factors number one less than a multiple of 4 (7 factors:
    8 runs for 8 coefficients): it leaves no degree of freedom for error, so no effect can be tested
    without more runs.

    Parameters
    ----------
    total_budget : int or None
        Total runs across all stages.  If ``None``, computes an ideal budget.
    n_factors : int
        Total number of candidate factors.
    needs_screening : bool
        Whether a screening stage is needed.
    needs_rsm : bool
        Whether an RSM optimization stage is needed.
    screening_design : str
        Preferred screening design type.
    rsm_design : str
        Preferred RSM design type.
    domain_weights : dict or None
        Stage-to-weight mapping from the domain template (see :func:`_stage_fractions`).
    min_confirmation : int
        Minimum confirmation runs (domain-dependent); a tight budget cuts them to three.
    n_center_points : int
        Center points for RSM design.

    Returns
    -------
    dict
        Keys: ``"screening"``, ``"optimization"``, ``"confirmation"``,
        ``"total"``, ``"ideal_total"``, ``"is_tight"``, ``"over_budget"``, ``"warnings"``.
        ``"total"`` is above *total_budget* only when ``"over_budget"`` is True.
    """
    # Assume screening reduces to ~3 significant factors for RSM
    n_rsm_factors = min(n_factors, 3) if needs_screening else n_factors
    ideal = {
        "screening": estimate_screening_runs(n_factors, screening_design) if needs_screening else 0,
        "optimization": estimate_rsm_runs(n_rsm_factors, rsm_design, n_center_points) if needs_rsm else 0,
        "confirmation": estimate_confirmation_runs(min_confirmation),
    }
    ideal_total = sum(ideal.values())
    if total_budget is None:  # no budget constraint: use the ideal allocation
        return {
            **ideal,
            "total": ideal_total,
            "ideal_total": ideal_total,
            "is_tight": False,
            "over_budget": False,
            "warnings": [],
        }

    smallest = {
        "screening": min(_plackett_burman_runs(n_factors), ideal["screening"]),
        "optimization": _quadratic_terms(n_rsm_factors) + 1 if needs_rsm else 0,
        "confirmation": _FEWEST_CONFIRMATION,
    }
    minimum_feasible = sum(smallest.values())
    over_budget = total_budget < minimum_feasible
    is_tight = total_budget < ideal_total
    warnings: list[str] = []
    if over_budget:
        allocated = smallest
        needs = ", ".join(f"{stage} {runs}" for stage, runs in smallest.items() if runs)
        single = (
            " Consider a single Definitive Screening Design to combine screening and curvature detection."
            if needs_screening and needs_rsm
            else ""
        )
        warnings.append(
            f"Budget of {total_budget} runs is very tight for {n_factors} factors: the smallest plan needs "
            f"{minimum_feasible} runs ({needs}), {minimum_feasible - total_budget} more than the budget.{single}"
        )
    else:
        allocated = _split_budget(total_budget, smallest, _stage_fractions(domain_weights), min_confirmation)
        if is_tight:
            warnings.append(
                f"Budget of {total_budget} runs is tight (ideal is {ideal_total}). "
                "Designs may have reduced power or fewer center points."
            )

    return {
        **allocated,
        "total": sum(allocated.values()),
        "ideal_total": ideal_total,
        "is_tight": is_tight,
        "over_budget": over_budget,
        "warnings": warnings,
    }
