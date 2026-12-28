# (c) Kevin Dunn, 2010-2026. MIT License.

"""Unified design generation: ``generate_design()`` dispatcher.

This module provides a single entry point for creating any standard
experimental design.  It dispatches to specialized modules based on
``design_type`` and applies common post-processing (center points,
replication, randomization, coded/actual mapping).

Examples
--------
>>> from process_improve.experiments import generate_design, Factor
>>> factors = [
...     Factor(name="Temperature", low=150, high=200, units="degC"),
...     Factor(name="Pressure", low=1, high=5, units="bar"),
... ]
>>> result = generate_design(factors, design_type="full_factorial")
>>> result.n_runs
7
>>> result.design
"""

from __future__ import annotations

import functools
import itertools
import logging
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from process_improve._warnings import user_stacklevel
from process_improve.experiments._classical import ff2n
from process_improve.experiments._count_rules import is_count_rule
from process_improve.experiments._rules import mentions
from process_improve.experiments.designs_utils import (
    build_design_result,
    categorical_codes,
    foldover_center_runs,
    foldover_half,
    own_center_copies,
    refuse_reserved_names,
)
from process_improve.experiments.factor import Constraint, DesignResult, Factor, FactorType, as_constraints
from process_improve.experiments.omars import _block_columns, _full_second_order, _quadratic_columns

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dispatch handlers - each returns (coded_matrix, metadata_dict)
# ---------------------------------------------------------------------------


def _factor_codes(factor: Factor) -> np.ndarray:
    """Coded settings a full factorial gives ``factor``.

    -1 and +1 for a continuous factor; its ``levels`` (actual values inside
    ``[low, high]``) coded to ``[-1, 1]`` when given; the level codes of a categorical
    factor (see :func:`~process_improve.experiments.designs_utils.categorical_codes`).
    """
    if factor.type == FactorType.categorical:
        return categorical_codes(len(factor.levels or []))
    if not factor.levels:
        return np.array([-1.0, 1.0])
    low, high = float(factor.low), float(factor.high)  # type: ignore[arg-type]
    values = np.unique(np.asarray(factor.levels, dtype=float))
    if values.min() < low or values.max() > high:
        raise ValueError(f"Factor {factor.name!r}: levels {values.tolist()} must lie within low={low} and high={high}.")
    return (values - (low + high) / 2.0) / ((high - low) / 2.0)


def _dispatch_full_factorial(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    """Full factorial: every combination of every factor's levels, first factor changing fastest.

    Two-level factors give the 2^k design in standard order (``ff2n``); a continuous factor with
    ``levels`` or a categorical factor with more than two levels gives the general
    (mixed-level) full factorial. More than ``settings.max_factors_combinatorial``
    factors raise ``ValueError`` (SEC-19), as :func:`designs_factorial.full_factorial` does, and so do
    levels whose runs times factors number more than ``settings.max_cells``.
    """
    from process_improve.config import settings  # noqa: PLC0415

    cap = settings.max_factors_combinatorial
    if len(factors) > cap:
        raise ValueError(
            f"A full factorial in {len(factors)} factors exceeds the SEC-19 combinatorial cap of {cap} factors "
            f"(at least 2**{len(factors)} runs). Use a fractional factorial or a Plackett-Burman design, or raise "
            "settings.max_factors_combinatorial if this is intentional."
        )
    sets = [_factor_codes(f) for f in factors]
    # Factors of many levels give many runs in few factors (#1819). The cap is on cells, as the tools' results are,
    # not on 2**cap runs: textbook factorials of 80,640 runs in 7 factors are in the reference catalogue.
    n_runs = math.prod(len(codes) for codes in sets)
    if n_runs * len(factors) > settings.max_cells:
        raise ValueError(
            f"A full factorial of these levels has {n_runs:,} runs of {len(factors)} factors, more than the "
            f"{settings.max_cells:,} cells of settings.max_cells. Use a fractional factorial, an optimal design or "
            "fewer levels, or raise settings.max_cells if this is intentional."
        )
    if all(len(codes) == 2 and codes.tolist() == [-1.0, 1.0] for codes in sets):
        return ff2n(len(factors)), {}
    grid = np.array(list(itertools.product(*sets[::-1])))[:, ::-1]
    return grid, {"levels_per_factor": [len(codes) for codes in sets]}


def _dispatch_fractional_factorial(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_screening import dispatch_fractional_factorial  # noqa: PLC0415

    if _three_level_fraction(factors, kwargs.get("generators")):
        from process_improve.experiments.designs_three_level import dispatch_three_level_fraction  # noqa: PLC0415

        codes = [_factor_codes(f) for f in factors]
        return dispatch_three_level_fraction(factors, kwargs["generators"], codes, kwargs.get("resolution"))
    return dispatch_fractional_factorial(
        factors,
        resolution=kwargs.get("resolution"),
        generators=kwargs.get("generators"),
        n_runs=kwargs.get("fraction_runs"),
        n_blocks=kwargs.get("blocks_of_a_replicate"),
    )


def _fraction_runs(
    design_type: str | None, factors: list[Factor], budget: int | None, overhead: _RunOverhead
) -> int | None:
    """Return the runs of the fraction a budget sizes, or ``None`` when the budget does not size it.

    A budget sizes a two-level fractional factorial or a Plackett-Burman design asked for by name (and
    without generators): the design is the largest that fits once the center runs are set aside and the
    replicates divided out (#956, #1586). A fraction has a power of two runs, a Plackett-Burman design a
    multiple of 4 that a Hadamard matrix is built for; neither has more than the half fraction (or than
    the smallest design). Rounding down warns. The caller passes ``design_type=None`` when the budget must
    not size the design: generators fix the fraction, and an automatically chosen design is sized by its
    own rules.

    Raises
    ------
    ValueError
        If the budget leaves fewer runs than the smallest such design of these factors.
    """
    if design_type not in ("fractional_factorial", "plackett_burman") or budget is None:
        return None
    from process_improve.experiments.designs_screening import plackett_burman_runs  # noqa: PLC0415

    k = len(factors)
    n_center_points, n_replicates = overhead
    room = (budget - n_center_points) // n_replicates
    half = 2 ** (k - 1)
    if design_type == "plackett_burman":
        name, unit, other = "Plackett-Burman design", "design", "'supersaturated'"
        smallest, most = plackett_burman_runs(k), plackett_burman_runs(k, half)
    else:
        name, unit, other = "fractional factorial", "fraction", "'plackett_burman' or 'supersaturated'"
        smallest, most = 2 ** math.ceil(math.log2(k + 1)), half
    if room < smallest:
        raise ValueError(
            f"budget={budget} leaves {max(room, 0)} run(s) for a {name} of {k} factors once "
            f"{n_center_points} center run(s) and {n_replicates} replicate(s) are counted; the smallest such "
            f"{unit} has {smallest} runs. Give a larger budget, or use {other}."
        )
    if design_type == "fractional_factorial":
        n_runs = min(2 ** int(math.log2(room)), most)
        cap = f"the half fraction of {k} factors has {n_runs} runs"
        step = "a two-level fraction has a power-of-two number of runs"
    else:
        n_runs = plackett_burman_runs(k, min(room, most))
        cap = f"a Plackett-Burman design of {k} factors has at most {most} runs here" + (
            ", the runs of the half fraction" if most == half else ""
        )
        step = "a Plackett-Burman design has a multiple of 4 runs that a Hadamard matrix is built for"
    if n_runs != room:
        reason = (
            f"{cap} (use design_type='full_factorial' for all {2**k})"
            if n_runs == most
            else f"{step}, so {n_runs} is the largest that fits"
        )
        warnings.warn(
            f"budget={budget} leaves {room} run(s) for the {unit} after {n_center_points} center run(s) and "
            f"{n_replicates} replicate(s); {reason}.",
            category=UserWarning,
            stacklevel=user_stacklevel(),
        )
    return n_runs


def _dispatch_plackett_burman(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_screening import dispatch_plackett_burman  # noqa: PLC0415

    return dispatch_plackett_burman(factors, n_runs=kwargs.get("fraction_runs"))


def _dispatch_box_behnken(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_response_surface import dispatch_box_behnken  # noqa: PLC0415

    return dispatch_box_behnken(factors, n_center_points=kwargs.get("n_center_points", 3))


def _dispatch_doehlert(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_doehlert import dispatch_doehlert  # noqa: PLC0415

    return dispatch_doehlert(factors, n_center_points=kwargs.get("n_center_points", 3))


def _dispatch_regular_simplex(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_saturated import dispatch_regular_simplex  # noqa: PLC0415

    return dispatch_regular_simplex(factors)


def _dispatch_koshal(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_saturated import dispatch_koshal  # noqa: PLC0415

    model_type, n_blocks = kwargs.get("model_type", "interactions"), kwargs.get("blocks") or 1
    if n_blocks > 1 and kwargs.get("n_replicates", 1) == 1:  # blocked by exchange, it would drop terms unsaid
        raise ValueError(
            f"A Koshal design has one run for each term of the {model_type!r} model and none to spare, so it "
            f"cannot also estimate a mean for each of n_blocks={n_blocks} blocks. Build it in one block, replicate "
            "it (n_replicates), or choose a design with runs to spare."
        )
    return dispatch_koshal(factors, model_type)


def _dispatch_three_level_screening(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_three_level_screening import (  # noqa: PLC0415
        dispatch_three_level_screening,
    )

    return dispatch_three_level_screening(factors)


def _dispatch_ccd(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_response_surface import dispatch_ccd  # noqa: PLC0415

    return dispatch_ccd(
        factors,
        n_center_points=kwargs.get("n_center_points", 3),
        alpha=kwargs.get("alpha"),
        cube=kwargs.get("cube", "full"),
        generators=kwargs.get("generators"),
        resolution=kwargs.get("resolution"),
        n_replicates=kwargs.get("n_replicates", 1),
        n_blocks=kwargs.get("blocks"),
        center_runs_per_block=kwargs.get("center_runs_per_block"),
    )


def _dispatch_dsd(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_response_surface import dispatch_dsd  # noqa: PLC0415

    return dispatch_dsd(
        factors, budget=kwargs.get("budget"), categorical_method=kwargs.get("categorical_method", "dsd")
    )


def _dispatch_omars(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    # With a run budget, reach the ILP enumerator (a larger OMARS member that
    # leaves error degrees of freedom for a full second-order model); without a
    # budget, return the minimal conference-foldover member, which is the minimal
    # definitive screening design (the DSD's default for 3 or 4 factors is larger).  This is a thin wrapper over
    # ``design_type="omars_ilp"`` so both spellings reach the same enumerator.
    if kwargs.get("budget") is not None:
        return _dispatch_omars_ilp(factors, **kwargs)

    from process_improve.experiments.designs_omars import dispatch_omars  # noqa: PLC0415

    return dispatch_omars(factors)


def _dispatch_omars_ilp(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_omars_ilp import _dispatch_omars_ilp as _run  # noqa: PLC0415

    return _run(
        factors,
        budget=kwargs.get("budget"),
        random_state=kwargs.get("random_state"),
        center_runs=kwargs.get("center_runs", 1),
    )


def _dispatch_optimal_family(
    criterion: str,
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_optimal import _dispatch_optimal, _OptimalRequest  # noqa: PLC0415

    request = _OptimalRequest(
        factors,
        budget=kwargs.get("budget"),
        hard_to_change=kwargs.get("hard_to_change"),
        constraints=kwargs.get("constraints"),
        model_type=kwargs.get("model_type", "interactions"),
        fixed_runs=kwargs.get("fixed_runs"),
        random_state=kwargs.get("random_state"),
        candidates=kwargs.get("candidates"),
        backend=kwargs.get("backend", "auto"),
        n_blocks=kwargs.get("n_blocks"),
        potential_terms=kwargs.get("potential_terms"),
        tau=kwargs.get("tau", 1.0),
        very_hard_to_change=kwargs.get("very_hard_to_change"),
        crossed=kwargs.get("crossed", False),
    )
    runs, meta = _dispatch_optimal(criterion, request)
    if not (request.hard_to_change or request.very_hard_to_change):  # a split-plot design's plots are not the runs
        for key in {"trace_criterion", "max_prediction_variance"} & meta.keys():
            meta[key] /= kwargs.get("n_replicates", 1)  # of the finished design: each replicate of the runs divides it
    return runs, meta


def _dispatch_alias_optimal(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_alias import AliasOptions, alias_optimal_design  # noqa: PLC0415
    from process_improve.experiments.designs_optimal import (  # noqa: PLC0415
        _floor_budget_at_model_size,
        _OptimalRequest,
        _prepare_prior_runs,
        _settled_budget,
    )

    model_type = kwargs.get("model_type", "main_effects")
    budget, fixed_runs, n_blocks = kwargs.get("budget"), kwargs.get("fixed_runs"), kwargs.get("n_blocks")
    if budget is None:  # the default leaves room past the fixed runs and for the blocks, as for 'd_optimal'
        request = _OptimalRequest(
            factors, None, None, kwargs.get("constraints"), model_type, fixed_runs, None, n_blocks=n_blocks
        )
        budget = _settled_budget(request) or _floor_budget_at_model_size(factors, 2 * len(factors) + 1, model_type)
    options = AliasOptions(
        model_type=model_type,
        alias_terms=kwargs.get("alias_terms"),
        min_d_efficiency=kwargs.get("min_d_efficiency", 0.9),
        candidates=kwargs.get("candidates"),
        fixed_runs=None if fixed_runs is None else _prepare_prior_runs(fixed_runs, factors, budget),
        n_blocks=n_blocks,
    )
    return alias_optimal_design(factors, budget, kwargs.get("constraints"), options, kwargs.get("random_state"))


def _dispatch_supersaturated(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_supersaturated import dispatch_supersaturated  # noqa: PLC0415

    return dispatch_supersaturated(factors, budget=kwargs.get("budget"))


def _dispatch_go_ssd(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_supersaturated import dispatch_go_ssd  # noqa: PLC0415

    return dispatch_go_ssd(factors, budget=kwargs.get("budget"), n_groups=kwargs.get("n_groups"))


def _dispatch_space_filling(
    method: str,
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_space_filling import space_filling_design  # noqa: PLC0415

    return space_filling_design(
        factors,
        kwargs.get("budget"),
        method,
        kwargs.get("constraints"),
        kwargs.get("random_state"),
        kwargs.get("theta"),
    )


def _dispatch_mixture(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_mixture import dispatch_mixture  # noqa: PLC0415

    return dispatch_mixture(
        factors,
        budget=kwargs.get("budget"),
        constraints=kwargs.get("constraints"),
        model_type=kwargs.get("model_type", "interactions"),
        random_state=kwargs.get("random_state"),
    )


def _dispatch_mixture_screening(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_mixture import mixture_screening_design  # noqa: PLC0415

    model_type = kwargs.get("model_type", "interactions")
    if model_type.startswith("scheffe_") and model_type != "scheffe_linear":
        raise ValueError(
            f"A mixture screening design is for the Scheffé linear model; model_type={model_type!r} needs more "
            "blends than it has. Use design_type='mixture' for that model."
        )
    blends, meta = mixture_screening_design(
        factors, kwargs.get("constraints"), kwargs.get("budget"), kwargs.get("random_state")
    )
    if "max_prediction_variance" in meta:  # of the finished design: each replicate of the blends divides it
        meta["max_prediction_variance"] /= kwargs.get("n_replicates", 1)
    return blends, meta


def _dispatch_simplex_centroid(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_mixture import simplex_centroid_design  # noqa: PLC0415

    return simplex_centroid_design(factors, kwargs.get("constraints"), kwargs.get("model_type", "interactions"))


def _dispatch_extreme_vertices(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_mixture import extreme_vertices_design  # noqa: PLC0415

    return extreme_vertices_design(
        factors, kwargs.get("constraints"), kwargs.get("model_type", "interactions"), kwargs.get("face_dimension")
    )


def _dispatch_taguchi(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_screening import dispatch_taguchi  # noqa: PLC0415

    return dispatch_taguchi(factors, kwargs.get("orthogonal_array"))


def _dispatch_main_effects_plan(
    factors: list[Factor],
    **kwargs: Any,  # noqa: ANN401
) -> tuple[np.ndarray, dict]:
    from process_improve.experiments.designs_main_effects import main_effects_plan  # noqa: PLC0415

    return main_effects_plan(factors, kwargs.get("budget"), kwargs.get("random_state"))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

#: Space-filling design types (see designs_space_filling.py); none adds center points.
_SPACE_FILLING = (
    "latin_hypercube",
    "maximin_lhs",
    "uniform",
    "sobol",
    "halton",
    "maximin",
    "audze_eglais",
    "maximum_entropy",
    "imse",
    "maxpro",
    "clustered_maxpro",
)

#: Design types chosen by an optimality criterion; the only ones that take fixed_runs or candidates.
_OPTIMAL_FAMILIES = frozenset({"d_optimal", "i_optimal", "a_optimal", "e_optimal", "g_optimal", "k_optimal"})
#: Design types whose runs are blends of mixture components, returned as proportions.
_MIXTURE_FAMILIES = frozenset({"mixture", "mixture_screening", "simplex_centroid", "extreme_vertices"})


#: Design types that accept categorical factors: the optimal families with any number of
#: levels, the full factorial and Taguchi arrays with the levels the design provides,
#: and the two-level designs with two-level categorical factors.
_CATEGORICAL_ANY_LEVELS = frozenset(
    {
        "full_factorial",
        "taguchi",
        "main_effects_plan",
        "alias_optimal",
        "clustered_maxpro",
        *_OPTIMAL_FAMILIES,
    }
)
_CATEGORICAL_TWO_LEVELS = frozenset({"fractional_factorial", "plackett_burman", "dsd"})


#: Levels of every factor of a three-level fractional factorial (:mod:`.designs_three_level`).
_THREE_LEVELS = 3


def _three_level_fraction(factors: list[Factor], generators: list[str] | None) -> bool:
    """Say whether a fractional factorial is a 3^(k-p) fraction: generators given, and three levels to every factor."""
    return bool(generators) and bool(factors) and all(len(set(f.levels or [])) == _THREE_LEVELS for f in factors)


def _refuse_unsupported_categorical(factors: list[Factor], design_type: str, generators: list[str] | None) -> None:
    """Raise one clear message when ``design_type`` cannot place a categorical factor."""
    categorical = [f for f in factors if f.type == FactorType.categorical]
    if not categorical or design_type in _CATEGORICAL_ANY_LEVELS:
        return
    if design_type in _CATEGORICAL_TWO_LEVELS:
        many = [f.name for f in categorical if len(f.levels or []) != 2]
        if not many or (design_type == "fractional_factorial" and _three_level_fraction(factors, generators)):
            return
        raise ValueError(
            f"design_type={design_type!r} takes two-level categorical factors only; {many} have more levels. "
            "Use 'full_factorial', 'taguchi' or an optimal design ('d_optimal', 'i_optimal')."
        )
    raise ValueError(
        f"design_type={design_type!r} needs continuous factors, but {[f.name for f in categorical]} are "
        "categorical. Use 'd_optimal' or 'i_optimal' (any levels), 'dsd', 'fractional_factorial' or "
        "'plackett_burman' (two-level categorical factors), 'full_factorial' or 'taguchi'."
    )


def _is_mixture_process(factors: list[Factor]) -> bool:
    """Say whether the factors are mixture components together with process factors."""
    is_mixture = [f.type == FactorType.mixture for f in factors]
    return any(is_mixture) and not all(is_mixture)


def _refuse_unenforced_rules(
    factors: list[Factor], constraints: list[Constraint] | None, design_type: str, meta: dict
) -> None:
    """Refuse a design that does not follow constraints naming categorical factors, or counting the factors in use.

    Other constraints a design family cannot follow are reported with a warning. A
    constraint on the levels usually says that a combination cannot be run at all (two
    materials that react, a catalyst that degrades when hot), and a run sheet holding one
    could be run by someone who never saw the warning, so it is refused instead. So is a
    limit on how many factors a run uses (``count_nonzero(...)``): a classical design
    uses every factor in most of its runs.
    """
    if meta.get("constraints_enforced"):
        return
    categorical = [f.name for f in factors if f.type == FactorType.categorical]
    named = [c.expression for c in constraints or [] if mentions(c.expression, categorical)]
    if named:
        raise ValueError(
            f"design_type={design_type!r} cannot follow the constraints {named}, which name categorical factors. "
            "Use an optimal design ('d_optimal', 'i_optimal', ...), which places runs only in the combinations "
            "of levels and settings the constraints allow."
        )
    counted = [c.expression for c in constraints or [] if is_count_rule(c.expression)]
    if counted:
        raise ValueError(
            f"design_type={design_type!r} cannot follow the constraints {counted}, which limit how many factors "
            "a run uses. Use an optimal design ('d_optimal', 'i_optimal', ...), which places runs only where "
            "that number is allowed."
        )


def _refuse_mixture_process(factors: list[Factor], design_type: str) -> None:
    """Raise when mixture components beside process factors are given to a family that cannot place them.

    The proportions must sum to 1 while the process factors range freely, so only the
    optimal families, which choose runs from candidates in that region, build these designs
    (see :mod:`~process_improve.experiments.designs_mixture_process`).
    """
    if _is_mixture_process(factors) and design_type not in _OPTIMAL_FAMILIES:
        process = [f.name for f in factors if f.type != FactorType.mixture]
        raise ValueError(
            f"Mixture components together with process factors {process} need an optimal design: use "
            f"design_type='d_optimal' (or one of {sorted(_OPTIMAL_FAMILIES - {'d_optimal'})}), or leave design_type "
            f"unset; design_type={design_type!r} cannot place them."
        )


def _refuse_mixture_in_box_family(factors: list[Factor], design_type: str) -> None:
    """Raise when mixture components are given to a family that places runs in the factor box.

    Those families return coded +/-1 settings, which are not proportions and do not sum to 1.
    """
    from process_improve.experiments.designs_space_filling import ANY_REGION  # noqa: PLC0415

    if not any(f.type == FactorType.mixture for f in factors):
        return
    allowed = {*_MIXTURE_FAMILIES, *_OPTIMAL_FAMILIES, *ANY_REGION}
    if design_type not in allowed:
        raise ValueError(
            f"design_type={design_type!r} places runs in a box of factor settings, so it cannot give mixture "
            f"proportions that sum to 1. Use one of {sorted(allowed)}."
        )


#: Moved to :func:`process_improve.experiments.factor.as_constraints`; kept for callers of the old name.
_as_constraints = as_constraints


def _refuse_duplicate_names(factors: list[Factor]) -> None:
    """Raise when two factors share a name: their columns would silently collapse into one."""
    names = [f.name for f in factors]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Factor names must be unique; {duplicates} appear more than once.")


_DESIGN_REGISTRY: dict[str, Callable[..., tuple[np.ndarray, dict]]] = {
    "full_factorial": _dispatch_full_factorial,
    "fractional_factorial": _dispatch_fractional_factorial,
    "plackett_burman": _dispatch_plackett_burman,
    "box_behnken": _dispatch_box_behnken,
    "doehlert": _dispatch_doehlert,
    "regular_simplex": _dispatch_regular_simplex,
    "koshal": _dispatch_koshal,
    "three_level_screening": _dispatch_three_level_screening,
    "ccd": _dispatch_ccd,
    "dsd": _dispatch_dsd,
    "omars": _dispatch_omars,
    "omars_ilp": _dispatch_omars_ilp,
    "d_optimal": functools.partial(_dispatch_optimal_family, "d_optimal"),
    "i_optimal": functools.partial(_dispatch_optimal_family, "i_optimal"),
    "a_optimal": functools.partial(_dispatch_optimal_family, "a_optimal"),
    "e_optimal": functools.partial(_dispatch_optimal_family, "e_optimal"),
    "g_optimal": functools.partial(_dispatch_optimal_family, "g_optimal"),
    "k_optimal": functools.partial(_dispatch_optimal_family, "k_optimal"),
    "alias_optimal": _dispatch_alias_optimal,
    "mixture": _dispatch_mixture,
    "mixture_screening": _dispatch_mixture_screening,
    "simplex_centroid": _dispatch_simplex_centroid,
    "extreme_vertices": _dispatch_extreme_vertices,
    "taguchi": _dispatch_taguchi,
    "main_effects_plan": _dispatch_main_effects_plan,
    "supersaturated": _dispatch_supersaturated,
    "go_ssd": _dispatch_go_ssd,
    **{name: functools.partial(_dispatch_space_filling, name) for name in _SPACE_FILLING},
}


# ---------------------------------------------------------------------------
# Auto-selection
# ---------------------------------------------------------------------------

_DEFAULT_CENTER_POINTS = 3


def _default_center_points(factors: list[Factor]) -> int:
    """Return the center runs a design gets when none are asked for: none when every factor is categorical.

    A categorical factor has no center, so a "center run" of a design with only categorical factors
    repeats one of its cells: a 3 x 3 factorial would get three of its diagonal cells twice.
    """
    if factors and all(f.type == FactorType.categorical for f in factors):
        return 0
    return _DEFAULT_CENTER_POINTS


class _RunOverhead(NamedTuple):
    """Runs a design gains beyond its own structure: appended center points, and replicates."""

    n_center_points: int = _DEFAULT_CENTER_POINTS
    n_replicates: int = 1


def _auto_select(
    factors: list[Factor],
    budget: int | None,
    constraints: list[Constraint] | None,
    hard_to_change: list[str] | None,
    overhead: _RunOverhead | None = None,
) -> str:
    """Choose the best design type based on factors, budget, and constraints.

    Parameters
    ----------
    factors : list[Factor]
        Factor specifications.
    budget : int or None
        Maximum number of runs the experimenter can afford, center points and
        replicates included.
    constraints : list[Constraint] or None
        Factor-space constraints.
    hard_to_change : list[str] or None
        Names of hard-to-change factors.
    overhead : _RunOverhead or None
        Center points a factorial or Plackett-Burman design would add, and replicates
        of the whole design; ``None`` means 3 center points and no replicates.

    Returns
    -------
    str
        Selected design type key.
    """
    k_mixture = sum(1 for f in factors if f.type == FactorType.mixture)
    k = len(factors) - k_mixture

    # Mixture factors dominate; beside process factors, only the optimal designs place them
    if k_mixture > 0:
        return "mixture" if k_mixture == len(factors) else "d_optimal"

    # Constraints, split-plot, or an ingredient that is 0 or at least a minimum -> D-optimal
    if constraints or hard_to_change or any(f.min_when_used is not None for f in factors):
        return "d_optimal"

    return _auto_select_by_budget(
        factors, k, budget if budget is not None else float("inf"), overhead or _RunOverhead()
    )


def _fractional_factorial_runs(k: int) -> int:
    """Return the runs in the fraction ``generate_design`` builds automatically for ``k >= 3`` factors.

    The half fraction below six factors, and from six factors the smallest resolution IV
    fraction: ``N`` runs hold up to ``N / 2`` factors at resolution IV.
    """
    if k < 6:
        return 2 ** (k - 1)
    return 1 << (2 * k - 1).bit_length()


def _auto_select_by_budget(  # noqa: PLR0911
    factors: list[Factor],
    k: int,
    budget: float,
    overhead: _RunOverhead,
) -> str:
    """Pick the unconstrained design family that fits ``budget`` runs for ``k`` process factors.

    A family fits when its runs times the replicates, plus the center points it adds
    (which are not replicated), stay within the budget. When none fits, the Plackett-Burman design is chosen and a
    warning is logged.
    """
    from process_improve.experiments.designs_screening import plackett_burman_runs  # noqa: PLC0415

    n_center_points, n_replicates = overhead

    def fits(n_runs: int, n_center: int = n_center_points) -> bool:
        return n_runs * n_replicates + n_center <= budget

    full_runs = int(np.prod([len(_factor_codes(f)) for f in factors]))
    if k <= 5 and fits(full_runs):
        return "full_factorial"
    if any(f.type == FactorType.categorical and len(f.levels or []) > 2 for f in factors):
        # Only the full factorial and the optimal designs place a factor at more than two levels.
        return "full_factorial" if fits(full_runs) else "d_optimal"
    # Fewer runs than main effects: a supersaturated design screens them all, when one exists
    # for this budget without fully aliased factors.
    if all(f.type == FactorType.continuous for f in factors) and n_replicates == 1:
        from process_improve.experiments.designs_supersaturated import supersaturated_available  # noqa: PLC0415

        if supersaturated_available(k, budget):
            return "supersaturated"
    pb_runs = plackett_burman_runs(k)
    if k >= 6 and budget <= 2 * k + 1 and fits(pb_runs):
        return "plackett_burman"
    if k >= 3 and fits(_fractional_factorial_runs(k)):
        return "fractional_factorial"
    if fits(pb_runs):
        return "plackett_burman"
    if fits(len(factors) + 1, 0):  # an optimal design for the main effects
        return "d_optimal"
    logger.warning(
        "No design for %d factors fits a budget of %d runs; the Plackett-Burman design has %d runs, center "
        "points and replicates included.",
        len(factors),
        budget,
        pb_runs * n_replicates + n_center_points,
    )
    return "plackett_burman"


def _n_parameters(factors: list[Factor], model_type: str) -> int:
    """Return the number of coefficients in the model ``model_type`` names for these factors."""
    from process_improve.experiments.designs_optimal import _n_model_parameters  # noqa: PLC0415

    if _is_mixture_process(factors):
        from process_improve.experiments.designs_mixture_process import (  # noqa: PLC0415
            category_levels,
            mixture_process_model,
        )

        mixture = [f.name for f in factors if f.type == FactorType.mixture]
        process = [f.name for f in factors if f.type != FactorType.mixture]
        return mixture_process_model(mixture, process, model_type, category_levels(factors)).n_parameters
    return _n_model_parameters(factors, model_type)


def _model_that_fits(factors: list[Factor], model_type: str, budget: int) -> str:
    """Return *model_type*, or the largest smaller model an automatically chosen optimal design can fit in *budget*."""
    order = ["quadratic", "interactions", "main_effects"]
    if model_type not in order:
        return model_type
    for candidate in order[order.index(model_type) :]:
        if _n_parameters(factors, candidate) <= budget:
            if candidate != model_type:
                logger.warning(
                    "A budget of %d runs cannot estimate the %r model, so the automatically chosen D-optimal "
                    "design is built for the %r model.",
                    budget,
                    model_type,
                    candidate,
                )
            return candidate
    return model_type


# ---------------------------------------------------------------------------
# Argument checks
# ---------------------------------------------------------------------------

#: Design types that append ``n_center_points`` center runs after building the design.
_ADDS_CENTER_POINTS = frozenset({"full_factorial", "fractional_factorial", "plackett_burman", "regular_simplex"})
#: Design types that place ``n_center_points`` center runs inside their own structure.
_BUILDS_CENTER_POINTS = frozenset({"ccd", "box_behnken", "doehlert"})
#: Design types with center runs of their own; ``n_center_points`` is then the total, at least theirs.
_OWN_CENTER_RUNS = frozenset({"dsd", "omars", "omars_ilp"})

#: Design types whose run count the design structure fixes, so a budget cannot change it. A mixture
#: screening design is not one: in a region that bounds or constraints cut, the budget is its size.
_FIXED_SIZE = frozenset(
    {
        "full_factorial",
        "fractional_factorial",
        "plackett_burman",
        "box_behnken",
        "doehlert",
        "regular_simplex",
        "koshal",
        "three_level_screening",
        "ccd",
        "taguchi",
        "simplex_centroid",
        "extreme_vertices",
    }
)


def _center_points_by_rule(
    n_center_points: int | str | None,
    design_type: str | None,
    factors: list[Factor],
    alpha: str | float | None,
    ccd: dict[str, Any],
) -> tuple[int | None, str | float | None]:
    """Turn a rule named for a CCD's center runs into their number, and the axial distance it assumes.

    Box and Hunter's rules hold for a rotatable design in one block, so the design takes the rotatable axial distance.
    *ccd* holds the composite design's ``cube``, ``generators``, ``resolution``, ``n_replicates`` and
    ``n_blocks``. A number of center runs (or ``None``) passes through unchanged.
    """
    if not isinstance(n_center_points, str):
        return n_center_points, alpha
    from process_improve.experiments.designs_response_surface import (  # noqa: PLC0415
        _fractional_cube,
        _plackett_burman_cube,
        ccd_center_points,
    )

    if design_type != "ccd":
        raise ValueError(
            f"n_center_points={n_center_points!r} names a rule for a central composite design; "
            f"design_type={design_type!r} takes a number of center runs."
        )
    if alpha not in (None, "rotatable") or (ccd["n_blocks"] or 1) > 1:
        raise ValueError(
            f"n_center_points={n_center_points!r} is Box and Hunter's rule for a rotatable CCD in one block; "
            f"with alpha={alpha!r} and n_blocks={ccd['n_blocks']!r}, give the number of center runs instead."
        )
    k = len(factors)
    if ccd["cube"] == "full":
        cube_runs = 2**k
    elif ccd["cube"] == "plackett_burman":  # rotatable; it has as many runs with one center run as with more
        cube_runs = len(
            _plackett_burman_cube([f.name for f in factors], (0, 1), lambda n_cube_runs: n_cube_runs**0.25)[0]
        )
    else:
        cube_runs = len(_fractional_cube(factors, ccd["generators"], ccd["resolution"])[0])
    return int(ccd_center_points(n_center_points, cube_runs, k, ccd["n_replicates"])), "rotatable"


def _center_runs_by_block(
    n_center_points: int | str | list[int] | None, design_type: str | None, n_blocks: int | None
) -> tuple[int | str | None, list[int] | None]:
    """Split center runs given block by block into their total and the list, for a blocked central composite design.

    A number, a rule's name or ``None`` passes through, with no list. A list or tuple is the center runs of each
    block of a blocked CCD, the cube blocks first and the axial block last, as a source prints them (NIST/SEMATECH
    e-Handbook 5.3.3.6.4); the axial distance that blocks the design orthogonally depends on them.

    Raises
    ------
    ValueError
        If the list is not for a CCD with as many blocks, a count is not a whole number >= 0, or the cube blocks
        take different numbers of center runs.
    """
    if not isinstance(n_center_points, (list, tuple)):
        return n_center_points, None
    counts = list(n_center_points)
    if design_type != "ccd" or n_blocks is None or len(counts) != n_blocks or n_blocks < 2:
        raise ValueError(
            "A list of center runs gives those of each block of a blocked central composite design, the cube "
            f"blocks first and the axial block last: design_type='ccd' with n_blocks={len(counts)}. Got "
            f"n_center_points={counts!r} with design_type={design_type!r} and n_blocks={n_blocks!r}."
        )
    if any(isinstance(c, bool) or int(c) != c or c < 0 for c in counts):
        raise ValueError(f"Each block's center runs must be a whole number >= 0; got n_center_points={counts!r}.")
    if len(set(counts[:-1])) > 1:
        # The cube blocks are halves (quarters, ...) of the cube: blocked orthogonally, each takes as many.
        raise ValueError(
            f"The cube blocks take the same number of center runs, as orthogonal blocking needs; got {counts[:-1]} "
            f"for the {len(counts) - 1} cube blocks."
        )
    counts = [int(c) for c in counts]
    return sum(counts), counts


def _check_counts(n_center_points: int | None, n_replicates: int, n_blocks: int | None) -> None:
    """Raise for a center-point, replicate or block count that cannot be meant literally."""
    if n_center_points is not None and (int(n_center_points) != n_center_points or n_center_points < 0):
        raise ValueError(f"n_center_points must be a whole number >= 0; got {n_center_points}.")
    if int(n_replicates) != n_replicates or n_replicates < 1:
        raise ValueError(f"n_replicates must be a whole number >= 1; got {n_replicates}.")
    if n_blocks is not None and (int(n_blocks) != n_blocks or n_blocks < 1):
        raise ValueError(f"n_blocks must be a whole number >= 1, or None; got {n_blocks}.")


def _refuse_unused_arguments(
    design_type: str,
    n_center_points: int | None,
    resolution: int | None,
    generators: list[str] | None,
    cube: str,
    n_groups: int | None = None,
    face_dimension: int | None = None,
) -> None:
    """Raise when an argument is given to a design type that would silently ignore it."""
    if face_dimension is not None and design_type != "extreme_vertices":
        raise ValueError(
            f"face_dimension={face_dimension!r} is the largest dimension of the faces whose centroids an "
            f"extreme-vertices design takes; design_type={design_type!r} does not use it. Use "
            "design_type='extreme_vertices'."
        )
    if n_groups is not None and design_type != "go_ssd":
        raise ValueError(
            f"n_groups={n_groups!r} is the number of groups of a group-orthogonal supersaturated design; "
            f"design_type={design_type!r} does not use it. Use design_type='go_ssd'."
        )
    takes_centers = _ADDS_CENTER_POINTS | _BUILDS_CENTER_POINTS | _OWN_CENTER_RUNS
    if n_center_points and design_type not in takes_centers:
        hint = (
            " Seed a center run with fixed_runs instead."
            if design_type in {*_OPTIMAL_FAMILIES, "alias_optimal"}
            else ""
        )
        raise ValueError(
            f"design_type={design_type!r} does not add center points, so n_center_points={n_center_points} "
            f"cannot be honored; leave it unset or 0.{hint}"
        )
    uses_fraction = design_type == "fractional_factorial" or (design_type == "ccd" and cube == "fractional")
    if not uses_fraction and (resolution is not None or generators is not None):
        raise ValueError(
            f"resolution and generators define a fractional factorial; design_type={design_type!r}"
            + (f" with cube={cube!r}" if design_type == "ccd" else "")
            + " does not use them. Use design_type='fractional_factorial', or a CCD with cube='fractional'."
        )


def _refuse_orthogonal_array(design_type: str | None, orthogonal_array: str | None) -> None:
    """Raise when ``orthogonal_array`` names an array for a design type other than a Taguchi design."""
    if orthogonal_array is not None and design_type != "taguchi":
        raise ValueError(
            f"orthogonal_array={orthogonal_array!r} names the array of a Taguchi design; "
            f"design_type={design_type!r} does not use it. Use design_type='taguchi'."
        )


def _refuse_categorical_method(design_type: str, categorical_method: str) -> None:
    """Raise when ``categorical_method`` asks a design type other than a DSD for ORTH-augment, which only a DSD has."""
    if categorical_method != "dsd" and design_type != "dsd":
        raise ValueError(
            f"categorical_method={categorical_method!r} chooses how a DSD adds two-level categorical factors; "
            f"design_type={design_type!r} does not use it."
        )


def _blocks_from_generators(design_type: str, block_generators: list[str], n_blocks: int | None) -> int:
    """Return the number of blocks the block generators make, refusing them on a design they cannot block."""
    if design_type not in ("full_factorial", "fractional_factorial"):
        raise ValueError(
            "block_generators confound interaction words with blocks in a two-level full or fractional "
            f"factorial; design_type={design_type!r} is blocked otherwise. Leave block_generators unset."
        )
    if isinstance(block_generators, str) or not block_generators:
        raise ValueError(
            f"block_generators must be a list of one or more words, such as ['ADE', 'BCE']; got {block_generators!r}."
        )
    return 2 ** len(block_generators) if n_blocks is None else n_blocks


def _center_mask(coded_matrix: np.ndarray, factors: list[Factor], metadata: dict[str, Any]) -> np.ndarray:
    """Mark the runs with every non-categorical factor at its center (0 in coded units).

    A conference-matrix fold-over's are the rows after its ``2m`` fold-over rows. They are found by
    position, as with one numeric factor its fold-over pair with that factor at 0 is at the center too (#1631).
    """
    columns = [j for j, f in enumerate(factors) if f.type != FactorType.categorical]
    if not columns or coded_matrix.dtype == object:
        return np.zeros(len(coded_matrix), dtype=bool)
    if metadata.get("conference_order"):
        return np.arange(len(coded_matrix)) >= 2 * metadata["conference_order"]
    return np.all(np.isclose(coded_matrix[:, columns].astype(float), 0.0), axis=1)


def _own_center_rows(
    design_type: str, coded_matrix: np.ndarray, factors: list[Factor], metadata: dict[str, Any]
) -> np.ndarray | None:
    """Return the center runs a design builds in, which replication leaves single; None for the others.

    In a CCD, Box-Behnken, DSD or OMARS design a center run is part of the construction,
    and ``n_center_points`` counts the design's center runs. Elsewhere a run at the center
    is an ordinary run (an optimal design may choose one), replicated with the rest.
    """
    if design_type in _BUILDS_CENTER_POINTS | _OWN_CENTER_RUNS:
        return _center_mask(coded_matrix, factors, metadata)
    return None


def _total_runs(
    n_rows: int, own_center_rows: np.ndarray | None, extra_center_points: int, n_replicates: int, own_copies: int
) -> int:
    """Count the finished design's runs: the replicated runs, then the center runs, its own ``own_copies`` times."""
    n_own = 0 if own_center_rows is None else int(own_center_rows.sum())
    return (n_rows - n_own) * n_replicates + n_own * own_copies + extra_center_points


def _replicate_budget(
    design_type: str,
    budget: int | None,
    factors: list[Factor],
    n_center_points: int | None,
    n_replicates: int,
    categorical_method: str,
) -> int | None:
    """Return the budget that sizes one replicate of a design that the budget sizes.

    ``budget`` counts every run of the finished design: each replicate, and the center runs made
    once (#1636). The design is built once and then replicated, so it is built for
    ``(budget - center runs) // n_replicates`` runs, plus the center runs it holds itself. A design
    type of fixed size takes the budget as given; the finished design is checked against it.
    """
    if budget is None or design_type in _FIXED_SIZE:
        return budget
    if design_type not in _OWN_CENTER_RUNS:
        return budget // n_replicates
    if design_type == "dsd":
        from process_improve.experiments.designs_response_surface import _dsd_centre_runs  # noqa: PLC0415

        own = _dsd_centre_runs(sum(f.type == FactorType.categorical for f in factors), categorical_method)
        copies = own_center_copies({"categorical_method": categorical_method}, n_replicates)
    else:  # an OMARS design built to a budget holds all its center runs (``center_runs``)
        own, copies = max(n_center_points or 1, 1), 1
    center_runs = max(n_center_points or 0, copies * own)
    return (budget - center_runs) // n_replicates + own


def _runs_counter(
    design_type: str, factors: list[Factor], n_center_points: int | None, n_blocks: int | None, n_replicates: int
) -> Callable[[np.ndarray, dict[str, Any]], int] | None:
    """Return a count of the finished design's runs for a DSD, whose blocks add center runs; None for the others."""
    if design_type != "dsd":
        return None

    def count(coded_matrix: np.ndarray, meta: dict[str, Any]) -> int:
        extra = _extra_center_points(design_type, n_center_points, coded_matrix, factors, n_blocks, meta, n_replicates)
        own_rows = _own_center_rows(design_type, coded_matrix, factors, meta)
        return _total_runs(len(coded_matrix), own_rows, extra, n_replicates, own_center_copies(meta, n_replicates))

    return count


def _dispatch_to_budget(
    dispatch_fn: Callable[..., tuple[np.ndarray, dict]],
    factors: list[Factor],
    dispatch_kwargs: dict[str, Any],
    budget: int | None,
    count: Callable[[np.ndarray, dict[str, Any]], int] | None,
) -> tuple[np.ndarray, dict]:
    """Build the largest design whose finished runs, counted by *count*, fit the budget.

    The center runs a DSD's blocks take depend on its runs (:func:`foldover_center_runs`), so a
    DSD they push over the budget is built again one size smaller, until it fits. When none fits,
    the smallest is returned and the budget check refuses it, naming its runs. A budget refused
    outright names the caller's budget, when the part of it for one replicate was refused.
    """
    built = None
    while True:
        try:
            coded_matrix, meta = dispatch_fn(factors, **dispatch_kwargs)
        except ValueError as err:
            if built is not None:
                return built
            if dispatch_kwargs["budget"] == budget:
                raise
            raise ValueError(
                f"{err} Here budget={dispatch_kwargs['budget']} is the part of budget={budget} for one of "
                f"n_replicates={dispatch_kwargs['n_replicates']} replicate(s), after the center runs made once."
            ) from err
        built = coded_matrix, meta
        if budget is None or count is None or count(coded_matrix, meta) <= budget:
            return built
        dispatch_kwargs["budget"] = len(coded_matrix) - 1


def _extra_center_points(
    design_type: str,
    n_center_points: int | None,
    coded_matrix: np.ndarray,
    factors: list[Factor],
    n_blocks: int | None = None,
    metadata: dict[str, Any] | None = None,
    n_replicates: int = 1,
) -> int:
    """Center runs to append to the dispatched design.

    A definitive screening design blocked by its fold-over pairs takes a center run for each
    block when their number is not given (Jones and Nachtsheim 2016): with fewer, the squares
    cannot all be estimated beside the blocks. With categorical factors it takes the mirrored
    pairs of center runs the squares need instead (:func:`foldover_center_runs`).
    """
    if design_type in _ADDS_CENTER_POINTS:
        return _default_center_points(factors) if n_center_points is None else n_center_points
    metadata = metadata or {}
    own_copies = own_center_copies(metadata, n_replicates)
    half = foldover_half(design_type, metadata, factors)
    if n_center_points is None and (n_blocks or 1) > 1 and half:
        n_center_points = foldover_center_runs(coded_matrix, factors, half, n_blocks or 1, n_replicates, own_copies)
    if design_type in _OWN_CENTER_RUNS and n_center_points is not None:
        return max(n_center_points - own_copies * int(_center_mask(coded_matrix, factors, metadata).sum()), 0)
    return 0


def _warn_if_saturated(design_type: str, result: DesignResult, factors: list[Factor]) -> None:
    """Warn when an optimal design of the default size has as many runs as its model has coefficients.

    The default, ``2 * k + 1`` runs or the model's size when that is more, leaves no run over to estimate error with
    for a quadratic model of two or more factors, and for an interactions model of three or more.
    """
    from process_improve.experiments.designs_optimal import _coded_rows  # noqa: PLC0415

    model_type = result.metadata["model_type"]
    rows = _coded_rows(factors, result.design, model_type)
    if result.blocks is not None:
        rows = np.hstack([rows, _block_columns(result.blocks, len(rows))])
    n_estimated = int(np.linalg.matrix_rank(rows))
    if len(rows) > n_estimated:
        return
    fitted = "is" if result.blocks is None else "and the blocks are"
    warnings.warn(
        f"This {design_type!r} design leaves no degrees of freedom for error once the {model_type!r} model {fitted} "
        f"fitted, so no effect can be tested: no budget was given, and the default is {len(rows)} runs for "
        f"{n_estimated} coefficients. Give a larger budget: each run beyond {len(rows)} is one degree of freedom.",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )


def _warn_if_no_error_df(
    design_type: str, result: DesignResult, factors: list[Factor], budget: int | None = None
) -> None:
    """Warn when a DSD or OMARS design leaves ``analyze_omars`` no degrees of freedom to estimate error.

    An optimal design is warned about when ``budget`` is None (:func:`_warn_if_saturated`): the caller who gave one
    chose its size. The mixture engines' own default leaves runs for error.

    The staged analysis estimates the error variance from what the full second-order model in the
    continuous factors, and the blocks of a blocked design, cannot fit. The default design for an
    even number of factors has none left, so the analysis has no t-test of each main effect: it judges
    them by their size and against the second-order terms, which misses main effects when
    second-order effects are active (the module documentation of ``omars`` has the numbers).
    """
    optimal = design_type in {*_OPTIMAL_FAMILIES, "alias_optimal"}
    if optimal and budget is None and all(f.type != FactorType.mixture for f in factors):
        _warn_if_saturated(design_type, result, factors)
    columns = [f.name for f in factors if f.type != FactorType.categorical]
    if design_type not in _OWN_CENTER_RUNS or not columns:
        return
    runs = result.design[columns].to_numpy(dtype=float)
    n_runs = len(runs)
    blocks = np.empty((n_runs, 0)) if result.blocks is None else _block_columns(result.blocks, n_runs)
    second_order = _full_second_order(runs, _quadratic_columns(runs))
    if n_runs > np.linalg.matrix_rank(np.hstack([np.ones((n_runs, 1)), blocks, runs, second_order])):
        return
    fitted, center_runs = ("is", 3) if result.blocks is None else ("and the blocks are", 1 + len(set(result.blocks)))
    warnings.warn(
        f"This {design_type!r} design leaves no degrees of freedom for error once the full second-order model {fitted} "
        f"fitted, so analyze_omars has no t-test of each main effect: it judges them by their size and against the "
        "second-order terms, which misses main effects when second-order effects are active. "
        f"Add center runs (for example n_center_points={center_runs}) or give a larger budget.",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )


def _with_the_blends_error_df(result: DesignResult, factors: list[Factor]) -> DesignResult:
    """Return the design with the terms of a mixture's Scheffé model, and what its runs leave for error, recorded.

    The terms are those the region can estimate, and the runs are all of the finished design's, replicates included.
    Nothing is recorded for a model that is not one Scheffé model of every component.
    """
    from process_improve.experiments.designs_mixture_constrained import (  # noqa: PLC0415
        SCHEFFE_MODELS,
        scheffe_matrix,
    )

    model = result.metadata.get("model_type")
    if model not in SCHEFFE_MODELS or any(f.type != FactorType.mixture for f in factors):
        return result
    terms = scheffe_matrix(np.ones((1, len(factors))), model).shape[1]
    terms -= len(result.metadata.get("inestimable_columns", []))
    result.metadata |= {"pi_n_terms": terms, "pi_df_residual": result.n_runs - terms}
    return result


def _alpha_inside_limits(design_type: str, alpha: str | float | None, factors: list[Factor]) -> str | float | None:
    """Return a CCD's axial distance: face-centered when none is given and a factor's range is a hard limit.

    The default axial distance steps past the ranges, which a hard limit forbids.
    """
    if design_type == "ccd" and alpha is None and any(f.hard_limits for f in factors):
        return "face_centered"
    return alpha


def _note_alpha_chosen(meta: dict, given: str | float | None, used: str | float | None) -> None:
    """Record why the axial distance is not the one asked for, when hard limits chose it."""
    if used != given:
        meta["alpha_reason"] = (
            "face-centered: a factor's range is a hard limit, and axial runs further out would pass it"
        )


def _note_runs_beyond_ranges(design_type: str, coded_matrix: np.ndarray, factors: list[Factor], meta: dict) -> None:
    """Record, and warn about, runs that set a continuous factor beyond its low or high value; refuse a hard limit.

    A CCD with ``alpha`` above 1 (rotatable, orthogonal or circumscribed) puts its axial
    runs at plus or minus ``alpha`` in coded units, which is past the ranges the
    factors were given. That is intended when the ranges are a convenient scale, and
    impossible when they are limits: a negative concentration, a temperature the
    equipment cannot reach. ``meta["runs_beyond_ranges"]`` maps each such factor to
    the lowest and highest setting the design asks for, in its own units. A factor
    whose range is a hard limit (``Factor.hard_limits``) cannot be set there, so the
    design is refused instead.
    """
    beyond: dict[str, dict[str, float]] = {}
    for j, factor in enumerate(factors):
        if factor.type != FactorType.continuous or factor.low is None or factor.high is None:
            continue
        column = coded_matrix[:, j].astype(float)
        if column.min() >= -1 - 1e-9 and column.max() <= 1 + 1e-9:
            continue
        mid, half = (factor.high + factor.low) / 2, (factor.high - factor.low) / 2
        beyond[factor.name] = {"lowest": float(mid + column.min() * half), "highest": float(mid + column.max() * half)}
    if not beyond:
        return
    meta["runs_beyond_ranges"] = beyond
    by_name = {f.name: f for f in factors}

    def said(names: list[str]) -> str:
        return "; ".join(
            f"{name} from {beyond[name]['lowest']:.4g} to {beyond[name]['highest']:.4g}"
            f"{' ' + by_name[name].units if by_name[name].units else ''}"
            f" against a range of {by_name[name].low:.4g} to {by_name[name].high:.4g}"
            for name in names
        )

    remedy = (
        " Use alpha='face_centered' to keep every run inside the ranges, or 'inscribed' to shrink the cube so the "
        "axial runs reach the ranges exactly."
        if design_type == "ccd"
        else ""
    )
    hard = [name for name in beyond if by_name[name].hard_limits]
    if hard:
        raise ValueError(f"This {design_type!r} design sets factors past their hard limits: {said(hard)}.{remedy}")
    detail = said(list(beyond))
    remedy = f" If the ranges are limits, mark them with hard_limits=True.{remedy}" if remedy else ""
    warnings.warn(
        f"This {design_type!r} design sets factors beyond the ranges given: {detail}.{remedy}",
        category=UserWarning,
        stacklevel=user_stacklevel(),
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def generate_design(  # noqa: PLR0913
    factors: list[Factor],
    design_type: str | None = None,
    budget: int | None = None,
    n_center_points: int | str | list[int] | None = None,
    n_replicates: int = 1,
    n_blocks: int | None = None,
    resolution: int | None = None,
    generators: list[str] | None = None,
    alpha: str | float | None = None,
    cube: str = "full",
    categorical_method: str = "dsd",
    constraints: list[Constraint] | None = None,
    hard_to_change: list[str] | None = None,
    model_type: str = "interactions",
    fixed_runs: pd.DataFrame | None = None,
    candidates: pd.DataFrame | None = None,
    random_state: int | np.random.Generator | None = 42,
    backend: str = "auto",
    block_generators: list[str] | None = None,
    orthogonal_array: str | None = None,
    potential_terms: str | Sequence[str] | None = None,
    tau: float = 1.0,
    alias_terms: str | Sequence[str] | None = None,
    min_d_efficiency: float = 0.9,
    theta: Mapping[str, float] | None = None,
    very_hard_to_change: list[str] | None = None,
    crossed: bool = False,
    n_groups: int | None = None,
    face_dimension: int | None = None,
) -> DesignResult:
    """Generate an experimental design matrix.

    Parameters
    ----------
    factors : list[Factor]
        Factor specifications.  Each ``Factor`` has a *name*, *type*
        (``"continuous"``, ``"categorical"``, ``"mixture"``), *low*/*high*
        bounds (for continuous), *levels* (for categorical), and optional
        *units*. The names ``"RunOrder"`` and ``"Block"`` are reserved for the
        columns the design adds.
    design_type : str or None
        One of ``"full_factorial"``, ``"fractional_factorial"``,
        ``"plackett_burman"``, ``"box_behnken"``, ``"doehlert"`` (a quadratic design of
        ``k^2 + k`` runs on a shell, plus center runs, that can be moved onto one of its runs or given
        another factor: see :mod:`~process_improve.experiments.designs_doehlert`),
        ``"regular_simplex"`` (Box's first-order design in ``k + 1`` runs, plus center runs; inside the
        ranges its slopes have ``k`` times the variance of a two-level design's in as many runs) and
        ``"koshal"`` (one factor at a time, a run per coefficient of ``model_type``): see
        :mod:`~process_improve.experiments.designs_saturated`, ``"three_level_screening"`` (27 runs in
        up to 13 factors, any five of which fit the full quadratic model: see
        :mod:`~process_improve.experiments.designs_three_level_screening`), ``"ccd"``, ``"dsd"``,
        ``"omars"``, ``"omars_ilp"``, ``"d_optimal"``, ``"i_optimal"``,
        ``"a_optimal"``, ``"e_optimal"``, ``"g_optimal"`` (smallest worst-case prediction
        variance over the region), ``"k_optimal"`` (best-conditioned ``X'X``), ``"alias_optimal"``
        (least aliasing of the ``alias_terms`` at a D-efficiency floor), ``"mixture"``,
        ``"mixture_screening"`` (Snee and Marquardt's ``3q + 1`` blends for screening ``q`` components;
        where upper bounds or constraints cut the simplex, ``q + 10`` runs or *budget* runs: vertices of
        the region and their centroid),
        ``"simplex_centroid"`` (Scheffé's ``2^q - 1`` blends of equal proportions of every set of
        components), ``"extreme_vertices"`` (McLean and Anderson's vertices, facet centroids and
        centroid of a constrained mixture region),
        ``"taguchi"``, ``"main_effects_plan"`` (factors of any level counts in an
        orthogonal array of ``budget`` runs, or the design nearest to one), ``"supersaturated"``,
        ``"go_ssd"`` (a group-orthogonal supersaturated design: factors in groups orthogonal to each
        other, and fake factors that estimate the error; see
        :func:`~process_improve.experiments.designs_supersaturated.dispatch_go_ssd`), and the
        space-filling types ``"latin_hypercube"``, ``"maximin_lhs"``, ``"uniform"``, ``"sobol"``,
        ``"halton"``, ``"maximin"``, ``"audze_eglais"``, ``"maximum_entropy"``,
        ``"imse"`` (least integrated mean squared prediction error of a Gaussian process),
        ``"maxpro"`` and ``"clustered_maxpro"`` (``budget`` runs,
        default ``10 * k``; the last also takes categorical factors). A ``"sobol"`` design is
        balanced when ``budget`` is a power of two, such as 16, 32 or 64, in a region with no limits.
        If ``None``, the design type is chosen automatically based on the
        factor count, budget, and constraints, so that the design, center points
        and replicates included, fits within *budget* (a warning is logged when no
        design does). *resolution* or *generators* choose a fractional factorial.
        An automatically chosen fractional factorial for six or more factors is
        the smallest one of resolution IV, and an automatically chosen D-optimal
        design is built for the largest model, up to *model_type*, that *budget* can
        estimate.
    budget : int or None
        Maximum number of runs the experimenter can afford, center points and
        replicates included. The optimal, mixture, space-filling and supersaturated
        designs (a group-orthogonal one to exactly *budget* runs, or ``ValueError`` naming
        the run counts that have one), and OMARS with a budget, are built to it (OMARS to the largest
        foldover size within it). Without a budget an optimal design has ``2k + 1`` runs, or one
        for each coefficient of the model when that is more, and a ``UserWarning`` says when that
        leaves no degrees of freedom for error. With *n_replicates*, a design the budget sizes is
        built for one replicate, ``(budget - center runs made once) // n_replicates``
        runs, and then replicated; ``ValueError`` is raised when the finished design,
        with the center runs that blocks add, has more runs than *budget*. A fractional
        factorial without *generators* is the minimum-aberration fraction of the largest
        power of two of runs that fits, at most the half fraction, with a ``UserWarning``
        when that is fewer runs than the budget leaves; with *resolution* as well, it
        must reach it. A Plackett-Burman design is the one of the largest multiple of 4
        runs that fits and that a Hadamard matrix is built for, at most the half fraction
        and 256 runs, with a ``UserWarning`` when that is fewer runs than the budget leaves.
        A family whose size the design structure fixes (full factorials, a fraction from
        *generators*, Box-Behnken, CCD, Doehlert, Taguchi, regular simplex, Koshal, three-level screening) raises
        ``ValueError`` when it needs more runs than *budget*. A DSD with a budget
        above its minimal size gains fake factors (error degrees of freedom); for an
        odd number of factors (5, 7, 9 or 11, all continuous), a budget of ``2k + 1``
        or ``2k + 2`` runs gives Jones and Nachtsheim's (2011) design of ``2k + 1``
        runs, two fewer than the default, whose main effects are slightly correlated.
    n_center_points : int, str, list of int or None
        Number of center runs in the whole design: they are not replicated with
        *n_replicates*, but for an ORTH-augment DSD's own, which balance its categorical
        columns and so are made once a replicate. ``None`` (the default) means 3 for the
        full and fractional factorials, Plackett-Burman, regular simplex, CCD and Box-Behnken designs, and
        the design's own center runs for the others; a Doehlert design takes 3 too, and
        needs at least one. A design whose factors are all
        categorical has no center, so ``None`` gives it none: a 3 x 3 factorial has
        9 runs. Give a number to add runs to it anyway. CCD, Box-Behnken and Doehlert
        designs place them within the design structure. For a DSD or OMARS design it is the total
        number of center runs, at least the one the design has (two for a DSD with
        categorical factors, four for the ORTH-augment method with two or more). A DSD
        or OMARS design that leaves the full second-order
        model no error degrees of freedom (the default for an even number of factors)
        warns, since :func:`analyze_omars` then has no t-test of each main effect; extra
        center runs fix that. Any other design type takes no center points, so a positive value
        raises ``ValueError``. For a CCD, ``"uniform_precision"`` or ``"orthogonal"``
        sets the number by Box and Hunter's rule for a rotatable design in one block
        (:func:`~process_improve.experiments.designs_response_surface.ccd_center_points`),
        and takes the rotatable axial distance: four factors get 7 or 12 center runs. With a
        fractional cube below resolution V, or a Plackett-Burman one, the design is not rotatable, so the
        rule does not hold, and a ``UserWarning`` says so. For a CCD in
        *n_blocks* blocks, a list gives the center runs of each block, the cube blocks
        first and the axial block last, as a source prints them: ``[2, 2, 2]`` for three
        blocks. The cube blocks take the same number. Without the list, half the total,
        rounded down, goes to the cube blocks and the rest to the axial block; without *alpha*, the
        cube blocks take the number nearest to half that they can share equally, as the
        orthogonal blocks need: of three center runs in three blocks, each block has one.
    n_replicates : int
        Number of replicates of the design's runs, center runs excepted but for an
        ORTH-augment DSD's own (default 1 = no replication): a 2^3 factorial with ``n_center_points=3`` and
        ``n_replicates=2`` has 16 factorial runs and 3 center runs. A CCD's orthogonal
        axial distance allows for it. Cannot be combined with *fixed_runs*.
    n_blocks : int or None
        Number of blocks the runs are made in (days, batches, raw-material lots), with
        a ``Block`` column on the design. A replicated two-level factorial first gives whole replicates to the
        blocks: three replicates in three blocks confound nothing, and two in four blocks split each replicate
        in two. A replicate, or an unreplicated design, is split by confounding chosen interactions with
        the blocks, the same in every replicate; ``metadata["blocking"]["confounded_with"]`` names them.
        With a categorical factor, the center runs can also confound a little of its effects, and a two-level
        factorial that no interactions split (one with a categorical factor in three blocks, say) is blocked as
        any other design is, by an exchange. So is one whose center runs, at a categorical factor's levels, let an
        exchange lose less than the interactions would: no more of the main effects, and less of the two-factor
        interactions. ``metadata["blocking"]["partly_confounded_with"]`` then gives each effect that differs
        between the blocks, and the fraction of its sum of squares that they explain (the main effects and the
        two-factor interactions alone past eight factors; a Plackett-Burman design in blocks does not report
        it). A fractional factorial
        whose fraction cannot be split so, with every main effect clear of the blocks, takes the fraction of
        least aberration, of the same number of runs, that can: five factors in 16 runs and 8 blocks are
        ``E=ABC``, of resolution IV. A ``UserWarning`` and ``metadata["fraction_note"]`` name both fractions;
        with *resolution*, the fraction must still reach it, and *generators* are never replaced. A CCD puts its
        axial runs in a block of their own and its cube runs in the others (``n_blocks`` 2, 3, 5, ...), the cube
        split as a factorial is; without *alpha* it takes the axial distance at
        which the blocks are orthogonal to every model term, squares included
        (``alpha_rule`` ``"orthogonal_blocks"``; Box and Hunter 1957), and
        ``metadata["blocking"]["orthogonal"]`` says whether they are. A D-, A- or I-optimal design from the built-in
        exchange chooses its runs for the model with the blocks as fixed effects, so the
        factor effects are estimated as precisely as they can be once block-to-block
        differences are removed (``metadata["blocking"]["method"]`` is
        ``"optimal_exchange"``); with *fixed_runs*, those runs are the first block, and
        the new runs fill the others. An alias-optimal design is chosen the same way, its
        aliasing measured for the model's terms adjusted for the blocks. A definitive screening design built from a
        conference matrix is blocked by its fold-over pairs: each run and its mirror
        image share a block, so the blocks are orthogonal to every main effect and to
        every fake factor (Jones and Nachtsheim 2016; ``metadata["blocking"]["method"]``
        is ``"foldover_pairs"``). With numeric factors only, each block has a center run:
        without *n_center_points* it has as many center runs as blocks; with fewer, the
        squares cannot all be estimated beside the blocks. With two-level categorical
        factors, the center runs (and a pair of the ORTH-augment method) go to a block in
        sets that cancel in every categorical column; without *n_center_points*, a pair of
        center runs, its categorical factors at opposite levels, is added for each block
        the squares need one in. A design with no numeric factor, and any other design,
        is split into near-equal blocks after it is built, chosen for the largest of the
        quadratic, interactions and main-effects models they leave estimable
        (``metadata["blocking"]["model"]``). A Box-Behnken or Doehlert design whose runs
        cannot hold the quadratic model and a mean for each block is blocked for a smaller
        model, with a ``UserWarning``; so is a three-level screening design whose blocks leave fewer
        factors than before in which every choice fits the quadratic model
        (``metadata["quadratic_projection"]``). An unreplicated Koshal design, which has no run to
        spare, refuses blocks.
    resolution : int or None
        Desired minimum resolution for fractional factorials (III=3, IV=4, V=5),
        and for the cube of a CCD with ``cube="fractional"``.
        The design is the minimum-aberration fraction with the fewest runs that
        reaches it. Without *resolution* or *generators*, a fractional factorial
        is the half fraction 2^(k-1), of resolution k. The result reports the
        resolution the design achieves. With *generators*, generators that fall
        short of it raise ``ValueError``. Any other design type raises
        ``ValueError``.
    generators : list[str] or None
        Explicit generators for fractional factorials (and the cube of a CCD with
        ``cube="fractional"``), e.g. ``["D=ABC", "E=AC"]``; ``"D=-ABC"`` gives the
        alternate fraction. When every factor has three levels (a continuous factor with
        three ``levels``, or a categorical factor with three), the generators make a
        3^(k-p) fraction in arithmetic modulo 3: ``"D=A2BC2"`` sets
        x_D = 2 x_A + x_B + 2 x_C (mod 3), the digits 0, 1 and 2 being each factor's
        levels from the lowest (see :mod:`~process_improve.experiments.designs_three_level`).
        Any other design type raises ``ValueError``.
    alpha : str, float, or None
        Axial distance for CCD designs: ``"rotatable"`` (which makes the design rotatable with a
        full cube or a fraction of resolution V or more; another cube warns, and sets
        ``metadata["rotatable"]`` to False), ``"face_centered"``,
        ``"inscribed"``, ``"spherical"`` (``k ** 0.5`` for ``k`` factors, the distance
        of the cube's corners), ``"orthogonal"`` (the default), or a positive number.
        Any other value raises ``ValueError``.
    cube : str
        For CCD designs, how to build the cube (factorial) portion:
        ``"full"`` (default) uses the complete 2^k factorial; ``"fractional"``
        uses a fractional factorial, keeping the run count practical for k >= 5.
        When ``"fractional"`` and *generators* or *resolution* is given, they
        define the cube; otherwise it is the minimum-aberration half-fraction,
        which must leave the full quadratic model estimable (resolution V, or for
        two and three factors Hartley's small composite design). A cube given that aliases
        two-factor interactions in pairs is built with a warning, for a model with
        one interaction of each pair; ``metadata["aliased_interactions"]`` lists the pairs.
        ``"plackett_burman"`` (3 or more factors) takes ``k`` columns of a Plackett-Burman
        design, a small composite design that for five factors and for seven or more has fewer
        runs than Hartley's (Draper and Lin, 1990); ``metadata["columns"]`` names the columns, chosen for
        the precision of the full quadratic model's coefficients, and
        ``metadata["largest_variance_inflation"]`` gives the least precise term and how many times its
        variance is inflated by the others. A ``UserWarning`` names it past 10 times.
    categorical_method : {"dsd", "orth"}
        For a DSD with two-level categorical factors, how they are added (Jones and
        Nachtsheim 2013): ``"dsd"`` (default), the DSD-augment method, two center runs
        and a little correlation between a categorical and the other main effects; or
        ``"orth"``, the ORTH-augment method, every main effect orthogonal to every other
        (up to four categorical factors) but partly aliased with some second-order
        effects, in the same runs for one categorical factor and two more center runs
        for more. Any other design type refuses ``"orth"``.
    constraints : list[Constraint] or None
        Inequalities on the continuous factors, in actual units, e.g.
        ``Constraint(expression="3*T + 5*D <= 600")``; a dict of ``Constraint`` fields or
        a bare expression string is accepted too. Honored by the optimal
        families (``"d_optimal"``, chosen automatically when constraints are given,
        ``"i_optimal"``, ``"a_optimal"``, ``"e_optimal"``, ``"g_optimal"`` and
        ``"k_optimal"``), whose runs are selected
        from a candidate set of feasible points; by ``"mixture"`` (linear constraints
        in the proportions); and by the ``"sobol"``, ``"halton"``, ``"maximin"``,
        ``"audze_eglais"``, ``"maximum_entropy"``, ``"maxpro"`` and
        ``"clustered_maxpro"`` space-filling designs. Other design
        types do not enforce them and set ``metadata["constraints_enforced"] = False``.
    hard_to_change : list[str] or None
        Names of hard-to-change factors, for a split-plot design: they are set once for
        each whole plot, and the design is D-, I- or A-optimal on the generalized least
        squares information ``X'V^-1 X``, with the whole-plot variance half the run-to-run
        variance. The runs are returned in the order the search leaves them, whole plot by whole
        plot, and ``random_state`` does not randomize it: before running, put the whole plots in
        random order, and the runs in random order within each (the user guide's page on
        split-plot experiments has the lines that do it). Only the optimal families build one, so
        any other *design_type* raises ``ValueError``; with *design_type* unset, a D-optimal design is chosen.
    model_type : str
        Model the optimal designs (``"d_optimal"``, ``"i_optimal"``,
        ``"a_optimal"``, ``"e_optimal"``, ``"g_optimal"``, ``"k_optimal"``) are built
        for: ``"main_effects"``, ``"interactions"`` (default), or ``"quadratic"``.  With a categorical factor present,
        ``"quadratic"`` builds a partial response-surface model (quadratics on
        the continuous factors only; the categorical enters as a main effect
        plus its interactions), since a categorical factor has no square.
        Ignored by the classical (non-optimal) design families, but for ``"koshal"``, which has one run
        for each of its terms. For mixture components it
        names a Scheffé model, and for components in groups (``Factor(group=...)``) one Scheffé
        model per group joined by ``*`` (see
        :func:`~process_improve.experiments.designs_mixture.dispatch_mixture`).
    fixed_runs : pandas.DataFrame or None
        Runs to hold fixed while the optimizer fills the rest (design augmentation), for the
        optimal families only (``"d_optimal"``, ``"i_optimal"``, ``"a_optimal"``, ``"e_optimal"``,
        ``"g_optimal"``, ``"k_optimal"``) and ``"alias_optimal"``. One row per
        fixed run, one column per factor, in the same coding as the returned design: continuous
        factors in coded ``[-1, 1]`` units, categorical factors as level labels, and mixture
        components as proportions that sum to 1 (blends already made, to which an optimal
        mixture design adds the blends that say most beside them).
        The fixed runs occupy the first rows of the result and ``budget`` counts them, so
        ``budget`` must exceed ``len(fixed_runs)``. A common use is to seed a center point. In a
        split-plot design (``hard_to_change``) they fill the first whole plots in order, and a whole
        plot that holds one keeps its hard-to-change settings. Raises ``ValueError`` if given for a
        non-optimal ``design_type``.
    candidates : pandas.DataFrame or None
        The settings the runs must be chosen from, for the optimal families only: for
        example historical operating points, the discrete settings a piece of
        equipment offers, or blends that can actually be made up. One row per
        candidate, one column per factor, in actual units (categorical factors as
        labels, mixtures as proportions). Replaces the generated candidate grid, so it
        also defines the region I-optimality averages over. Rows that break a
        constraint are dropped. A candidate may be chosen more than once, and
        ``metadata["selected_candidates"]`` counts the picks per index label.
    random_state : int, numpy.random.Generator or None
        Seeds the run-order randomization and any random search (default 42, so the
        same call gives the same design). ``None`` draws fresh entropy; see
        :doc:`/development/reproducibility`.
    backend : {"auto", "exchange", "pyoptex"}
        Engine for the optimal families. ``"auto"`` (default) and ``"exchange"`` use the
        built-in engines, so the same call gives the same design whether or not the
        optional pyoptex package is installed: the coordinate exchange of
        :func:`~process_improve.experiments.designs_split_plot.split_plot_design` for a
        split-plot design (``hard_to_change``), the candidate exchange otherwise.
        ``"pyoptex"`` asks for pyoptex's coordinate exchange.

        .. deprecated:: 2.7.0
            ``backend="pyoptex"`` will be removed in 3.0. The default built-in engines
            build every optimal design, split-plot designs included.
    block_generators : list[str] or None
        The interaction words that define the blocks of a two-level full or fractional
        factorial, in place of the words the library would choose: ``["ADE", "BCE"]``
        makes four blocks, with ADE, BCE and their product ABCD confounded with them
        (join names longer than one letter with ``*``). *n_blocks*, when given, must be
        2 to the power of their number. Words that confound a main effect, depend on
        each other, or lie in the fraction's defining relation are refused. For a
        fraction, ``metadata["blocking"]["aliases"]`` lists each confounded word's
        aliases, which go with it to the blocks: all of them up to 2,048 words in the defining
        relation, and past that the main effects and two-factor interactions. The words
        split every replicate of a replicated design alike.
    orthogonal_array : str or None
        For ``design_type="taguchi"``, the array to use in place of the smallest that
        holds the factors: a stored name such as ``"L8(2^7)"``, or the part before the
        bracket, such as ``"L8"`` (an outer array of eight runs for three noise factors,
        where the smallest would be the L4). When the array has a column of each factor's
        level count for every factor, the factors take the columns that alias least: four
        two-level factors in an L8 take columns 1, 2, 4 and 7, resolution IV; otherwise the
        columns are assigned in order. Refused for other design types, and when the array has
        no column for every factor.
    potential_terms : str, sequence of str or None
        For ``design_type="d_optimal"``, terms beyond ``model_type`` that may be active
        although the runs cannot estimate them all: a larger model type (``"interactions"``
        or ``"quadratic"``) for every term of it that ``model_type`` lacks, or the terms by
        name, an interaction as ``"A:B"`` and a square as ``"A^2"``. The design is then
        Bayesian D-optimal (DuMouchel and Jones 1994): the runs estimate the ``model_type``
        terms, which ``budget`` must cover, and are placed so that an active potential term
        biases those estimates little and can be detected. ``metadata["potential_terms"]``
        lists them, and :func:`~process_improve.experiments.evaluate_design` with
        ``alias_terms`` shows what each would do to the estimates. With ``n_blocks`` the
        block effects join the primary terms. Not with ``hard_to_change`` or mixture
        components.
    tau : float
        With ``potential_terms``, the prior standard deviation of a potential term's
        coefficient in units of the error standard deviation, the term scaled to a range
        of 1 over the candidates (default 1.0). A smaller value says the potential terms
        are less likely to matter, and near 0 the design is the D-optimal one for
        ``model_type`` alone.
    alias_terms : str, sequence of str or None
        For ``design_type="alias_optimal"``, the terms left out of ``model_type`` whose
        aliasing with its terms is made as small as possible (Jones and Nachtsheim 2011): a
        larger model type, or the terms by name, an interaction as ``"A:B"`` and a square as
        ``"A^2"``. ``None`` is the next larger model type. The design minimizes ``tr(A'A)``
        for the alias matrix ``A``, which ``metadata["alias_sum_of_squares"]`` reports.
        ``candidates``, ``constraints``, ``fixed_runs`` and ``n_blocks`` are honored;
        ``hard_to_change`` is refused.
    min_d_efficiency : float
        For ``design_type="alias_optimal"``, the least D-efficiency the design may have, as
        a fraction of the D-optimal design's for the same model, runs, candidates and
        ``fixed_runs`` (default 0.9). ``metadata["d_efficiency_relative_to_d_optimal"]`` reports the
        fraction reached.
    theta : mapping of str to float, or None
        For ``design_type="maximum_entropy"`` and ``"imse"``, the correlation parameter of each
        factor, by name, in 1 / (the factor's units squared): the responses of two runs that differ by
        ``d`` in that factor alone have correlation ``exp(-theta * d^2)`` under the
        Gaussian-process model the design is made for, so a larger ``theta`` says the
        response changes over a shorter distance. ``dict(zip(fit.inputs, fit.theta))`` passes
        the values :func:`~process_improve.experiments.gaussian_process.fit_gaussian_process`
        estimated from earlier runs. ``None`` uses, for ``"maximum_entropy"``,
        ``4 / (k range^2)`` for each of the ``k`` factors: a correlation of 0.37 between two
        runs half a range apart in every factor. For ``"imse"`` it uses ``4 / range^2``: that
        correlation between two runs half a range apart in one factor.
        ``metadata["theta"]`` reports the values used.
    very_hard_to_change : list[str] or None
        With ``hard_to_change``, the names of a second set of factors that are set for a group
        of runs, for a design with two kinds of plot. With ``crossed=False`` the design is a
        split-split-plot design: these factors are set once for each whole plot, the
        ``hard_to_change`` factors once for each subplot inside it, and the other factors for
        each run. The design has ``WholePlot`` and ``SubPlot`` columns. Each of the two
        variances is taken as half the run-to-run variance. The design is D-, I- or A-optimal,
        and ``candidates`` and blocks are refused. ``fixed_runs`` are the first runs. A whole plot
        or subplot that holds one keeps its settings for all its runs; in a strip-plot design, so
        do its row and its column. A search places each fixed run where its plots, or its row and
        column, hold no fixed run with other settings, so a design's own runs can often be grown
        to a larger budget. The fixed runs then take the plots of the new layout, not those they
        were run in. Fixed runs for which no such place is found are refused: then call
        :func:`~process_improve.experiments.designs_split_plot.split_split_plot_design` or
        :func:`~process_improve.experiments.designs_split_plot.strip_plot_design` with a layout that fits.
    crossed : bool
        ``True``, with ``hard_to_change`` and ``very_hard_to_change``, gives a strip-plot
        (two-way split-plot) design: the ``very_hard_to_change`` factors are set once for each
        row, the ``hard_to_change`` factors once for each column, and every row meets every
        column in one run, so ``budget`` is the rows times the columns; without ``budget``, the
        default is raised to the next such product. The design has ``Row`` and ``Column`` columns.
    n_groups : int or None
        For ``design_type="go_ssd"``, the number of groups of the design, its first group (the
        intercept and the fake factors) included: 2, or a multiple of 4 up to 200. ``None`` takes
        the most groups the run count allows, but no more than the factors fill. Any other design
        type raises ``ValueError``.
    face_dimension : int or None
        For ``design_type="extreme_vertices"``, the vertices and the centroids of every face of the
        region of dimension 1 to ``face_dimension`` (edges, 2-faces, ...), from 0 (the vertices
        alone) to ``q - 1`` for ``q`` components, which adds the overall centroid. Commercial
        software calls ``face_dimension + 1`` the design's degree. ``None`` takes McLean and
        Anderson's vertices, facet centroids and centroid. Any other design type raises ``ValueError``.

    Returns
    -------
    DesignResult
        Contains ``design`` (coded ``Expt``), ``design_actual`` (actual-units
        ``Expt``), ``run_order``, and design metadata (generators, defining
        relation, resolution, etc.). ``generators``, ``defining_relation`` and
        ``resolution`` describe the design built, and are ``None`` for a design
        without a defining relation. The metadata of a design of mixture components alone
        has ``pi_n_terms``, the terms of its Scheffé model that the region can estimate, and
        ``pi_df_residual``, the runs less those terms: 0 leaves no error to test a term with.
        Replicates give one, and check blends also test the fit of the model (see
        :func:`~process_improve.experiments.designs_mixture.dispatch_mixture`).

    Raises
    ------
    ValueError
        If *design_type* is unknown, if factor/budget constraints
        cannot be satisfied, or if an argument is given that the design type
        cannot honor.

    Examples
    --------
    >>> from process_improve.experiments import generate_design, Factor
    >>> factors = [
    ...     Factor(name="T", low=150, high=200, units="degC"),
    ...     Factor(name="P", low=1, high=5, units="bar"),
    ... ]
    >>> result = generate_design(factors, design_type="full_factorial")
    >>> result.design_actual
    """
    # --- Validate ----------------------------------------------------------
    if not factors:
        raise ValueError("At least one factor must be provided.")
    constraints = _as_constraints(constraints)
    ccd = {
        "cube": cube,
        "generators": generators,
        "resolution": resolution,
        "n_replicates": n_replicates,
        "n_blocks": n_blocks,
    }
    n_center_points, center_runs_per_block = _center_runs_by_block(n_center_points, design_type, n_blocks)
    n_center_points, alpha = _center_points_by_rule(n_center_points, design_type, factors, alpha, ccd)
    _check_counts(n_center_points, n_replicates, n_blocks)
    _refuse_orthogonal_array(design_type, orthogonal_array)

    auto_selected = design_type is None
    if design_type is None:
        design_type, resolution, model_type = _auto_design(
            factors,
            {
                "budget": budget,
                "constraints": constraints,
                "hard_to_change": hard_to_change or very_hard_to_change or crossed,
                "candidates": candidates,
                "resolution": resolution,
                "generators": generators,
                "model_type": model_type,
                "overhead": _RunOverhead(
                    _default_center_points(factors) if n_center_points is None else n_center_points, n_replicates
                ),
            },
        )
        if design_type == "supersaturated" and budget is not None:
            # The budget is a ceiling: the largest unaliased supersaturated run count under it.
            from process_improve.experiments.designs_supersaturated import supersaturated_runs  # noqa: PLC0415

            budget = supersaturated_runs(len(factors), budget)

    if design_type not in _DESIGN_REGISTRY:
        raise ValueError(f"Unknown design_type={design_type!r}.  Choose from: {', '.join(sorted(_DESIGN_REGISTRY))}.")
    _refuse_optimal_only_arguments(
        design_type,
        candidates,
        fixed_runs,
        {"hard_to_change": hard_to_change, "very_hard_to_change": very_hard_to_change, "crossed": crossed},
        factors,
        (potential_terms, alias_terms, theta),
    )
    _refuse_duplicate_names(factors)
    refuse_reserved_names(factors)
    _refuse_mixture_process(factors, design_type)
    _refuse_mixture_in_box_family(factors, design_type)
    _refuse_unsupported_categorical(factors, design_type, generators)
    _refuse_unused_arguments(design_type, n_center_points, resolution, generators, cube, n_groups, face_dimension)
    _refuse_categorical_method(design_type, categorical_method)
    if block_generators is not None:
        n_blocks = _blocks_from_generators(design_type, block_generators, n_blocks)

    # --- Dispatch ----------------------------------------------------------
    dispatch_fn = _DESIGN_REGISTRY[design_type]
    alpha_given, alpha = alpha, _alpha_inside_limits(design_type, alpha, factors)

    # Build kwargs for the dispatch handler
    dispatch_kwargs: dict[str, Any] = {
        "budget": _replicate_budget(design_type, budget, factors, n_center_points, n_replicates, categorical_method),
        "n_center_points": _default_center_points(factors) if n_center_points is None else n_center_points,
        "center_runs": max(n_center_points or 1, 1),
        "resolution": resolution,
        "generators": generators,
        "fraction_runs": _fraction_runs(
            None if generators or auto_selected else design_type,
            factors,
            budget,
            _RunOverhead(_default_center_points(factors) if n_center_points is None else n_center_points, n_replicates),
        ),
        "alpha": alpha,
        "cube": cube,
        "categorical_method": categorical_method,
        "hard_to_change": hard_to_change,
        "constraints": constraints,
        "model_type": model_type,
        "fixed_runs": fixed_runs,
        "random_state": random_state,
        "candidates": candidates,
        "backend": backend,
        # The optimal designs build blocks into the runs they choose; replicated, they are blocked afterwards.
        "n_blocks": n_blocks if n_replicates == 1 else None,
        "n_replicates": n_replicates,
        # A CCD is blocked by its portions, replicated or not; its axial distance depends on it.
        "blocks": n_blocks,
        # Whole replicates go to blocks first, so a fraction is only split into the blocks that are left; given
        # generators split every replicate.
        "blocks_of_a_replicate": (
            n_blocks if block_generators or not n_blocks else n_blocks // math.gcd(int(n_blocks), int(n_replicates))
        ),
        "center_runs_per_block": center_runs_per_block,
        "orthogonal_array": orthogonal_array,
        "potential_terms": potential_terms,
        "tau": tau,
        "alias_terms": alias_terms,
        "min_d_efficiency": min_d_efficiency,
        "theta": theta,
        "very_hard_to_change": very_hard_to_change,
        "crossed": crossed,
        "n_groups": n_groups,
        "face_dimension": face_dimension,
    }

    coded_matrix, meta = _dispatch_to_budget(
        dispatch_fn,
        factors,
        dispatch_kwargs,
        budget,
        _runs_counter(design_type, factors, n_center_points, n_blocks, n_replicates),
    )
    _note_alpha_chosen(meta, alpha_given, alpha)
    _refuse_unenforced_rules(factors, constraints, design_type, meta)
    if constraints and not meta.get("constraints_enforced"):
        # Only the optimal, mixture and sobol/halton/maximin paths honor constraints; say so on the result.
        logger.warning(
            "design_type=%r does not enforce constraints; use an optimal design ('d_optimal', 'i_optimal', ...), "
            "'mixture', or the 'sobol', 'halton' or 'maximin' space-filling designs.",
            design_type,
        )
        meta["constraints_enforced"] = False
    all_mixture = all(f.type == FactorType.mixture for f in factors)
    if all_mixture or meta.get("constraints_enforced") or any(f.min_when_used is not None for f in factors):
        # Record the region the runs were placed in, so evaluate_design and
        # optimize_responses can work over the same region (see DesignRegion).
        from process_improve.experiments.region import DesignRegion  # noqa: PLC0415

        meta["region"] = DesignRegion(factors, constraints if meta.get("constraints_enforced") else None).to_dict()

    extra_center_points = _extra_center_points(
        design_type, n_center_points, coded_matrix, factors, n_blocks, meta, n_replicates
    )
    _refuse_traces(design_type, coded_matrix, factors, extra_center_points, int(meta.get("n_fixed_runs", 0)))
    if not all_mixture and design_type != "mixture":
        _note_runs_beyond_ranges(design_type, coded_matrix, factors, meta)
    own_center_rows = _own_center_rows(design_type, coded_matrix, factors, meta)
    if budget is not None and not auto_selected:
        _refuse_over_budget(
            design_type,
            _total_runs(
                coded_matrix.shape[0],
                own_center_rows,
                extra_center_points,
                n_replicates,
                own_center_copies(meta, n_replicates),
            ),
            budget,
        )

    # A split-plot optimal design keeps its run order: the whole plots are part of the solution.
    split_plot = design_type in _OPTIMAL_FAMILIES and ("whole_plot" in meta or "row" in meta)

    result = build_design_result(
        coded_matrix=coded_matrix,
        factors=factors,
        design_type=design_type,
        n_center_points=extra_center_points,
        n_replicates=n_replicates,
        center_rows=own_center_rows,
        n_blocks=n_blocks,
        random_state=random_state,
        generators=meta.get("generators_used"),
        defining_relation=meta.get("defining_relation"),
        resolution=meta.get("resolution"),
        alpha=meta.pop("alpha_value", None),
        metadata=meta,
        # Mixture designs return proportions (actual units), not coded
        is_actual=design_type in _MIXTURE_FAMILIES or all_mixture,
        n_leading_fixed=int(meta.get("n_fixed_runs", 0)),
        randomize=not split_plot,
        block_generators=block_generators,
    )
    _warn_if_no_error_df(design_type, result, factors, budget)
    return _with_the_blends_error_df(result, factors)


def _refuse_traces(
    design_type: str, coded_matrix: np.ndarray, factors: list[Factor], n_center_points: int, n_fixed: int
) -> None:
    """Raise when a run sets a factor between 0 and its ``min_when_used``.

    The candidate exchange of the optimal designs keeps every run at 0 or at least the
    minimum. A classical design takes its levels from the factor's range alone, so its
    center points or its axial runs can fall between the two, and so can the runs of a
    split-plot design or of another backend. The first ``n_fixed`` runs are the caller's
    ``fixed_runs``, which are kept as given.
    """
    traces = []
    for j, f in enumerate(factors):
        if f.min_when_used is None:
            continue
        amount = np.asarray(coded_matrix[n_fixed:, j], dtype=float)
        if f.type != FactorType.mixture:  # a process factor is coded; a mixture component is a proportion as it is
            coded = np.append(amount, 0.0) if n_center_points else amount
            amount = (coded + 1.0) * f.high / 2.0  # type: ignore[operator]
        tol = 1e-9 * f.high  # type: ignore[operator]
        if np.any((amount > tol) & (amount < f.min_when_used - tol)):
            traces.append(f"{f.name} (min_when_used={f.min_when_used:g})")
    if traces:
        raise ValueError(
            f"design_type={design_type!r} sets {', '.join(traces)} between 0 and its minimum in some runs"
            f"{' or center points' if n_center_points else ''}. An optimal design ('d_optimal', 'i_optimal', "
            "'a_optimal') built by the candidate exchange keeps every run at 0 or at least the minimum; leave "
            "design_type unset to get one."
        )


def _refuse_one_types_arguments(
    design_type: str, potential_terms: object, alias_terms: object, theta: object = None
) -> None:
    """Raise when potential terms, alias terms or ``theta`` are given to a design type that does not use them."""
    if potential_terms is not None and design_type != "d_optimal":
        raise ValueError(
            "potential_terms give a Bayesian D-optimal design, so they need design_type='d_optimal'; "
            f"got design_type={design_type!r}."
        )
    if alias_terms is not None and design_type != "alias_optimal":
        raise ValueError(f"alias_terms need design_type='alias_optimal'; got design_type={design_type!r}.")
    if theta is not None and design_type not in ("maximum_entropy", "imse"):
        raise ValueError(
            "theta is the correlation parameter of design_type='maximum_entropy' and 'imse'; "
            f"got design_type={design_type!r}, which has no correlation to set."
        )


def _refuse_optimal_only_arguments(
    design_type: str,
    candidates: pd.DataFrame | None,
    fixed_runs: pd.DataFrame | None,
    plots: dict[str, Any],
    factors: list[Factor],
    one_types_arguments: tuple = (None, None),
) -> None:
    """Raise when an argument only the optimal families honor is given to another design type.

    ``candidates``, ``fixed_runs`` and the arguments in ``plots`` (``hard_to_change``,
    ``very_hard_to_change`` and ``crossed``) are those arguments; an
    alias-optimal design takes ``candidates`` and ``fixed_runs`` too. ``one_types_arguments`` are the
    potential terms, for the D-optimal design alone, the alias terms, for the
    alias-optimal one, and ``theta``, for the maximum entropy one. Only the optimal
    families build split-plot structure; any other design type would drop
    ``hard_to_change`` and randomize every run, resetting the hard-to-change factors from
    run to run.
    """
    _refuse_one_types_arguments(design_type, *one_types_arguments)
    families = ", ".join(sorted(_OPTIMAL_FAMILIES))
    given = [f"{name}={list(value) if isinstance(value, list) else value}" for name, value in plots.items() if value]
    if given and design_type not in _OPTIMAL_FAMILIES:
        if all(f.type == FactorType.mixture for f in factors):
            hint = "Split-plot mixture designs are not supported."
        else:
            hint = "Use design_type='d_optimal' or 'i_optimal', or leave design_type unset to choose one."
        raise ValueError(
            f"{', '.join(given)} asks for a split-plot design, which only the optimal design "
            f"families ({families}) build; design_type={design_type!r} would randomize every run. {hint}"
        )
    if candidates is not None and design_type not in {*_OPTIMAL_FAMILIES, "alias_optimal"}:
        raise ValueError(
            f"candidates is only supported for the optimal design families ({families}); "
            f"got design_type={design_type!r}."
        )
    if fixed_runs is not None and design_type not in {*_OPTIMAL_FAMILIES, "alias_optimal"}:
        raise ValueError(
            f"fixed_runs (design augmentation) is only supported for the optimal design families ({families}) "
            f"and 'alias_optimal'; got design_type={design_type!r}."
        )


def _refuse_over_budget(design_type: str, n_runs: int, budget: int) -> None:
    """Raise when the finished design needs more runs than the budget: a design type of fixed size, or blocks' runs."""
    if n_runs > budget:
        raise ValueError(
            f"design_type={design_type!r} gives {n_runs} runs (center points and replicates included), more than "
            f"budget={budget}. Use fewer center points or replicates, a smaller design, or design_type=None to "
            "choose one that fits."
        )


def _auto_design(factors: list[Factor], options: dict[str, Any]) -> tuple[str, int | None, str]:
    """Return the design type, resolution and model type for ``generate_design(design_type=None)``.

    *options* holds ``generate_design``'s ``budget``, ``constraints``, ``hard_to_change``,
    ``candidates``, ``resolution``, ``generators`` and ``model_type``, and the run
    ``overhead``.
    """
    resolution, model_type, budget = options["resolution"], options["model_type"], options["budget"]
    if options["candidates"] is not None:
        # A candidate set means "choose runs from these", which only the optimal families do.
        design_type = "d_optimal"
    elif resolution is not None or options["generators"] is not None:
        # Only a fractional factorial takes a resolution or generators.
        design_type = "fractional_factorial"
    else:
        design_type = _auto_select(
            factors, budget, options["constraints"], options["hard_to_change"], options["overhead"]
        )
    if (
        design_type == "fractional_factorial"
        and resolution is None
        and options["generators"] is None
        and len(factors) >= 6
    ):
        # Screening many factors: the smallest resolution IV fraction (main effects clear of
        # two-factor interactions), not the half fraction (512 runs for 10 factors).
        resolution = 4
    if design_type == "d_optimal" and budget is not None:
        model_type = _model_that_fits(factors, model_type, budget // options["overhead"].n_replicates)
    return design_type, resolution, model_type
