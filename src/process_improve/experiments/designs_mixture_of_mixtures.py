# (c) Kevin Dunn, 2010-2026. MIT License.

"""Mixture-of-mixtures designs: components in groups, each group a blend of its own.

The major components of a formulation (a fat phase, a sugar phase) are often blends
themselves. Every ingredient is then a minor component of one major component, which
``Factor(group=...)`` names. A component's value stays what it is in any mixture, its
fraction of the whole formulation, so the fractions of a run sum to 1, and a constraint
holds each group to its total: ``"0.4 <= butter + palm + shea <= 0.4"``.

With every group's total fixed, the components of group ``g`` range over a simplex of
their own, ``sum_j x_gj = c_g``, and the region is the product of those simplexes. The
model built here for that region is *crossed*: one Scheffé model per group, and every
term of one multiplied by every term of the others.
``"scheffe_quadratic * scheffe_linear"``, for a group of three components and a group
of two, has ``6 x 2 = 12`` terms. Three facts about it follow from that definition, and
the tests check each one:

- The crossed model spans the products of the groups' own polynomials. A group's Scheffé
  model is a space of polynomials on that group's simplex, and the products of the
  terms span the products of the polynomials.
- It takes no intercept. The product over the groups of ``sum_j x_gj`` is the constant
  ``prod_g c_g``, and it is the sum of the products of one component from each group,
  which are terms of every crossed model.
- The blends of the ``{q_g, m_g}`` simplex lattices, one lattice per group and every
  combination of their blends, estimate the crossed model of the Scheffé models of
  degree ``m_g`` (linear, quadratic, full cubic) with one run per term. The model
  matrix of those runs is the Kronecker product of the groups' own model matrices, and
  each of those has an inverse.

The design (:func:`mixture_of_mixtures_design`) is chosen from every combination of the
groups' candidate blends, by the Fedorov exchange the other optimal designs use. A
group's candidate blends are the region's (the vertices, edge points, face centroids
and centroid of
:func:`~process_improve.experiments.designs_mixture_constrained.mixture_candidates`),
read for that group's components alone.

A crossed model is not built when a group's total varies from blend to blend. Its
terms are products of fractions of the whole formulation, so it predicts zero for a
blend that leaves a group out, whatever the other groups hold. A Scheffé model in all
the components (``model_type="scheffe_quadratic"``) fits such a region.
"""

from __future__ import annotations

import functools
import itertools
import logging
from typing import TYPE_CHECKING

import numpy as np

from process_improve._random import check_random_state
from process_improve.experiments._count_rules import without_count_rules
from process_improve.experiments._criterion_report import ReportedModel
from process_improve.experiments.designs_constrained import (
    _N_G_REGION_SAMPLES,
    ConstrainedOptions,
    budget_beside_fixed_runs,
    fedorov_exchange,
    make_criterion,
    region_criterion_metadata,
    selection_counts,
)
from process_improve.experiments.designs_mixture_constrained import (
    _NO_USABLE_BLEND,
    _TOL,
    _fixed_blends,
    _fixed_run_metadata,
    _refuse_budget_short_of_fixed_blends,
    _traces,
    _unique_rows,
    _user_blends,
    candidate_blends,
    mixture_inequalities,
    mixture_sets,
    scheffe_model,
)
from process_improve.experiments.designs_mixture_process import (
    _EXTRA_RUNS,
    _N_REGION_SAMPLES,
    MAX_CANDIDATES,
    MixtureProcessModel,
    Term,
    scheffe_terms,
)
from process_improve.experiments.designs_utils import refuse_budget_below_model

if TYPE_CHECKING:
    from process_improve.experiments.factor import Constraint, Factor

logger = logging.getLogger(__name__)


def names_crossed_model(model_type: str) -> bool:
    """Say whether ``model_type`` is Scheffé model names joined by ``*``, and so not a formula."""
    parts = model_type.split("*")
    try:
        return len(parts) > 1 and all(scheffe_model(part.strip()) for part in parts)
    except ValueError:
        return False


def component_groups(factors: list[Factor]) -> dict[str, list[str]]:
    """Return the names of the components in each group, the groups in the order they first appear."""
    groups: dict[str, list[str]] = {}
    for factor in factors:
        if factor.group is not None:
            groups.setdefault(factor.group, []).append(factor.name)
    return groups


def crossed_scheffe_model(factors: list[Factor], model_type: str) -> MixtureProcessModel:
    """Build the crossed model ``model_type`` names: one Scheffé model per group of components.

    Parameters
    ----------
    factors : list[Factor]
        The mixture components, each with a ``group``.
    model_type : str
        One Scheffé model per group, joined by ``*`` and in the order the groups first
        appear among the factors: ``"scheffe_quadratic * scheffe_linear"``.

    Returns
    -------
    MixtureProcessModel
        The model: every term of the first group's Scheffé model multiplied by every
        term of the second's, and so on. Its name holds the Scheffé models' full names.

    Raises
    ------
    ValueError
        If a component has no group, there is one group only, or ``model_type`` does not
        name one Scheffé model per group.

    Examples
    --------
    >>> from process_improve.experiments import Factor
    >>> from process_improve.experiments.designs_mixture_of_mixtures import crossed_scheffe_model
    >>> fat = [Factor(name=n, type="mixture", group="fat") for n in ("butter", "palm", "shea")]
    >>> sugar = [Factor(name=n, type="mixture", group="sugar") for n in ("sucrose", "glucose")]
    >>> crossed_scheffe_model(fat + sugar, "scheffe_quadratic * scheffe_linear").n_parameters
    12
    """
    groups = component_groups(factors)
    ungrouped = [f.name for f in factors if f.group is None]
    if ungrouped or len(groups) < 2:
        raise ValueError(
            f"model_type={model_type!r} is a crossed model, one Scheffé model per group of components, so it "
            "needs two groups or more and every component in one. Give each mixture factor a group, e.g. "
            f"Factor(name='butter', type='mixture', group='fat'); the groups are {list(groups)}"
            + (f" and {ungrouped} have none." if ungrouped else ".")
        )
    parts = [scheffe_model(part.strip()) for part in model_type.split("*")]
    if len(parts) != len(groups):
        example = " * ".join(["scheffe_quadratic"] * len(groups))
        raise ValueError(
            f"model_type={model_type!r} names {len(parts)} Scheffé model(s) for the {len(groups)} groups "
            f"{list(groups)}. Give one per group, in that order, e.g. {example!r}."
        )
    terms: list[Term] = [()]
    for names, part in zip(groups.values(), parts, strict=True):
        terms = [term + more for term in terms for more in scheffe_terms(names, part)]
    return MixtureProcessModel(" * ".join(parts), tuple(terms))


def blending_products(factors: list[Factor]) -> list[str]:
    """Return the products of one component from each group, as a formula writes them: ``"butter:sucrose"``.

    Their sum is the product of the groups' totals, which is a constant when every total
    is fixed. They are to a crossed model what the components are to a Scheffé model: the
    terms that hold its intercept.
    """
    return [":".join(names) for names in itertools.product(*component_groups(factors).values())]


def group_totals(factors: list[Factor], blends: np.ndarray) -> dict[str, tuple[float, float]]:
    """Return the smallest and the largest total of each group over ``blends``, a column per factor."""
    columns = {f.name: j for j, f in enumerate(factors)}
    totals = {
        group: blends[:, [columns[name] for name in names]].sum(axis=1)
        for group, names in component_groups(factors).items()
    }
    return {group: (float(total.min()), float(total.max())) for group, total in totals.items()}


def _refuse_totals_that_vary(totals: dict[str, tuple[float, float]], model: MixtureProcessModel) -> None:
    """Raise when a group's total is not the same in every candidate blend."""
    varying = {group: limits for group, limits in totals.items() if limits[1] - limits[0] > _TOL}
    if varying:
        ranges = ", ".join(f"{group!r} from {low:.4g} to {high:.4g}" for group, (low, high) in varying.items())
        raise ValueError(
            f"The crossed model {model.name!r} needs every group held to a fixed total, and the region lets these "
            f"vary: {ranges}. Fix each total with a constraint, e.g. '0.4 <= butter + palm + shea <= 0.4', or use a "
            "Scheffé model in all the components (model_type='scheffe_quadratic'), which fits a region whose "
            "group totals vary."
        )


def _crossed_blends(
    factors: list[Factor], constraints: list[Constraint], blends: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return every combination of the groups' candidate blends that a run may use, as rows in the factors' order.

    A group's candidate blends are the distinct rows of ``blends`` in that group's
    columns. More than ``MAX_CANDIDATES`` combinations are sampled down to that number.
    A combination is dropped when it breaks a constraint that names components of
    several groups, holds a component between 0 and its ``min_when_used``, or uses a
    number of components that a ``count_nonzero`` limit does not allow.
    """
    position = {f.name: j for j, f in enumerate(factors)}
    columns = [[position[name] for name in names] for names in component_groups(factors).values()]
    parts = [_unique_rows(blends[:, group]) for group in columns]
    index = np.array(list(itertools.product(*(range(len(part)) for part in parts))))
    if len(index) > MAX_CANDIDATES:
        logger.info("%d candidate blends are too many to search; sampling %d of them.", len(index), MAX_CANDIDATES)
        index = index[np.sort(rng.choice(len(index), size=MAX_CANDIDATES, replace=False))]
    points = np.empty((len(index), len(factors)))
    for g, (group, part) in enumerate(zip(columns, parts, strict=True)):
        points[:, group] = part[index[:, g]]
    a_mat, b_vec = mixture_inequalities(factors, without_count_rules(constraints))
    usable = np.all(points @ a_mat.T <= b_vec + _TOL, axis=1) & ~_traces(factors, points)
    sets = mixture_sets(factors, constraints)
    if sets is not None:
        usable &= sets.allows(points)
    return points[usable]


def mixture_of_mixtures_design(
    factors: list[Factor],
    budget: int | None,
    constraints: list[Constraint] | None = None,
    options: ConstrainedOptions | None = None,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate an optimal design for components in groups, each group held to a fixed total.

    Parameters
    ----------
    factors : list[Factor]
        Mixture components, each with a ``group``; ``low`` and ``high`` are their bounds
        as fractions of the whole formulation.
    budget : int or None
        Number of runs. ``None`` means the model's number of terms plus 3. A budget below
        the number of terms raises a ``ValueError``. A candidate blend may be chosen more
        than once.
    constraints : list[Constraint] or None
        Linear inequalities in the fractions. They must hold every group to a fixed
        total, e.g. ``"0.4 <= butter + palm + shea <= 0.4"``; the last group's total
        follows from the others'.
    options : ConstrainedOptions or None
        ``model_type``, a crossed model (see :func:`crossed_scheffe_model`), and
        ``criterion``: ``"d_optimal"`` (default), ``"i_optimal"``, ``"a_optimal"``,
        ``"e_optimal"``, ``"g_optimal"`` or ``"k_optimal"``. ``candidates``: the blends
        the runs are chosen from, a column per component, in place of the region's; those
        that break a constraint, hold a component between 0 and its ``min_when_used``, or
        use a number of components a ``count_nonzero`` limit does not allow are left out.
        ``fixed_runs``: blends already made, a column per component, kept as given (a
        warning counts those outside the region); the budget counts them, and the design
        chooses the other runs beside them. A blend of five decimals or fewer meets a limit
        and sums to 1 to its rounding, and such a candidate is moved onto the limit.
    random_state : int, numpy.random.Generator or None
        Seed for the exchange's random starts and the region sample.

    Returns
    -------
    tuple[np.ndarray, dict]
        The blends ``(n_runs, n_components)`` as fractions whose rows sum to 1, and
        metadata. ``formula`` is the model's right-hand side, to give
        :func:`~process_improve.experiments.analyze_experiment`, ``component_groups``
        names each group's components and ``group_totals`` gives each group's total.

    Raises
    ------
    ValueError
        If a component has no group, the model does not name one Scheffé model per
        group, a group's total varies over the region, the region is empty, the
        candidate blends cannot support the model, a candidate or fixed run is not a
        blend, or the budget leaves no run to choose beside the fixed ones.
    """
    from process_improve.experiments.region import DesignRegion  # noqa: PLC0415  region imports this module

    opts = options if options is not None else ConstrainedOptions(model_type="scheffe_quadratic * scheffe_quadratic")
    constraints = list(constraints or [])
    model = crossed_scheffe_model(factors, opts.model_type)
    p = model.n_parameters
    rng = check_random_state(random_state)

    blends = candidate_blends(factors, constraints)
    if len(blends) == 0:
        raise ValueError(
            "Every candidate blend has a component between 0 and its min_when_used, or uses a number of components "
            "that a count_nonzero limit does not allow."
        )
    totals = group_totals(factors, blends)
    _refuse_totals_that_vary(totals, model)
    limits = mixture_inequalities(factors, without_count_rules(constraints))
    sets = mixture_sets(factors, constraints)
    labels: list = []
    if opts.candidates is None:
        points = _crossed_blends(factors, constraints, blends, rng)
    else:
        points, labels = _user_blends(factors, opts.candidates, *limits)
        usable = ~_traces(factors, points) & (True if sets is None else sets.allows(points))
        points, labels = points[usable], [label for label, keep in zip(labels, usable, strict=True) if keep]
        if not len(points):
            raise ValueError(_NO_USABLE_BLEND)
    fixed = _fixed_blends(factors, opts.fixed_runs)
    names = [f.name for f in factors]

    def model_rows(rows: np.ndarray) -> np.ndarray:
        return model.matrix({name: rows[:, j] for j, name in enumerate(names)})

    f_pool = model_rows(points)
    f_fixed = model_rows(fixed) if len(fixed) else np.empty((0, p))
    if np.linalg.matrix_rank(np.vstack([f_fixed, f_pool])) < p:
        raise ValueError(
            f"The region ({len(points)} candidate blends) cannot support the {model.name!r} model with {p} terms. "
            "Use a simpler model or loosen the constraints."
        )
    if budget is not None:
        refuse_budget_below_model(budget, p, repr(model.name))
    budget = budget_beside_fixed_runs(f_fixed, p, _EXTRA_RUNS) if budget is None else budget
    _refuse_budget_short_of_fixed_blends(f_fixed, budget)

    region = DesignRegion(factors, constraints)
    # The caller's blends stand for the region. shortcut: so do the candidate blends for a region made of pieces, which
    # no sampler here draws from; upgrade with such a sampler.
    stands_in = opts.candidates is not None or bool(region.gaps or region.counts)

    @functools.cache  # one draw, for the search and for the report of its design
    def region_blends() -> np.ndarray:
        return points if stands_in else region.sample(_N_REGION_SAMPLES, rng)

    criterion = make_criterion(opts.criterion, p, lambda: model_rows(region_blends()), f_pool)
    rows, value = fedorov_exchange(f_pool, budget - len(fixed), f_fixed, rng, criterion)
    meta = {
        "backend": "candidate_exchange",
        "method": f"{opts.criterion}_mixture_of_mixtures",
        "optimality_criterion": opts.criterion,
        "model_type": model.name,
        "formula": model.formula_rhs(),
        "n_parameters": p,
        "component_groups": component_groups(factors),
        "group_totals": {group: round((low + high) / 2.0, 12) for group, (low, high) in totals.items()},
        "n_candidates": len(points),
        "constraints": [c.expression for c in constraints],
        "constraints_enforced": True,
        **region_criterion_metadata(
            criterion,
            value,
            np.vstack([f_fixed, f_pool[rows]]),
            None if stands_in else lambda: ReportedModel(region, {}, model.matrix, model.degree(names)),
            lambda: [
                dict(zip(names, blends.T, strict=True)) for blends in (points, region_blends()[:_N_G_REGION_SAMPLES])
            ],
        ),
        **_fixed_run_metadata(fixed, factors, limits, sets),
    }
    if opts.candidates is not None:
        meta.update(
            candidate_source="user",
            n_candidates_supplied=len(opts.candidates),
            selected_candidates=selection_counts(labels, rows),
        )
    return np.vstack([fixed, points[rows]]), meta
