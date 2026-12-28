# (c) Kevin Dunn, 2010-2026. MIT License.

"""Response optimization for designed experiments (Tool 4).

Find optimal factor settings for one or multiple responses after fitting
a model with :func:`analyze_experiment` (Tool 3).

Implemented methods
-------------------
- **desirability** - Derringer-Suich desirability functions (single and
  multi-response) with ``scipy.optimize.minimize`` (SLSQP).
- **steepest_ascent** / **steepest_descent** - Move along the gradient
  of a first-order model from the design center, or from a base given.
- **stationary_point** - Locate the stationary point of a second-order
  model via ``numpy.linalg.solve``.
- **canonical_analysis** - Eigenvalue decomposition of the *B* matrix
  to classify the stationary point (max / min / saddle).
- **ridge_analysis** - Trace the constrained optimum along spheres of
  increasing radius, by solving Draper's secular equation for the
  Lagrange multiplier.
- **pareto_front** - The non-dominated set over several responses, via
  augmented Chebyshev scalarization on a Das-Dennis weight lattice.

:func:`feasible_region` answers the reverse question: at which settings every
response is predicted inside a specification window, and how surely a new run
there meets it.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import itertools
import logging
import math
import numbers
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from patsy import PatsyError
from scipy import optimize, special, stats

from process_improve._linalg import DEFAULT_RTOL, is_negligible, relative_tolerance
from process_improve._random import check_random_state
from process_improve._warnings import user_stacklevel
from process_improve.experiments._desirability import (
    SCORED_GOALS,
    check_goal,
    check_importances,
    individual_desirability,
    overall_desirability,
    smooth_scale,
)
from process_improve.experiments._exact_optimum import StraightRegion, exact_optimum
from process_improve.experiments._uniform_sampling import UniformSampler, _affine_form
from process_improve.experiments.designs_mixture_constrained import _ROUNDING, CUBIC_DIFFERENCE, _rounded

if TYPE_CHECKING:
    from process_improve.experiments._count_rules import UsedSets
    from process_improve.experiments.region import DesignRegion

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_METHODS = {
    "desirability",
    "steepest_ascent",
    "steepest_descent",
    "stationary_point",
    "canonical_analysis",
    "ridge_analysis",
    "pareto_front",
}

# ---------------------------------------------------------------------------
# Model evaluation layer
# ---------------------------------------------------------------------------


_POWER = re.compile(r"I\((\w+)\s*\*\*\s*(\d+)\)|(?:np\.)?power\((\w+)\s*,\s*(\d+)\)")


def _parse_term(term: str) -> tuple[str, ...]:
    """Classify a coefficient term name into its components.

    Returns
    -------
    tuple[str, ...]
        Empty tuple for ``"Intercept"``, single-element for linear,
        ``("A", "B")`` for interaction ``"A:B"``, ``("A", "A")`` for
        quadratic ``"I(A ** 2)"``, and each factor of a product of powers
        repeated as often as the power multiplies it: ``("A", "A", "A")`` for
        ``"I(A ** 3)"``, ``("A", "B", "B")`` for ``"A:I(B ** 2)"``.
    """
    if term == "Intercept":
        return ()

    # A power is ``I(A ** 2)`` (older statsmodels) or ``np.power(A, 2)`` /
    # ``power(A, 2)`` (newer). Both spellings appear in the wild depending on
    # the installed statsmodels / patsy version. SEC-27 (#276): if either is
    # missed, the term silently falls through to the linear branch and the
    # downstream surface / optimization produces wrong results.
    components: list[str] = []
    for part in term.split(":"):
        m = _POWER.fullmatch(part.strip())
        if m:
            components += [m.group(1) or m.group(3)] * int(m.group(2) or m.group(4))
        else:
            components.append(part)
    return tuple(components)


def _monomials(term: str) -> list[tuple[tuple[str, ...], int]]:
    """Return a term as a sum of signed products of factors.

    One product with sign +1 for every term :func:`_parse_term` reads. The full cubic Scheffe
    model's ``I(A * B * (A - B))`` is two: ``A * A * B`` with +1 and ``A * B * B`` with -1.
    Multiplied by other factors, as in ``I(A * B * (A - B)):z``, each of the two takes them.
    """
    parts = [part.strip() for part in term.split(":")]
    pairs = [match.groups() for part in parts if (match := CUBIC_DIFFERENCE.fullmatch(part))]
    rest = [part for part in parts if not CUBIC_DIFFERENCE.fullmatch(part)]
    monomials = [(_parse_term(":".join(rest)) if rest else (), 1)]
    for a, b in pairs:
        monomials = [
            (have + more, sign * s) for have, sign in monomials for more, s in (((a, a, b), 1), ((a, b, b), -1))
        ]
    return monomials


#: A contrast between the levels of a factor, as patsy names it: ``supplier[S.a]``, ``C(supplier)[T.b]``.
_CONTRAST = re.compile(r"(?:C\((\w+)[^\[]*\)|(\w+))\[[^\]]*\]")


def _refuse_contrasts(terms: list[str]) -> None:
    """Refuse terms that are contrasts of a categorical factor, saying what they are and what to do instead."""
    found = [match for term in terms for match in _CONTRAST.finditer(term)]
    if not found:
        return
    names = sorted({match.group(1) or match.group(2) for match in found})
    msg = (
        f"Cannot evaluate the model term(s) {terms}: they are contrasts between the levels of {names}, taken as "
        "categorical, and there is no setting between two levels to search or to step through. A categorical factor "
        "is taken with two levels only, named in the model as it is and not in C(). For one of three levels or more, "
        f"fit the runs of each level on their own, without {names}, find the best settings of each fit, and compare "
        "what they predict."
    )
    raise ValueError(msg)


def _term_monomials(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    *,
    max_order: int | None = None,
) -> list[list[tuple[tuple[str, ...], int]]]:
    """Return the signed products of factors of each coefficient's term, refusing a term that is not such a sum.

    Parameters
    ----------
    coefficients : list[dict]
        Each with ``"term"`` and ``"coefficient"``.
    factor_names : list[str]
        The factors a term may be built from.
    max_order : int or None
        The largest number of factors a term may multiply together; 2 for the
        second-order analyses, which work with ``b`` and ``B`` only. ``None``
        allows any product.

    Returns
    -------
    list[list[tuple[tuple[str, ...], int]]]
        For each coefficient, in order, the products of its term with their signs: see
        :func:`_monomials`.

    Raises
    ------
    ValueError
        If a term names something other than a product of whole powers of the
        factors and of cubic differences ``I(A * B * (A - B))`` (a categorical
        ``C(A)[T.1]``, a misspelt factor), or has a product of more than
        *max_order* components (``A:B:C`` or ``I(A ** 3)`` in a second-order
        analysis, which would otherwise be dropped and the analysis run on a
        truncated model).
    """
    terms = [_monomials(entry["term"]) for entry in coefficients]
    known = set(factor_names)
    unknown = [
        e["term"]
        for e, term in zip(coefficients, terms, strict=True)
        if any(not set(parts) <= known for parts, _ in term)
    ]
    if unknown:
        _refuse_contrasts(unknown)
        msg = (
            f"Cannot evaluate the model term(s) {unknown}: a term must be the intercept, a factor, or a product of "
            "factors and their whole powers such as 'A:B', 'I(A ** 2)' or 'A:I(B ** 2)', or the full cubic "
            "Scheffe model's 'I(A * B * (A - B))', over the factors "
            f"{factor_names}."
        )
        raise ValueError(msg)
    if max_order is not None:
        too_high = [
            e["term"]
            for e, term in zip(coefficients, terms, strict=True)
            if any(len(parts) > max_order for parts, _ in term)
        ]
        if too_high:
            msg = (
                f"This analysis needs a second-order model, with linear, two-factor interaction and squared "
                f"terms only; the model also has {too_high}. Use method='desirability' or 'pareto_front', "
                "which evaluate any polynomial, or refit without those terms."
            )
            raise ValueError(msg)
    return terms


def _refuse_missing_coefficients(coefficients: list[dict[str, Any]], of: str = "the model") -> None:
    """Refuse a coefficient that is missing or not a finite number, which would give a setting that is no answer."""
    missing = {
        entry["term"]: entry["coefficient"]
        for entry in coefficients
        if entry["coefficient"] is None or not math.isfinite(float(entry["coefficient"]))
    }
    if missing:
        msg = (
            f"The coefficients of {of} must be finite numbers; got {missing}. A fit that cannot estimate a term "
            "gives such a coefficient: leave the term out of the model and fit it again."
        )
        raise ValueError(msg)


def _parsed_terms(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    *,
    max_order: int | None = None,
) -> list[tuple[tuple[str, ...], float]]:
    """Return a model as products of factors with their coefficients, whose sum is the model.

    A term that is one product gives one entry. The full cubic Scheffe model's
    ``I(A * B * (A - B))`` gives two, with the coefficient and its negative. The arguments and
    the refusals are those of :func:`_term_monomials`.
    """
    _refuse_missing_coefficients(coefficients)
    terms = _term_monomials(coefficients, factor_names, max_order=max_order)
    return [
        (parts, sign * float(entry["coefficient"]))
        for entry, term in zip(coefficients, terms, strict=True)
        for parts, sign in term
    ]


def _build_model_evaluator(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
) -> Callable[[np.ndarray], float]:
    """Return a function ``f(point) -> float`` that evaluates the model.

    Parameters
    ----------
    coefficients : list[dict]
        Each dict has ``"term"`` and ``"coefficient"`` keys, as returned
        by ``analyze_experiment(..., analysis_type="coefficients")``.
    factor_names : list[str]
        Ordered factor names (e.g. ``["A", "B"]``).

    Returns
    -------
    callable
        ``f(x)`` where *x* is a 1-D array of coded factor values in the
        same order as *factor_names*.
    """
    name_to_idx = {n: i for i, n in enumerate(factor_names)}
    parsed = _parsed_terms(coefficients, factor_names)

    def _eval(x: np.ndarray) -> float:
        y = 0.0
        for components, coef in parsed:
            if len(components) == 0:
                # Intercept
                y += coef
            elif len(components) == 1:
                # Linear
                y += coef * x[name_to_idx[components[0]]]
            elif len(components) == 2:
                # Interaction or quadratic
                y += coef * x[name_to_idx[components[0]]] * x[name_to_idx[components[1]]]
            else:
                # Higher-order (unusual but handle gracefully)
                val = 1.0
                for c in components:
                    val *= x[name_to_idx[c]]
                y += coef * val
        return y

    return _eval


def evaluate_model(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    point: dict[str, float],
) -> float:
    """Evaluate predicted response at an arbitrary coded point.

    Parameters
    ----------
    coefficients : list[dict]
        Coefficient list from ``analyze_experiment``.
    factor_names : list[str]
        Ordered factor names.
    point : dict[str, float]
        Factor settings in coded units, e.g. ``{"A": 0.5, "B": -1.0}``.

    Returns
    -------
    float
        Predicted response value.
    """
    f = _build_model_evaluator(coefficients, factor_names)
    x = np.array([point[n] for n in factor_names], dtype=float)
    return float(f(x))


# ---------------------------------------------------------------------------
# Extract b vector and B matrix from second-order model
# ---------------------------------------------------------------------------


def _extract_b_and_B(  # noqa: N802
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Extract intercept, linear vector *b* and quadratic matrix *B*.

    For a second-order model ``y = b0 + b'x + x'Bx``, returns
    ``(b0, b, B)`` where *B* is symmetric with off-diagonal elements
    equal to half the interaction coefficients.

    Raises
    ------
    ValueError
        If a term is not part of a second-order model in *factor_names*; see
        :func:`_parsed_terms`.
    """
    k = len(factor_names)
    name_to_idx = {n: i for i, n in enumerate(factor_names)}
    b0 = 0.0
    b = np.zeros(k)
    B = np.zeros((k, k))

    for components, coef in _parsed_terms(coefficients, factor_names, max_order=2):
        if len(components) == 0:
            b0 = coef
        elif len(components) == 1:
            b[name_to_idx[components[0]]] = coef
        else:  # two components: _parsed_terms(max_order=2) refuses anything longer
            i = name_to_idx[components[0]]
            j = name_to_idx[components[1]]
            if i == j:
                # Quadratic term: coefficient is the diagonal of B
                B[i, i] = coef
            else:
                # Interaction: split equally across B[i,j] and B[j,i]
                B[i, j] = coef / 2.0
                B[j, i] = coef / 2.0

    return b0, b, B


# ---------------------------------------------------------------------------
# A Scheffe model: its components sum to 1
# ---------------------------------------------------------------------------

#: The methods that work inside a mixture region; the others ignore one.
_IN_A_MIXTURE_REGION = {"desirability", "pareto_front", "stationary_point", "canonical_analysis"}
#: What a result says when it was worked on the simplex.
_SUM_TO_ONE = "the components sum to 1"
#: How far below zero a component of a stationary blend may be, by rounding, and still be on the simplex.
_SIMPLEX_EDGE = 1e-9


def _is_blend_model(
    model: Mapping[str, Any], factor_names: list[str], region: DesignRegion | None, method: str
) -> bool:
    """Whether a model of at most second order is of a blend, whose components sum to 1.

    The components are not free to move one at a time, so the surface has no meaning off the
    simplex, and neither has a stationary point, a gradient or a sphere worked there. The model
    says that they are the components (:func:`is_of_a_blend`), and for a *method* that works in
    a mixture region, so does a *region* that is a mixture of its factors.

    Raises
    ------
    ValueError
        If the model is of a blend and cannot be read as one of all its factors:
        ``"mixture_components"`` that leave out a factor, a
        factor with no term of its own (the form of a mixture model crossed with process
        factors), or a region that is not a mixture of these factors.
    """
    terms = [parts for parts, _ in _parsed_terms(model["coefficients"], factor_names, max_order=2)]
    is_mixture = region is not None and region.kind == "mixture" and set(region.mixture_names) == set(factor_names)
    if is_mixture and method in _IN_A_MIXTURE_REGION:
        return True
    if not is_of_a_blend(model, factor_names, method):
        return False
    alone = {parts[0] for parts in terms if len(parts) == 1}
    others = set(factor_names) - set(model.get("mixture_components") or alone)
    if not others and (region is None or is_mixture):
        return True
    raise ValueError(_not_one_blend(method, others))


#: The methods that a stored result of a fit, which does not say whether it is of a blend, was never refused by for
#: its form: they still read it as a model of process factors. A model written by hand has no ``"coding"``.
_ANSWERS_A_STORED_FIT = {"desirability", "pareto_front", "steepest_path"}


def fit_says_blend(model: Mapping[str, Any]) -> bool | None:
    """Whether a fit is of a blend, by what it says of itself, or None when it says nothing.

    ``analyze_experiment`` names the ``"mixture_components"`` of a fit to blends, and gives an empty list for one
    whose runs show that the factors move freely. A result without the key, as one stored by an earlier version,
    still names its model, and a Scheffe model is of a blend.
    """
    from process_improve.experiments.designs_mixture_constrained import SCHEFFE_MODELS  # noqa: PLC0415

    if (components := model.get("mixture_components")) is not None:
        return bool(components)
    return True if (model.get("model_summary") or {}).get("model") in SCHEFFE_MODELS else None


def refuse_constant_total(model: Mapping[str, Any]) -> None:
    """Refuse a fit whose runs hold a total of the factors, other than 1, that no method or plot would keep.

    ``analyze_experiment`` gives it as ``"constant_total"``. The factors are then the parts of a blend in other
    units, percent say, or proportions that were rounded, and a setting at another total was never run.
    """
    held = model.get("constant_total")
    if not held:
        return
    names, low, high = held["factors"], held["low"], held["high"]
    if low is None:
        found = f"The runs hold a combination of the factors {names} constant"
        remedy = "Leave one of them out of the model, as the others set it, and fit it again."
    elif high - low <= _ON_RESTRICTION * abs(high):
        found = f"The runs hold the total of {names} at {high:g}"
        remedy = f"Give them as fractions of the total, each divided by {high:g}, so that they sum to 1, and fit again."
    else:
        found = f"The settings of {names} sum to between {low:g} and {high:g} in the runs"
        remedy = "Give them as fractions that sum to 1 in every run, and fit model='scheffe_quadratic' to them."
    msg = (
        f"{found}, so they are the parts of a blend and do not move one at a time: the model says nothing of a "
        f"setting with another total. {remedy}"
    )
    raise ValueError(msg)


def is_of_a_blend(model: Mapping[str, Any], factor_names: list[str], method: str) -> bool:
    """Whether a model of any order is of a blend: what its fit says, or else its form.

    The form decides only for a model whose fit says nothing (:func:`fit_says_blend`): one written by hand, or a
    stored result. ``y ~ A * B - 1`` of process factors has the form of a Scheffe model too, so the methods that
    answered for a stored result whatever its form (:data:`_ANSWERS_A_STORED_FIT`) still do. The Scheffe model of
    second order or more has no intercept and no power, and a blending term. The linear one has the form of any
    first-order model without an intercept, so it is not read as a blend.
    """
    if (says := fit_says_blend(model)) is not None:
        return says
    if "coding" in model and method in _ANSWERS_A_STORED_FIT:
        return False
    crossed = False
    for entry in model["coefficients"]:
        products = [parts for parts, _ in _parsed_terms([entry], factor_names)]
        if len(products) == 1 and len(set(products[0])) < max(len(products[0]), 1):
            return False  # the intercept or a power; a cubic difference, of two products, is a blending term
        crossed = crossed or len(set(products[0])) > 1
    return crossed


def check_components(model: Mapping[str, Any], factor_names: Sequence[str], region: DesignRegion | None = None) -> None:
    """Refuse ``"mixture_components"`` that name no factor of the model, or others than the *region*'s."""
    components = model.get("mixture_components") or []
    if isinstance(components, str) or (unknown := sorted(set(components) - set(factor_names))):
        wrong = components if isinstance(components, str) else unknown
        msg = f"mixture_components is a list of the model's factors, which are {list(factor_names)}; got {wrong!r}."
        raise ValueError(msg)
    if components and region is not None and region.mixture_names and set(components) != set(region.mixture_names):
        msg = (
            f"The model's mixture_components are {sorted(components)}, and the region's are "
            f"{sorted(region.mixture_names)}: give the region of the mixture the model was fitted to."
        )
        raise ValueError(msg)


def _components_of(
    fitted_models: Sequence[Mapping[str, Any]], factor_names: list[str], region: DesignRegion | None, method: str
) -> list[str]:
    """Return the mixture components, as the region names them for a *method* that works in one, or else the fits."""
    for model in fitted_models:
        check_components(model, factor_names, region)
    if region is not None and region.mixture_names and method in _IN_A_MIXTURE_REGION:
        return list(region.mixture_names)
    return list(dict.fromkeys(name for model in fitted_models for name in model.get("mixture_components") or ()))


def _in_proportions(model: dict[str, Any], components: Sequence[str]) -> dict[str, Any]:
    """Return *model* with its mixture *components* as proportions, in place of coded settings.

    A model of a mixture fitted in coded units has each component from -1 to +1 over its range, while the
    blends are searched as proportions, which are 0 or more and sum to 1. Each coded setting is
    ``(proportion - center) / half range``, so the model is written out again as a polynomial in the
    proportions, and the covariance of its coefficients with it. ``"component_coding"`` keeps the
    ranges, for the fitted object itself, which still takes coded settings.
    """
    coding = model.get("factor_coding") or {}
    ranges = {name: _span(coding[name]) for name in components if name in coding}
    if not ranges:
        return model
    left = {**model, "factor_coding": {name: how for name, how in coding.items() if name not in ranges}}
    if model.get("coding") == "actual":
        return left
    left["component_coding"] = {name: {"low": low, "high": high} for name, (low, high) in ranges.items()}
    order = {name: j for j, name in enumerate(model["factor_names"])}
    rows: dict[tuple[str, ...], np.ndarray] = {}  # each product of the new model, by the old coefficients
    for i, term in enumerate(_term_monomials(model["coefficients"], model["factor_names"])):
        for parts, sign in term:
            expanded: list[tuple[tuple[str, ...], float]] = [((), float(sign))]
            for part in parts:
                low, high = ranges.get(part, (-1.0, 1.0))
                slope, shift = 2.0 / (high - low), -(high + low) / (high - low)
                expanded = [
                    (more, value * by)
                    for product, value in expanded
                    for more, by in (((*product, part), slope), (product, shift))
                    if by != 0.0
                ]
            for product, value in expanded:
                row = rows.setdefault(
                    tuple(sorted(product, key=order.__getitem__)), np.zeros(len(model["coefficients"]))
                )
                row[i] += value
    change = np.array(list(rows.values()))
    values = change @ np.array([float(entry["coefficient"]) for entry in model["coefficients"]])
    left["coefficients"] = [
        {"term": _written(product), "coefficient": float(value)} for product, value in zip(rows, values, strict=True)
    ]
    if model.get("unscaled_covariance") is not None:
        covariance = np.asarray(model["unscaled_covariance"], dtype=float)
        left["unscaled_covariance"] = (change @ covariance @ change.T).tolist()
    return left


def _written(product: tuple[str, ...]) -> str:
    """Return the name of the term that is a product of factors, a power as ``I(A ** 2)``: see :func:`_parse_term`."""
    powers = [(name, product.count(name)) for name in dict.fromkeys(product)]
    return ":".join(name if n == 1 else f"I({name} ** {n})" for name, n in powers) or "Intercept"


def _not_one_blend(method: str, others: set[str]) -> str:
    """Say why *method* cannot read a Scheffe model as a blend of all its factors, *others* not being components."""
    return (
        f"The model is of a blend, by its mixture_components or by its form, that of a Scheffe model, but {method!r} "
        "cannot read it as a blend of all its factors"
        + (f": {sorted(others)} have no term of their own, or are not components" if others else "")
        + ". For a mixture with process factors, or a mixture region with other factors, use method='desirability' "
        "with the region."
    )


def _blends_of(
    fitted_models: list[dict[str, Any]],
    factor_names: list[str],
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None,
    method: str,
) -> DesignRegion | None:
    """Return the region of blends to search for models of a blend given without a region; None for other models.

    The stationary point of such a model is found on the simplex, so its best blend is too: the
    components are 0 or more and sum to 1, within any *search_bounds* given.

    Raises
    ------
    ValueError
        If a factor of the models is not a component, so that a region has to say what each factor
        is, or if one model is of a blend and another is not.
    """
    if method not in {"desirability", "pareto_front"}:
        return None
    of_a_blend = [is_of_a_blend(model, factor_names, method) for model in fitted_models]
    if not any(of_a_blend):
        return None
    components: set[str] = set()
    for model, blend in zip(fitted_models, of_a_blend, strict=True):
        parsed = [parts for parts, _ in _parsed_terms(model["coefficients"], factor_names)]
        says_process = "coding" in model or () in parsed or any(len(parts) > 1 for parts in parsed)
        if not blend and says_process:
            msg = (
                "One model is of a blend, by its mixture_components or by its form, that of a Scheffe model, and "
                "another is not, so nothing says whether the factors are proportions that sum to 1. Give the "
                "mixture region, or, for factors that are not proportions, an intercept of 0 in the model without one."
            )
            raise ValueError(msg)
        components |= set(model.get("mixture_components") or [parts[0] for parts in parsed if len(parts) == 1])
    if others := set(factor_names) - components:
        raise ValueError(_not_one_blend(method, others))
    # Lazy: region imports the design engines, which import this module.
    from process_improve.experiments.factor import Factor, FactorType  # noqa: PLC0415
    from process_improve.experiments.region import DesignRegion  # noqa: PLC0415

    limits = zip(factor_names, _resolve_search_bounds(search_bounds, factor_names), strict=True)
    return DesignRegion(
        [
            Factor(name=name, type=FactorType.mixture, low=max(low, 0.0), high=min(high, 1.0))
            for name, (low, high) in limits
        ]
    )


#: What 'canonical_analysis' says of a blend, in place of forms written for factors that move one at a time.
_NO_CANONICAL_FORM_OF_A_BLEND = (
    "The model is a model of a blend: its components sum to 1, so the canonical forms, which are written "
    "for factors that move one at a time, do not describe it. 'stationary_point' gives the stationary blend, "
    "its kind and the eigenvalues in the free directions of the simplex. Give restrictions that hold the "
    "components' total, such as ['x1 + x2 + x3 == 1'] with the components' names, for the canonical form in the "
    "directions that keep it."
)


def _blend_for_method(
    model: Mapping[str, Any],
    factor_names: list[str],
    region: DesignRegion | None,
    method: str,
    restrictions: tuple[np.ndarray, np.ndarray] | None = None,
) -> DesignRegion | bool:
    """Return whether *method* is to work on the simplex: False, True, or the mixture region to work in.

    The stationary point of a blend is found on the simplex. A path of steepest ascent and a
    ridge analysis step off it, so they refuse a blend, unless the ridge's *restrictions* hold
    the components' total, as Box and Draper (2007, Section 19.4) trace it; the ridge is then
    traced in the factors. A canonical analysis under such restrictions works in the directions
    that keep them (Section 20.4), and its stationary blend is judged against the mixture region.

    Raises
    ------
    ValueError
        If the model is a Scheffe model and *method* is ``"steepest_ascent"``,
        ``"steepest_descent"`` or ``"ridge_analysis"`` without restrictions, if *restrictions*
        do not hold the components' total, or hold it at 0 or less, or at other than 1 with a
        mixture region, or if the model cannot be read as a blend of all its factors
        (:func:`_is_blend_model`).
    """
    if method not in _SINGLE_RESPONSE_METHODS or not _is_blend_model(model, factor_names, region, method):
        return False
    total = None if restrictions is None else _held_total(*restrictions)
    if total is not None and (total <= 0 or (region is not None and abs(total - 1.0) > _ON_RESTRICTION)):
        msg = f"The restrictions hold the components' total at {total:g}, but " + (
            "the components of a blend take a positive total."
            if total <= 0
            else "a mixture region's proportions sum to 1."
        )
        raise ValueError(msg)
    if restrictions is not None and total is None:
        msg = (
            f"The model is a model of a blend, and the restrictions do not hold the components' total, so "
            f"{method!r} would leave the simplex. Give restrictions that hold it, such as "
            f"{' + '.join(factor_names)} == 1, or use method='desirability' with the mixture region to optimize."
        )
        raise ValueError(msg)
    if method == "ridge_analysis" and total is not None:
        return False
    if method not in {"stationary_point", "canonical_analysis"}:
        msg = (
            f"The model is a model of a blend, whose components sum to 1; {method!r} moves each factor "
            "on its own and would leave the simplex. Use method='stationary_point' for the stationary blend, or "
            "method='desirability' with the mixture region to optimize"
            + (
                f", or give the ridge restrictions that hold the components' total, such as "
                f"{' + '.join(factor_names)} == 1."
                if method == "ridge_analysis"
                else "."
            )
        )
        raise ValueError(msg)
    return True if region is None else region


def _blend_bounds(
    model: Mapping[str, Any], factor_names: list[str], restrictions: tuple[np.ndarray, np.ndarray] | None
) -> tuple[float, float] | None:
    """Return the bounds (0, total) each component of a blend keeps, when the restrictions hold the total; else None.

    Without them a ridge of a Scheffe model would be checked against the cube from -1 to 1, which holds
    negative proportions.
    """
    if restrictions is None or not _is_blend_model(model, factor_names, None, "ridge_analysis"):
        return None
    total = _held_total(*restrictions)
    return None if total is None else (0.0, total)


def _held_total(rows: np.ndarray, values: np.ndarray) -> float | None:
    """Return the sum of the settings that restrictions ``rows @ x = values`` hold, or None if they do not hold it."""
    ones = np.ones(rows.shape[1])
    weights = np.linalg.lstsq(rows.T, ones, rcond=None)[0]
    if np.linalg.norm(ones - rows.T @ weights) > _ON_RESTRICTION * np.sqrt(len(ones)):
        return None
    return float(weights @ values)


class _Frame(NamedTuple):
    """Coordinates ``v`` on the settings that keep linear restrictions: ``x = origin + basis.T @ v``.

    The rows of the basis ``T`` are orthonormal directions that keep the restrictions, so a step in ``v``
    is as long as the change in ``x`` it makes, and the eigenvalues of ``T B T'`` do not depend on the
    basis chosen. With no restrictions the origin is the design center and the basis the identity, so
    ``v`` is ``x``. For a blend the restriction holds the components' total at 1, and the origin is the
    centroid.
    """

    origin: np.ndarray
    basis: np.ndarray

    @classmethod
    def of(cls, restrictions: tuple[np.ndarray, np.ndarray] | None, k: int) -> _Frame:
        """Return the frame of the restrictions ``rows @ x = values``, about their point nearest the design center.

        That point lies in the span of the rows, so ``v = T x`` there and everywhere on the restrictions.
        """
        if restrictions is None:
            return cls(np.zeros(k), np.eye(k))
        return cls(_restricted_focus(*restrictions, None), restriction_basis(restrictions[0]))

    def surface(self, b0: float, b: np.ndarray, B: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Write ``b0 + b'x + x'Bx`` in ``v``: its value at the origin, its slope ``T(b + 2B origin)``, ``T B T'``."""
        origin, basis = self.origin, self.basis
        return float(b0 + b @ origin + origin @ B @ origin), basis @ (b + 2.0 * B @ origin), basis @ B @ basis.T

    def place(self, v: np.ndarray) -> np.ndarray:
        """Return the settings ``x`` at the coordinates ``v``."""
        return self.origin + self.basis.T @ v


# ---------------------------------------------------------------------------
# Stationary point
# ---------------------------------------------------------------------------


#: An eigenvalue of *B* this small, relative to the largest in magnitude, is
#: zero: the surface is flat along its eigenvector (a ridge), not curved. The
#: default of the ``flat_tolerance`` argument.
_FLAT_EIGENVALUE_TOL = 1e-8

#: An eigenvalue below this fraction of the largest in size, though above the flat
#: tolerance, gets a note: the surface is nearly flat along its eigenvector, and
#: the data may not tell it from a ridge (#789 B3).
_NEARLY_FLAT = 0.05


@dataclass
class _SurfaceShape:
    """The shape of a second-order surface ``b0 + b'x + x'Bx``, read off the eigenvalues of *B*."""

    classification: str
    flat: np.ndarray  # True for an eigenvalue that counts as zero
    drifts: bool  # b has a component along a flat direction, so there is no stationary point
    ridge_of: str | None = None  # "maxima", "minima" or "minimax" for a ridge system, else None


def _surface_shape(
    b: np.ndarray, eigenvalues: np.ndarray, eigenvectors: np.ndarray, flat_tolerance: float = _FLAT_EIGENVALUE_TOL
) -> _SurfaceShape:
    """Classify the surface, treating eigenvalues at most ``flat_tolerance`` of the largest in size as a ridge.

    All curved directions bending down gives a maximum, all bending up a
    minimum, and both a saddle. When some eigenvalue is zero the surface is a
    ridge system (Myers, Montgomery and Anderson-Cook, *Response Surface
    Methodology*, sec. 6.4): a *stationary ridge*, a line or plane of equal
    optima, when *b* has no component along the flat directions, and a *rising
    ridge*, with no stationary point, when it has one and the response keeps
    changing along them. The slope along the flat directions is judged as their
    eigenvalues are: at most ``flat_tolerance`` of the largest eigenvalue in size
    is none, so a ridge whose estimated slope is small is stationary. A flat
    direction beside curved ones of both signs, with no slope along it, is a line
    or plane of saddle centers: a stationary ridge of ``"minimax"`` form (Box and
    Draper 2007, Table 11.1 (E)).
    """
    scale = float(np.abs(eigenvalues).max())
    flat = np.abs(eigenvalues) <= flat_tolerance * scale
    slope = float(np.linalg.norm(eigenvectors[:, flat].T @ b))
    drifts = slope > max(_FLAT_EIGENVALUE_TOL * float(np.linalg.norm(b)), flat_tolerance * scale)
    curved = eigenvalues[~flat]
    if np.all(curved < 0):
        kind, ridge_of = "maximum", "maxima"
    elif np.all(curved > 0):
        kind, ridge_of = "minimum", "minima"
    elif flat.any() and not drifts:
        return _SurfaceShape("stationary_ridge", flat, drifts, "minimax")
    else:
        return _SurfaceShape("saddle_point", flat, drifts)
    if not flat.any():
        return _SurfaceShape(kind, flat, drifts)
    return _SurfaceShape("rising_ridge" if drifts else "stationary_ridge", flat, drifts, ridge_of)


def _eigen_by_size(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the eigenvalues of *B*, largest in size first, and their eigenvectors as columns in the same order."""
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    order = np.argsort(-np.abs(eigenvalues), kind="stable")
    return eigenvalues[order], eigenvectors[:, order]


def _refuse_unused_factors(coefficients: list[dict[str, Any]], factor_names: list[str], basis: np.ndarray) -> None:
    """Refuse a factor name that no model term uses: it would add a zero eigenvalue to *B* (#796 item 4).

    A row and column of zeros in *B* reads as a direction along which the surface is
    flat, so a maximum would be called a stationary ridge. Such a name is not a factor
    of the model: a block column, or a copy of a factor in other units. Restrictions
    whose directions, the rows of *basis*, all move a used factor leave no such direction:
    one that fixes the unused factor, for instance.
    """
    used = {part for parts, _ in _parsed_terms(coefficients, factor_names) for part in parts}
    unused = [name for name in factor_names if name not in used]
    if unused and np.linalg.matrix_rank(basis[:, [name in used for name in factor_names]]) < len(basis):
        msg = (
            f"No term of the model uses {unused}, so the second-order analysis would read each as a direction "
            "along which the surface is flat, and could call a maximum or minimum a ridge. Leave them out of "
            "factor_names."
        )
        raise ValueError(msg)


def _nearly_flat_note(eigenvalues: np.ndarray, shape: _SurfaceShape) -> str | None:
    """Say when a curved direction has an eigenvalue below :data:`_NEARLY_FLAT` of the largest in size."""
    scale = float(np.abs(eigenvalues).max())
    small = [i for i, ev in enumerate(eigenvalues) if not shape.flat[i] and abs(ev) < _NEARLY_FLAT * scale]
    if not small:
        return None
    sizes = ", ".join(f"{eigenvalues[i]:.4g} ({100 * abs(eigenvalues[i]) / scale:.2g}% of the largest)" for i in small)
    return (
        f"The surface is nearly flat along the eigenvector of the eigenvalue {sizes}: the data may not tell this "
        f"{shape.classification.replace('_', ' ')} from a ridge. flat_tolerance={_NEARLY_FLAT} reads it as flat."
    )


def _find_stationary_point(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    factor_ranges: dict[str, dict[str, float]] | None = None,
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
    flat_tolerance: float = _FLAT_EIGENVALUE_TOL,
    blend: DesignRegion | bool = False,
    restrictions: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Find the stationary point of a second-order response surface model.

    Solves ``2*B*x_s + b = 0`` for ``x_s``. For a Scheffe model of a *blend* it is solved in
    the free directions of the simplex, so the stationary point is a blend: its components
    sum to 1. Under *restrictions* it is solved in the directions that keep them (:class:`_Frame`).

    Parameters
    ----------
    coefficients : list[dict]
        Model coefficients.
    factor_names : list[str]
        Ordered factor names.
    factor_ranges : dict or None
        Maps factor name to ``{"low": float, "high": float}`` in actual
        units.  Used to convert coded -> actual.
    search_bounds : tuple[float, float] or dict[str, tuple[float, float]] or None
        Coded-unit region used to decide ``inside_design_space``. Pass a
        single ``(low, high)`` tuple to apply the same bounds to every
        factor, or a per-factor dict to give each factor its own bounds.
        Defaults to the factorial cube ``(-1, 1)`` for each factor when
        ``None``; supply a wider region for e.g. a central composite
        design's axial distance.
    flat_tolerance : float
        An eigenvalue of ``B`` at most this fraction of the largest in size is
        read as zero, a direction along which the surface is flat.
    blend : DesignRegion or bool
        ``True`` for a Scheffe model of a blend (:func:`_is_blend_model`), or its mixture
        region, whose limits then decide ``inside_design_space``; without a region a blend
        is inside when no component is negative. The point is in proportions, the
        ``eigenvalues`` are the ``q - 1`` of ``B`` in the free directions of the simplex,
        a ridge's point is the one nearest the centroid, and ``constraint`` says that the
        components sum to 1. *search_bounds* and *factor_ranges* are not used.
    restrictions : tuple[numpy.ndarray, numpy.ndarray] or None
        The rows and right-hand sides of linear restrictions ``rows @ x = values`` that the
        point keeps. The ``eigenvalues`` are then those of ``T B T'``, and a ridge's point is
        the one nearest the design center. With *blend* they hold the components' total, in
        place of the simplex, and there is no ``constraint``.

    Returns
    -------
    dict
        ``stationary_point_coded``, ``predicted_response``, ``classification``
        (``"maximum"``, ``"minimum"``, ``"saddle_point"`` or
        ``"stationary_ridge"``), ``eigenvalues`` (list of floats, spectrum of
        the pure-quadratic matrix ``B``, largest in size first, as
        :func:`_canonical_analysis` gives them), and ``inside_design_space`` (bool,
        whether the stationary point falls inside ``search_bounds``). Also
        includes ``stationary_point_actual`` when ``factor_ranges`` is provided.
        For a stationary ridge, where an eigenvalue is zero and every point
        along its eigenvector is equally good, the point reported is the one
        nearest the design center and ``ridge_of`` says whether the ridge is
        one of ``"maxima"``, ``"minima"`` or saddle centers, ``"minimax"``. ``classification_note`` says when
        an eigenvalue is small next to the largest though not flat, so the
        surface may be a ridge.

        Returns a dict with an ``error`` key instead when the model has no
        quadratic or interaction terms (or, under restrictions, no curvature in
        the directions they leave), or when there is no stationary point
        (a rising ridge, or a saddle that drifts along a flat direction); the
        latter also carries ``classification`` and ``eigenvalues``.
    """
    simplex = (np.ones((1, len(factor_names))), np.ones(1))  # the directions that hold the components' total at 1
    frame = _Frame.of(simplex if blend is not False and restrictions is None else restrictions, len(factor_names))
    b0, b, B = frame.surface(*_extract_b_and_B(coefficients, factor_names))

    if _no_curvature(B, coefficients):
        return {
            "error": "Model has no quadratic or interaction terms - cannot find stationary point."
            if restrictions is None and blend is False
            else _NO_CURVATURE_ON_RESTRICTIONS
        }
    _refuse_unused_factors(coefficients, factor_names, frame.basis)

    eigenvalues, eigenvectors = _eigen_by_size(B)
    shape = _surface_shape(b, eigenvalues, eigenvectors, flat_tolerance)
    if shape.drifts:
        follow = (
            "'ridge_analysis' with the same restrictions"
            if restrictions is not None
            else "method='desirability' with the region"
            if blend is not False
            else "'ridge_analysis' or steepest ascent/descent"
        )
        return {
            "error": (
                "No stationary point: B has a zero eigenvalue and the linear terms keep the response changing along "
                f"its eigenvector (a rising ridge). Use {follow} to follow it."
            ),
            "classification": shape.classification,
            "eigenvalues": [float(e) for e in eigenvalues],
        }

    # Solve 2*B*x_s = -b in the eigenbasis. Along a flat direction b has no
    # component, so any step there is equally stationary; take none, which gives
    # the stationary point nearest the center.
    curved = ~shape.flat
    v_s = eigenvectors[:, curved] @ (-0.5 * (eigenvectors[:, curved].T @ b) / eigenvalues[curved])
    x_s = frame.place(v_s)

    result: dict[str, Any] = {
        "stationary_point_coded": {n: float(x_s[i]) for i, n in enumerate(factor_names)},
        "predicted_response": float(b0 + b @ v_s + v_s @ B @ v_s),
        "classification": shape.classification,
        "eigenvalues": [float(e) for e in eigenvalues],
        "inside_design_space": _inside_design_space(x_s, factor_names, search_bounds, blend),
    }
    if shape.ridge_of is not None:
        result["ridge_of"] = shape.ridge_of
    if note := _nearly_flat_note(eigenvalues, shape):
        result["classification_note"] = note
    if blend is not False and restrictions is None:
        result["constraint"] = _SUM_TO_ONE  # the point is in proportions already: no other units to give
    elif blend is False and factor_ranges:
        result["stationary_point_actual"] = _coded_to_actual(result["stationary_point_coded"], factor_ranges)

    return result


def _inside_design_space(
    x_s: np.ndarray,
    factor_names: list[str],
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None,
    blend: DesignRegion | bool,
) -> bool:
    """Return whether a stationary point is inside the region the experiment covered.

    The default region is the factorial cube; a central composite design reaches further, so its axial
    distance can be supplied via *search_bounds*. A blend is inside its mixture region, or inside the
    simplex: no component negative.
    """
    if blend is True:
        return bool(np.all(x_s >= -_SIMPLEX_EDGE))
    if not isinstance(blend, bool):
        columns = [factor_names.index(name) for name in blend.names]
        return bool(blend.feasible(x_s[None, columns])[0])
    region = _resolve_search_bounds(search_bounds, factor_names)
    return bool(all(low <= value <= high for value, (low, high) in zip(x_s, region, strict=True)))


def _no_curvature(B: np.ndarray, coefficients: list[dict[str, Any]]) -> bool:
    """Whether *B*, written in a frame's coordinates, is what rounding leaves beside the model's coefficients.

    Judged beside them and not against a fixed size, a response in small units keeps its curvature.
    """
    sizes = [float(entry["coefficient"]) for entry in coefficients]
    return bool(is_negligible(B, sizes, rtol=_FITTED_ZERO).all())


#: What a second-order analysis under restrictions says when the surface has no curvature in the directions left.
_NO_CURVATURE_ON_RESTRICTIONS = (
    "The model has no curvature in the directions the restrictions leave, so it has no stationary point or "
    "canonical form there."
)


# ---------------------------------------------------------------------------
# Canonical analysis
# ---------------------------------------------------------------------------


def _canonical_analysis(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    flat_tolerance: float = _FLAT_EIGENVALUE_TOL,
    restrictions: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Canonical analysis of a second-order response surface model.

    Computes eigenvalues and eigenvectors of the *B* matrix to determine
    the shape and orientation of the response surface, largest eigenvalue in
    size first. An eigenvalue at most ``flat_tolerance`` of the largest in size
    is read as zero.

    Under *restrictions*, the rows and right-hand sides of linear restrictions
    ``rows @ x = values``, the surface is reduced in the directions that keep them
    (Box and Draper 2007, Section 20.4): with ``T`` from :func:`restriction_basis` and
    ``v = T x``, it is y = d0 + d'v + v'(T B T')v, and the eigenvalues and eigenvectors are
    those of ``T B T'``. The forms below are then about the restrictions' point nearest the
    design center, where ``v`` is 0, in place of the design center.

    Returns
    -------
    dict
        ``eigenvalues``, ``eigenvectors``, ``classification`` (``"maximum"``,
        ``"minimum"``, ``"saddle_point"``, ``"stationary_ridge"`` or
        ``"rising_ridge"``), and ``canonical_form_description``, which labels
        each canonical axis concave, convex, or flat (a zero eigenvalue). A
        ridge also carries ``ridge_of``, ``"maxima"``, ``"minima"`` or ``"minimax"``. A
        ``"saddle_point"`` with ``n_flat_axes`` above 0 is a rising ridge of saddle centers: a
        flat axis beside curved ones of both signs, with a slope along it. ``classification_note``
        says when an eigenvalue is small next to the largest though not flat. Under restrictions
        the ``eigenvectors`` are those of ``T B T'``, in the coordinates ``v``; ``canonical_axes``
        gives each axis in the factors.

        ``ridge_form`` is the surface in the ridge form of Box and Draper (2007,
        Eq. 11.1.2), the form a ridge is read in: y = y0 + sum of theta_i X_i + sum of lambda_i X_i^2,
        with X_i = v_i'(x - x0) and a linear term theta_i along the ridge's axes only. Its axis ``k``
        is that of the smallest eigenvalue in size, the ridge's direction; each flat axis is a
        direction of the ridge too. Its ``origin`` x0 is the point nearest the design center where
        the response stops changing along every other axis, the point R of Box and Draper's
        Section 11.2. It holds the ``origin`` (coded), the ``origin_response`` y0 there, the
        ``origin_distance`` OR from the design center (under restrictions, from their point nearest
        it, which for a blend is the centroid), the ``linear`` coefficient theta along
        the ridge, v_k'b, the ``slopes`` theta_i = v_i'b along each of the ridge's axes in the order
        of ``eigenvalues`` (``None`` along the others, whose X_i is centered), and each axis's
        ``offset``, the constant c_i of the plane X_i = v_i'x + c_i = 0. The form is exact for any
        surface: a maximum, minimum or saddle is a ridge whose smallest eigenvalue is not zero. Where
        flat eigenvalues are equal, their axes can be any orthonormal directions of the flat space,
        so only the slopes' combined size along it is defined.

        Box and Draper take several small eigenvalues as zero to read a surface as the nearest
        limiting form of their Table 11.1, a line or a plane of centers (Eqs. 11.2.3 and 11.2.4).
        A ``flat_tolerance`` that reads them as flat does that here: the ``classification``, and
        ``n_flat_axes``, the number of eigenvalues read as zero (1 a line, 2 a plane), name the
        form, and the ridge form's origin is then R on that line or plane, its ``origin_response``
        the response there and its ``slopes`` those along the line or plane. It is not Box and
        Draper's B canonical form, which is centered on the stationary point (below).

        ``rotated_form`` is Box and Draper's A canonical form (Eq. 10.3.9), the
        axes rotated about the design center: y = b0 + sum of theta_i X_i + sum of
        lambda_i X_i^2, with X_i = v_i'x. It holds the ``linear`` slope theta_i =
        v_i'b along every axis, in the order of ``eigenvalues``, and the
        ``stationary_point``, X_iS = -theta_i / (2 lambda_i) on each axis, ``None``
        along a flat one. It exists with or without a stationary point. Box and
        Draper's summary of it (Section 11.2) is there too: the ``unit_change``
        along each axis, r_i = (3 theta_i^2 + lambda_i^2)^(1/2), how much the
        response changes one unit either way along it (Eq. 11.2.5); and the
        ``stationary_point_distance`` D from the design center, ``None`` when an
        axis is flat.

        ``axis_angles`` gives, for each canonical axis in the order of
        ``eigenvalues``, its angle in degrees to each factor's axis, between 0
        and 90: arccos(|v_ij|). ``determinant`` is that of *B*, the product of
        the eigenvalues.

        When the surface has a stationary point x_s, ``canonical_axes`` gives
        each canonical variable W_i = v_i'(x - x_s) as its ``constant``,
        -v_i'x_s, and ``coefficients``: Box and Draper's B canonical form is
        y = y_s + sum of lambda_i W_i^2. Under restrictions v_i is the axis in the
        factors, the i-th column of ``T'M`` with ``M`` the ``eigenvectors``, so W = M'T(x - x_s)
        (Eq. 20.4.19); for the mixture restriction alone its coefficients sum to zero. Each
        axis then also gives ``zero_crossings``: for each factor, the coded point where the
        axis, the line through x_s along v_i, meets that factor's zero (an edge of a mixture),
        ``None`` where it runs parallel to it.

        Under restrictions, ``restricted_form`` is the surface in ``v = T x``: its ``basis``,
        the rows of ``T`` by factor name, as ``ridge_analysis`` gives them; its ``origin``, the
        restrictions' point nearest the design center, where ``v`` is 0, and the
        ``origin_response`` d0 there; the ``linear`` slope d = T(b + 2B origin) along each
        row of ``T``; and the ``stationary_point`` v_s = T x_s, ``None`` without one.

        Returns a dict with an ``error`` key instead when the model has no quadratic or
        interaction terms, or, under restrictions, no curvature in the directions they leave.
    """
    frame = _Frame.of(restrictions, len(factor_names))
    b0, b, B = frame.surface(*_extract_b_and_B(coefficients, factor_names))

    if _no_curvature(B, coefficients):
        return {
            "error": "Model has no quadratic or interaction terms - canonical analysis not applicable."
            if restrictions is None
            else _NO_CURVATURE_ON_RESTRICTIONS
        }
    _refuse_unused_factors(coefficients, factor_names, frame.basis)

    eigenvalues, eigenvectors = _eigen_by_size(B)
    shape = _surface_shape(b, eigenvalues, eigenvectors, flat_tolerance)
    axes = frame.basis.T @ eigenvectors  # each canonical axis's direction in the factors

    desc_parts = []
    digits = ".4f" if np.abs(eigenvalues).max() >= 0.01 else ".4g"  # four decimals show a small one as 0
    for i, (ev, is_flat) in enumerate(zip(eigenvalues, shape.flat, strict=True)):
        direction = "flat" if is_flat else ("concave" if ev < 0 else "convex")
        desc_parts.append(f"W{i + 1}: eigenvalue={ev:{digits}} ({direction})")

    result: dict[str, Any] = {
        "eigenvalues": [float(e) for e in eigenvalues],
        "eigenvectors": [[float(v) for v in eigenvectors[:, i]] for i in range(len(eigenvalues))],
        "classification": shape.classification,
        "n_flat_axes": int(shape.flat.sum()),
        "canonical_form_description": desc_parts,
        "factor_names": factor_names,
        "ridge_form": _ridge_form((b0, b, B), (eigenvalues, eigenvectors), frame, factor_names, shape.flat),
        "rotated_form": _rotated_form(b, eigenvalues, eigenvectors, shape.flat),
        # An axis has no direction along it, so its angle to a factor's axis lies in [0, 90] degrees.
        "axis_angles": [
            dict(zip(factor_names, map(float, np.degrees(np.arccos(np.clip(np.abs(v), 0.0, 1.0)))), strict=True))
            for v in axes.T
        ],
        "determinant": float(np.prod(eigenvalues)),
    }
    v_s = None
    if not shape.drifts:  # a stationary point exists: the B canonical form's axes are centered on it
        curved = ~shape.flat
        v_s = eigenvectors[:, curved] @ (-0.5 * (eigenvectors[:, curved].T @ b) / eigenvalues[curved])
        result["canonical_axes"] = _canonical_axes(axes, frame.place(v_s), factor_names, restrictions is not None)
    if shape.ridge_of is not None:
        result["ridge_of"] = shape.ridge_of
    if note := _nearly_flat_note(eigenvalues, shape):
        result["classification_note"] = note
    if restrictions is not None:
        result["restricted_form"] = {
            "basis": [dict(zip(factor_names, map(float, row), strict=True)) for row in frame.basis],
            "origin": dict(zip(factor_names, map(float, frame.origin), strict=True)),
            "origin_response": b0,
            "linear": [float(d) for d in b],
            "stationary_point": None if v_s is None else [float(v) for v in v_s],
        }
    return result


def _canonical_axes(axes: np.ndarray, x_s: np.ndarray, factor_names: list[str], crossings: bool) -> list[dict]:
    """Return each canonical variable W_i = v_i'(x - x_s), with *axes* the v_i as columns; with *crossings*, its edges.

    The axis, the line x_s + t v_i, meets a factor's zero at t = -x_s[j] / v_ij; it runs parallel to it when
    v_ij is rounding.
    """
    found = []
    for axis in axes.T:
        entry: dict[str, Any] = {
            "constant": float(-axis @ x_s),
            "coefficients": dict(zip(factor_names, map(float, axis), strict=True)),
        }
        if crossings:
            entry["zero_crossings"] = {
                name: None
                if abs(axis[j]) <= _SAME_DIRECTION
                else dict(zip(factor_names, map(float, x_s - x_s[j] / axis[j] * axis), strict=True))
                for j, name in enumerate(factor_names)
            }
        found.append(entry)
    return found


def _rotated_form(b: np.ndarray, eigenvalues: np.ndarray, eigenvectors: np.ndarray, flat: np.ndarray) -> dict[str, Any]:
    """Return Box and Draper's A canonical form (Eq. 10.3.9): the slope along each axis, and where it stops changing."""
    slopes = eigenvectors.T @ b
    stationary = [
        None if is_flat else float(-s / (2 * ev)) for s, ev, is_flat in zip(slopes, eigenvalues, flat, strict=True)
    ]
    return {
        "linear": [float(s) for s in slopes],
        "stationary_point": stationary,
        "unit_change": [float(np.sqrt(3 * s**2 + ev**2)) for s, ev in zip(slopes, eigenvalues, strict=True)],
        "stationary_point_distance": None if flat.any() else float(np.linalg.norm(slopes / (2 * eigenvalues))),
    }


def _ridge_form(
    surface: tuple[float, np.ndarray, np.ndarray],
    eigen: tuple[np.ndarray, np.ndarray],
    frame: _Frame,
    factor_names: list[str],
    flat: np.ndarray,
) -> dict[str, Any]:
    """Return Box and Draper's ridge form (Eq. 11.1.2), taking the last axis (the smallest eigenvalue) as the ridge.

    The origin x0 = -1/2 sum over the other curved axes of (v_i'b / lambda_i) v_i is the point nearest
    the center where the gradient has no component along them, so the form keeps a linear term only along
    the ridge. An axis whose eigenvalue is *flat* has no such point and is left out, as the last axis
    is (#965), and keeps its linear term too (#971 K2). *surface* is the fitted quadratic's intercept,
    linear vector b and matrix B, written in the *frame*'s coordinates, and *eigen* the eigenvalues of B
    and its eigenvectors as columns.
    """
    b0, b, B = surface
    eigenvalues, eigenvectors = eigen
    others = ~flat
    others[-1] = False
    origin = eigenvectors[:, others] @ (-0.5 * (eigenvectors[:, others].T @ b) / eigenvalues[others])
    slopes = eigenvectors.T @ b  # the origin has no part along an axis left out, so its slope there is v_i'b
    return {
        "ridge_axis": len(eigenvalues) - 1,
        "origin": dict(zip(factor_names, map(float, frame.place(origin)), strict=True)),
        "origin_response": float(b0 + b @ origin + origin @ B @ origin),
        "origin_distance": float(np.linalg.norm(origin)),
        "linear": float(slopes[-1]),
        "slopes": [None if centered else float(slope) for slope, centered in zip(slopes, others, strict=True)],
        "offsets": [float(-eigenvectors[:, i] @ origin) for i in range(len(eigenvalues))],
    }


# ---------------------------------------------------------------------------
# Steepest ascent / descent
# ---------------------------------------------------------------------------


def _steepest_path(
    model: dict[str, Any],
    step_size: float = 0.5,
    n_steps: int = 10,
    direction: str = "ascent",
    factor_ranges: dict[str, dict[str, float]] | None = None,
    region: DesignRegion | None = None,
    base: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return the path of steepest ascent (or descent) from *base*, for ``optimize_responses``.

    :func:`~process_improve.experiments.sequential.steepest_path` sets the path out; this steps
    ``step_size``, a distance in coded units, as ``optimize_responses`` does.

    Parameters
    ----------
    model : dict
        The fitted model: its ``coefficients`` and its ordered ``factor_names``.
    step_size : float
        Euclidean distance, in coded units, between successive points on the
        path (default 0.5). Each step moves every factor in proportion to its
        slope, so a factor moves by ``step_size * b_j / ||b||``.
        Must be positive.
    n_steps : int
        Number of steps to take away from the base (default 10).
        The returned ``steps`` list has ``n_steps + 1`` entries because it
        also includes step 0 at the base.
    direction : str
        ``"ascent"`` or ``"descent"``.
    factor_ranges : dict or None
        For coded → actual conversion.
    region : DesignRegion or None
        A box region whose linear constraints, in actual units, the path turns along, with the
        ends of each factor with ``hard_limits`` (:func:`_path_limits`).
    base : Mapping[str, float] or None
        The coded point the path starts from, by factor name; a factor not named is at 0. By
        default the path starts at the design center.

    Returns
    -------
    dict
        The path as :func:`~process_improve.experiments.sequential.steepest_path` returns it,
        or ``{"error": ...}`` when the model is flat at the base: every linear coefficient is
        zero, for a path from the center.

    Raises
    ------
    ValueError
        If *step_size* is not a positive finite number or *n_steps* < 1: a
        negative step would walk the path the wrong way. If *base* names a factor the model
        lacks or gives a value that is not finite. Also if *region* has constraints on
        categorical factors, or a linear one that names a factor the model lacks or that the
        base breaks, or the limits stop the path at its base
        (:func:`~process_improve.experiments.sequential.steepest_path`).
    """
    from process_improve.experiments.sequential import NoSteepestDirectionError, _path_from  # noqa: PLC0415

    if not (np.isfinite(step_size) and step_size > 0):
        msg = f"step_size must be a positive number of coded units; got {step_size}."
        raise ValueError(msg)
    if n_steps < 1:
        msg = f"n_steps must be at least 1; got {n_steps}."
        raise ValueError(msg)
    factor_names = model["factor_names"]
    start = _coded_point(base or {}, factor_names, "base")
    coding, constraints = _path_limits(region, factor_names, dict(factor_ranges or {}))
    # A model of a blend was refused before this, so the path is told not to read the model by its form again.
    path_model = {"coefficients": model["coefficients"], "factor_names": factor_names, "factor_coding": coding}
    path_model["mixture_components"] = []
    goal = "minimize" if direction == "descent" else "maximize"
    try:
        return _path_from(path_model, start, step_size, n_steps, goal, constraints)  # type: ignore[arg-type]
    except NoSteepestDirectionError as flat:
        return {"error": "All linear coefficients are zero - no steepest direction." if base is None else str(flat)}


def _path_limits(
    region: DesignRegion | None, factor_names: list[str], coding: dict[str, dict[str, float]]
) -> tuple[dict[str, dict[str, float]], list[str] | None]:
    """Return the coding of a path of steepest ascent, and the limits it turns along, from a box region.

    The limits are the region's linear inequalities, in actual units, and the ends of each of the
    model's factors with ``hard_limits``; the other ends are no limit, as the path is for leaving
    the box. A constraint joined with ``and`` is split into its clauses, a ``not`` written out and a
    chain split into its comparisons, so each linear piece holds the path. A path is straight
    between its turns, so it cannot follow a limit that is not linear, such as ``A * B <= 1000``,
    a ``count_nonzero`` rule, or the gap below a factor's ``min_when_used``: these are left out,
    with a warning that names them. The region's factors code those that *coding* leaves out.

    Raises
    ------
    ValueError
        If *region* has constraints on categorical factors: each combination of their levels
        has its own region.
    """
    if region is None:
        return coding, None
    from process_improve.experiments._count_rules import is_count_rule  # noqa: PLC0415
    from process_improve.experiments.sequential import _linear_pieces  # noqa: PLC0415

    _refuse_rules(region)
    numeric = [factor for factor in region.factors if factor.name in region.names]
    # A coded model's actual units are its coding's; the region's ends code a factor only where that is missing.
    coding = {**{f.name: {"low": float(f.low), "high": float(f.high)} for f in numeric}, **coding}  # type: ignore[arg-type]
    written = [constraint.expression for constraint in region.constraints]
    # The region's inequalities: an ``and`` split into its clauses, a ``not`` written out, a count rule's place held.
    plain = [text for source, text in region._plain if not is_count_rule(written[source])]
    linear, curved = _linear_pieces(numeric, plain)
    gaps = [
        f"{f.name} == 0 or {f.name} >= {f.min_when_used:g}"
        for f in numeric
        if f.min_when_used is not None and f.name in factor_names
    ]
    if left_out := [text for text in written if is_count_rule(text)] + curved + gaps:
        warnings.warn(
            f"A path of steepest ascent or descent turns along linear limits only; it leaves out {left_out}, "
            "which its steps may break.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return coding, linear + [
        f"{f.name} {sign} {end}"
        for f in numeric
        if f.hard_limits and f.name in factor_names
        for sign, end in ((">=", f.low), ("<=", f.high))
    ]


def _resolve_search_bounds(
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None,
    factor_names: list[str],
) -> list[tuple[float, float]]:
    """Return per-factor coded bounds for the region to search.

    The default of (-1, 1) is the factorial cube, which is the right region for
    a two-level design. It is not the right region for a central composite
    design, whose axial runs sit at plus or minus alpha: restricting the search
    to the cube there would refuse to consider settings the experiment actually
    covered. Pass the design's axial distance to search the whole region.

    Parameters
    ----------
    search_bounds : tuple, dict, or None
        A single ``(low, high)`` pair applied to every factor, or a mapping from
        factor name to its own pair. Factors absent from the mapping fall back to
        (-1, 1). ``None`` means (-1, 1) throughout.
    factor_names : list[str]
        Ordered factor names.

    Returns
    -------
    list[tuple[float, float]]
        One ``(low, high)`` pair per factor, in *factor_names* order.

    Raises
    ------
    ValueError
        If a pair is malformed, non-finite, or has low >= high, or if the
        mapping names a factor the model does not have.
    """
    default = (-1.0, 1.0)

    def _check(pair: Sequence[float], where: str) -> tuple[float, float]:
        try:
            low, high = (float(pair[0]), float(pair[1]))
        except (TypeError, ValueError, IndexError, KeyError) as exc:
            msg = f"search_bounds{where} must be a (low, high) pair of numbers; got {pair!r}."
            raise ValueError(msg) from exc
        if not (np.isfinite(low) and np.isfinite(high)):
            msg = f"search_bounds{where} must be finite; got ({low}, {high})."
            raise ValueError(msg)
        if low >= high:
            msg = f"search_bounds{where} must have low < high; got ({low}, {high})."
            raise ValueError(msg)
        return low, high

    if search_bounds is None:
        return [default] * len(factor_names)

    if isinstance(search_bounds, dict):
        unknown = set(search_bounds) - set(factor_names)
        if unknown:
            msg = f"search_bounds names unknown factor(s) {sorted(unknown)}; the model has {factor_names}."
            raise ValueError(msg)
        return [
            _check(search_bounds[name], f"[{name!r}]") if name in search_bounds else default for name in factor_names
        ]

    return [_check(search_bounds, "")] * len(factor_names)


def _align_goals_to_models(
    fitted_models: list[dict[str, Any]],
    goals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return *goals* reordered to match *fitted_models*.

    When every model names its response and every goal names one, the goals are
    reordered by name, and names that do not pair up one to one are an error:
    pairing them by position instead would optimize each response against another
    response's goal whenever the lists are in different orders. When either side
    leaves a name out, the goals are taken in list order, with a warning when there
    is more than one response, since position is then the only reading left.

    Parameters
    ----------
    fitted_models : list[dict]
        Each optionally has ``"response_name"``.
    goals : list[dict]
        Each optionally has ``"response"``.

    Returns
    -------
    list[dict]
        Goals in the same order as *fitted_models*.

    Raises
    ------
    ValueError
        If the two lists differ in length, or if both sides name every response
        but the names do not correspond one to one (a typo, a case difference, or
        a duplicate).
    """
    if len(goals) != len(fitted_models):
        msg = f"Got {len(fitted_models)} fitted model(s) but {len(goals)} goal(s); they must correspond one to one."
        raise ValueError(msg)

    model_names = [m.get("response_name") for m in fitted_models]
    goal_names = [g.get("response") for g in goals]

    if any(n is None for n in model_names) or any(n is None for n in goal_names):
        if len(goals) > 1:
            warnings.warn(
                "Matching goals to fitted models by position: not every model has 'response_name' and not every "
                "goal has 'response'. Name both to have them matched by name instead.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )
        return goals

    model_keys = [str(n) for n in model_names]
    by_name = {str(g["response"]): g for g in goals}
    if len(by_name) != len(goals) or len(set(model_keys)) != len(model_keys) or set(by_name) != set(model_keys):
        unmatched_goals = sorted(set(by_name) - set(model_keys))
        unmatched_models = sorted(set(model_keys) - set(by_name))
        msg = (
            f"The goals' 'response' names {[str(n) for n in goal_names]} do not correspond one to one with the "
            f"models' 'response_name' values {model_keys}: goal name(s) {unmatched_goals} match no model and "
            f"model name(s) {unmatched_models} match no goal, and each name must appear once on each side. "
            "Fix the names (they are case-sensitive), or leave 'response' out of every goal to pair them by position."
        )
        raise ValueError(msg)

    return [by_name[key] for key in model_keys]


#: How close to 0 (coded -1) a factor with a ``min_when_used`` is taken as left out.
_LEFT_OUT_TOL = 1e-9
#: SLSQP iterations spent on a neighboring set of factors before it is searched in full (if it is better by then).
_SET_SCREEN_ITERATIONS = 8
#: A coefficient of a fitted model or straight constraint this small, beside its largest, is rounding: taken as 0.
#: Left in a gradient (as 1e-15, say), it gave the limit of an ingredient that a search leaves out a slope on the
#: ingredients in use, and SLSQP then stopped at its start.
_FITTED_ZERO = 1e-12


@dataclass
class _SearchSpace:
    """Where SLSQP may look: bounds, scipy constraint dicts, and feasible starting points.

    ``gaps`` holds ``(column, zero, minimum)`` for each factor with a ``min_when_used``,
    in the search's units: ``zero`` is where the factor is left out (coded -1 for a
    process factor, 0 for a mixture component). A search cannot cross from there to
    the minimum, so each one keeps the set of factors its start uses (see
    :meth:`bounds_at`), and :func:`_best_set_of_factors` then tries the neighboring sets.
    """

    bounds: list[tuple[float, float]]
    constraints: list[dict[str, Any]]
    starts: list[np.ndarray]
    gaps: list[tuple[int, float, float]] = field(default_factory=list)
    #: Whether a setting uses a number of factors that the region's count rules allow; None without such rules.
    allowed: Callable[[np.ndarray], bool] | None = None
    #: The same space as bounds and straight constraints, for the exact search; None when a constraint is curved.
    straight: StraightRegion | None = None

    def left_out(self, x: np.ndarray, column: int, zero: float) -> bool:
        """Whether ``x`` leaves the factor in ``column`` out."""
        return bool(x[column] <= zero + _LEFT_OUT_TOL)

    def bounds_at(self, start: np.ndarray) -> list[tuple[float, float]]:
        """Return the bounds of a search from ``start``.

        A factor with a ``min_when_used`` stays left out when ``start`` leaves it out (or
        when the search box ends below its minimum), and at or above its minimum otherwise.
        """
        bounds = list(self.bounds)
        for j, zero, minimum in self.gaps:
            out = self.left_out(start, j, zero) or bounds[j][1] < minimum
            bounds[j] = (zero, zero) if out else (minimum, bounds[j][1])
        return bounds

    def constraints_at(self, start: np.ndarray) -> list[dict[str, Any]]:
        """Return the constraints of a search from ``start``: those that a factor free to move enters.

        A straight constraint on factors that the search holds fixed (the limits of an
        ingredient that ``start`` leaves out) is a constant during it, so it cannot steer
        the search, and whether it holds is for the test of the result. Most of a
        formulation's ingredients are left out of any one blend, and so are most of
        these constraints. A constraint without a gradient is kept.
        """
        free = np.array([low < high for low, high in self.bounds_at(start)])
        return [c for c in self.constraints if "jac" not in c or np.any(c["jac"](start)[free] != 0.0)]


#: The most combinations of the levels of categorical factors that are searched one by one, six such factors, and
#: about the most searches they start together: from 32 combinations on each has fewer starts than one factor has.
_MOST_COMBINATIONS = 64
_MOST_STARTS = 256


def _labels_of(fitted_models: Sequence[Mapping[str, Any]], factor_names: Sequence[str]) -> dict[str, tuple[Any, Any]]:
    """Return the two labels, at coded -1 and +1, of each two-level categorical factor of the models.

    ``analyze_experiment`` codes such a factor -1 and +1, gives its labels as its ``factor_coding``, and
    lists it under ``factor_levels``, which tells the labels 1 and 2 from the ends of a range.

    Raises
    ------
    ValueError
        If two models code a factor's labels differently.
    """
    found: dict[str, tuple[Any, Any]] = {}
    for model in fitted_models:
        coding, levels = model.get("factor_coding") or {}, model.get("factor_levels") or {}
        for name in factor_names:
            if name not in coding:
                continue
            low, high = (
                end.item() if isinstance(end, np.generic) else end
                for end in (coding[name]["low"], coding[name]["high"])
            )
            if name not in levels and all(
                isinstance(end, numbers.Real) and not isinstance(end, bool) for end in (low, high)
            ):
                continue  # the ends of a numeric factor's range
            if found.setdefault(name, (low, high)) != (low, high):
                msg = (
                    f"The models code the labels of {name} differently (from {found[name][0]!r} to {found[name][1]!r}, "
                    f"and from {low!r} to {high!r}), so a coded setting does not mean the same in each. Fit them all "
                    "to runs with the same two labels."
                )
                raise ValueError(msg)
    return found


def _refuse_labels(
    fitted_models: Sequence[Mapping[str, Any]],
    factor_names: list[str],
    method: str,
    restrictions: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Refuse a two-level categorical factor for a *method* that moves the factors through settings in between.

    One that the *restrictions* of a ridge or a canonical analysis hold at a level is not moved, and neither is
    one that no term uses on a path of steepest ascent. The other methods search each level.
    """
    if method in {"desirability", "pareto_front"}:
        return
    second_order = method in {"stationary_point", "canonical_analysis", "ridge_analysis"}
    labels = _labels_of(fitted_models, factor_names)
    if restrictions is not None:
        frame = _Frame.of(restrictions, len(factor_names))
        moved = np.abs(frame.basis).max(axis=0, initial=0.0) > _SAME_DIRECTION
        off = np.abs(np.abs(frame.origin) - 1.0) > _ON_RESTRICTION
        left = {name for j, name in enumerate(factor_names) if moved[j] or off[j]}
    elif second_order:
        left = set(factor_names)
    else:
        left = {
            part for m in fitted_models for parts, _ in _parsed_terms(m["coefficients"], factor_names) for part in parts
        }
    labels = {name: ends for name, ends in labels.items() if name in left}
    if not labels:
        return
    name, (low, high) = next(iter(labels.items()))
    surface = "ridge_analysis" if method == "ridge_analysis" else "canonical_analysis"
    hold = (
        f"Hold each at a level, as method={surface!r} with restrictions=['{name} == 1'] does for {high!r}, or"
        if second_order
        else "Fit the runs of one level on their own, or"
    )
    msg = (
        f"{sorted(labels)} are categorical: {name!r} is {low!r} at -1 and {high!r} at +1, with no setting between "
        f"them, and {method!r} moves each factor through such settings. {hold} use optimize_responses with "
        "method='desirability', which searches each level."
    )
    raise ValueError(msg)


def _at_levels(space: _SearchSpace, labels: Mapping[str, Any], factor_names: list[str]) -> _SearchSpace:
    """Return *space* with every categorical factor at one of its two levels, and each start at each combination.

    Such a factor is like one with a ``min_when_used``: it is at -1, or at +1 and no less. Each search keeps
    the levels of its start, and the exact search chooses among them. A level outside the search box is left out.

    Raises
    ------
    ValueError
        If the search box holds neither level of a factor, or there are more than
        :data:`_MOST_COMBINATIONS` combinations to start from.
    """
    if not labels:
        return space
    choices: dict[int, list[float]] = {}
    for name in labels:
        j = factor_names.index(name)
        low, high = space.bounds[j]
        choices[j] = [level for level in (-1.0, 1.0) if low <= level <= high]
        if not choices[j]:
            msg = f"{name!r} is categorical, at -1 or +1, and its search_bounds ({low:g}, {high:g}) hold neither."
            raise ValueError(msg)
        space.bounds[j] = (choices[j][0], choices[j][-1])
        if len(choices[j]) == 2:
            space.gaps.append((j, -1.0, 1.0))
    if space.straight is not None:
        space.straight = replace(space.straight, bounds=space.bounds, gaps=space.gaps)
    combinations = math.prod(len(levels) for levels in choices.values())
    if space.starts and combinations > _MOST_COMBINATIONS:
        msg = (
            f"The categorical factors {sorted(labels)} have {combinations} combinations of levels, and at most "
            f"{_MOST_COMBINATIONS} are searched; 'desirability' alone searches more, where every model is first-order. "
            "Hold some of them at one level with search_bounds, as "
            f"{{{next(iter(labels))!r}: (0, 1)}} does at +1."
        )
        raise ValueError(msg)
    placed: list[np.ndarray] = []
    for levels in itertools.product(*choices.values()):
        for start in space.starts[: _MOST_STARTS // combinations]:
            at = start.copy()
            at[list(choices)] = levels
            placed.append(at)
    space.starts = placed
    return space


def _levels_at(labels: Mapping[str, tuple[Any, Any]], coded: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """Return ``{"levels": ...}``, the label of each categorical factor at a coded setting; empty without one."""
    return {"levels": {name: ends[int(coded[name] > 0)] for name, ends in labels.items()}} if labels else {}


def _search_space(
    factor_names: list[str],
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None,
    region: DesignRegion | None,
    rng: np.random.Generator,
    n_starts: int,
    score: Callable[[np.ndarray], float] | None = None,
) -> _SearchSpace:
    """Translate a search box, and optionally a :class:`DesignRegion`, into SLSQP inputs.

    Without a region the search is the coded box, started from its center and from
    random points in it. With a box region its constraints become inequality
    constraints on top of that box. A mixture region replaces the box: its component
    bounds become the bounds, ``sum(x) = 1`` an equality constraint, and its linear
    constraints inequalities. A mixture-process region does both: the components'
    part as a mixture region's, the process factors' as a box region's. The starts are
    then drawn uniformly from the feasible set itself, since a start outside it can
    leave SLSQP stranded at an infeasible point.

    A factor with a ``min_when_used`` is left out by about half of the starts (see
    :meth:`DesignRegion.sample`), and the space records its minimum, so each search stays
    on the set of factors its start uses (:meth:`_SearchSpace.bounds_at`). With ``score``,
    which is smaller for a better setting, the starts of such a region are the most
    promising of many (see :func:`_region_starts`).
    """
    bounds = _resolve_search_bounds(search_bounds, factor_names)
    lows, highs = np.array(bounds).T
    if region is None:
        starts: list[np.ndarray] = [
            (lows + highs) / 2.0,
            *(np.asarray(rng.uniform(lows, highs)) for _ in range(n_starts - 1)),
        ]
        return _SearchSpace(bounds, [], starts[:n_starts], straight=StraightRegion(bounds))

    _refuse_rules(region)
    if set(region.names) != set(factor_names):
        msg = f"The region's factors {region.names} do not match the model's factors {factor_names}."
        raise ValueError(msg)
    idx = [factor_names.index(n) for n in region.names]  # region column j is model column idx[j]
    gaps = [(idx[j], region.bounds[j][0], minimum) for j, minimum in region.gaps]
    sets = region._sets  # the sets of factors that count rules allow in use together, if any
    for j, zero, _minimum in gaps:  # an amount is not below 0, however wide the search box
        bounds[j] = (max(bounds[j][0], zero), bounds[j][1])
    lows, highs = np.array(bounds).T
    components = [factor_names.index(n) for n in region.mixture_names]
    for j in components:
        bounds[j] = region.bounds[region.names.index(factor_names[j])]
    limits = tuple(np.array(region.bounds, dtype=float).T)
    forms = [_straight_form(_affine_form(g, *limits), idx, len(factor_names)) for g in region.inequalities]
    constraints = [_slsqp_inequality(g, form, idx) for g, form in zip(region.inequalities, forms, strict=True)]
    straight = _straight_region(bounds, forms, components, gaps, sets)
    if components:
        ones = np.zeros(len(factor_names))
        ones[components] = 1.0
        constraints.append({"type": "eq", "fun": lambda x: float(x[components].sum() - 1.0), "jac": lambda _x: ones})

    def placed(sample: np.ndarray) -> np.ndarray:
        start = np.empty(len(factor_names))
        start[idx] = sample
        return start

    in_region = None if score is None else (lambda sample: score(placed(sample)))
    starts = [placed(sample) for sample in _region_starts(region, (lows[idx], highs[idx]), rng, n_starts, in_region)]
    allowed = None if sets is None else (lambda x: bool(sets.allows(x[idx][None, :])[0]))
    return _SearchSpace(bounds, constraints, starts, gaps, allowed, straight)


#: With a score, the starts of a region whose factors can be left out are the best of this many times as many settings.
_START_CANDIDATES = 30


def _region_starts(
    region: DesignRegion,
    box: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
    n_starts: int,
    score: Callable[[np.ndarray], float] | None = None,
) -> np.ndarray:
    """Return up to ``n_starts`` settings of the region's columns to search from, uniform over it where it is sampled.

    ``box`` is the search box in the region's columns, which may reach beyond the coded cube.

    A search keeps the set of factors its start uses, so in a region whose factors can
    be left out the starts decide which sets are searched at all. With ``score`` they
    are chosen, not drawn: of the region's candidate blends, or of ``_START_CANDIDATES``
    times as many draws from it, the best by ``score`` of as many different sets.
    """
    sets = region._sets
    choose = bool(region.gaps) and score is not None
    if not n_starts:
        return np.empty((0, len(region.names)))
    if any(region.names[j] in region.mixture_names for j, _minimum in region.gaps):
        # A region with such a component is not sampled: the searches start from its vertices and edge midpoints.
        points = region.support_points()
        if not choose:
            points = points[rng.choice(len(points), size=n_starts, replace=len(points) < n_starts)]
    elif region.kind != "box":
        points = region.sample(n_starts, rng)
    else:  # uniform over the search box cut by the constraints
        points = UniformSampler(
            region.inequalities,
            box,
            lambda m: rng.uniform(*box, size=(m, len(box[0]))),
            seeds=region.seed_points,
            tolerances=region._widen(),  # so a start passes region.feasible()
            gaps=region.gaps,  # so the starts differ in which factors with a min_when_used they leave out
            allowed=None if sets is None else sets.allows,
        ).draw(n_starts * (_START_CANDIDATES if choose else 1), rng)
    if not choose:
        return points
    assert score is not None
    columns = [column for column, _minimum in region.gaps]
    used = points[:, columns] > np.array([region.bounds[column][0] for column in columns]) + _LEFT_OUT_TOL
    best_of_each_set: dict[bytes, int] = {}
    for i in np.argsort([score(point) for point in points], kind="stable"):
        best_of_each_set.setdefault(used[i].tobytes(), int(i))
    return points[list(best_of_each_set.values())[:n_starts]]


def _straight_form(
    form: tuple[np.ndarray, float] | None, idx: list[int], n_factors: int
) -> tuple[np.ndarray, float] | None:
    """Return a fitted straight constraint ``a @ x <= b`` over the model's factors, its rounding taken as 0.

    ``form`` is over the region's columns, which ``idx`` places among the model's
    factors; None, for a curved constraint, stays None.
    """
    if form is None:
        return None
    a, b = form
    row = np.zeros(n_factors)
    row[idx] = np.where(np.abs(a) > _FITTED_ZERO * np.abs(a).max(), a, 0.0)
    return row, b


def _straight_region(
    bounds: list[tuple[float, float]],
    forms: list[tuple[np.ndarray, float] | None],
    components: list[int],
    gaps: list[tuple[int, float, float]],
    sets: UsedSets | None,
) -> StraightRegion | None:
    """Return the search space as the exact search takes it, or None when that search does not apply.

    It does not when a constraint is curved. Nor when a factor that a count rule counts
    has no ``min_when_used``: it is in use at any amount above 0, however small, so the
    best setting may be one that is approached and never reached, and there is no best
    setting to prove.

    ``gaps`` is in the order of ``sets.optional``, so a count rule's members are positions in it.
    """
    rows = [form for form in forms if form is not None]
    if len(rows) < len(forms) or any(minimum <= zero for _column, zero, minimum in gaps):
        return None
    members = sets._members if sets is not None else []
    counts = [(list(counted), rule.at_least - always, rule.at_most - always) for counted, always, rule in members]
    return StraightRegion(bounds, rows, components, gaps, counts)


def _slsqp_inequality(
    g: Callable[[np.ndarray], np.ndarray], form: tuple[np.ndarray, float] | None, idx: list[int]
) -> dict[str, Any]:
    """Return a region's inequality ``g(x) <= 0`` as SLSQP's ``-g(x) >= 0``, with its gradient when ``g`` is straight.

    Without a gradient SLSQP estimates one by finite differences, a call of ``g`` per
    factor at every iteration. A formulation of 45 ingredients has a limit for each group
    total, and those estimates took nearly all of a search's time. ``form`` is the
    ``(a, b)`` of ``g(x) = a @ x - b`` over the model's factors (see :func:`_straight_form`),
    or None when ``g`` is curved, and ``idx`` places the region's columns among them.
    """
    constraint: dict[str, Any] = {"type": "ineq", "fun": lambda x: -float(g(x[idx][None, :])[0])}
    if form is not None:
        gradient = -form[0]
        constraint["jac"] = lambda _x: gradient
    return constraint


def _straight_models(
    fitted_models: list[dict[str, Any]], factor_names: list[str]
) -> list[tuple[np.ndarray, float]] | None:
    """Return each model's slopes and intercept, or None when a model has a term of more than one factor."""
    models = []
    for fitted in fitted_models:
        slopes, intercept = np.zeros(len(factor_names)), 0.0
        for parts, coefficient in _parsed_terms(fitted["coefficients"], factor_names):
            if len(parts) > 1:
                return None
            if parts:
                slopes[factor_names.index(parts[0])] += coefficient
            else:
                intercept += coefficient
        models.append((slopes, intercept))
    return models


def _refuse_rules(region: DesignRegion) -> None:
    """Refuse a region whose constraints on categorical factors make one region per combination of their levels."""
    if region.rules is not None:
        example = ", ".join(f"{name}={levels[0]!r}" for name, levels in region.rules.levels.items())
        msg = (
            f"The region's constraints on the categorical factors {region.rules.factors} give one region of "
            f"settings per allowed combination of levels; use one of them, as region.given({example})."
        )
        raise ValueError(msg)


def _region_for_method(region: DesignRegion | None, method: str) -> DesignRegion | None:
    """Return ``region`` for the methods that search inside one, warning and dropping it otherwise."""
    steepest = method in {"steepest_ascent", "steepest_descent"}
    if (
        region is not None
        and method not in {"desirability", "pareto_front"}
        and not (steepest and region.kind == "box")
    ):
        warnings.warn(
            "region is honored by 'desirability', 'pareto_front' and, for a box region, the steepest paths; "
            f"it is ignored by {method!r}" + ("." if steepest else ", which works over search_bounds instead."),
            UserWarning,
            stacklevel=user_stacklevel(),
        )
        return None
    return region


def _multistart_results(
    objective: Callable[[np.ndarray], float],
    space: _SearchSpace,
    accept: Callable[[np.ndarray], bool],
    options: dict[str, Any] | None = None,
) -> list[optimize.OptimizeResult]:
    """Run SLSQP from every start in ``space``; return the accepted results, best first (ties in start order)."""
    results = []
    for x0 in space.starts:
        res = optimize.minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=space.bounds_at(x0),
            constraints=space.constraints_at(x0),
            options=options,
        )
        if accept(res.x) and np.isfinite(res.fun):
            results.append(res)
    return sorted(results, key=lambda res: res.fun)


#: The gain, as a fraction of what D varies over the starts, from which a search is taken to have stopped short.
_STOPPED_SHORT = 0.01


def _searched_to_the_end(
    objective: Callable[[np.ndarray], float],
    space: _SearchSpace,
    accept: Callable[[np.ndarray], bool],
    tight: dict[str, Any],
) -> list[optimize.OptimizeResult]:
    """Search on the composite desirability, and again with *tight* options where the first search stopped short.

    SLSQP stops at a change of 1e-6 in D. Limits far beyond what a response can reach leave D nearly level over
    the whole region, and that is then met anywhere. Going on from the best setting tells: where that gains more than
    :data:`_STOPPED_SHORT` of what D varies over the starts, they are searched with *tight*. A smaller gain, along a
    factor of small effect, leaves the results as found: a kept study opens with the settings it showed.
    """
    results = _multistart_results(objective, space, accept)
    if not results or results[0].fun <= _TIED - 1.0:
        return results
    best = results[0]
    further = _multistart_results(objective, replace(space, starts=[best.x]), accept, tight)
    varies = float(np.ptp([objective(start) for start in space.starts]))
    if further and best.fun - further[0].fun > _STOPPED_SHORT * varies:
        return _multistart_results(objective, space, accept, tight)
    return results


def _best_set_of_factors(
    objective: Callable[[np.ndarray], float],
    space: _SearchSpace,
    accept: Callable[[np.ndarray], bool],
    best: optimize.OptimizeResult,
    options: dict[str, Any] | None,
) -> optimize.OptimizeResult:
    """Change which factors with a ``min_when_used`` are in use, one or two at a time, while that improves ``best``.

    A search keeps the set of factors its start uses, and the starts cover only some of
    the sets. From the best result, the search is run again over each neighboring set:
    one factor left out or brought in at its minimum, and then one factor in use
    exchanged for one that is left out, which a limit on a total can require (bringing
    the second in before the first is left out may not fit under the limit, or may score
    worse on the way). A better result is taken at once, and the passes end when no
    neighboring set gives one. It is a local search over the sets, not a proof that no
    better set exists.
    """

    def search(start: np.ndarray) -> optimize.OptimizeResult | None:
        # A few iterations tell whether the set is better, since the start is next to its optimum; most are not.
        for limit in ({"maxiter": _SET_SCREEN_ITERATIONS}, {}):
            res = optimize.minimize(
                objective,
                start,
                method="SLSQP",
                bounds=space.bounds_at(start),
                constraints=space.constraints_at(start),
                options={**(options or {}), **limit},
            )
            better = np.isfinite(res.fun) and res.fun < best.fun - 1e-9 * max(1.0, abs(best.fun))
            if not (better and accept(res.x)):
                return None
            start = res.x
        return res

    def changed(columns: tuple[int, ...]) -> np.ndarray:
        start = best.x.copy()
        for j in columns:
            zero, minimum = ends[j]
            start[j] = minimum if space.left_out(start, j, zero) else zero
        return start

    ends = {j: (zero, minimum) for j, zero, minimum in space.gaps}
    improved = True
    while improved:
        improved = False
        left_out = [j for j, (zero, _minimum) in ends.items() if space.left_out(best.x, j, zero)]
        in_use = [j for j in ends if j not in left_out]
        moves = [(j,) for j in ends] + [(i, j) for i in in_use for j in left_out]
        for columns in moves:
            start = changed(columns)
            if space.allowed is not None and not space.allowed(start):
                continue  # the count rules do not allow this set of factors
            if (res := search(start)) is not None:
                best, improved = res, True
                break  # the sets next to the new best are not the ones listed above
    return best


#: How many times the search over the sets of factors may start again from a setting the models' tangents gave.
_TANGENT_STEPS = 10
#: A composite desirability within this of 1 is 1: the search has nothing left to find.
_FULL_DESIRABILITY = 1e-12
#: From how many of the best results, each of a different set of factors, the search over the sets is run.
_SET_SEARCHES = 3
#: The searches started in a region whose factors can be left out, each in the best setting of a different set.
#: Over ten components in three responses with blending terms, the set of the best setting was among the 14
#: most promising of 535 in every case tried, and first in most.
_STARTS_OVER_SETS = 30


def _of_different_sets(
    results: list[optimize.OptimizeResult], space: _SearchSpace, n: int
) -> list[optimize.OptimizeResult]:
    """Return the first ``n`` of ``results`` that each use a different set of the factors that can be left out."""
    kept: dict[tuple[bool, ...], optimize.OptimizeResult] = {}
    for res in results:
        kept.setdefault(tuple(space.left_out(res.x, j, zero) for j, zero, _minimum in space.gaps), res)
    return list(kept.values())[:n]


@dataclass
class _SetSearch:
    """The search for the best set of factors to use, for models that are not all straight lines.

    Two searches take turns until neither improves the setting. :func:`_best_set_of_factors`
    tries the sets next to the best one. The other replaces each model by its tangent at
    the best setting, a straight line, for which the best set of factors is found exactly
    (:func:`exact_optimum`); the search then runs on the models themselves from that
    setting. The first sees only the neighboring sets, and the second any set, as far
    as the tangents describe the models there. Neither proves the result.
    """

    fitted_models: list[dict[str, Any]]
    factor_names: list[str]
    goals: list[dict[str, Any]]
    importances: list[float] | None
    #: Whether the time limit of the exact search ended one of those over the tangents.
    out_of_time: bool = False

    def best(
        self,
        objective: Callable[[np.ndarray], float],
        space: _SearchSpace,
        accept: Callable[[np.ndarray], bool],
        best: optimize.OptimizeResult,
    ) -> optimize.OptimizeResult:
        """Return the best result the two searches reach from ``best``."""
        best = _best_set_of_factors(objective, space, accept, best, None)
        for _ in range(_TANGENT_STEPS if space.straight is not None else 0):
            start = self._from_tangents(space, best.x)
            if start is None:
                break
            found = optimize.minimize(
                objective, start, method="SLSQP", bounds=space.bounds_at(start), constraints=space.constraints_at(start)
            )
            if not (
                np.isfinite(found.fun) and found.fun < best.fun - 1e-9 * max(1.0, abs(best.fun)) and accept(found.x)
            ):
                break
            best = _best_set_of_factors(objective, space, accept, found, None)
        return best

    def _from_tangents(self, space: _SearchSpace, x: np.ndarray) -> np.ndarray | None:
        """Return the best setting for the models' tangents at ``x``, or None when none scores above 0 for them."""
        tangents = [_tangent(fitted["coefficients"], self.factor_names, x) for fitted in self.fitted_models]

        def desirability(point: np.ndarray) -> float:
            d_values = [
                individual_desirability(float(slopes @ point + intercept), goal)
                for (slopes, intercept), goal in zip(tangents, self.goals, strict=True)
            ]
            return overall_desirability(d_values, self.goals, self.importances)

        assert space.straight is not None
        try:
            found = exact_optimum(space.straight, tangents, self.goals, self.importances, desirability)
        except TimeoutError:
            self.out_of_time = True
            return None
        if found is None:
            return None
        self.out_of_time = self.out_of_time or found.out_of_time
        return found.x


def _tangent(coefficients: list[dict[str, Any]], factor_names: list[str], x: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the slopes and the intercept of the straight line that touches a polynomial model at ``x``."""
    position = {name: j for j, name in enumerate(factor_names)}
    value, slopes = 0.0, np.zeros(len(factor_names))
    for parts, coefficient in _parsed_terms(coefficients, factor_names):
        columns = [position[part] for part in parts]
        value += coefficient * float(np.prod(x[columns]))
        for p, column in enumerate(columns):  # the product rule: each factor of the term in turn
            slopes[column] += coefficient * float(np.prod(x[columns[:p] + columns[p + 1 :]]))
    return slopes, value - float(slopes @ x)


def _multistart_slsqp(
    objective: Callable[[np.ndarray], float],
    space: _SearchSpace,
    accept: Callable[[np.ndarray], bool],
    options: dict[str, Any] | None = None,
) -> optimize.OptimizeResult | None:
    """Run SLSQP from every start in ``space``; return the best accepted result, or ``None``."""
    results = _multistart_results(objective, space, accept, options)
    return results[0] if results else None


def _within_region(region: DesignRegion | None, factor_names: list[str], x: np.ndarray) -> bool | None:
    """Whether ``x`` (model column order) lies in ``region``; ``None`` without a region.

    A box region's own ``[-1, 1]`` cube is not imposed: the search box
    (``search_bounds``) bounds the search, and the region adds its constraints on top.
    Nor is it for the process factors of a mixture-process region, whose components
    must still sum to 1.
    """
    if region is None:
        return None
    point = x[[factor_names.index(n) for n in region.names]][None, :]
    if region.kind == "mixture":
        return bool(region.feasible(point, tol=1e-6)[0])
    components = [region.names.index(n) for n in region.mixture_names]
    # a blend written with five decimals or fewer meets each limit, and the sum, to its rounding (#1742)
    rounding = _ROUNDING if components and _rounded(point[:, components])[0] else 0.0
    weights = region._proportion_weights()
    inside = all(float(g(point)[0]) <= 1e-6 + rounding * w for g, w in zip(region.inequalities, weights, strict=True))
    if region._sets is not None:  # the number of factors in use is one the count rules allow
        inside = inside and bool(region._sets.allows(point)[0])
    inside = inside and not any(trace[0] for _name, trace in region._traces(point, 1e-6))  # nothing in a gap
    if not components:
        return inside
    return inside and abs(float(point[0, components].sum()) - 1.0) <= 1e-6 + len(components) * rounding


def _ramp_values(y_values: Sequence[float], goals: list[dict[str, Any]]) -> np.ndarray:
    """Return the unclipped linear desirability ramps, all positive exactly where every d is.

    A maximize goal contributes ``(y - low) / (high - low)``, a minimize goal
    ``(high - y) / (high - low)``, a target goal both of its sides, and an in-range
    goal both of its margins, each over the width of the range. Unlike the
    desirabilities themselves, these keep a slope outside the acceptable limits,
    so they show which way to move from a setting where some response scores 0.
    """
    pieces: list[float] = []
    for y, goal in zip(y_values, goals, strict=True):
        low, high = float(goal["low"]), float(goal["high"])
        if goal["goal"] == "maximize":
            pieces.append((y - low) / (high - low))
        elif goal["goal"] == "minimize":
            pieces.append((high - y) / (high - low))
        elif goal["goal"] == "in_range":
            pieces.extend(((y - low) / (high - low), (high - y) / (high - low)))
        else:
            target = float(goal["target"])
            pieces.extend(((y - low) / (target - low), (high - y) / (high - target)))
    return np.array(pieces)


def _closest_to_specification(
    evaluators: list[Callable[[np.ndarray], float]],
    goals: list[dict[str, Any]],
    space: _SearchSpace,
    accept: Callable[[np.ndarray], bool],
) -> np.ndarray | None:
    """Return the setting that maximizes the smallest unclipped ramp, a start with every d > 0 if one exists.

    A Derringer-Suich desirability is exactly 0, with zero gradient, wherever its
    response lies outside the acceptable limits, so a gradient search started there
    cannot leave. Tight limits can leave the region where the composite is positive
    small enough for every random start to miss it. Maximizing ``t`` subject to
    every ramp being at least ``t`` (and ``t <= 1``, beyond which every
    desirability is already 1) is smooth everywhere and reaches that region
    whenever the search finds a setting with ``t > 0``; when none exists, the
    result is the setting that comes closest to meeting every limit.
    """
    n = len(space.bounds)

    def ramps(z: np.ndarray) -> np.ndarray:
        return _ramp_values([f(z[:n]) for f in evaluators], goals)

    every_ramp = {"type": "ineq", "fun": lambda z: ramps(z) - z[n]}
    best: tuple[float, np.ndarray] | None = None
    for x0 in space.starts:
        z0 = np.append(x0, min(1.0, float(ramps(np.append(x0, 0.0)).min())))
        res = optimize.minimize(
            lambda z: -z[n],
            z0,
            method="SLSQP",
            bounds=[*space.bounds_at(x0), (None, 1.0)],
            constraints=[every_ramp, *(_with_bound(c, n) for c in space.constraints_at(x0))],
        )
        x = res.x[:n]
        t = float(ramps(res.x).min())
        if np.all(np.isfinite(res.x)) and accept(x) and (best is None or t > best[0]):
            best = (t, x)
    return None if best is None else best[1]


#: How far, as a fraction of its range, an in-range response may sit outside its limits at an accepted point.
_LIMIT_TOL = 1e-6


def _response_limits(
    evaluators: list[Callable[[np.ndarray], float]], goals: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return SLSQP constraints that hold each ``"in_range"`` response within its limits.

    Each margin is divided by the width of the range, so the constraints of responses in
    different units are on one scale.
    """
    constraints: list[dict[str, Any]] = []
    for f, goal in zip(evaluators, goals, strict=True):
        if goal["goal"] != "in_range":
            continue
        low, high = float(goal["low"]), float(goal["high"])
        width = high - low
        constraints.append({"type": "ineq", "fun": lambda x, f=f, low=low, width=width: (f(x) - low) / width})
        constraints.append({"type": "ineq", "fun": lambda x, f=f, high=high, width=width: (high - f(x)) / width})
    return constraints


def _check_desirability_goals(goals: list[dict[str, Any]]) -> None:
    """Check every goal, and that at least one scores a response rather than only limiting it."""
    for goal in goals:
        check_goal(goal)
    if not any(goal["goal"] in SCORED_GOALS for goal in goals):
        msg = (
            "Every goal is 'in_range', which only limits a response: give at least one response a goal of "
            "'maximize', 'minimize' or 'target' to optimize."
        )
        raise ValueError(msg)


def _log_shortfall(
    evaluators: list[Callable[[np.ndarray], float]], goals: list[dict[str, Any]], importances: list[float] | None
) -> Callable[[np.ndarray], float] | None:
    """Return the logarithm of ``-log D`` to search for its lowest, or None where D itself is searched.

    Every goal of smooth shape to maximize or minimize has ``d = exp(-exp(-u))``, with ``u`` a straight line
    in the response. As D comes near 1 its slope vanishes, and a search on D stops wherever it is, a factor well
    inside its bound. ``log(-log D) = log(sum w exp(-u))`` falls where D rises and keeps its slope at any height:
    for one response it is ``-u``. A target or a linear ramp reaches 1, where this has no value.
    """
    if any(g["goal"] not in ("maximize", "minimize") or g.get("shape", "linear") != "smooth" for g in goals):
        return None
    at_zero, per_unit = np.array([smooth_scale(goal) for goal in goals]).T
    weights = np.ones(len(goals)) if importances is None else np.array(importances, dtype=float)

    def log_shortfall(x: np.ndarray) -> float:
        exponents = -(at_zero + per_unit * np.array([f(x) for f in evaluators]))
        largest = exponents.max()  # taken out of the sum, whose terms can be past a float's range
        return float(largest + np.log(weights / weights.sum() @ np.exp(exponents - largest)))

    return log_shortfall


def _with_a_say(
    fitted_models: list[dict[str, Any]],
    evaluators: list[Callable[[np.ndarray], float]],
    goals: list[dict[str, Any]],
    importances: list[float] | None,
) -> tuple[list[dict[str, Any]], list[Callable[[np.ndarray], float]], list[dict[str, Any]], list[float] | None]:
    """Return the models, evaluators, goals and importances without the scored responses of importance 0.

    Such a response is left out of the composite, so its limits must not steer the search either. An
    ``"in_range"`` goal holds its response whatever its importance.
    """
    if importances is None:
        return fitted_models, evaluators, goals, None
    weights = [w for w, goal in zip(importances, goals, strict=True) if goal["goal"] != "in_range"]
    check_importances(weights, len(weights))
    kept = [i for i, goal in enumerate(goals) if goal["goal"] == "in_range" or importances[i] > 0]
    return (
        [fitted_models[i] for i in kept],
        [evaluators[i] for i in kept],
        [goals[i] for i in kept],
        [importances[i] for i in kept],
    )


def _no_optimum(region: DesignRegion | None, limits: list[dict[str, Any]]) -> Exception:
    """Return the error for a search in which no start ended at an accepted point."""
    if limits:
        return ValueError(
            "No setting in the search region holds every 'in_range' response within its limits; widen "
            "search_bounds or the limits."
        )
    if region is None:
        return RuntimeError("optimization produced no result")
    # A counted factor with no minimum counts as used at any amount above 0, so under "at least n" the best setting
    # can hold a trace of it that the search approaches and never reaches (#1259).
    floored = {f.name for f in region.factors if f.min_when_used is not None}
    traces = [name for rule in region.counts for name in rule.names if name not in floored]
    if traces:
        return RuntimeError(
            f"no start converged inside the region. {sorted(set(traces))} are counted by a count_nonzero limit "
            "and have no min_when_used, so any amount above 0 counts as used, and the best setting can be one with "
            "a trace of one of them, which a search approaches and never reaches. Give each a min_when_used, the "
            "least amount at which it is used."
        )
    return RuntimeError("no start converged inside the region")


#: An alternative's composite desirability is at least this fraction of the best's.
_ALTERNATIVE_FRACTION = 0.95

#: An alternative lies at least this far, in coded units, from the best and from every other alternative.
_ALTERNATIVE_DISTANCE = 0.5


@dataclass(frozen=True)
class _Scored:
    """What a desirability result reports at a setting: the models and their goals, and how settings are shown."""

    factor_names: list[str]
    names: list[str]
    evaluators: list[Callable[[np.ndarray], float]]
    goals: list[dict[str, Any]]
    importances: list[float] | None
    factor_ranges: dict[str, dict[str, float]] | None
    region: DesignRegion | None
    labels: dict[str, tuple[Any, Any]]

    def at(self, x: np.ndarray) -> dict[str, Any]:
        """Return the settings, the predicted responses and their desirabilities at coded settings ``x``."""
        predictions = {name: float(f(x)) for name, f in zip(self.names, self.evaluators, strict=True)}
        each = [individual_desirability(predictions[name], g) for name, g in zip(self.names, self.goals, strict=True)]
        point: dict[str, Any] = {
            "optimal_coded": {n: float(x[i]) for i, n in enumerate(self.factor_names)},
            "predicted_responses": predictions,
            "individual_desirability": {name: float(d) for name, d in zip(self.names, each, strict=True)},
            "composite_desirability": float(overall_desirability(each, self.goals, self.importances)),
        }
        if self.region is not None:
            point["within_region"] = _within_region(self.region, self.factor_names, x)
        if self.factor_ranges:
            point["optimal_actual"] = _coded_to_actual(point["optimal_coded"], self.factor_ranges)
        return point | _levels_at(self.labels, point["optimal_coded"])


def _alternatives(
    results: list[optimize.OptimizeResult], neg_composite: Callable[[np.ndarray], float], n_alternatives: int
) -> list[np.ndarray]:
    """Return up to ``n_alternatives`` other optima of a search: nearly as good as the best, and far from it.

    The results are taken best first. One is kept when its composite desirability is at least
    :data:`_ALTERNATIVE_FRACTION` of the best's and it lies at least :data:`_ALTERNATIVE_DISTANCE`
    from the best and from every alternative kept before it, so each is a different choice.
    """
    best = -neg_composite(results[0].x)
    if best <= 0.0:
        return []
    kept = [results[0].x]
    for res in results[1:]:
        if -neg_composite(res.x) < _ALTERNATIVE_FRACTION * best or len(kept) > n_alternatives:
            break
        if min(float(np.linalg.norm(res.x - x)) for x in kept) >= _ALTERNATIVE_DISTANCE:
            kept.append(res.x)
    return kept[1:]


def _optimize_desirability(  # noqa: PLR0913
    fitted_models: list[dict[str, Any]],
    goals: list[dict[str, Any]],
    factor_names: list[str],
    factor_ranges: dict[str, dict[str, float]] | None = None,
    importances: list[float] | None = None,
    random_state: int | np.random.Generator | None = 42,
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
    region: DesignRegion | None = None,
    *,
    align_goals: bool = True,
    n_alternatives: int = 0,
) -> dict[str, Any]:
    """Optimize composite desirability using scipy SLSQP.

    Parameters
    ----------
    fitted_models : list[dict]
        Each has ``"coefficients"`` and ``"response_name"``.
    goals : list[dict]
        Per-response goals. Matched to *fitted_models* by response name when
        both sides supply one, otherwise by position.
    factor_names : list[str]
        Ordered factor names.
    factor_ranges : dict or None
        Factor bounds in actual units.
    importances : list[float] or None
        Relative importance of each response in the composite. This is not the
        same as a goal's ``weight``, which shapes that response's own ramp.
    search_bounds : tuple, dict, or None
        Coded region to search. Defaults to the factorial cube, (-1, 1).
    region : DesignRegion or None
        Constraints the optimum must satisfy; see :func:`_search_space`.
    align_goals : bool
        False when the caller has already aligned *goals* with
        :func:`_align_goals_to_models`, so a positional pairing is not warned about twice.
    n_alternatives : int
        How many other optima to report (see :func:`_alternatives`). Asking for any searches
        from ten more starts for each.

    Returns
    -------
    dict
        Optimal settings, predicted responses, individual and composite
        desirability, ``within_region`` when a region is given,
        ``alternatives`` when *n_alternatives* is above 0, and ``proven_optimal``:
        whether no setting of the search region can score higher (see
        :func:`_exact_result`, and a composite desirability of 1).
    """
    if align_goals:
        goals = _align_goals_to_models(fitted_models, goals)
    _check_desirability_goals(goals)
    evaluators = [_build_model_evaluator(m["coefficients"], factor_names) for m in fitted_models]
    labels = _labels_of(fitted_models, factor_names)
    names = [m.get("response_name", "response") for m in fitted_models]
    scored = _Scored(factor_names, names, evaluators, goals, importances, factor_ranges, region, labels)
    # What is reported at a setting is of every response; the search is over those that have a say in it.
    fitted_models, evaluators, goals, importances = _with_a_say(fitted_models, evaluators, goals, importances)

    def neg_composite(x: np.ndarray, *, ranges_held: bool = False) -> float:
        """Return the negated composite desirability at coded settings ``x``, for minimization.

        With *ranges_held* a response with a range is counted as within it. That is for a setting that
        ``accept`` has taken: ``accept`` allows a range the tolerance of the search, while the score of a range
        is 0 from its edge on, so a setting that a search left on an edge scores in full or 0 by its last digit.
        """
        d_vals = [
            1.0 if ranges_held and goal["goal"] == "in_range" else individual_desirability(f(x), goal)
            for f, goal in zip(evaluators, goals, strict=True)
        ]
        return -overall_desirability(d_vals, goals, importances)

    objective = _log_shortfall(evaluators, goals, importances) or neg_composite

    # Multi-start: try center + random points.
    # SEC-33 (#282): the hard-coded ``42`` moved to the public signature
    # ``random_state=42`` (default preserves the previous deterministic
    # behavior). Resolved via the ENG-08 helper.
    rng = check_random_state(random_state)

    limits = _response_limits(evaluators, goals)

    def accept(x: np.ndarray) -> bool:
        within = _within_region(region, factor_names, x) is not False
        return within and all(c["fun"](x) >= -_LIMIT_TOL for c in limits)

    # With straight models over straight constraints the best setting is found exactly, and proven. That
    # takes no starting points, which cost the most to find in a region whose factors can be left out.
    space = _at_levels(_search_space(factor_names, search_bounds, region, rng, n_starts=0), labels, factor_names)
    exact, out_of_time = _exact_result(fitted_models, factor_names, goals, importances, space, neg_composite, accept)
    if exact is not None:
        exact.fun = objective(exact.x)  # to be compared with the search's results
    if exact is not None and exact.found.proven and space.gaps and not n_alternatives:
        results = [exact]
        space.constraints.extend(limits)
    else:
        # Start from the center of the searched region, then sample across it, so
        # that widening the bounds actually widens where the search looks.
        # Where factors can be left out a search keeps its start's set of them, so more sets are started from.
        n_starts = (_STARTS_OVER_SETS if region is not None and region.gaps else 10) + 10 * n_alternatives
        space = _search_space(factor_names, search_bounds, region, rng, n_starts, score=objective)
        space = _at_levels(space, labels, factor_names)
        space.constraints.extend(limits)
        space.starts[:0] = _first_starts(exact, evaluators, goals, space, accept)
        search = _searched_to_the_end if objective is neg_composite else _multistart_results
        results = _with_exact(search(objective, space, accept, _SLSQP_OPTIONS), exact, bool(space.gaps))
    if not results:
        raise _no_optimum(region, limits)
    proven = _is_proven(-neg_composite(results[0].x), exact)
    if space.gaps and not proven:
        over_sets = _SetSearch(fitted_models, factor_names, goals, importances)
        leaders = _of_different_sets(results, space, _SET_SEARCHES)
        results = sorted(
            [*(over_sets.best(objective, space, accept, res) for res in leaders), *results], key=lambda res: res.fun
        )
        out_of_time = out_of_time or over_sets.out_of_time

    best_result = results[0]
    composite_d = -neg_composite(best_result.x)
    if composite_d <= 0.0:
        _warn_of_no_setting()

    proven = proven or _is_proven(composite_d, exact)  # the search over the sets may have reached the bound
    result = scored.at(best_result.x) | {
        "optimizer_success": bool(best_result.success),
        "proven_optimal": proven,
        "stopped_by_time_limit": out_of_time,
    }
    unused = _factors_without_effect(fitted_models, factor_names)
    # Every setting the ties are judged at is one that `accept` has taken, the best one too.
    result |= _Ties(
        evaluators, goals, space, accept, functools.partial(neg_composite, ranges_held=True), unused
    ).fields(results, scored, result)
    if n_alternatives:
        result["alternatives"] = [scored.at(x) for x in _alternatives(results, neg_composite, n_alternatives)]
    return result


#: Two settings whose composite desirabilities differ by no more than this do equally well: the search finds the best
#: to about as much.
_TIED = 1e-6
#: Two settings closer together than this, in coded units, are taken as the same one. On a rounded top a search that
#: is within _TIED of the best can be 0.01 from it.
_SAME_SETTING = 0.05


def _factors_without_effect(fitted_models: list[dict[str, Any]], factor_names: list[str]) -> list[int]:
    """Return the positions of the factors that no term of any model uses, but for terms with a coefficient of 0."""
    used = {
        part
        for model in fitted_models
        for parts, coefficient in _parsed_terms(model["coefficients"], factor_names)
        for part in parts
        if coefficient != 0.0
    }
    return [j for j, name in enumerate(factor_names) if name not in used]


@dataclass(frozen=True)
class _Ties:
    """Whether settings away from the best one do as well, so that the one reported is one of several, or of many."""

    evaluators: list[Callable[[np.ndarray], float]]
    goals: list[dict[str, Any]]
    space: _SearchSpace
    accept: Callable[[np.ndarray], bool]
    neg_composite: Callable[[np.ndarray], float]
    unused: list[int]

    def fields(
        self, results: list[optimize.OptimizeResult], scored: _Scored, reported: dict[str, Any]
    ) -> dict[str, Any]:
        """Return what the result says of other settings that do as well as the first of *results*."""
        x, composite = results[0].x, reported["composite_desirability"]
        as_good = any(self._as_good(res.x, x) for res in results[1:]) or self._reached_from(x)
        said: dict[str, Any] = {"other_settings_as_good": as_good}
        if as_good and composite > 0.0:
            said["note"] = _note_of_ties(scored, reported, in_full=composite >= 1.0 - _TIED)
        return said

    def _reached_from(self, x: np.ndarray) -> bool:
        """Whether moving one factor of ``x`` gives another setting that does as well.

        A factor without an effect moves with nothing lost, and one with two levels, or that can be left out, is
        put on its other side. Where every goal is met in full, each factor in turn is moved as far as the goals
        stay met, and the others are moved to meet them again across such a gap.
        """
        in_full = self._in_full()
        met = in_full is not None and -self.neg_composite(x) >= 1.0 - _TIED
        for j, zero, least in self.space.gaps:
            across = x.copy()
            across[j] = least if self.space.left_out(x, j, zero) else zero
            if self._as_good(across, x):
                return True
            if met and in_full is not None and self._as_good(self._met_from(across, in_full), x):
                return True
        bounds = self.space.bounds_at(x)
        for j in self.unused:
            for end in bounds[j]:
                moved = x.copy()
                moved[j] = end
                if self._as_good(moved, x):
                    return True
        if in_full is None or not met:
            return False
        constraints = [*self.space.constraints_at(x), *in_full]
        for j, sign in itertools.product(range(len(x)), (-1.0, 1.0)):
            moved = optimize.minimize(
                lambda z, j=j, sign=sign: sign * z[j],
                x,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options=_SLSQP_OPTIONS,
            ).x
            if self._as_good(moved, x):
                return True
        return False

    def _met_from(self, start: np.ndarray, in_full: list[dict[str, Any]]) -> np.ndarray:
        """Return the setting nearest ``start``, with the set of factors it uses, that meets every goal in full."""
        return optimize.minimize(
            lambda z: float(np.sum((z - start) ** 2)),
            start,
            method="SLSQP",
            bounds=self.space.bounds_at(start),
            constraints=[*self.space.constraints_at(start), *in_full],
            options=_SLSQP_OPTIONS,
        ).x

    def _as_good(self, moved: np.ndarray, x: np.ndarray) -> bool:
        """Whether *moved* is another setting than ``x``, allowed, and scores as much."""
        apart = np.linalg.norm(moved - x) > _SAME_SETTING
        return bool(apart and self.accept(moved) and self.neg_composite(moved) <= self.neg_composite(x) + _TIED)

    def _in_full(self) -> list[dict[str, Any]] | None:
        """Return constraints that hold each scored goal met in full, or None when one only comes near that."""
        constraints: list[dict[str, Any]] = []
        for f, goal in zip(self.evaluators, self.goals, strict=True):
            low, high, kind = float(goal["low"]), float(goal["high"]), goal["goal"]
            if kind == "in_range":  # held by the space's own constraints
                continue
            if kind != "target" and goal.get("shape", "linear") == "smooth":
                return None
            sign, limit = {"maximize": (1.0, high), "minimize": (-1.0, low)}.get(kind, (1.0, goal.get("target")))
            constraints.append(
                {
                    "type": "eq" if kind == "target" else "ineq",
                    "fun": lambda z, f=f, sign=sign, limit=limit, width=high - low: sign * (f(z) - limit) / width,
                }
            )
        return constraints


def _note_of_ties(scored: _Scored, result: dict[str, Any], *, in_full: bool) -> str:
    """Say that other settings do as well as the one in *result*, and where every goal is met what that leaves open."""
    if not in_full:
        return (
            "Other settings have the same composite desirability, as where a factor has no effect on the responses "
            "scored: this is one of them."
        )
    limits = {"maximize": "high", "minimize": "low"}
    beyond = [
        f"{name!r} is predicted at {result['predicted_responses'][name]:.6g}, and its goal to {goal['goal']} is met "
        f"from {limits[goal['goal']]} = {float(goal[limits[goal['goal']]]):.6g} on"
        for name, goal in zip(scored.names, scored.goals, strict=True)
        if goal["goal"] in limits and result["individual_desirability"][name] >= 1.0 - _TIED
    ]
    note = (
        "Every goal is met in full, a composite desirability of 1, at other settings too: this is one of them, and "
        "which one is reported can depend on where the search began (random_state)."
    )
    if not beyond:
        return note
    return (
        f"{note} It need not be where a response is at its best: {'; '.join(beyond)}. For the best setting of the "
        "model itself, give a limit that the model does not reach."
    )


def _warn_of_no_setting() -> None:
    """Say that no setting scores above 0, and what the one reported is."""
    warnings.warn(
        "No setting in the search region was found where every response has a desirability above 0, so "
        "the composite desirability is 0. The setting reported is the one that came closest to meeting every "
        "goal's limits; widen search_bounds or relax the limits.",
        UserWarning,
        stacklevel=user_stacklevel(),
    )


def _is_proven(desirability: float, exact: optimize.OptimizeResult | None) -> bool:
    """Whether no setting of the search region scores above ``desirability``.

    None does when it is 1, or when it reaches the bound of the exact search, whichever
    search found the setting that scores it.
    """
    return bool(desirability >= 1.0 - _FULL_DESIRABILITY or (exact is not None and exact.found.proves(desirability)))


def _first_starts(
    exact: optimize.OptimizeResult | None,
    evaluators: list[Callable[[np.ndarray], float]],
    goals: list[dict[str, Any]],
    space: _SearchSpace,
    accept: Callable[[np.ndarray], bool],
) -> list[np.ndarray]:
    """Return the settings to search from first.

    Where factors can be left out the first is the exact setting, when there is one. A proven
    one needs no other. Otherwise the setting closest to meeting every limit follows: from
    there the search can climb even when every other start sits where some d is 0, and on a
    tie at D = 0 it is the setting reported.
    """
    starts = [exact.x] if exact is not None and space.gaps else []
    if not (starts and exact is not None and exact.found.proven):
        closest = _closest_to_specification(evaluators, goals, space, accept)
        starts += [] if closest is None else [closest]
    return starts


#: A searched setting whose objective, the composite desirability or its shortfall, is within this fraction of the
#: exact one's is as good.
_AS_GOOD = 1e-6


def _with_exact(
    searched: list[optimize.OptimizeResult], exact: optimize.OptimizeResult | None, left_out: bool
) -> list[optimize.OptimizeResult]:
    """Return the search's results, best first, with the exact one ahead of them where it is the one to report.

    Where no factor can be left out (``left_out`` is False) the search's best setting is
    reported as it was before there was an exact search, which then only says whether
    that setting is proven: a kept study opens with the settings it showed. Such a region
    is one piece, in which the search does not end at a poorer set of factors; it can
    stop a little short along a factor of small effect, and it leaves a factor without
    an effect where it began, in the middle of its range, where the exact search would
    put it at an end.

    Where factors can be left out the exact setting is reported, unless the search did
    as well.
    """
    if exact is None or (searched and not left_out):
        return searched
    if searched and searched[0].fun <= exact.fun + _AS_GOOD * abs(exact.fun):
        return searched
    return [exact, *searched]


def _exact_result(
    fitted_models: list[dict[str, Any]],
    factor_names: list[str],
    goals: list[dict[str, Any]],
    importances: list[float] | None,
    space: _SearchSpace,
    neg_composite: Callable[[np.ndarray], float],
    accept: Callable[[np.ndarray], bool],
) -> tuple[optimize.OptimizeResult | None, bool]:
    """Return the exact optimum as a search result that holds what was ``found``, or None when it does not apply.

    With it comes whether the time limit ended the exact search.

    It applies when every model is a straight line in the factors and every constraint of
    the space is one (see :mod:`~process_improve.experiments._exact_optimum`), and some
    setting scores above 0.
    """
    models = _straight_models(fitted_models, factor_names)
    if models is None or space.straight is None:
        return None, False
    try:
        found = exact_optimum(space.straight, models, goals, importances, lambda x: -neg_composite(x))
    except TimeoutError:
        return None, True
    if found is None or not accept(found.x):
        return None, found is not None and found.out_of_time
    result = optimize.OptimizeResult(x=found.x, fun=neg_composite(found.x), success=True, found=found)
    return result, found.out_of_time


# ---------------------------------------------------------------------------
# Ridge analysis
# ---------------------------------------------------------------------------

#: A slope along the leading eigenspace this small, relative to the others or to the curvature over the sphere's
#: radius, is rounding, and so is a difference of two eigenvalues beside the largest in size.
_RIDGE_HARD_CASE_TOL = 1e-10
#: What is left of a unit candidate direction once the restricted directions are taken out, below which it is rounding.
_SAME_DIRECTION = 1e-9
#: How far, relative to the settings' size, a point may miss a restriction and still meet it.
_ON_RESTRICTION = 1e-9


def _ridge_point(
    b: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    radius: float,
    *,
    maximise: bool,
) -> tuple[np.ndarray, float]:
    r"""Return the constrained optimum on a sphere, and the multiplier that gives it.

    For ``y = b0 + b'x + x'Bx`` restricted to ``||x|| = radius``, the Lagrange
    condition is ``(B - mu*I) x = -b/2``. Writing ``g = V'b`` for the linear
    coefficients in the eigenbasis of *B*:

    .. math::

        x(\mu) = -\tfrac{1}{2} (B - \mu I)^{-1} b,
        \qquad
        \lVert x(\mu) \rVert^2 = \sum_i \frac{g_i^2}{4 (\lambda_i - \mu)^2}.

    The Hessian of the Lagrangian is ``2 (B - mu*I)``, so the point is a
    constrained *maximum* exactly when ``mu > lambda_max``, and a constrained
    *minimum* when ``mu < lambda_min``. On either of those intervals every
    ``|lambda_i - mu|`` grows as ``mu`` moves away from the spectrum, so the
    radius is strictly monotone in ``mu`` and the multiplier for a given radius
    is unique. Finding it is therefore a one-dimensional root-find, not a
    search: this is Draper's ridge analysis, and equivalently the trust-region
    subproblem.

    The "hard case" is handled as well. When *b* has no component along the
    leading eigenspace the radius stays bounded as ``mu`` approaches that
    eigenvalue, so no interior multiplier exists; the optimum for any larger
    radius is the limiting point plus a step along the leading eigenvector.
    A model whose stationary point sits at the center (``b = 0``) is the common
    instance, and its ridge runs straight along that eigenvector. A fitted model
    has a *b* of rounding there, in the response's units, so its size is judged
    against the other slopes and against the curvature over the radius.

    The unknown is the multiplier's distance from the leading eigenvalue, not the
    multiplier: next to a large eigenvalue the spacing of floats is wider than the
    distances that matter. With ``g_1`` the slope along the leading eigenspace, the
    distance lies between ``|g_1| / (2 radius)`` and ``||g|| / (2 radius)``, since no
    eigenvalue is nearer the multiplier than the leading one.

    Parameters
    ----------
    b : np.ndarray
        Linear coefficients, shape (k,).
    eigenvalues : np.ndarray
        Ascending eigenvalues of *B*, shape (k,), as ``numpy.linalg.eigh``
        returns them.
    eigenvectors : np.ndarray
        The matching eigenvectors in columns, shape (k, k).
    radius : float
        Radius of the sphere, in coded units. Must be positive.
    maximise : bool
        True traces the ridge of maxima, False the ridge of minima.

    Returns
    -------
    tuple[np.ndarray, float]
        The optimal coded point on that sphere, and the multiplier ``mu`` that
        produced it. ``mu`` is the boundary eigenvalue in the hard case.
    """
    g = eigenvectors.T @ b
    edge = float(eigenvalues[-1] if maximise else eigenvalues[0])
    sign = 1.0 if maximise else -1.0
    curvature = float(np.abs(eigenvalues).max())
    leading = is_negligible(eigenvalues - edge, curvature, rtol=_RIDGE_HARD_CASE_TOL)
    gaps = np.where(leading, 0.0, eigenvalues - edge)
    slope = float(np.linalg.norm(g[leading]))
    if is_negligible(slope, [float(np.linalg.norm(g)), curvature * radius], rtol=_RIDGE_HARD_CASE_TOL):
        slope = 0.0
        limit = np.zeros_like(g)
        limit[~leading] = -0.5 * g[~leading] / gaps[~leading]
        limit_radius = float(np.linalg.norm(limit))
        if limit_radius <= radius:
            step = np.sqrt(max(radius**2 - limit_radius**2, 0.0))
            limit[leading] = step / np.sqrt(float(leading.sum()))
            return eigenvectors @ limit, edge
        g = np.where(leading, 0.0, g)

    def coordinates(distance: float) -> np.ndarray:
        # A slope of zero gives a zero, also at a distance of 0 from its eigenvalue.
        return np.divide(-0.5 * g, gaps - sign * distance, out=np.zeros_like(g), where=g != 0.0)

    # Solve on 1 / ||x(mu)||, which is smooth and near-linear in mu; ||x(mu)|| itself
    # blows up at the inner end of the bracket. The ends are moved out by more than rounding.
    def residual(distance: float) -> float:
        return 1.0 / float(np.linalg.norm(coordinates(distance))) - 1.0 / radius

    inner, outer = (end / (2.0 * radius) for end in (slope * (1.0 - 1e-9), float(np.linalg.norm(g)) * (1.0 + 1e-9)))
    distance = float(optimize.brentq(residual, inner, outer, xtol=np.finfo(float).tiny, rtol=8.9e-16, maxiter=1000))
    return eigenvectors @ coordinates(distance), edge + sign * distance


def _ridge_analysis(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    *,
    direction: str = "maximize",
    n_radii: int = 10,
    max_radius: float = 1.0,
    at: _RidgeAt | None = None,
) -> dict[str, Any]:
    """Trace the constrained optimum along spheres of increasing radius.

    When a second-order model's stationary point falls outside the region the
    experiment covered, or is a saddle, it is not a usable recommendation. The
    ridge answers the question actually being asked: *given that I will move no
    further than r from the center, where is the best point and what does the
    model predict there?* Tracing r upwards shows how fast the prediction
    improves, which factors have to move to get it, and where the returns
    flatten off.

    Parameters
    ----------
    coefficients : list[dict]
        Model coefficients, each with ``"term"`` and ``"coefficient"``.
    factor_names : list[str]
        Ordered factor names.
    direction : {"maximize", "minimize"}
        Which ridge to trace.
    n_radii : int
        How many radii to report, over and above the center.
    max_radius : float
        The largest radius to trace, in coded units. ``optimize_responses``
        derives it from ``search_bounds``: the factorial cube's default of
        (-1, 1) traces out to 1, and a rotatable central composite design's
        ``(-1.41, 1.41)`` traces out to its axial distance.
    at : _RidgeAt or None
        Where to report the ridge instead, and about which point. Its ``radii``
        replace the *n_radii* evenly spaced ones, in coded units. Its
        ``multipliers`` replace radii, as sources set out a ridge table: each
        gives the point ``x = -(B - mu I)^-1 b / 2`` directly, and its radius
        ``|x|``. A multiplier above the largest eigenvalue of *B* is on the ridge
        of maxima, one below the smallest on the ridge of minima (*direction* is
        not used), and one between them on one of the other stationary paths. An
        infinite multiplier gives the center. Its ``focus`` centers the spheres
        on that coded point instead of the design center (Box and Draper 2007,
        Section 12.4): the ridge is that of the surface written about the focus,
        ``b0 + b'f + f'Bf``, ``b + 2Bf`` and the same *B*, so each radius, and
        ``stationary_point_radius``, is the distance from the focus. Its
        ``restrictions`` keep every point on ``A x = c`` (Box and Draper 2007,
        Section 19.4): the ridge is traced in the directions ``T`` that keep them,
        :func:`restriction_basis`, with ``x = f + T'w``, ``T(b + 2Bf)`` and
        ``TBT'``. The focus is moved onto the restrictions, and is their point
        nearest the design center when not given.

    Returns
    -------
    dict
        ``direction``, ``eigenvalues`` (of *B*, or of ``TBT'`` under restrictions,
        in ascending order: the values a multiplier is compared with),
        ``max_radius``, ``stationary_point_radius`` (the distance to the
        unconstrained stationary point: where that point is a maximum, the ridge of
        maxima passes through it at that radius and goes on outward, the response
        falling, since each entry is the best point on its sphere and not within it;
        a ridge of minima passes through a minimum in the same way; ``None`` when *B*
        is exactly singular, and very large when *B* is nearly so), and
        ``path``: one entry per radius, each carrying ``radius``, ``mu``, ``kind``,
        ``coded`` and ``predicted_response``. At radius 0 ``mu`` is infinite, plus
        on the ridge of maxima and minus on that of minima, the limit the multiplier
        goes to as the radius shrinks. ``kind`` says what the point is on its
        sphere (see :func:`_ridge_kind`): ``"maximum"`` or ``"minimum"`` on the two
        ridges, and ``"local maximum"``, ``"local minimum"``, ``"saddle"`` or
        ``"degenerate"`` for a multiplier between the eigenvalues, which gives a
        point on one of the other stationary paths (Box and Draper 2007,
        Section 12.3). ``path_starts`` lists where each pair of those paths begins
        (see :func:`_path_starts`), each with the two eigenvalues it lies
        ``between``, its ``mu``, ``radius``, ``coded`` point and
        ``predicted_response``: no path between those eigenvalues comes nearer the
        focus. With a focus or restrictions, ``focus``; with restrictions,
        ``basis``, the rows of ``T`` by factor name.

        Returns a dict with a single ``error`` key when the model has no
        quadratic or interaction terms: there is then no curvature to trace, and
        steepest ascent is the right tool.

    Raises
    ------
    ValueError
        If *direction* is not one of the two accepted values, *n_radii* < 1,
        *max_radius* is not positive, both *radii* and *multipliers* are given,
        a radius is negative or a multiplier is an eigenvalue of *B*.

    References
    ----------
    Draper, N.R. (1963). Ridge analysis of response surfaces.
    *Technometrics*, 5(4), 469-479.
    """
    if direction not in ("maximize", "minimize"):
        msg = f"direction must be 'maximize' or 'minimize'; got {direction!r}."
        raise ValueError(msg)
    if n_radii < 1:
        msg = f"n_radii must be at least 1; got {n_radii}."
        raise ValueError(msg)
    if not max_radius > 0:
        msg = f"max_radius must be positive; got {max_radius}."
        raise ValueError(msg)

    at = at or _RidgeAt()
    if at.restrictions is None:
        basis = np.eye(len(factor_names))
        focus = np.zeros(len(factor_names)) if at.focus is None else at.focus
    else:
        basis = restriction_basis(at.restrictions[0])
        focus = _restricted_focus(*at.restrictions, at.focus)
    # The surface written about the focus, then in the directions the restrictions leave: x = focus + basis.T @ w.
    frame = _Frame(focus, basis)
    b0, b, B = frame.surface(*_extract_b_and_B(coefficients, factor_names))
    if _no_curvature(B, coefficients):
        return {
            "error": (
                "Model has no quadratic or interaction terms - ridge analysis needs curvature to trace. "
                "Use 'steepest_ascent' or 'steepest_descent' for a first-order model."
                if at.restrictions is None
                else "The model has no curvature in the directions the restrictions leave, so there is no ridge "
                "to trace."
            )
        }

    eigenvalues, eigenvectors = np.linalg.eigh(B)
    chosen = at.radii is not None or at.multipliers is not None
    path: list[dict[str, Any]] = []
    grid = at.radii if chosen else np.linspace(0.0, max_radius, n_radii + 1)
    for radius, w, mu in _ridge_points(b, B, (eigenvalues, eigenvectors), direction, grid, at.multipliers):
        entry: dict[str, Any] = {
            "radius": radius,
            "mu": mu,
            "kind": _ridge_kind(w, mu, B, eigenvalues, maximise=direction == "maximize"),
            "coded": dict(zip(factor_names, map(float, frame.place(w)), strict=True)),
            "predicted_response": float(b0 + b @ w + w @ B @ w),
        }
        path.append(entry)
    starts = [
        {
            "between": between,
            "mu": mu,
            "radius": float(np.linalg.norm(w)),
            "coded": dict(zip(factor_names, map(float, frame.place(w)), strict=True)),
            "predicted_response": float(b0 + b @ w + w @ B @ w),
        }
        for mu, w, between in _path_starts(b, (eigenvalues, eigenvectors))
    ]

    stationary_radius: float | None = None
    with contextlib.suppress(np.linalg.LinAlgError):
        stationary_radius = float(np.linalg.norm(np.linalg.solve(2.0 * B, -b)))

    result: dict[str, Any] = {
        "direction": direction,
        "eigenvalues": [float(e) for e in eigenvalues],
        "max_radius": max(e["radius"] for e in path) if chosen else float(max_radius),
        "stationary_point_radius": stationary_radius,
        "path": path,
        "path_starts": starts,
    }
    if at.focus is not None or at.restrictions is not None:
        result["focus"] = dict(zip(factor_names, map(float, focus), strict=True))
    if at.restrictions is not None:
        result["basis"] = [dict(zip(factor_names, map(float, row), strict=True)) for row in basis]
    return result


class _RidgeAt(NamedTuple):
    """Where to report a ridge, as :func:`_ridge_analysis` describes: radii or multipliers, a focus, restrictions."""

    radii: Sequence[float] | None = None
    multipliers: Sequence[float] | None = None
    focus: np.ndarray | None = None
    #: The rows and right-hand sides of linear restrictions ``rows @ x = values`` on the coded settings.
    restrictions: tuple[np.ndarray, np.ndarray] | None = None


def restriction_basis(rows: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return an orthonormal basis of the directions that keep linear restrictions, one direction per row.

    For restrictions ``rows @ x = values``, a move ``d`` keeps them when ``rows @ d = 0``. The basis ``T``
    has one row per such direction, with ``T @ rows.T = 0`` and ``T @ T.T = I``. Its rows are the normalized
    orthogonal polynomials of degree 0 to ``k - 1`` over ``k`` equally spaced levels, each with what the
    restrictions fix regressed out and normalized, and taken in turn while they add a direction (Box and
    Draper 2007, Appendix 19A). For the mixture restriction alone, a row of ones, they are the orthogonal
    polynomials of degree 1 to ``k - 1`` themselves. Any such ``T`` traces the same ridge.

    Parameters
    ----------
    rows : array-like of shape (n_restrictions, k)
        The coefficients of each restriction, one column per factor.

    Returns
    -------
    numpy.ndarray of shape (k - rank, k)
        The basis, with ``rank`` the number of independent restrictions; no rows when they fix every factor.

    Raises
    ------
    ValueError
        If *rows* is not a finite two-dimensional array with at least one column.

    Examples
    --------
    >>> (restriction_basis([[1, 1, 1]]).round(6) + 0.0).tolist()  # + 0.0 turns a rounded -0.0 into 0.0
    [[-0.707107, 0.0, 0.707107], [0.408248, -0.816497, 0.408248]]
    """
    restrictions = np.asarray(rows, dtype=float)
    if restrictions.ndim != 2 or restrictions.shape[1] == 0 or not np.isfinite(restrictions).all():
        msg = f"rows must be a finite two-dimensional array, one row per restriction; got {rows!r}."
        raise ValueError(msg)
    k = restrictions.shape[1]
    sizes = np.linalg.norm(restrictions, axis=1, keepdims=True)
    restrictions = restrictions / np.where(sizes > 0, sizes, 1.0)  # a row's scale says nothing about its direction
    polynomials, upper = np.linalg.qr(np.vander(np.arange(k) - (k - 1) / 2, k, increasing=True))
    polynomials = polynomials * np.where(np.diag(upper) < 0, -1.0, 1.0)  # each with a positive leading term
    singular = np.linalg.svd(restrictions, full_matrices=False)
    spanned = singular.Vh[singular.S.max(initial=0.0) * k * np.finfo(float).eps < singular.S]
    basis: list[np.ndarray] = []
    for candidate in polynomials.T:
        # Twice: once, a direction nearly in the span keeps a remainder of rounding that points anywhere.
        for _ in range(2):
            candidate = candidate - spanned.T @ (spanned @ candidate)  # noqa: PLW2901 - Gram-Schmidt in place
            for row in basis:
                candidate = candidate - (row @ candidate) * row  # noqa: PLW2901
        size = np.linalg.norm(candidate)
        # Each candidate starts at unit length, so what is left below this is rounding, not a direction.
        if size > _SAME_DIRECTION and len(basis) < k - len(spanned):
            basis.append(candidate / size)
    return np.array(basis).reshape(-1, k)


def _restriction_rows(restrictions: Sequence[str], factor_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return each restriction ``"x1 + x2 + x3 == 0.9"`` as a row of coefficients and its right-hand side."""
    # Lazy: designs_constrained imports the design engines, which import this module.
    from process_improve.experiments.designs_constrained import factor_lookup  # noqa: PLC0415

    if isinstance(restrictions, str) or not restrictions:
        msg = f"restrictions is a list of equalities such as ['x1 + x2 + x3 == 0.9']; got {restrictions!r}."
        raise ValueError(msg)
    lookup = factor_lookup(factor_names)
    rows, values = [], []
    for text in restrictions:
        row, value = _restriction_row(text, lookup, factor_names)
        rows.append(row)
        values.append(value)
    if np.linalg.matrix_rank(np.array(rows)) == len(factor_names):
        msg = (
            f"The restrictions {list(restrictions)} fix every factor, so no direction is left for a ridge or a "
            "canonical analysis."
        )
        raise ValueError(msg)
    return np.array(rows), np.array(values)


def _restriction_row(text: object, lookup: dict[str, str], factor_names: list[str]) -> tuple[np.ndarray, float]:
    """Return one restriction as a unit row of coefficients and its right-hand side, so tolerances are on x's scale."""
    from process_improve.experiments._expression_text import MAX_EXPRESSION_LENGTH  # noqa: PLC0415
    from process_improve.experiments.designs_constrained import _compile  # noqa: PLC0415
    from process_improve.experiments.region import _exact_difference  # noqa: PLC0415

    if not isinstance(text, str) or len(text) > MAX_EXPRESSION_LENGTH:
        msg = f"A restriction is an equality of at most {MAX_EXPRESSION_LENGTH} characters; got {text!r}."
        raise ValueError(msg)
    try:
        tree = ast.parse(re.sub(r"(?<![<>=!])=(?!=)", "==", text), mode="eval").body
    except SyntaxError as err:
        msg = f"Restriction {text!r} is not a valid expression: {err.msg}."
        raise ValueError(msg) from err
    if not (isinstance(tree, ast.Compare) and len(tree.ops) == 1 and isinstance(tree.ops[0], ast.Eq)):
        msg = f"Restriction {text!r} must be one equality, such as 'x1 + x2 + x3 == 0.9'."
        raise ValueError(msg)
    try:
        for side in (tree.left, tree.comparators[0]):
            _compile(side, lookup, "restriction")  # refuses a name that is not a factor, and other syntax
        form = _exact_difference(tree.left, tree.comparators[0], factor_names)
    except OverflowError:  # a number too large for a float
        form = None
    if form is None or not np.isfinite(form[1]) or not np.isfinite(form[0]).all():
        msg = f"Restriction {text!r} must be linear in the factors, with finite numbers, such as 'x1 + x2 == 0.9'."
        raise ValueError(msg)
    size = float(np.linalg.norm(form[0]))
    if size == 0:
        msg = f"Restriction {text!r} has no factor left once its two sides are collected, so it restricts nothing."
        raise ValueError(msg)
    return form[0] / size, form[1] / size


def _restricted_focus(rows: np.ndarray, values: np.ndarray, focus: np.ndarray | None) -> np.ndarray:
    """Return the focus moved onto the restrictions, or their point nearest the design center without one."""
    start = np.zeros(rows.shape[1]) if focus is None else focus
    moved = start - np.linalg.lstsq(rows, rows @ start - values, rcond=None)[0]
    scale = max(1.0, float(np.abs(values).max()), float(np.abs(start).max()))
    if np.abs(rows @ moved - values).max() > _ON_RESTRICTION * scale:
        msg = f"The restrictions cannot all hold at once: no settings x give {rows.tolist()} @ x = {values.tolist()}."
        raise ValueError(msg)
    if focus is not None and np.abs(moved - focus).max() > _ON_RESTRICTION * scale:
        warnings.warn(
            f"The focus {focus.tolist()} does not meet the restrictions; the ridge is traced about the nearest "
            f"point that does, {moved.tolist()}, which the result's focus gives.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return moved


def _farthest_on_restrictions(rows: np.ndarray, focus: np.ndarray, box: list[tuple[float, float]]) -> float | None:
    """Return how far the farthest point of the box that keeps the restrictions lies from *focus*, or None.

    The farthest point is a vertex of that polytope, where all but ``m`` settings sit at a bound and the ``m``
    independent restrictions give the rest, so the vertices are enumerated. None when no point of the box keeps
    the restrictions, or when the vertices are too many to enumerate.
    """
    singular = np.linalg.svd(rows, full_matrices=False)
    spanned = singular.Vh[singular.S.max() * rows.shape[1] * np.finfo(float).eps < singular.S]
    k, m = rows.shape[1], len(spanned)
    low, high = np.array(box, dtype=float).T
    # shortcut: 2**16 bound settings of the fixed factors at most; past it the largest |bound| is used instead.
    if math.comb(k, m) << (k - m) > 2**16:
        return None
    signs = np.array(list(itertools.product((0, 1), repeat=k - m)), dtype=bool).reshape(-1, k - m)
    best = None
    for free in itertools.combinations(range(k), m):
        fixed = [j for j in range(k) if j not in free]
        square = spanned[:, list(free)]
        if np.linalg.cond(square) > 1e12:
            continue  # these settings do not decide the free ones
        settings = np.empty((len(signs), k))
        settings[:, fixed] = np.where(signs, high[fixed], low[fixed])
        settings[:, list(free)] = np.linalg.solve(
            square, (spanned @ focus)[:, None] - spanned[:, fixed] @ settings[:, fixed].T
        ).T
        slack = _ON_RESTRICTION * max(1.0, float(np.abs(box).max()))
        inside = np.all((settings >= low - slack) & (settings <= high + slack), axis=1)
        if inside.any():
            reach = float(np.linalg.norm(settings[inside] - focus, axis=1).max())
            best = reach if best is None else max(best, reach)
    return best or None


def _ridge_points(
    b: np.ndarray,
    B: np.ndarray,
    eigen: tuple[np.ndarray, np.ndarray],
    direction: str,
    radii: Sequence[float] | np.ndarray | None,
    multipliers: Sequence[float] | None,
) -> list[tuple[float, np.ndarray, float]]:
    """Return the ridge's (radius, point, multiplier) at each radius, or at each multiplier."""
    if radii is not None and multipliers is not None:
        msg = "Give the ridge's radii or its multipliers, not both."
        raise ValueError(msg)
    if multipliers is not None:
        points = []
        for mu in map(float, multipliers):
            if np.isnan(mu) or np.any(is_negligible(eigen[0] - mu, eigen[0], rtol=_FITTED_ZERO)):
                msg = (
                    "A ridge multiplier must be a number, not an eigenvalue of the second-order part (T B T' under "
                    f"restrictions) {eigen[0].tolist()}; got {mu}."
                )
                raise ValueError(msg)
            x = np.zeros_like(b) if np.isinf(mu) else np.linalg.solve(B - mu * np.eye(len(b)), -0.5 * b)
            points.append((float(np.linalg.norm(x)), x, mu))
        return points
    if radii is None or any(not np.isfinite(r) or r < 0 for r in radii):
        msg = f"Ridge radii must be finite numbers, 0 or more; got {radii}."
        raise ValueError(msg)
    maximise = direction == "maximize"
    return [
        (float(r), np.zeros_like(b), math.inf if maximise else -math.inf)  # the multiplier's limit as r goes to 0
        if r == 0
        else (float(r), *_ridge_point(b, *eigen, float(r), maximise=maximise))
        for r in radii
    ]


def _ridge_kind(w: np.ndarray, mu: float, B: np.ndarray, eigenvalues: np.ndarray, *, maximise: bool) -> str:
    """Return what a stationary point of the surface on its sphere is: a maximum, a minimum, or neither.

    A multiplier above the largest eigenvalue of *B* gives the largest response on the sphere, one below
    the smallest the smallest (Draper 1963). With every eigenvalue equal, one multiplier is both, and the
    ridge's direction (*maximise*) names it. Between them, the point at ``w`` is a local maximum on the
    sphere where ``B - mu I`` curves down in every direction along the sphere (each at right angles to
    ``w``), a local minimum where it curves up in every one, a saddle where it does both, and degenerate
    where it is flat in one: two paths meet there, as at the start of a pair (:func:`_path_starts`). A
    point at the centre, ``w = 0``, has no directions along its sphere, so one between the eigenvalues is
    degenerate too.
    """
    ends = [(mu >= eigenvalues[-1], "maximum"), (mu <= eigenvalues[0], "minimum")]
    for reached, kind in ends if maximise else ends[::-1]:
        if reached:
            return kind
    if not w.any():
        return "degenerate"
    along = np.linalg.svd(w[None, :])[2][1:].T  # the directions at right angles to w
    curvature = np.linalg.eigvalsh(along.T @ (B - mu * np.eye(len(w))) @ along)
    flat = relative_tolerance(eigenvalues, rtol=1e-9)
    if (curvature < -flat).all():
        return "local maximum"
    if (curvature > flat).all():
        return "local minimum"
    return "degenerate" if (np.abs(curvature) <= flat).any() else "saddle"


def _path_starts(b: np.ndarray, eigen: tuple[np.ndarray, np.ndarray]) -> list[tuple[float, np.ndarray, list[float]]]:
    """Return where each pair of stationary paths between two eigenvalues begins: its multiplier, point and gap.

    Between adjacent eigenvalues ``l1 < l2`` of *B*, the squared radius of ``x(mu) = -(B - mu I)^-1 b / 2``,
    ``sum g_k^2 / (4 (l_k - mu)^2)`` with ``g = V'b``, is convex in ``mu``, so it has one smallest value, where
    two of the stationary paths begin and run out to either side (Box and Draper 2007, Section 12.3: Hoerl's
    paths 2 and 3 begin at R = 0.19685). It is the root of ``sum g_k^2 / (l_k - mu)^3``, which rises from minus
    to plus infinity across the gap when ``g`` has a part along the eigenvectors at both ends. Where ``b`` is
    at right angles to one end's eigenvectors, that eigenvalue is no pole: the radius is convex across the two
    gaps beside it, and its smallest value lies in one of them, or in neither. A gap is reported where the
    slope changes sign inside it; one without that, or of equal eigenvalues, is left out.
    """
    eigenvalues, eigenvectors = eigen
    g = eigenvectors.T @ b

    def slope(mu: float) -> float:
        return float((g**2 / (eigenvalues - mu) ** 3).sum())

    starts = []
    for low, high in itertools.pairwise(eigenvalues.tolist()):
        # a few spacings at least, so that a gap of a few spacings does not round its ends onto the poles
        inner = max(1e-9 * (high - low), 4 * float(np.spacing(max(abs(low), abs(high)))))
        if high - low > 2 * inner and slope(low + inner) < 0 < slope(high - inner):
            mu = float(optimize.brentq(slope, low + inner, high - inner, xtol=np.finfo(float).tiny, rtol=8.9e-16))
            starts.append((mu, eigenvectors @ (-0.5 * g / (eigenvalues - mu)), [low, high]))
    return starts


#: The radii at which the ridge is first traced to find where it leaves the box, the bisections that then find
#: the radius where it meets the bound, and how far past a bound a point is before it counts as outside.
_BOUND_RADII = 200
_BOUND_BISECTIONS = 60
_BOUND_TOLERANCE = 1e-9


def _ridge_within_bounds(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None,
    direction: str,
    n_radii: int,
    at: _RidgeAt | None = None,
) -> dict[str, Any]:
    """Trace the ridge out to the farthest bound, flagging the points that leave the search box.

    *at* holds the radii or the multipliers at which to report the ridge instead, and its focus.

    The ridge lives on spheres around the focus, the design center by default, so it can follow a box
    only as far as its largest ``|bound|``. Bounds that differ between factors, or
    that are not symmetric about 0, are therefore not followed: each path entry, and each start of a pair of
    paths, carries ``inside_search_bounds`` instead, and a warning says so. Under restrictions the spheres
    go out to the farthest point of the box that keeps them, so no warning is needed. ``first_bound`` is where
    the ridge first leaves the box (:func:`_first_bound`).
    """
    box = _resolve_search_bounds(search_bounds, factor_names)
    max_radius = max(max(abs(low), abs(high)) for low, high in box)
    at = at or _RidgeAt()
    farthest = None
    if at.restrictions is not None:
        focus = _restricted_focus(*at.restrictions, at.focus)
        farthest = _farthest_on_restrictions(at.restrictions[0], focus, box)
        at = at._replace(focus=focus)
        max_radius = farthest or max_radius
    ridge = _ridge_analysis(
        coefficients, factor_names, direction=direction, n_radii=n_radii, max_radius=max_radius, at=at
    )
    for entry in [*ridge.get("path", []), *ridge.get("path_starts", [])]:
        entry["inside_search_bounds"] = all(
            low - 1e-9 <= entry["coded"][name] <= high + 1e-9
            for name, (low, high) in zip(factor_names, box, strict=True)
        )
    if "path" in ridge:
        # A sphere no larger than the largest |bound| can stay inside the box all the way, so the first bound is
        # sought out to the box's farthest corner from the focus, unless the restrictions reach less far.
        low, high = np.array(box).T
        focus = np.zeros(len(box)) if at.focus is None else np.asarray(at.focus, dtype=float)
        reach = farthest or float(np.linalg.norm(np.maximum(np.abs(low - focus), np.abs(high - focus))))
        seen = [entry["radius"] for entry in ridge["path"]]
        ridge["first_bound"] = _first_bound(coefficients, factor_names, box, direction, (reach, at), seen)
    unfollowed = farthest is None and (len(set(box)) > 1 or box[0][0] != -box[0][1])
    if at.radii is None and at.multipliers is None and unfollowed:
        warnings.warn(
            f"ridge_analysis traces spheres around the focus (the design center by default) out to radius "
            f"{max_radius}, the largest |bound|; it cannot follow search_bounds that differ between factors or are "
            "not symmetric about 0. Path points outside the bounds have inside_search_bounds=False.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return ridge


def _first_bound(
    coefficients: list[dict[str, Any]],
    factor_names: list[str],
    box: list[tuple[float, float]],
    direction: str,
    reach: tuple[float, _RidgeAt],
    seen: Sequence[float] = (),
) -> dict[str, Any] | None:
    """Return where the ridge first meets a bound of the box, with the restriction that holds it there; else None.

    *reach* is the radius the ridge is traced to, and the focus and restrictions it is traced with; *seen* holds
    the radii of the path already reported, which are traced too, so that a point the path flags as outside is not
    missed. The ridge's points at ``_BOUND_RADII`` radii find the first one outside the box, bisection on the
    radius between it and the one before finds the factor that leaves first, and a second bisection, on that
    factor's own side of its bound, finds the point on the bound (Box and Draper 2007, Section 19.5). The point
    carries the path entry's keys, the ``factor`` and the ``bound`` it meets, and the ``restriction`` that holds
    the factor there, to add to the restrictions for the next stage of the analysis. None when the ridge does not
    go from inside the box to outside it, as when the focus is outside.
    """
    max_radius, at = reach
    low, high = np.array(box).T

    def traced(radii: Sequence[float]) -> list[dict[str, Any]]:
        at_radii = at._replace(radii=list(radii), multipliers=None)
        return _ridge_analysis(coefficients, factor_names, direction=direction, at=at_radii)["path"]

    def beyond(entry: dict[str, Any]) -> np.ndarray:
        x = np.array([entry["coded"][name] for name in factor_names])
        return np.maximum(low - x, x - high)

    def bisected(past: Callable[[float], bool], inside: float, outside: float) -> tuple[float, float]:
        for _ in range(_BOUND_BISECTIONS):
            middle = (inside + outside) / 2
            inside, outside = (inside, middle) if past(middle) else (middle, outside)
        return inside, outside

    # shortcut: a ridge that leaves the box and comes back between two of the radii is not seen; use more radii if
    # a ridge is found to do so.
    radii = np.union1d(np.linspace(0.0, max_radius, _BOUND_RADII + 1), [r for r in seen if r <= max_radius])
    path = traced(radii.tolist())
    first = next((i for i, entry in enumerate(path) if beyond(entry).max() > _BOUND_TOLERANCE), None)
    if not first:  # inside all the way, or outside from the start
        return None
    _, outside = bisected(
        lambda radius: bool(beyond(traced([radius])[0]).max() > _BOUND_TOLERANCE),
        path[first - 1]["radius"],
        path[first]["radius"],
    )
    # The tolerance, which a factor held on its bound needs, finds the factor; its own side of the bound then finds
    # the point on the bound, not the tolerance past it.
    j = int(np.argmax(beyond(traced([outside])[0])))
    name = factor_names[j]
    side = -1.0 if traced([outside])[0]["coded"][name] < low[j] else 1.0
    value = float(low[j] if side < 0 else high[j])
    on_bound = path[first - 1]["radius"]
    # A ridge from a focus on the bound leaves it at once; bisecting towards radius 0 would ask for spheres too
    # small to solve.
    if side * (path[first - 1]["coded"][name] - value) < -_BOUND_TOLERANCE:
        on_bound, _ = bisected(
            lambda radius: side * (traced([radius])[0]["coded"][name] - value) > 0, on_bound, outside
        )
    return {
        **traced([on_bound])[0],
        "inside_search_bounds": True,
        "factor": name,
        "bound": value,
        "restriction": f"{name} == {value!r}",
    }


# ---------------------------------------------------------------------------
# Pareto front
# ---------------------------------------------------------------------------

#: Weight on the augmentation term in the Chebyshev scalarization, the sum of the unweighted gaps. Small enough
#: not to distort the front; of two settings with the same largest weighted gap it takes the one that the other does
#: not beat on any response, also on one whose weight is 0.
_PARETO_AUGMENT = 1e-4
#: Two settings whose Chebyshev distances differ by no more than this are as good as each other.
_SAME_DISTANCE = 1e-10
#: Relative tolerance when deciding that one objective vector dominates another.
_PARETO_TOL = 1e-9
#: An objective that falls by less than this fraction of its range over the region is flat across the payoff table.
_SPREAD_FLOOR = 1e-6
#: Tighter than SLSQP's default, since each evaluation is a polynomial.
_SLSQP_OPTIONS = {"ftol": 1e-12, "maxiter": 500}


def _objective_senses(goals: list[dict[str, Any]]) -> list[tuple[str, float | None]]:
    """Map each goal onto ``(kind, target)``, where kind drives the scalarization."""
    senses: list[tuple[str, float | None]] = []
    for goal in goals:
        kind = str(goal.get("goal", "maximize")).lower()
        if kind == "target":
            if goal.get("target") is None:
                msg = "A goal with goal='target' must supply 'target'."
                raise ValueError(msg)
            senses.append(("target", float(goal["target"])))
        elif kind in ("maximize", "minimize"):
            senses.append((kind, None))
        else:
            msg = f"Unknown goal {kind!r}; expected 'maximize', 'minimize' or 'target'."
            if kind == "in_range":
                msg += " To hold a response within limits, use method='desirability' with an 'in_range' goal."
            raise ValueError(msg)
    return senses


def _as_utilities(
    values: np.ndarray,
    senses: list[tuple[str, float | None]],
) -> np.ndarray:
    """Turn raw predicted responses into quantities where more is always better.

    A ``"target"`` goal becomes the negated *squared* deviation rather than the
    negated absolute one: both are maximized at the target and both order points
    identically, but the square is differentiable there, which matters because
    SLSQP has to work through this point.
    """
    out = np.empty_like(values)
    for i, (kind, target) in enumerate(senses):
        if kind == "maximize":
            out[i] = values[i]
        elif kind == "minimize":
            out[i] = -values[i]
        else:
            out[i] = -((values[i] - float(target)) ** 2)  # type: ignore[arg-type]
    return out


def _simplex_weights(n_objectives: int, n_points: int) -> np.ndarray:
    """Return weight vectors spread evenly over the unit simplex (Das-Dennis).

    For two objectives this is just ``n_points`` evenly spaced pairs. For more,
    it is the standard stars-and-bars lattice: every way of splitting *divisions*
    into *n_objectives* non-negative parts, where *divisions* is the smallest
    number giving at least *n_points* vectors.
    """
    if n_objectives == 1:
        return np.ones((1, 1))
    if n_objectives == 2:
        fraction = np.linspace(0.0, 1.0, max(n_points, 2))
        return np.column_stack([fraction, 1.0 - fraction])

    divisions = _simplex_divisions(n_objectives, n_points)
    rows = [
        np.diff((0, *cuts, divisions + n_objectives)) - 1
        for cuts in itertools.combinations(range(1, divisions + n_objectives), n_objectives - 1)
    ]
    return np.array(rows, dtype=float) / divisions


def _simplex_divisions(n_objectives: int, n_points: int) -> int:
    """Return the fewest divisions of the simplex whose lattice holds at least ``n_points`` weight vectors."""
    divisions = 1
    while math.comb(divisions + n_objectives - 1, n_objectives - 1) < n_points:
        divisions += 1
    return divisions


def pareto_weight_count(n_objectives: int, n_points: int) -> int:
    """Return how many weight vectors, each an optimization, a Pareto front of ``n_points`` takes.

    The lattice for three objectives or more holds the next size up from ``n_points``, which can
    be many more: 101 points for 10 objectives take 220 vectors, and for 30 objectives 465.
    """
    if n_objectives <= 2:
        return 1 if n_objectives == 1 else max(n_points, 2)
    return math.comb(_simplex_divisions(n_objectives, n_points) + n_objectives - 1, n_objectives - 1)


def _non_dominated(utilities: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the rows no other row dominates (more is better)."""
    keep = np.ones(len(utilities), dtype=bool)
    for i, row in enumerate(utilities):
        # Strictly better somewhere, and no worse anywhere: that dominates row i.
        scale = np.maximum(np.abs(row), 1.0)
        better_or_equal = (utilities >= row - _PARETO_TOL * scale).all(axis=1)
        strictly_better = (utilities > row + _PARETO_TOL * scale).any(axis=1)
        if (better_or_equal & strictly_better).any():
            keep[i] = False
    return keep


def _front_entries(
    points: np.ndarray,
    raw: Callable[[np.ndarray], np.ndarray],
    factor_names: list[str],
    names: list[str],
) -> list[dict[str, Any]]:
    """Describe each distinct front point, sorted by the first response.

    Neighboring weight vectors often land on the same solution, and duplicates
    say nothing about the trade-off, so they are dropped here rather than
    reported as separate options.
    """
    entries: list[dict[str, Any]] = []
    seen: list[np.ndarray] = []
    for x in points:
        if any(np.allclose(x, other, atol=1e-6) for other in seen):
            continue
        seen.append(x)
        values = raw(x)
        entry: dict[str, Any] = {
            "coded": {n: float(x[i]) for i, n in enumerate(factor_names)},
            "responses": {name: float(values[i]) for i, name in enumerate(names)},
        }
        entries.append(entry)

    entries.sort(key=lambda entry: entry["responses"][names[0]])
    return entries


def _spread(payoff_utility: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Return how far each objective falls over a payoff table, or its *size* where that is next to nothing."""
    fall = payoff_utility.diagonal() - payoff_utility.min(axis=0)
    return np.where(fall > _SPREAD_FLOOR * size, fall, size)


def _payoff_table(
    best_of: Callable[[Callable[[np.ndarray], float]], np.ndarray],
    raw: Callable[[np.ndarray], np.ndarray],
    utility: Callable[[np.ndarray], np.ndarray],
    size: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize each objective in turn, then the others with it held, and record what every response does there.

    The diagonal of the result is the ideal point; the worst entry in each column
    estimates the nadir. Together they set the scale each objective is normalized
    by, so responses in different units carry equal say in the scalarization.

    An objective often has many optima, as when a factor has no part in it: the best of them for the others is
    the one on the front, and any other would give a nadir that no point of the front has. *size* is how far
    each objective ranges over the region, which the first optimization is scaled by.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The table in raw response units and in utility units, both (m, m).
    """

    def alone(x: np.ndarray, index: int) -> float:
        return float(-utility(x)[index] / size[index])

    best = [best_of(functools.partial(alone, index=i)) for i in range(len(size))]
    first = np.array([utility(x) for x in best])
    ideal, spread = first.diagonal(), _spread(first, size)

    def held(x: np.ndarray, index: int) -> float:
        gaps = (ideal - utility(x)) / spread
        return float(gaps[index] + _PARETO_AUGMENT * gaps.sum())

    anchors = [best_of(functools.partial(held, index=i)) for i in range(len(size))]
    payoff_raw, payoff_utility = np.array([raw(x) for x in anchors]), np.array([utility(x) for x in anchors])
    # Holding an objective costs it a hair: the ideal is its value alone.
    np.fill_diagonal(payoff_raw, [raw(x)[i] for i, x in enumerate(best)])
    np.fill_diagonal(payoff_utility, ideal)
    return payoff_raw, payoff_utility


def _with_bound(constraint: dict[str, Any], n: int) -> dict[str, Any]:
    """Return a constraint on ``n`` settings as one on the settings and a bound ``t`` after them, which it ignores."""
    wider = {**constraint, "fun": lambda z: constraint["fun"](z[:n])}
    if "jac" in constraint:
        wider["jac"] = lambda z: np.append(constraint["jac"](z[:n]), 0.0)
    return wider


def _chebyshev(gaps: np.ndarray, weights: np.ndarray) -> float:
    """Return the augmented Chebyshev distance: the largest weighted gap, and a little of every gap.

    The sum is of the gaps themselves. Weighted, it would say nothing of a response whose weight is 0, and a point
    that another beats on that response alone would be as good.
    """
    return float((weights * gaps).max() + _PARETO_AUGMENT * gaps.sum())


def _least_chebyshev(
    gaps: Callable[[np.ndarray], np.ndarray],
    weights: np.ndarray,
    space: _SearchSpace,
    accept: Callable[[np.ndarray], bool],
    starts: Sequence[np.ndarray],
) -> np.ndarray | None:
    """Return the setting of least augmented Chebyshev distance that SLSQP reaches from *starts*, or None.

    The largest of several gaps has a corner where two are equal, which is where most points of a front lie, and
    a gradient search stops short on one. So the search is for the least ``t`` that no weighted gap exceeds.
    """
    n = len(space.bounds)
    below = {"type": "ineq", "fun": lambda z: z[n] - weights * gaps(z[:n])}
    best: tuple[float, np.ndarray] | None = None
    for x0 in starts:
        res = optimize.minimize(
            lambda z: float(z[n] + _PARETO_AUGMENT * gaps(z[:n]).sum()),
            np.append(x0, (weights * gaps(x0)).max()),
            method="SLSQP",
            bounds=[*space.bounds_at(x0), (None, None)],
            constraints=[below, *(_with_bound(c, n) for c in space.constraints_at(x0))],
            options=_SLSQP_OPTIONS,
        )
        x = res.x[:n]
        distance = _chebyshev(gaps(x), weights)
        # As good to rounding is not better: a factor that no response uses stays where the first start has it.
        better = best is None or distance < best[0] - _SAME_DISTANCE
        if better and np.isfinite(distance) and accept(x):
            best = (distance, x)
    return None if best is None else best[1]


def _pareto_front(
    fitted_models: list[dict[str, Any]],
    goals: list[dict[str, Any]],
    factor_names: list[str],
    *,
    n_points: int = 21,
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
    random_state: int | np.random.Generator | None = 42,
    region: DesignRegion | None = None,
) -> dict[str, Any]:
    """Compute the Pareto front of several fitted response-surface models.

    Where ``"desirability"`` collapses the responses into one number and returns
    the single point that maximizes it, this returns the whole set of
    non-dominated compromises: every setting where no response can be improved
    without giving something up elsewhere. Choosing among them is a judgment
    about trade-offs, and it is better made on the trade-offs themselves than on
    a weight chosen in advance.

    Method: augmented weighted Chebyshev scalarization, solved with SLSQP from
    several starts, over a Das-Dennis lattice of weights, then filtered to the
    non-dominated set. Each response is normalized by the range of its own
    payoff table, so responses in different units carry equal say. The table is
    of settings on the front: each response is optimized, then the others with it
    held, since a response that lacks a factor has its best at any level of it.

    NSGA-II would be the usual choice, and is the wrong one here. It is built
    for expensive black-box objectives, where a population is the only way to
    make progress. These objectives are low-order polynomials over a box,
    evaluated in microseconds and differentiable everywhere, so a gradient
    solver reaches each front point to solver tolerance rather than to whatever
    a finite population converged to, with no generation count to tune. Some of
    its starts are drawn at random, from *random_state*. Chebyshev scalarization is
    used rather than a weighted sum because a weighted sum can only ever find points
    on the convex hull of the front, and quadratic models routinely produce
    non-convex fronts.

    Parameters
    ----------
    fitted_models : list[dict]
        Each with ``"coefficients"`` and ``"response_name"``.
    goals : list[dict]
        One per response, with ``"goal"`` in ``{"maximize", "minimize",
        "target"}`` and, for ``"target"``, a ``"target"`` value. Matched to
        *fitted_models* by response name when both sides name their responses,
        otherwise by position. The ``"low"`` / ``"high"`` desirability limits are
        not used: the front is computed on the predicted responses themselves.
    factor_names : list[str]
        Ordered factor names.
    n_points : int
        Target number of weight vectors. The front returned is usually smaller,
        because dominated and duplicate solutions are dropped.
    search_bounds : tuple, dict, or None
        The coded region to search. Defaults to the factorial cube, (-1, 1).
    random_state : int, Generator, or None
        Seed for the extra random starts. The default keeps the result
        reproducible.
    region : DesignRegion or None
        Constraints every front point must satisfy.

    Returns
    -------
    dict
        ``objectives`` (response name and goal, in order), ``ideal`` and
        ``nadir`` (the payoff table's corners, in raw response units),
        ``n_weights``, and ``front``: the non-dominated points, each with
        ``coded`` and ``responses``, sorted by the first response.

    Raises
    ------
    ValueError
        If fewer than two models are supplied (a front needs a trade-off), or a
        goal is malformed.
    """
    if len(fitted_models) < 2:
        msg = (
            f"A Pareto front needs at least two responses to trade off; got {len(fitted_models)}. "
            "Use 'desirability' or 'stationary_point' for a single response."
        )
        raise ValueError(msg)

    goals = _align_goals_to_models(fitted_models, goals)
    _check_goal_scales(goals, fitted_models, ("target",))  # a front takes no limits
    senses = _objective_senses(goals)
    evaluators = [_build_model_evaluator(m["coefficients"], factor_names) for m in fitted_models]
    names = [str(m.get("response_name", f"response_{i + 1}")) for i, m in enumerate(fitted_models)]

    rng = check_random_state(random_state)
    if region is None:
        bounds = _resolve_search_bounds(search_bounds, factor_names)
        lows, highs = np.array(bounds).T
        starts: list[np.ndarray] = [
            (lows + highs) / 2.0,
            lows.copy(),
            highs.copy(),
            *(np.asarray(rng.uniform(lows, highs)) for _ in range(5)),
        ]
        space = _SearchSpace(bounds, [], starts)
    else:
        space = _search_space(factor_names, search_bounds, region, rng, n_starts=8)
    labels = _labels_of(fitted_models, factor_names)
    space = _at_levels(space, labels, factor_names)

    def raw(x: np.ndarray) -> np.ndarray:
        return np.array([evaluator(x) for evaluator in evaluators])

    def utility(x: np.ndarray) -> np.ndarray:
        return _as_utilities(raw(x), senses)

    def accept(x: np.ndarray) -> bool:
        return _within_region(region, factor_names, x) is not False

    def best_of(objective: Callable[[np.ndarray], float]) -> np.ndarray | None:
        # shortcut: with min_when_used factors each front point keeps the set of factors one of the 8 starts
        # uses, upgrade by running _best_set_of_factors on each point if fronts over many such factors are needed.
        # SLSQP's default ftol of 1e-6 leaves front points a visible distance
        # short of the true frontier. These objectives cost microseconds to
        # evaluate, so there is nothing to buy by stopping early.
        res = _multistart_slsqp(
            objective, space, lambda x: _within_region(region, factor_names, x) is not False, _SLSQP_OPTIONS
        )
        return None if res is None else res.x

    def anchor(objective: Callable[[np.ndarray], float]) -> np.ndarray:
        if (x := best_of(objective)) is None:
            raise RuntimeError("Pareto front: no start converged inside the region for a single objective.")
        return x

    # How far each response ranges over the region: that of a response in small units is as large as any other's.
    size = np.ptp([utility(x) for x in space.starts], axis=0)
    size = np.where(size > 0, size, 1.0)
    payoff_raw, payoff_utility = _payoff_table(anchor, raw, utility, size)
    ideal_utility = payoff_utility.diagonal().copy()
    spread = _spread(payoff_utility, size)

    def gaps(x: np.ndarray) -> np.ndarray:
        return (ideal_utility - utility(x)) / spread

    weights = _simplex_weights(len(names), n_points)
    found = [_least_chebyshev(gaps, w, space, accept, space.starts) for w in weights]
    known = [x for x in found if x is not None]  # a weight with no feasible optimum adds no point
    # Each search again from the point of any weight that is best by its own: a start for one can miss a better
    # valley of the models that another found.
    again = [
        _least_chebyshev(gaps, w, space, accept, [min(known, key=lambda x: _chebyshev(gaps(x), w))])
        for w in (weights if known else [])
    ]
    points = np.array([x for x in again if x is not None])
    keep = _non_dominated(np.array([utility(x) / size for x in points]))
    front = _front_entries(points[keep], raw, factor_names, names)
    front = [entry | _levels_at(labels, entry["coded"]) for entry in front]

    return {
        "objectives": [{"response": name, "goal": senses[i][0]} for i, name in enumerate(names)],
        "ideal": {name: float(payoff_raw[j, j]) for j, name in enumerate(names)},
        "nadir": {name: float(payoff_raw[int(np.argmin(payoff_utility[:, j])), j]) for j, name in enumerate(names)},
        "n_weights": len(weights),
        "front": front,
    }


# ---------------------------------------------------------------------------
# Coded ↔ actual conversion helpers
# ---------------------------------------------------------------------------


def _add_actual_units(
    result: dict[str, Any],
    factor_ranges: dict[str, dict[str, float]] | None,
    *keys: str,
) -> dict[str, Any]:
    """Add an ``"actual"`` reading to every entry under each of *keys*, a list of entries or one, in place.

    Coded-to-actual conversion is reporting, not optimization, so the methods
    that build these lists do not carry *factor_ranges* through their own
    signatures just to decorate their output at the end.
    """
    if not factor_ranges:
        return result
    for key in keys:
        entries = result.get(key) or []
        for entry in [entries] if isinstance(entries, dict) else entries:
            entry["actual"] = _coded_to_actual(entry["coded"], factor_ranges)
    return result


def _coded_to_actual(coded: dict[str, float], factor_ranges: dict[str, dict[str, float]]) -> dict[str, float]:
    """Convert coded factor settings to actual units, as plain Python floats."""
    actual = {}
    for name, coded_val in coded.items():
        if name in factor_ranges:
            lo = float(factor_ranges[name]["low"])
            hi = float(factor_ranges[name]["high"])
            actual[name] = (lo + hi) / 2.0 + float(coded_val) * (hi - lo) / 2.0
        else:
            actual[name] = float(coded_val)
    return actual


# ---------------------------------------------------------------------------
# Public API - dispatcher
# ---------------------------------------------------------------------------


def _intervals_at_point(
    fitted_results: list[Any],
    fitted_models: list[dict[str, Any]],
    factor_names: list[str],
    point_coded: dict[str, float],
    significance_level: float,
) -> dict[str, Any]:
    """Confidence and prediction intervals for each response at one point.

    The optimizer works from coefficients alone, which is enough to locate an
    optimum but not to say how well it is known. The residual variance and the
    design's leverage at that point are needed for that, and both live on the
    fitted model object rather than in its coefficients.

    Parameters
    ----------
    fitted_results : list
        Statsmodels results objects, aligned with *fitted_models*, fitted on
        the coded factors.
    fitted_models : list[dict]
        Used only for the response names.
    factor_names : list[str]
        Ordered factor names, matching the columns the models were fitted on.
    point_coded : dict[str, float]
        Coded factor settings at which to report the intervals.
    significance_level : float
        Alpha. 0.05 gives 95% intervals.

    Returns
    -------
    dict
        Keyed by response name. Each entry has ``predicted``,
        ``confidence_interval``, ``prediction_interval``, and
        ``confidence_level``. A response whose model cannot be evaluated
        carries an ``error`` string instead, so one failure does not discard
        the intervals for the others.
    """
    from process_improve.experiments._analyses.prediction import _run_prediction  # noqa: PLC0415

    if len(fitted_results) != len(fitted_models):
        msg = (
            f"Got {len(fitted_models)} fitted model(s) but {len(fitted_results)} fitted result(s); "
            "they must correspond one to one and be in the same order."
        )
        raise ValueError(msg)

    intervals: dict[str, Any] = {}
    for i, (results_obj, model) in enumerate(zip(fitted_results, fitted_models, strict=True)):
        resp_name = model.get("response_name", f"Response {i + 1}")
        # A component is a proportion here, and at a coded setting in a fit to coded factors.
        ends = {name: _span(how) for name, how in model.get("component_coding", {}).items()}
        coded = {name: (2.0 * point_coded[name] - low - high) / (high - low) for name, (low, high) in ends.items()}
        new_point = pd.DataFrame([{name: coded.get(name, point_coded[name]) for name in factor_names}])
        try:
            record = _run_prediction(results_obj, new_point, significance_level, _transform_of(model))["predictions"][0]
        except (AttributeError, KeyError, TypeError, ValueError, PatsyError) as exc:
            logger.warning("Could not compute intervals for response %r: %s", resp_name, exc)
            intervals[resp_name] = {"error": str(exc)}
            continue

        intervals[resp_name] = {
            "predicted": record["predicted"],
            "confidence_interval": [record["ci_low"], record["ci_high"]],
            "prediction_interval": [record["pi_low"], record["pi_high"]],
            "confidence_level": 1.0 - significance_level,
            **{key: record[key] for key in ("response_units",) if key in record},
        }
    return intervals


#: Methods that analyze the surface of one fitted model.
_SINGLE_RESPONSE_METHODS = {
    "stationary_point",
    "canonical_analysis",
    "steepest_ascent",
    "steepest_descent",
    "ridge_analysis",
}


def _span(coding: dict[str, Any]) -> tuple[float, float]:
    return float(coding["low"]), float(coding["high"])


def _same_span(one: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether two ranges of a factor are the same to rounding, whatever its units."""
    return np.allclose(_span(one), _span(other), atol=relative_tolerance(_span(other), rtol=1e-8))


#: The range under which a coded setting and an actual one are the same number.
_AS_GIVEN = {"low": -1.0, "high": 1.0}


def _ranges_from_coding(
    fitted_models: list[dict[str, Any]],
    factor_ranges: dict[str, dict[str, float]] | None,
    components: Sequence[str] = (),
) -> dict[str, dict[str, float]] | None:
    """Check that each model is on the coded scale, and add the factor ranges its coding implies.

    ``analyze_experiment`` reports the scale of its coefficients as ``coding``, and how
    each factor maps to -1 and +1 as ``factor_coding``. The optimizer evaluates models at
    coded settings, so a model whose coefficients are in actual units would be searched
    over the wrong region (-1 to +1 degC, say). A coded model instead says which actual
    settings its coded optimum stands for. A model without these keys, such as one
    written out by hand, is taken to be coded, as before. Mixture ``components`` (those
    of the region searched) are proportions on either scale, so a model's coding of one
    is left out, and a range given for one in *factor_ranges* is replaced by the range
    that reports a setting as it is: the range given would read the proportion as a
    coded setting and report an amount that no run has.

    Raises
    ------
    ValueError
        If a model's coefficients are in actual units, if two models code a factor from
        different ranges, or if *factor_ranges* disagrees with a model's coding.
    """
    implied: dict[str, dict[str, float]] = {}
    for i, model in enumerate(fitted_models):
        coding = {f: how for f, how in (model.get("factor_coding") or {}).items() if f not in components}
        name = model.get("response_name", f"fitted_models[{i}]")
        if coding and model.get("coding") == "actual":
            spans = ", ".join(f"{factor} from {how['low']} to {how['high']}" for factor, how in coding.items())
            msg = (
                f"The coefficients of {name!r} are in actual units ({spans}), but optimize_responses evaluates "
                "models at coded settings, -1 to +1. Fit it with analyze_experiment(..., coding='coded'), or with "
                "coding set to the factor ranges, and pass that result. A split-plot fit is made on the runs as "
                "given: code its factors to -1 and +1 before fitting it."
            )
            raise ValueError(msg)
        for factor, how in coding.items():
            if not all(isinstance(how[end], numbers.Real) for end in ("low", "high")):
                continue  # a categorical factor's two levels: its setting stays coded
            known = implied.setdefault(factor, {"low": float(how["low"]), "high": float(how["high"])})
            if not _same_span(known, how):
                msg = (
                    f"The models code {factor} from different ranges ({known['low']} to {known['high']}, and "
                    f"{how['low']} to {how['high']} for {name!r}), so a coded setting does not mean the same in "
                    "each. Fit them all with the same ranges: analyze_experiment(..., coding={...})."
                )
                raise ValueError(msg)
    ranges = {factor: _AS_GIVEN if factor in components else given for factor, given in (factor_ranges or {}).items()}
    for factor, given in ranges.items():
        if factor in implied and not _same_span(given, implied[factor]):
            msg = (
                f"factor_ranges gives {factor} from {given['low']} to {given['high']}, but the coefficients are coded "
                f"with {factor} from {implied[factor]['low']} to {implied[factor]['high']}. Leave factor_ranges out, "
                "or fit with analyze_experiment(..., coding=factor_ranges) so that the two agree."
            )
            raise ValueError(msg)
    return {**implied, **ranges} or None


def _check_fitted_models(fitted_models: list[dict[str, Any]], method: str) -> None:
    """Check that *fitted_models* carries what *method* needs, naming what is missing.

    Raises
    ------
    ValueError
        If the list is empty, a model lacks ``"coefficients"`` or
        ``"factor_names"``, or a single-response method gets more than one model
        (it would otherwise analyze the first and ignore the rest).
    """
    if not fitted_models:
        msg = "At least one fitted model is required."
        raise ValueError(msg)
    for i, model in enumerate(fitted_models):
        if not isinstance(model, dict):
            msg = f"fitted_models[{i}] must be a dict; got {type(model).__name__}."
            raise TypeError(msg)
        if "coefficients" not in model:
            msg = (
                f"fitted_models[{i}] has no 'coefficients'. Run analyze_experiment with 'coefficients' among its "
                "analysis_type values, and pass its result."
            )
            raise ValueError(msg)
        _refuse_missing_coefficients(model["coefficients"], repr(model.get("response_name", f"fitted_models[{i}]")))
        if "factor_names" not in model:
            msg = (
                f"fitted_models[{i}] has no 'factor_names', the ordered factors its coefficients refer to "
                "(analyze_experiment returns them alongside 'coefficients'). Add e.g. 'factor_names': ['A', 'B']."
            )
            raise ValueError(msg)
        check_components(model, model["factor_names"])
        refuse_constant_total(model)
    if method in _SINGLE_RESPONSE_METHODS and len(fitted_models) > 1:
        names = [m.get("response_name", f"model {i}") for i, m in enumerate(fitted_models)]
        msg = (
            f"method={method!r} analyzes one response; got {len(fitted_models)} models ({names}). "
            "Call it once per response, or use 'desirability' or 'pareto_front' to optimize them together."
        )
        raise ValueError(msg)


def _check_ridge_options(
    method: str,
    radii: Sequence[float] | None,
    multipliers: Sequence[float] | None,
    focus: Mapping[str, float] | None,
    restrictions: Sequence[str] | None = None,
) -> None:
    """Refuse ridge radii, multipliers or a focus for a method that traces no ridge, and restrictions for one more."""
    if method != "ridge_analysis" and any(option is not None for option in (radii, multipliers, focus)):
        msg = f"radii, multipliers and focus go with method='ridge_analysis'; got method={method!r}."
        raise ValueError(msg)
    if method not in {"ridge_analysis", "canonical_analysis"} and restrictions is not None:
        msg = f"restrictions go with method='ridge_analysis' or 'canonical_analysis'; got method={method!r}."
        raise ValueError(msg)


def _check_path_base(method: str, base: Mapping[str, float] | None) -> None:
    """Refuse a base for a method that steps along no path."""
    if base is not None and method not in {"steepest_ascent", "steepest_descent"}:
        msg = f"base goes with method='steepest_ascent' or 'steepest_descent'; got method={method!r}."
        raise ValueError(msg)


def _coded_point(point: Mapping[str, float] | None, factor_names: list[str], label: str) -> np.ndarray | None:
    """Return a coded point given by factor name (*label*: a ridge's focus, a path's base) as a vector.

    The vector is in the order of *factor_names*; a factor not named is at 0.
    """
    if point is None:
        return None
    unknown = sorted(set(point) - set(factor_names))
    values = np.array([float(point.get(name, 0.0)) for name in factor_names])
    if unknown or not np.all(np.isfinite(values)):
        msg = f"{label} must give finite coded values for factors among {factor_names}; got {dict(point)}."
        raise ValueError(msg)
    return values


def _check_alternatives(n_alternatives: int) -> int:
    """Return ``n_alternatives``, refusing anything but a whole number of at least 0."""
    if isinstance(n_alternatives, bool) or not isinstance(n_alternatives, int) or n_alternatives < 0:
        msg = f"n_alternatives must be a whole number of at least 0; got {n_alternatives!r}."
        raise ValueError(msg)
    return n_alternatives


#: What a model holds of the scatter of its predictions: the profiler's confidence band is worked from them.
_SCATTER_KEYS = ("unscaled_covariance", "mse_residual", "df_residual", "prior_sigma", "error_variance", "error_df")


def _scatter_of(model: dict[str, Any]) -> dict[str, Any]:
    """Return what a model holds of its predictions' scatter, from it or its summary, as _new_run_scatter reads it."""
    summary = model.get("model_summary") or {}
    found = {key: model.get(key, summary.get(key)) for key in _SCATTER_KEYS}
    return {key: value for key, value in found.items() if value is not None}


class _Leaning(NamedTuple):
    """How far a model leans on its runs: what its leverage at a setting is worked from, and the most any run has."""

    name: str
    model: dict[str, Any]
    covariance: np.ndarray
    of_runs: float
    #: Whether ``of_runs`` is of the runs themselves, and not the 1 that no run exceeds.
    known: bool

    @classmethod
    def of(cls, model: dict[str, Any], name: str, fitted: Any) -> _Leaning | None:  # noqa: ANN401 - statsmodels or None
        """Return it for a model, with its statsmodels fit when there is one, or None when neither holds enough."""
        covariance, runs = model.get("unscaled_covariance"), None
        terms = [entry["term"] for entry in model["coefficients"]]
        try:
            own, rows = (np.asarray(m, dtype=float) for m in (fitted.normalized_cov_params, fitted.model.exog))
            runs = float(np.einsum("ij,jk,ik->i", rows, own, rows).max())
            covariance = own if covariance is None and list(fitted.params.index) == terms else covariance
        except (AttributeError, TypeError, ValueError):  # no fit, or not one that holds its runs
            # No run of an unweighted fit has a leverage above 1.
            covariance = None if (model.get("model_summary") or {}).get("weights") else covariance
        if covariance is None or np.shape(covariance) != (len(terms), len(terms)):
            return None
        return cls(name, model, np.asarray(covariance, dtype=float), 1.0 if runs is None else runs, runs is not None)

    def at(self, coded: dict[str, float]) -> float:
        """Return the model's leverage at a coded setting, ``x' (X'X)^-1 x``."""
        row = _matrix_over(self.model, pd.DataFrame([coded]), self.name)[0][0]
        return float(row @ self.covariance @ row)


def _beyond_runs(coded: dict[str, float], leanings: Sequence[_Leaning | None], limit: float | None) -> dict[str, Any]:
    """Say whether a coded setting lies beyond the runs the models were fitted to, and how that was judged.

    *limit* is how far from the design center a design can have its runs, or None for a blend, which has no
    such center. The distance is asked only where the leverages do not settle it.
    """
    said: dict[str, Any] = {"beyond_runs": None}
    judged = [(leaning.at(coded), leaning) for leaning in leanings if leaning is not None]
    if judged:
        at, most = max(judged, key=lambda pair: pair[0] / pair[1].of_runs)
        said["leverage"] = {"response": most.name, "at_setting": at, "of_runs": most.of_runs}
        if at > most.of_runs * (1.0 + DEFAULT_RTOL):
            why = f"the leverage of the model there is {at:.3g}, and no run has one above {most.of_runs:.3g}"
            said |= {"beyond_runs": True, "beyond_runs_because": why}
        elif len(judged) == len(leanings) and all(leaning.known for _, leaning in judged):
            said["beyond_runs"] = False
    if limit is not None:
        said["distance_from_center"] = distance = float(np.linalg.norm(list(coded.values())))
        if said["beyond_runs"] is None and distance > limit * (1.0 + 1e-3):  # a bound of 1.41 stands for 1.414
            why = (
                f"it is {distance:.3g} from the design center in coded units; the corners of the -1 to +1 cube and "
                f"axial runs at the search bounds are no farther than {limit:.3g}"
            )
            said |= {"beyond_runs": True, "beyond_runs_because": why}
    return said


def _flag_beyond_runs(
    result: dict[str, Any],
    fitted_models: list[dict[str, Any]],
    box: list[tuple[float, float]] | None,
    fitted_results: list[Any] | None,
) -> dict[str, Any]:
    """Say of each setting that *result* recommends whether it lies beyond the runs the models were fitted to.

    A model predicts anywhere, and how far its runs support it is its leverage there, the variance of the
    predicted mean over that of the error: above that of every run, a setting is an extrapolation. *box* is
    None for a blend.
    """
    fits = fitted_results
    if fits is None or len(fits) != len(fitted_models):  # 'desirability' refuses such a list, the others do not use it
        fits = [None] * len(fitted_models)
    leanings = [
        _Leaning.of(model, str(model.get("response_name", f"Response {i + 1}")), fit)
        for i, (model, fit) in enumerate(zip(fitted_models, fits, strict=True))
    ]
    limit = None if box is None else max(math.sqrt(len(box)), *(abs(end) for ends in box for end in ends))
    best = result.get("desirability", {})
    front = result.get("pareto_front", {}).get("front", [])
    for entry in [best, *best.get("alternatives", []), result.get("stationary_point", {}), *front]:
        place = next((key for key in ("optimal_coded", "stationary_point_coded", "coded") if key in entry), None)
        if place is not None:
            entry.update(_beyond_runs(entry[place], leanings, limit))
    return result


def _transform_of(model: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the transform of the response a model was fitted to, with its parameters, or None without one.

    None also for a transform that is not one of ``analyze_experiment``'s, or whose parameter is missing, as a model
    written by hand may have: its scale cannot be undone.
    """
    needs = {"box_cox": "box_cox_lambda", "power": "power_exponent", "angular": "angular_trials"}
    for held in (model, model.get("model_summary") or {}):
        name = held.get("transform")
        if name in ("log", "log10", "sqrt", "inverse") or (name in needs and held.get(needs[name]) is not None):
            return dict(held)
    return None


def _check_goal_scales(goals: list[dict[str, Any]], fitted_models: list[dict[str, Any]], keys: Sequence[str]) -> None:
    """Check each goal against the scale of its model's response, by the limits that *keys* names."""
    for goal, model in zip(goals, fitted_models, strict=True):
        if (info := _transform_of(model)) is not None:
            _warn_of_turned_goal(goal, info)
            _check_limits_scale(goal, model, info, [key for key in keys if goal.get(key) is not None])


def _of_response(goal: dict[str, Any]) -> str:
    return f" for response {goal['response']!r}" if goal.get("response") is not None else ""


def _turned(goal: dict[str, Any], info: dict[str, Any]) -> str | None:
    """Return what a goal to maximize or minimize a transform asks of the response itself, where that is the other."""
    turns = info["transform"] == "inverse" or info.get("power_exponent", 1.0) < 0
    return {"maximize": "minimize", "minimize": "maximize"}.get(goal.get("goal", "")) if turns else None


def _warn_of_turned_goal(goal: dict[str, Any], info: dict[str, Any]) -> None:
    """Warn where a larger value on the model's scale is a smaller response."""
    from process_improve.experiments._analyses.prediction import _scale_label  # noqa: PLC0415

    if other_way := _turned(goal, info):
        warnings.warn(
            f"The goal{_of_response(goal)} is on the scale the model was fitted on, the {_scale_label(info)}, where a "
            f"larger value is a smaller response: to {goal['goal']} there is to {other_way} the response itself.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def _check_limits_scale(goal: dict[str, Any], model: dict[str, Any], info: dict[str, Any], keys: list[str]) -> None:
    """Refuse the limits of a goal that are in the units of a response the model was fitted to a transform of.

    The model predicts the transformed response, so a goal is read on that scale. Limits that lie further beyond
    every transformed response than those lie apart, and among them once transformed themselves, are in the
    response's own units. Where only some lie that far nothing settles it, and there is a warning.

    Raises
    ------
    ValueError
        If the limits cannot be on the model's scale; the message gives them on it.
    """
    from process_improve.experiments._analyses.prediction import _scale_label  # noqa: PLC0415
    from process_improve.experiments._analyses.transforms import to_model_scale  # noqa: PLC0415

    summary = model.get("model_summary") or {}
    least, most = (model.get(key, summary.get(key)) for key in ("response_min", "response_max"))
    if not keys or least is None or most is None:  # a model written by hand may not hold its range
        return
    given = np.array([float(goal[key]) for key in keys])
    try:
        there = np.sort(to_model_scale(given, info))
    except ValueError:  # outside the transform's domain, so not in the response's units
        return
    width = most - least
    beyond = (given > most + width) | (given < least - width)
    said = (
        f"The goal{_of_response(goal)} gives {', '.join(f'{key}={v:g}' for key, v in zip(keys, given, strict=True))}, "
        f"which is read on the scale the model was fitted on, the {_scale_label(info)}, whose values run from "
        f"{least:.4g} to {most:.4g}"
    )
    converted = ", ".join(f"{key}={v:.6g}" for key, v in zip(keys, there, strict=True))
    # A front and a smooth goal take an aspiration no run comes near, and a limit that every run meets is met: these
    # have an answer as they are read. The others score 0 everywhere.
    no_answer = (
        "low" in keys
        and goal.get("shape", "linear") != "smooth"
        and {"maximize": given.min() > most, "minimize": given.max() < least}.get(goal.get("goal", ""), True)
    )
    one_side = (given > most).all() == (given > most).any()
    if beyond.all() and no_answer and there[0] <= most and there[-1] >= least and one_side:
        other_way = _turned(goal, info)
        msg = f"{said}: it is in the response's own units. Give it on the model's scale, {converted}" + (
            f", with a goal to {other_way}." if other_way else "."
        )
        raise ValueError(msg)
    if beyond.any() and there[0] >= least - width and there[-1] <= most + width:
        warnings.warn(
            f"{said}. If it is in the response's own units, give it on the model's scale: {converted}.",
            UserWarning,
            stacklevel=user_stacklevel(),
        )


def _in_response_units(result: dict[str, Any], fitted_models: list[dict[str, Any]]) -> dict[str, Any]:
    """Label a result whose models were fitted to a transformed response, and put its predictions back in units.

    ``prediction_scale`` names the scale of each such response. Beside each prediction,
    ``predicted_in_response_units`` is the response there, its median and not its mean: a transform keeps the
    order of the values and not their average.
    """
    from process_improve.experiments._analyses.prediction import _scale_label  # noqa: PLC0415
    from process_improve.experiments._analyses.transforms import to_original_scale  # noqa: PLC0415

    # A front names a response without a name by its place, and the other methods name it "response".
    unnamed = "response_{}" if "pareto_front" in result else "response"
    transforms = {
        str(model.get("response_name", unnamed.format(i + 1))): _transform_of(model)
        for i, model in enumerate(fitted_models)
    }
    if not any(transforms.values()):
        return result
    first = next(iter(transforms.values()))

    def put_back(node: Any) -> None:  # noqa: ANN401 - any part of a result
        if isinstance(node, list):
            for part in node:
                put_back(part)
        elif isinstance(node, dict):
            for part in list(node.values()):
                put_back(part)
            predicted = node.get("predicted_responses", node.get("responses") if "coded" in node else None)
            if predicted is not None:
                node["predicted_in_response_units"] = {
                    name: float(to_original_scale(value, transforms.get(name) or {}))
                    for name, value in predicted.items()
                }
            elif "predicted_response" in node:
                node["predicted_in_response_units"] = float(to_original_scale(node["predicted_response"], first or {}))

    put_back(result)
    result["prediction_scale"] = {name: _scale_label(info) for name, info in transforms.items()}
    return result


def _with_default_limits(goal: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """Return a scored goal with the limits and the target it leaves out.

    A limit left out is taken from the responses the model was fitted to (its ``response_min`` and
    ``response_max``, held by the model or its summary, on the scale the model was fitted on), so that
    the worst result is at one limit and the best at the other.
    With a target, a limit left out is as far from the target as the result farthest from it: with both
    left out the range is centered on the target, and every result is inside it. A target left out is
    the midpoint of the limits.
    """
    kind = goal.get("goal")
    no_target = kind == "target" and goal.get("target") is None
    missing = [key for key in ("low", "high") if goal.get(key) is None]
    if kind not in SCORED_GOALS or not (missing or no_target):
        return goal
    filled = dict(goal)
    if missing:
        where = f" for response {goal['response']!r}" if goal.get("response") is not None else ""
        gives_no = f"The {kind!r} goal{where} gives no {' or '.join(repr(key) for key in missing)}"
        least, most = seen = _fitted_range(model, gives_no)
        if kind == "target" and not no_target:
            target = float(goal["target"])
            half = max(target - least, most - target)
            least, most = target - half, target + half
        filled |= {key: {"low": least, "high": most}[key] for key in missing}
        if len(missing) == 1 and not float(filled["low"]) < float(filled["high"]):
            given = "high" if missing == ["low"] else "low"
            msg = (
                f"{gives_no}, and its {given!r}, {float(goal[given]):g}, leaves no range with the responses its "
                f"model was fitted to, which run from {seen[0]:g} to {seen[1]:g}: give the goal both 'low' and 'high'."
            )
            raise ValueError(msg)
    if no_target:
        filled["target"] = (float(filled["low"]) + float(filled["high"])) / 2.0
    return filled


def _fitted_range(model: dict[str, Any], gives_no: str) -> tuple[float, float]:
    """Return the least and the greatest response ``model`` was fitted to, which a goal takes its limits from.

    ``gives_no`` opens the sentence of a refusal: which goal gives which limit no value.
    """
    summary = model.get("model_summary") or {}
    seen = [model.get(key, summary.get(key)) for key in ("response_min", "response_max")]
    if seen[0] is None or seen[1] is None:
        msg = (
            f"{gives_no}, and its model holds no 'response_min' and 'response_max' to take a limit from (the "
            "result of analyze_experiment holds them): give the goal both 'low' and 'high'."
        )
        raise ValueError(msg)
    try:
        least, most = float(seen[0]), float(seen[1])
    except (TypeError, ValueError):
        least = most = float("nan")
    if not least < most:  # alike, the wrong way round, or not numbers
        msg = (
            f"{gives_no}, and the responses its model was fitted to run from {seen[0]!r} to {seen[1]!r}, which is "
            "no range: give the goal both 'low' and 'high'."
        )
        raise ValueError(msg)
    return least, most


def _desirability_result(  # noqa: PLR0913
    *,
    fitted_models: list[dict[str, Any]],
    goals: list[dict[str, Any]],
    factor_names: list[str],
    factor_ranges: dict[str, dict[str, float]] | None,
    response_importance: list[float] | None,
    fitted_results: list[Any] | None,
    significance_level: float,
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
    region: DesignRegion | None = None,
    random_state: int | np.random.Generator | None = 42,
    n_alternatives: int = 0,
) -> dict[str, Any]:
    """Assemble the full desirability result: optimum, intervals, and plot input.

    Returns
    -------
    dict
        The optimum from :func:`_optimize_desirability`, plus
        ``"response_intervals"`` when *fitted_results* is supplied, plus
        ``"responses"``, which pairs each model's coefficients with its
        specification limits and importance, with what the model holds of the
        scatter of its predictions, and with its factor coding, so the result
        can be passed straight to the overlay plot and the profiler.
    """
    aligned_goals = _align_goals_to_models(fitted_models, goals)
    _check_goal_scales(aligned_goals, fitted_models, ("low", "target", "high"))
    aligned_goals = [_with_default_limits(g, m) for g, m in zip(aligned_goals, fitted_models, strict=True)]
    for goal in aligned_goals:
        check_goal(goal)
    importances = response_importance
    if importances is None:
        importances = [g.get("importance", 1.0) for g in aligned_goals]
    check_importances(importances, len(fitted_models))

    desirability = _optimize_desirability(
        fitted_models,
        aligned_goals,
        factor_names,
        factor_ranges,
        importances,
        random_state=random_state,
        search_bounds=search_bounds,
        region=region,
        align_goals=False,
        n_alternatives=n_alternatives,
    )

    if fitted_results is not None:
        desirability["response_intervals"] = _intervals_at_point(
            fitted_results, fitted_models, factor_names, desirability["optimal_coded"], significance_level
        )

    linear = ("goal", "low", "high", "target", "weight", "weight_high", "importance")
    carried = (*linear, "shape", "exponent", "desirability_at_low", "desirability_at_high")
    desirability["responses"] = [
        {
            "name": model.get("response_name", f"Response {i + 1}"),
            "coefficients": model.get("coefficients", []),
            **{key: goal[key] for key in carried if key in goal},
            "importance": importances[i],  # response_importance, when given, in place of the goal's
            **_scatter_of(model),
            **{key: model[key] for key in ("factor_coding", "factor_levels") if model.get(key)},
            **{key: model[key] for key in ("mixture_components",) if key in model},
        }
        for i, (model, goal) in enumerate(zip(fitted_models, aligned_goals, strict=True))
    ]
    return desirability


def optimize_responses(  # noqa: PLR0913
    fitted_models: list[dict[str, Any]],
    goals: list[dict[str, Any]] | None = None,
    method: str = "desirability",
    factor_ranges: dict[str, dict[str, float]] | None = None,
    step_size: float = 0.5,
    n_steps: int = 10,
    response_importance: list[float] | None = None,
    fitted_results: list[Any] | None = None,
    significance_level: float = 0.05,
    search_bounds: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
    ridge_direction: str = "maximize",
    n_pareto_points: int = 21,
    region: DesignRegion | None = None,
    random_state: int | np.random.Generator | None = 42,
    n_alternatives: int = 0,
    flat_tolerance: float = _FLAT_EIGENVALUE_TOL,
    radii: Sequence[float] | None = None,
    multipliers: Sequence[float] | None = None,
    focus: Mapping[str, float] | None = None,
    restrictions: Sequence[str] | None = None,
    base: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Find optimal factor settings for one or multiple responses.

    Parameters
    ----------
    fitted_models : list[dict]
        One model for the single-response methods (``"stationary_point"``,
        ``"canonical_analysis"``, ``"steepest_ascent"``, ``"steepest_descent"``,
        ``"ridge_analysis"``), one or more for ``"desirability"`` and two or more
        for ``"pareto_front"``. The models are evaluated at coded settings, so
        their coefficients must be on the coded scale: pass the result of
        ``analyze_experiment(..., analysis_type="coefficients", coding="coded")``
        as it is. One fitted with ``coding="actual"`` on factors that are not
        already coded is refused, since its optimum would be searched for between
        -1 and +1 in actual units. Each dict describes a fitted model with keys:

        - ``"response_name"`` (str) - name of the response.
        - ``"coefficients"`` (list[dict]) - coefficient list, each with
          ``"term"`` and ``"coefficient"`` keys as returned by
          ``analyze_experiment(..., analysis_type="coefficients")``.
        - ``"factor_names"`` (list[str]) - ordered factor names.
        - ``"mse_residual"`` (float, optional) - mean squared error.
        - ``"r_squared"`` (float, optional) - model R-squared.
        - ``"coding"`` and ``"factor_coding"`` (optional) - the scale of the
          coefficients and each factor's coded range, as ``analyze_experiment``
          reports them. A model without them is taken to be coded.

        A two-level categorical factor, whose ``"factor_coding"`` holds two
        labels, takes its two levels only, coded -1 and +1.
        ``"desirability"`` and ``"pareto_front"`` search each combination of
        levels, up to 64 of them, and give the labels under ``"levels"``; hold a
        factor at one level with *search_bounds*, as ``{"S": (0, 1)}`` for +1.
        The other methods move each factor through settings in between and
        refuse one, unless *restrictions* hold it at a level.

    goals : list[dict] or None
        Per-response optimization goals.  Each dict has keys:

        - ``"response"`` (str) - response name. Matched against each model's
          ``"response_name"``; when both sides name their responses the goals
          are reordered to match, so the two lists need not be in the same
          order, and names that do not pair up one to one raise a
          ``ValueError``. When either side omits a name, goals are taken in
          list order, with a warning.
        - ``"goal"`` (str) - ``"maximize"``, ``"minimize"``, ``"target"``
          or ``"in_range"``. An ``"in_range"`` goal holds the predicted response between ``low`` and ``high``:
          the search keeps to settings where it does, its individual
          desirability is 1 there, and it is left out of the composite. At
          least one goal must be of another kind. ``"pareto_front"`` takes
          the other three only.
        - ``"target"`` (float, optional) - target value, for
          ``goal="target"``. Left out, it is the midpoint of ``low`` and
          ``high``, for the ``"desirability"`` method.
        - ``"low"`` (float) - lower acceptable bound.
        - ``"high"`` (float) - upper acceptable bound. For the
          ``"desirability"`` method, a goal to maximize, minimize or reach a
          target may leave ``low`` or ``high`` out when its model holds the
          least and the greatest of its responses (``response_min`` and
          ``response_max`` in ``model_summary``, as the result of
          ``analyze_experiment`` does): the limit is then the least
          or the greatest response observed, so the worst result is at one
          limit and the best at the other. With a ``target`` given, a limit
          left out is as far from the target as the result farthest from it,
          so with both left out the range is centered on the target. Limits
          and target, given or left out, are on the scale the model was fitted
          on: with ``transform="log"`` a limit of 40 is given as ``log(40)``.
          Limits that can only be in the response's own units are refused,
          with their values on the model's scale. The limits used are in the result's ``responses``. An
          ``"in_range"`` goal needs both.
        - ``"weight"`` (float, default 1) - the exponent shaping *this*
          response's desirability ramp between ``low`` and ``high``. Above 1
          concentrates desirability near the good end; below 1 flattens it.
        - ``"weight_high"`` (float, optional) - a separate exponent for the
          falling side of a ``"target"`` goal. Defaults to ``"weight"``.
        - ``"shape"`` (str, default ``"linear"``) - ``"linear"`` is the ramp of
          Derringer and Suich: 0 at or beyond a limit and 1 at the target or
          the acceptable limit. ``"smooth"`` is the curve of Harrington, which
          has no corner and never reaches 0, so a response that misses a limit
          lowers the composite instead of setting it to 0. With it ``low`` and
          ``high`` are specification limits, where the response is at the edge
          of acceptable: a ``"target"`` goal scores 1 at the target and
          ``exp(-1)``, about 0.37, at each limit; ``"maximize"`` and
          ``"minimize"`` score about 0.37 at the limit to stay clear of and
          0.99 at the other. A smooth goal takes no ``weight``, and not
          ``"in_range"``. Its setting is proven as a linear goal's is (see
          ``proven_optimal`` below), except that of a ``"target"`` with an
          ``"exponent"`` below 1.
        - ``"exponent"`` (float, default 2) - for a smooth ``"target"`` goal:
          how flat the curve is about the target. A larger exponent keeps the
          desirability near 1 over more of the range and drops it faster at
          the limits.
        - ``"desirability_at_low"``, ``"desirability_at_high"`` (float,
          optional) - for a smooth ``"maximize"`` or ``"minimize"`` goal: the
          desirability at ``low`` and at ``high``, each strictly between 0 and
          1, in place of 0.37 and 0.99. The curve is the one of Harrington's
          form through those two points.
        - ``"importance"`` (float, default 1) - how much this response counts
          relative to the others when the composite is formed. Unlike
          ``weight``, it has no effect on this response's own ramp. With an
          importance of 0 the response has no say: its limits do not hold
          the search either, and its desirability is reported only.

    method : str
        Optimization method: ``"desirability"``,
        ``"steepest_ascent"``, ``"steepest_descent"``,
        ``"stationary_point"``, ``"canonical_analysis"``,
        ``"ridge_analysis"``, ``"pareto_front"``.
    factor_ranges : dict or None
        Maps factor name to ``{"low": float, "high": float}`` in actual
        units.  Used for coded ↔ actual conversion. A coded model from
        ``analyze_experiment`` supplies the ranges of its own factors, and
        a range given here for one of them must agree with it. A range
        for a mixture component of *region* is not used: a proportion is
        the same on either scale, and is reported as it is.
    step_size : float
        Step length for steepest ascent/descent: the Euclidean distance, in
        coded units, between successive points on the path. Must be positive.
    n_steps : int
        Number of steps along a path: the steepest ascent/descent steps, or the
        radii reported by ridge analysis over and above the center.
    response_importance : list[float] or None
        Relative importance per response, overriding the per-goal
        ``"importance"`` values. Aligned with *fitted_models*.
    fitted_results : list or None
        Optional statsmodels results objects, one per entry in *fitted_models*
        and in the same order, as returned by ``lm()`` or by
        ``analyze_experiment``. When supplied, a confidence interval and a
        prediction interval for each response are reported at the optimum.
        The models must have been fitted on the coded factors, since the
        optimum is located in coded units.
    significance_level : float
        Alpha for those intervals. The default of 0.05 gives 95% intervals.
    search_bounds : tuple, dict, or None
        The coded region to search, and the region against which a stationary
        point is judged inside or outside. Defaults to the factorial cube,
        ``(-1, 1)`` on every factor. ``"ridge_analysis"`` traces spheres out to
        the largest ``|bound|`` and flags each path point, and each start of a
        pair of paths, with ``inside_search_bounds``, since a sphere cannot
        follow bounds that differ between factors or are asymmetric. Its
        ``first_bound`` is where the ridge first meets a bound (Box and Draper
        2007, Section 19.5): the path entry there, the ``factor`` and the
        ``bound`` it meets, and the ``restriction`` that holds the factor at it,
        such as ``"x3 == 0.08"``, to add to *restrictions* for the next stage,
        with the point as the *focus* (a factor whose name is not an
        identifier cannot be named in a restriction). It is sought past the
        path's largest radius, out to the box's farthest corner from the focus,
        and is None when the ridge does not go from inside the box to outside
        it, as when the focus is outside.

        That default suits a two-level design but understates a central
        composite design, whose axial runs sit at plus or minus alpha: leaving
        it at the cube would refuse to consider settings the experiment
        actually covered. Pass ``(-1.41, 1.41)`` for a two-factor rotatable
        central composite design, or a mapping such as
        ``{"T": (-1.41, 1.41)}`` to widen one factor only. Factors left out of
        a mapping keep the (-1, 1) default.

        That wider box also has corners, at 1.99 from the center, where such a
        design has no run: its runs are all within 1.41. A best setting or
        a stationary point there is inside the search bounds and beyond the runs,
        which ``beyond_runs`` says (see Returns).
    ridge_direction : {"maximize", "minimize"}
        Which ridge ``method="ridge_analysis"`` traces.
    n_pareto_points : int
        Target number of weight vectors for ``method="pareto_front"``. The front
        returned is usually smaller, since dominated and duplicate solutions are
        dropped. The ``nadir`` is the worst of each response over the points that are
        best for one response. For two responses that is the worst on the front; for three
        or more it is an estimate, and a point of the front can be worse. The time grows
        with the number of weight vectors and of factors, and two-level categorical factors,
        whose levels are each searched, multiply it by up to about fifty: a front
        with six takes about half a minute.
    region : DesignRegion or None
        The region the optimum must lie in, for ``"desirability"`` and
        ``"pareto_front"``: the same constraints the design was built under
        (``DesignRegion.from_dict(result.metadata["region"])``), so the
        recommended settings are ones the process can run. For a box region the
        constraints apply on top of *search_bounds*. For a mixture region the
        factors are the proportions the Scheffé model was fitted on, their bounds
        replace *search_bounds*, and the optimum sums to 1. The desirability
        result then carries ``within_region``. For a Scheffé model,
        ``"stationary_point"`` and ``"canonical_analysis"`` take the mixture
        region too: its limits decide ``inside_design_space``. A path of steepest
        ascent or descent turns along a box region's linear constraints, in actual units (Box
        and Draper, 2007, Section 6.5), and along the ends of a factor with ``hard_limits``;
        the other ends of the box are no limit, as the path is for leaving it. A constraint
        joined with ``and``, or a chain such as ``A <= B <= 0.8``, is followed piece by piece.
        A path is straight between its turns, so a constraint that is not linear, a
        ``count_nonzero`` rule, and the gap below a factor's ``min_when_used`` are left out,
        with a warning that names them. The region's factors code those that *factor_ranges*
        and the models leave out. Other methods ignore the region, with a warning.

        A Scheffé quadratic model (no intercept, no squares, a term for each
        component and for each pair) is the model of a blend, whose components
        sum to 1. ``"stationary_point"`` solves it on the simplex: the point is a
        blend, classified by the curvature in the directions that keep the
        total, with ``constraint`` saying so; without a region, the blend is
        inside when no component is negative. ``"canonical_analysis"`` gives
        that stationary point and no canonical forms, which are written for
        factors that move one at a time, unless *restrictions* hold the
        components' total. ``"desirability"`` and ``"pareto_front"``, given such a
        model of any order and no region, search the blends of its factors: each
        proportion 0 or more, and within *search_bounds* if given, their sum 1.
        The result then carries the same ``constraint``. A linear Scheffé model is
        known for one by the ``"mixture_components"`` that ``analyze_experiment``
        gives; one written by hand needs them, or the region. A fit with those
        components is of a blend whatever its form, and one fitted in coded units is
        put back in proportions first, so every setting reported is a proportion. A
        fit with an empty list, which ``analyze_experiment`` gives when the runs show that
        the factors move freely, is of process factors, also without an intercept. A fit
        whose runs hold another total of the factors, such as components in percent, has a
        ``"constant_total"`` instead and is refused: give fractions that sum to 1. A model
        written by hand has none of these and is read by its form. Neither has a result
        stored by an earlier version: one of a named Scheffé model is of a blend, and any
        other is searched over its box, as it was then. Fit such a mixture again, whether
        by a formula or, in coded units, by ``"main_effects"``, ``"interactions"`` or
        ``"quadratic"``. A model in which some factor is not a component needs the region of the mixture and its process
        factors.

        The desirability result also carries ``proven_optimal``: whether no
        setting of the region has a higher composite desirability than the one
        reported, to one part in a million. When every model is a straight line in the factors
        (no interaction or squared term) and every constraint is one, the
        best setting and that bound are found by mixed-integer linear
        programming. Where factors can be left out
        (``Factor(min_when_used=...)``, ``count_nonzero`` limits) that
        setting is the one reported, and it is proven. Elsewhere the setting
        reported is the search's, as before, and is proven when it reaches
        the bound. A goal of smooth shape is proven the same way, from
        tangents to the logarithm of its curve. With a curved model or
        constraint, or a smooth target whose ``"exponent"`` is below 1, the
        optimum is searched for from starting points, and ``proven_optimal``
        is False unless the composite desirability reaches 1.

        A setting that no other beats can still be one of many.
        ``other_settings_as_good`` says whether another was found that scores as
        much, to one part in a million, more than 0.05 away in coded units, and a
        ``note`` then says why. False says that none was found, not that there is
        none. A goal to maximize whose ``high`` the model can pass, as it often can
        when ``high`` is left out, is met in full over a whole area.
        The setting reported is then one of that area, not the model's maximum.

        The exact search may take 20 seconds of the clock, far more than an ordinary
        problem needs. ``stopped_by_time_limit`` is True when that limit cut it
        short. ``proven_optimal`` is then True only where a bound found in time proves
        the setting. Whether another call proves it, or, where factors can be left
        out, finds a better one, depends on the speed and the load of the machine.
    random_state : int, Generator, or None
        Seed for the random starting points of the multistart search used by
        ``"desirability"`` and ``"pareto_front"``; the other methods are
        deterministic. The default of 42 keeps results reproducible; try another
        seed to check that an optimum does not depend on where the search began.
    n_alternatives : int
        For ``"desirability"``: how many other settings that do almost as well to
        report beside the best, under ``"alternatives"``. Each is a local optimum of
        the multistart search whose composite desirability is at least 95% of the
        best's, at least 0.5 apart in coded units from the best and from every other
        alternative, best first. Asking for any searches from ten more starts for
        each. The default of 0 reports none and leaves the search as it was.
    flat_tolerance : float
        For ``"stationary_point"`` and ``"canonical_analysis"``: an eigenvalue of
        the pure-quadratic matrix ``B`` at most this fraction of the largest in size
        is read as zero, so the surface is classified as a ridge along its
        eigenvector, and so is the slope along that eigenvector: a ridge rises
        only when its slope is above this fraction of the largest eigenvalue. The
        default, 1e-8, reads only rounding as zero. An estimated eigenvalue is
        rarely exactly zero, and the sources read a small one as flat: Box,
        Hunter and Hunter's stationary ridge has eigenvalues -9.02 and 0.0017 and
        a slope of 0.005 along it, which ``flat_tolerance=0.05`` reads as a
        stationary ridge; their rising ridge, with a slope of 2.97, still rises.
        Below 5% of the largest, the result's ``classification_note`` says so.
    radii : Sequence[float] or None
        For ``method="ridge_analysis"``: the radii, in coded units, at which to
        report the ridge, in place of ``n_steps`` radii spaced evenly out to the
        largest ``|search_bounds|``.
    multipliers : Sequence[float] or None
        For ``method="ridge_analysis"``: the Lagrange multipliers at which to
        report the ridge, as a ridge table sets it out (Box and Draper 2007,
        Chapter 12). Each gives the point ``x = -(B - mu I)^-1 b / 2`` and its
        radius ``|x|``; a multiplier above the largest eigenvalue of *B* is on the
        ridge of maxima, one below the smallest on the ridge of minima, whatever
        ``ridge_direction`` says, and an infinite one gives the center. Give
        *radii* or *multipliers*, not both.
    focus : Mapping[str, float] or None
        For ``method="ridge_analysis"``: the coded point the spheres are centered
        on, by factor name, in place of the design center (Box and Draper 2007,
        Section 12.4); a factor not named is at 0. Each path entry's ``radius``
        is then its distance from the focus, and the result carries ``focus``.
    restrictions : Sequence[str] or None
        For ``method="ridge_analysis"``: linear equalities in the coded settings
        that every point of the ridge keeps, such as ``["x1 + x2 + x3 + x4 == 0.9"]``
        for the components of a mixture (Box and Draper 2007, Section 19.4), or a
        component held at a bound, ``"x3 == 0.08"``. The ridge is traced in the
        directions that keep them, given by :func:`restriction_basis` and returned
        as the result's ``basis``; its ``eigenvalues`` are then those of ``TBT'``,
        which bound the paths. The focus is moved onto the restrictions, with a
        warning if it is more than rounding away, and is their point nearest the
        design center when not given.

        For ``method="canonical_analysis"``: the same equalities, which the surface
        is reduced subject to (Box and Draper 2007, Section 20.4). With ``T`` from
        :func:`restriction_basis` and ``v = T x``, the ``eigenvalues`` and
        ``eigenvectors`` are those of ``T B T'``, ``restricted_form`` gives the
        surface in ``v``, and each of ``canonical_axes`` gives W = M'T(x - x_s) in
        the factors and where the axis meets each factor's zero. The stationary
        point is the one on the restrictions, and a Scheffé model of a blend takes
        restrictions that hold its components' total, such as
        ``["x1 + x2 + x3 == 1"]``: its stationary blend is then judged against the
        mixture *region*, if one is given, or else inside when no component is
        negative.
    base : Mapping[str, float] or None
        For ``"steepest_ascent"`` and ``"steepest_descent"``: the coded point the path
        starts from, by factor name, in place of the design center; a factor not named is
        at 0. The path leaves it along the model's gradient there. Start it here when the
        center breaks one of the limits of *region*, which the base must keep, or to go on
        from a step of an earlier path.

    Returns
    -------
    dict[str, Any]
        Results keyed by method.  Always includes ``"method"`` and
        ``"factor_names"``. For a model that ``analyze_experiment`` fitted to a
        transformed response, every prediction is on that scale, which
        ``"prediction_scale"`` names for each response. Beside each prediction,
        ``"predicted_in_response_units"`` is its value put back, the response's median
        there.

        Each best setting, alternative, stationary point and point of a front has
        ``"beyond_runs"``: True where it lies beyond the runs of the models, with the
        reason in ``"beyond_runs_because"``; False where the *fitted_results* show
        that it does not; and None where what is given does not tell. It is judged by
        the ``"leverage"``, the variance of the predicted mean there over that of the
        error, for the model that leans on its runs the most, beside the largest of its
        runs (1, which no run exceeds, without *fitted_results*). Where that does
        not settle it, the ``"distance_from_center"`` does, in coded units: True past
        the corners of the -1 to +1 cube and past axial runs at the *search_bounds*.

    Raises
    ------
    ValueError
        If *method* is unknown, if *flat_tolerance* is not in [0, 1), if
        *fitted_models* is empty or a model lacks ``"coefficients"`` or
        ``"factor_names"``, if ``"steepest_ascent"``, ``"steepest_descent"`` or
        ``"ridge_analysis"`` gets a Scheffé model of a blend (they would leave the
        simplex; a ridge whose *restrictions* hold the components' total does not), if
        *restrictions* are not equalities linear in the factors, cannot all hold at once,
        fix every factor, go with a method other than ``"ridge_analysis"`` and
        ``"canonical_analysis"``, or, for a blend, do not hold the components' total or
        hold it at 0 or less, or at other than 1 with a mixture *region*, if a
        model of that form cannot be read as a blend of all its factors, or stands
        beside a model with an intercept or a square and no region is given, if
        ``"stationary_point"`` or ``"canonical_analysis"``
        gets a factor name that no model term uses (unless no direction the restrictions leave moves
        such factors alone), if a single-response method
        (``"stationary_point"``, ``"canonical_analysis"``, ``"steepest_ascent"``,
        ``"steepest_descent"``, ``"ridge_analysis"``) gets more than one model, if
        a method that needs goals is called without them, or if a model's
        coefficients are in actual units, two models code a factor from
        different ranges or labels, or *factor_ranges* disagrees with a model's coding.
        Also for a two-level categorical factor: with a method other than
        ``"desirability"`` and ``"pareto_front"`` that would move it, with
        *search_bounds* that hold neither of its levels, or for more than 64
        combinations of levels to search.
        A path of steepest ascent or descent also raises it for a *base* that names a
        factor the model lacks or gives a value that is not finite, or that goes with
        another method, and for a *region* with constraints on categorical factors, or
        with a linear one that names a factor the model lacks or that the base breaks. It
        raises it too where the limits stop the path at its base, so no direction within
        them improves the model: a base at a corner of factors with ``hard_limits``, say.

    Examples
    --------
    >>> from process_improve.experiments.optimization import optimize_responses
    >>> model = {
    ...     "response_name": "yield",
    ...     "coefficients": [
    ...         {"term": "Intercept", "coefficient": 40.0},
    ...         {"term": "A", "coefficient": 5.25},
    ...         {"term": "B", "coefficient": -2.0},
    ...         {"term": "I(A ** 2)", "coefficient": -3.0},
    ...         {"term": "I(B ** 2)", "coefficient": -1.5},
    ...         {"term": "A:B", "coefficient": 1.5},
    ...     ],
    ...     "factor_names": ["A", "B"],
    ... }
    >>> result = optimize_responses(
    ...     fitted_models=[model],
    ...     method="stationary_point",
    ... )
    >>> result["stationary_point"]["classification"]
    'maximum'
    """
    logger.debug("optimize_responses: method=%r, %d fitted model(s)", method, len(fitted_models))
    if method not in _METHODS:
        available = sorted(_METHODS)
        msg = f"Unknown method {method!r}. Available: {available}"
        raise ValueError(msg)
    if not 0 <= flat_tolerance < 1:
        msg = (
            "flat_tolerance must be at least 0 and below 1, a fraction of the largest eigenvalue; "
            f"got {flat_tolerance}."
        )
        raise ValueError(msg)

    _check_fitted_models(fitted_models, method)
    _check_ridge_options(method, radii, multipliers, focus, restrictions)
    _check_path_base(method, base)
    # Use factor_names from the first model as the canonical ordering
    factor_names = fitted_models[0]["factor_names"]
    blends = None if region is not None else _blends_of(fitted_models, factor_names, search_bounds, method)
    region = blends if region is None else region
    searched = {"constraint": _SUM_TO_ONE} if blends is not None else {}
    components = _components_of(fitted_models, factor_names, region, method)
    given = [name for model in fitted_models for name in model.get("factor_coding") or {} if name in components]
    factor_ranges = {**dict.fromkeys(given, _AS_GIVEN), **(factor_ranges or {})}  # a proportion is reported as it is
    fitted_models = [_in_proportions(model, components) for model in fitted_models]
    factor_ranges = _ranges_from_coding(fitted_models, factor_ranges, components)
    coefficients = fitted_models[0]["coefficients"]
    restriction_rows = None if restrictions is None else _restriction_rows(restrictions, factor_names)

    result: dict[str, Any] = {"method": method, "factor_names": factor_names}
    blend = _blend_for_method(fitted_models[0], factor_names, region, method, restriction_rows)
    region = None if blend is not False else _region_for_method(region, method)
    _refuse_labels(fitted_models, factor_names, method, restriction_rows)

    if method == "stationary_point":
        result["stationary_point"] = _find_stationary_point(
            coefficients, factor_names, factor_ranges, search_bounds, flat_tolerance, blend
        )

    elif method == "canonical_analysis":
        result["canonical_analysis"] = (
            {"error": _NO_CANONICAL_FORM_OF_A_BLEND}
            if blend is not False and restriction_rows is None
            else _canonical_analysis(coefficients, factor_names, flat_tolerance, restriction_rows)
        )
        # Also include the stationary point for context, on the restrictions when there are some
        result["stationary_point"] = _find_stationary_point(
            coefficients, factor_names, factor_ranges, search_bounds, flat_tolerance, blend, restriction_rows
        )

    elif method in ("steepest_ascent", "steepest_descent"):
        direction = "ascent" if method == "steepest_ascent" else "descent"
        result["steepest_path"] = _steepest_path(
            fitted_models[0], step_size, n_steps, direction, factor_ranges, region, base
        )

    elif method == "desirability":
        if goals is None:
            msg = "Goals are required for desirability optimization."
            raise ValueError(msg)
        result["desirability"] = _desirability_result(
            fitted_models=fitted_models,
            goals=goals,
            factor_names=factor_names,
            factor_ranges=factor_ranges,
            response_importance=response_importance,
            fitted_results=fitted_results,
            significance_level=significance_level,
            search_bounds=search_bounds,
            region=region,
            random_state=random_state,
            n_alternatives=_check_alternatives(n_alternatives),
        )
        result["desirability"] |= searched

    elif method == "ridge_analysis":
        ridge = _ridge_within_bounds(
            coefficients,
            factor_names,
            _blend_bounds(fitted_models[0], factor_names, restriction_rows) if search_bounds is None else search_bounds,
            ridge_direction,
            n_steps,
            _RidgeAt(radii, multipliers, _coded_point(focus, factor_names, "focus"), restriction_rows),
        )
        result["ridge_analysis"] = _add_actual_units(ridge, factor_ranges, "path", "path_starts", "first_bound")

    else:  # "pareto_front", the last of _METHODS, which every call was checked against
        if goals is None:
            msg = "Goals are required for Pareto front optimization."
            raise ValueError(msg)
        result["pareto_front"] = _add_actual_units(
            _pareto_front(
                fitted_models,
                goals,
                factor_names,
                n_points=n_pareto_points,
                search_bounds=search_bounds,
                random_state=random_state,
                region=region,
            ),
            factor_ranges,
            "front",
        )
        result["pareto_front"] |= searched

    return _in_response_units(
        _flag_beyond_runs(
            result,
            fitted_models,
            None if components or blend is not False else _resolve_search_bounds(search_bounds, factor_names),
            fitted_results,
        ),
        fitted_models,
    )


# ---------------------------------------------------------------------------
# The settings that meet a specification
# ---------------------------------------------------------------------------


def _chances_below(
    predicted: np.ndarray, standard_error: np.ndarray, df: float, low: float | None, high: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the chance that one new run falls below ``low``, and below ``high``; an end of None is open.

    The new run is distributed about its prediction as Student's t with the model's residual
    degrees of freedom, scaled by the standard error of a new observation. The chance that it
    falls inside the window is the second less the first.
    """
    chance = lambda end, open_end: (  # noqa: E731
        np.full(len(predicted), open_end) if end is None else stats.t.cdf((end - predicted) / standard_error, df)
    )
    return chance(low, 0.0), chance(high, 1.0)


#: How many settings of the earlier responses' errors each later response is averaged over, when the responses'
#: errors are correlated: 2 to this power. With 128 the chance of two windows is right to four decimals.
_JOINT_NODES_LOG2 = 7


def _joint_probability(below_low: np.ndarray, below_high: np.ndarray, correlations: np.ndarray) -> np.ndarray:
    """Return the chance that every response's new run is inside its window, their errors correlated.

    ``below_low`` and ``below_high`` hold a row for each setting and a column for each response: the chance
    that its new run falls below its window's low end, and below its high end (:func:`_chances_below`).
    Each response keeps that distribution of its own, and the responses are joined as normal variables
    with a correlation are: a Gaussian copula. The chance is worked by Genz's method (1992): the first
    response's error is drawn inside its window, the second's window is then judged given the first, and so
    on, and the product is averaged over a set of evenly spread draws. ``correlations`` holds a correlation
    for each draw, as :func:`_correlations` gives them: the same one each time when it is known, a draw of its
    own each time when it is estimated, so the average is over the doubt in it too.
    """
    k = below_low.shape[1]
    # Perfectly correlated responses are allowed: a hair off them keeps the factors below defined.
    factors = np.linalg.cholesky((1 - 1e-9) * correlations + 1e-9 * np.eye(k))
    steps = 2**_JOINT_NODES_LOG2
    # Evenly spread over the unit cube, a point for each draw; off its faces by half a step.
    nodes = (
        np.zeros((1, 0))
        if k == 1
        else stats.qmc.Sobol(k - 1, scramble=False).random_base2(_JOINT_NODES_LOG2) + 0.5 / steps
    )
    low, high = special.ndtri(below_low), special.ndtri(below_high)  # each end on the normal scale
    total = np.zeros(len(below_low))
    # One response has one node and no correlation to draw from: its first factor stands for all.
    for node, factor in zip(nodes, factors[: len(nodes)], strict=True):
        d, e = below_low[:, 0], below_high[:, 0]
        inside = e - d
        drawn: list[np.ndarray] = []
        for i in range(1, k):
            # The response before, drawn inside its window; off the very ends, where the normal scale is infinite.
            drawn.append(special.ndtri(np.clip(d + node[i - 1] * (e - d), 1e-12, 1 - 1e-12)))
            shift = factor[i, :i] @ np.array(drawn)
            d = special.ndtr((low[:, i] - shift) / factor[i, i])
            e = special.ndtr((high[:, i] - shift) / factor[i, i])
            inside = inside * (e - d)
        total += inside
    return total / len(nodes)


def _correlations(
    correlation: np.ndarray, degrees_of_freedom: float | None, random_state: int | np.random.Generator | None
) -> np.ndarray:
    """Return a correlation of the responses' errors for each draw of :func:`_joint_probability`.

    Without ``degrees_of_freedom`` the correlation is taken as known, the same for every draw. With them it is
    an estimate from residuals with that many degrees of freedom, and each draw takes a correlation of its own
    from what the residuals leave possible: the covariance of the errors is drawn from the inverse Wishart
    distribution with those degrees of freedom about the residuals' cross-products, the posterior of a
    multivariate regression under Jeffreys' prior, and scaled to a correlation. The correlation of such a draw
    does not depend on the scale of the cross-products, so the correlation alone is enough to draw from.
    """
    k, draws = len(correlation), 2**_JOINT_NODES_LOG2
    if degrees_of_freedom is None:
        return np.broadcast_to(correlation, (draws, k, k))
    # A perfect correlation is allowed, as in _joint_probability: a hair off it keeps the scale positive definite.
    scale = (1 - 1e-9) * correlation + 1e-9 * np.eye(k)
    covariances = stats.invwishart.rvs(
        df=degrees_of_freedom, scale=scale, size=draws, random_state=check_random_state(random_state)
    ).reshape(draws, k, k)
    spread = np.sqrt(np.einsum("nii->ni", covariances))
    return covariances / (spread[:, :, None] * spread[:, None, :])


def _checked_correlation(raw: object, k: int) -> np.ndarray:
    """Return the responses' error correlation as a ``k`` by ``k`` array, or say why it is not one."""
    matrix = np.asarray(raw, dtype=float)
    if (
        matrix.shape != (k, k)
        or not np.allclose(matrix, matrix.T)
        or not np.allclose(np.diag(matrix), 1.0)
        or float(np.linalg.eigvalsh(matrix).min()) < -1e-9
    ):
        msg = (
            f"residual_correlation must be the {k} by {k} correlation matrix of the responses' errors, in the "
            "order of the models: symmetric, with 1 on its diagonal, and with no negative eigenvalue."
        )
        raise ValueError(msg)
    return matrix


def _matrix_over(model: dict[str, Any], points: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a model's matrix over some settings, a column for each of its terms, and its coefficients."""
    missing = [factor for factor in model["factor_names"] if factor not in points.columns]
    if missing:
        msg = f"The points have no column for the factor(s) {missing} of the model of {name!r}."
        raise ValueError(msg)
    # One column for each term, in the order of the model's covariance: a term of two products is their signed sum.
    terms = _term_monomials(model["coefficients"], model["factor_names"])
    columns = [
        sum(sign * np.prod([points[part].to_numpy(dtype=float) for part in parts], axis=0) for parts, sign in term)
        for term in terms
    ]
    matrix = np.column_stack([np.broadcast_to(column, len(points)) for column in columns])
    return matrix, np.array([float(entry["coefficient"]) for entry in model["coefficients"]])


def _new_run_scatter(
    model: dict[str, Any], matrix: np.ndarray, *, new_run: bool = True
) -> tuple[np.ndarray, float] | None:
    """Return the standard error of one new run at each row of a model's matrix, and the fit's degrees of freedom.

    With ``new_run=False`` it is the standard error of the mean response there, the fitted value's own.

    None when the model does not hold its residual mean square, its residual degrees of freedom and its
    unscaled covariance, or has no degrees of freedom left to estimate the error from. A model that holds
    a ``"prior_sigma"`` is scaled by it instead: the error is then known, not estimated, so the degrees of
    freedom are infinite (the normal distribution) and a saturated fit has a scatter too. One that holds an
    ``"error_variance"`` with its ``"error_df"`` (analyze_experiment's ``error``) is scaled by that error.
    """
    # A result of analyze_experiment holds these in its model summary.
    summary = model.get("model_summary") or {}
    keys = ("mse_residual", "df_residual", "prior_sigma", "error_variance", "error_df")
    mse, df, prior, error_variance, error_df = (model.get(key, summary.get(key)) for key in keys)
    covariance = model.get("unscaled_covariance")
    if prior is not None:
        mse, df = float(prior) ** 2, np.inf
    elif error_variance is not None:
        mse, df = error_variance, error_df
    if mse is None or df is None or covariance is None or float(df) <= 0:
        return None
    leverage = np.einsum("ij,jk,ik->i", matrix, np.asarray(covariance, dtype=float), matrix)
    return np.sqrt(float(mse) * (float(new_run) + leverage)), float(df)


def feasible_region(
    fitted_models: list[dict[str, Any]],
    windows: Mapping[str, Sequence[float | None]],
    points: pd.DataFrame,
    residual_correlation: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    correlation_degrees_of_freedom: float | None = None,
    random_state: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Say, at each of some settings, whether every response is predicted inside its window, and how surely.

    The best settings answer "where is the response best?". This answers the reverse:
    which settings give results inside a specification, such as a yield between 78 and
    82 with an impurity below 0.5? The settings where every prediction is inside its
    window are the region that meets the specification; those where a new run meets it
    with a high probability, 0.9 say, are the design space of quality by design.

    Parameters
    ----------
    fitted_models : list[dict]
        Each response's model, as :func:`optimize_responses` takes it: its
        ``"response_name"``, its ``"coefficients"`` (each a ``"term"`` and a
        ``"coefficient"``) and its ``"factor_names"``. For the probability a model also
        holds what the scatter of a new run about its prediction is worked from:

        - ``"mse_residual"`` (float) - the residual mean square of the fit.
        - ``"df_residual"`` (float) - its residual degrees of freedom.
        - ``"prior_sigma"`` (float, optional) - the standard deviation of the error,
          when it is known from before these runs. It replaces the two above, and the
          new run is then normal about its prediction.
        - ``"error_variance"`` and ``"error_df"`` (float, optional) - an error variance
          estimated from other runs and its degrees of freedom, analyze_experiment's
          ``error``. They replace the first two.
        - ``"unscaled_covariance"`` (2-D array) - the covariance of the coefficients
          over the residual variance, the inverse of ``X'X``, its rows and columns in
          the order of ``"coefficients"``. A statsmodels fit holds it as
          ``normalized_cov_params``.

        A result of ``analyze_experiment(..., analysis_type="coefficients")`` holds all
        three, the first two in its ``"model_summary"``, so it is taken as it is.
    windows : Mapping[str, Sequence[float | None]]
        Each response's window by its name, ``(low, high)``, on the scale its model was
        fitted on. An end of ``None`` is open: ``(None, 0.5)`` is "0.5 at most".
    points : pd.DataFrame
        The settings to judge, a row each, in a column for each factor of the models,
        on the scale the models were fitted on (coded, for a model from
        ``analyze_experiment(..., coding="coded")``). A grid over two factors gives a
        picture of the region; settings drawn evenly from the ranges give its fraction of
        them, as the mean of ``feasible``.
    residual_correlation : array-like of shape (n_responses, n_responses), optional
        The correlation of the responses' errors on one run, in the order of
        *fitted_models*: the correlation of the models' residuals estimates it. None
        (the default) takes the errors as independent. It changes ``"probability"``
        alone.
    correlation_degrees_of_freedom : float, optional
        The residual degrees of freedom *residual_correlation* was estimated from: the
        runs every model used, less the terms of the largest model. With it the chance
        is averaged over the doubt in the correlation as well; without it (the default)
        the correlation is taken as known. It must be more than the number of responses
        less one.
    random_state : int, numpy.random.Generator or None, optional
        Seeds the draws of the correlation that *correlation_degrees_of_freedom* asks
        for; the rest is not random. See the reproducibility contract.

    Returns
    -------
    pd.DataFrame
        A row for each of *points*, under its index:

        - a column for each response, by its name: its prediction;
        - ``"feasible"`` (bool) - whether every prediction is inside its window, the
          ends counted as inside;
        - ``"probability"`` (float) - the chance that one new run at those settings
          meets every window, or NaN when a model does not hold what it is worked from.

    Raises
    ------
    ValueError
        If the windows and the models do not name the same responses, if a window's
        low end is above its high end, if *points* lacks a factor's column, if
        *residual_correlation* is not a correlation matrix of the responses, or if
        *correlation_degrees_of_freedom* is given without it or is too few.

    Notes
    -----
    A response's new run is distributed about its prediction as Student's t with the
    residual degrees of freedom of its model, scaled by the standard error of a new
    observation, ``sqrt(mse_residual * (1 + x' C x))``, where ``x`` is the settings'
    row of the model matrix and ``C`` the unscaled covariance. The probability for
    one response is the fraction of that distribution inside its window. A model with a
    ``"prior_sigma"`` takes ``prior_sigma ** 2`` for the mean square and the normal
    distribution for the t, since its error is not estimated from these runs; one with an
    ``"error_variance"`` takes it, and the t on its ``"error_df"``. Without a
    *residual_correlation* the responses' errors are taken as independent, so the
    probability of meeting every window is the product over the responses. Responses
    measured on the same run are often correlated, and the product is then a guide:
    errors that move together make it likelier that both windows are met, or both
    missed. With a *residual_correlation* each response keeps its own distribution,
    and the responses are joined as normal variables with that correlation are (a
    Gaussian copula), which Genz's method (1992) integrates. A correlation estimated
    from few residual degrees of freedom is itself uncertain, and with one degree of
    freedom two models' residuals are always perfectly correlated: estimate it from
    fits that leave several, and give *correlation_degrees_of_freedom* so that each of
    the integration's draws takes a correlation of its own from the inverse Wishart
    posterior of the error covariance. Taking an estimate as known understates the
    chance a little, by up to a few points with three responses and five degrees of
    freedom. More runs shrink
    ``C`` and add degrees of freedom, so the region of a given probability grows
    towards the region where the predictions are inside their windows, and never
    beyond the window's own scatter: a window narrower than the noise is met with a
    low probability at every setting.

    Examples
    --------
    >>> import pandas as pd
    >>> model = {
    ...     "response_name": "y",
    ...     "coefficients": [{"term": "Intercept", "coefficient": 50.0}, {"term": "A", "coefficient": 10.0}],
    ...     "factor_names": ["A"],
    ... }
    >>> feasible_region([model], {"y": (45, 55)}, pd.DataFrame({"A": [-1.0, 0.0, 0.5, 1.0]}))["feasible"].tolist()
    [False, True, True, False]

    References
    ----------
    Genz, A. (1992). Numerical computation of multivariate normal probabilities.
    *Journal of Computational and Graphical Statistics*, 1(2), 141-149.
    """
    names = [model.get("response_name", f"Response {i + 1}") for i, model in enumerate(fitted_models)]
    if sorted(names) != sorted(windows) or len(set(names)) != len(names):
        msg = (
            f"The windows name the responses {sorted(windows)}, and the models {sorted(names)}: "
            "give one window for each model."
        )
        raise ValueError(msg)
    correlation = None if residual_correlation is None else _checked_correlation(residual_correlation, len(names))
    if correlation_degrees_of_freedom is not None and (
        correlation is None or not correlation_degrees_of_freedom > len(names) - 1
    ):
        msg = (
            "correlation_degrees_of_freedom goes with a residual_correlation, and must be more than the number of "
            f"responses less one ({len(names) - 1}); got {correlation_degrees_of_freedom!r}."
        )
        raise ValueError(msg)
    out = pd.DataFrame(index=points.index)
    feasible = np.ones(len(points), dtype=bool)
    chances: list[tuple[np.ndarray, np.ndarray]] | None = []  # each response's, or None once one has no scatter
    for name, model in zip(names, fitted_models, strict=True):
        low, high = windows[name]
        if low is not None and high is not None and low > high:
            msg = f"The window of {name!r} runs from {low} down to {high}: give its low end first."
            raise ValueError(msg)
        _refuse_missing_coefficients(model["coefficients"], repr(name))
        matrix, coefficients = _matrix_over(model, points, name)
        predicted = matrix @ coefficients
        out[name] = predicted
        feasible &= (low is None or predicted >= low) & (high is None or predicted <= high)
        scatter = _new_run_scatter(model, matrix)
        if scatter is None or chances is None:
            chances = None
        else:
            chances.append(_chances_below(predicted, *scatter, low, high))
    out["feasible"] = feasible
    if chances is None:
        out["probability"] = np.nan
    elif correlation is None:
        out["probability"] = np.prod([high - low for low, high in chances], axis=0)
    else:
        below_low, below_high = (np.column_stack(ends) for ends in zip(*chances, strict=True))
        drawn = _correlations(correlation, correlation_degrees_of_freedom, random_state)
        out["probability"] = _joint_probability(below_low, below_high, drawn)
    return out
