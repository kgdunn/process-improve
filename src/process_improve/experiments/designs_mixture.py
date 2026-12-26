# (c) Kevin Dunn, 2010-2026. MIT License.

"""Mixture designs: simplex-lattice and simplex-centroid points sized to the Scheffé model.

For mixture experiments the factor levels represent proportions that must
sum to 1.  These designs operate directly in actual proportions rather
than coded -1/+1 units.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

from process_improve._random import check_random_state
from process_improve.experiments._count_rules import count_rules
from process_improve.experiments.designs_constrained import _first_of_best, _improves
from process_improve.experiments.designs_mixture_constrained import (
    SCHEFFE_DEGREE,
    _estimable_columns,
    candidate_blends,
    scheffe_matrix,
    scheffe_model,
)
from process_improve.experiments.factor import FactorType

if TYPE_CHECKING:
    from process_improve.experiments.factor import Constraint, Factor


#: Default design names, by largest blend; the full simplex centroid is named as such.
_DEFAULT_METHOD = {
    1: "simplex_vertices_plus_centroid",
    2: "simplex_lattice_degree_2_plus_centroid",
    3: "simplex_centroid_ternary_plus_centroid",
}


def dispatch_mixture(
    factors: list[Factor],
    budget: int | None = None,
    constraints: list[Constraint] | None = None,
    model_type: str = "interactions",
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate a mixture design.

    On the full simplex (every component bounded by 0 and 1, no constraints) the
    design is sized to the Scheffé model: the pure components, the binary 50:50 blends
    for a quadratic model, and the ternary 1/3 blends for a special cubic one, each
    plus the overall centroid (Cornell 2002). These are the simplex-centroid points
    that blend at most one, two or three components; with three components the
    quadratic and special cubic designs are the full 7-run simplex centroid. A full
    cubic model is sized by the {q, 3} simplex lattice, every blend in thirds, plus
    the overall centroid when it is not one of them (four or more components).
    These classical designs leave one residual degree of freedom, or none: with three
    components a special or a full cubic model takes every run, and so does any but a
    linear one with two. ``generate_design`` records that number in
    ``metadata["pi_df_residual"]``. To test the fit of the model, add check blends:
    ``augment_design(result.design, "add_axial_points")`` puts one midway between the
    centroid and each vertex. ``n_replicates`` repeats the blends, which gives an error
    to test the terms with and no test of the fit: that needs more distinct blends than
    the model has terms. A
    *budget* smaller than that design gives a D-optimal subset of the candidate
    blends instead (see below), so the design never exceeds the budget. A budget below
    the number of model terms raises a ``ValueError``.

    When any component has a bound inside (0, 1) or a ``min_when_used``, or *constraints*
    are given, the region is a polytope inside the simplex, or pieces of one, and the
    design comes from
    :func:`~process_improve.experiments.designs_mixture_constrained.constrained_mixture_design`:
    vertices, edge midpoints and centroid without a budget, a D-optimal subset of the
    candidate blends with one.

    Parameters
    ----------
    factors : list[Factor]
        Mixture factors (proportions summing to 1); ``low``/``high`` are component bounds.
    budget : int or None
        Maximum number of runs.
    constraints : list[Constraint] or None
        Linear inequalities in the proportions, e.g. ``"x1 + x2 <= 0.7"``.
    model_type : str
        Scheffé model the design is built for: ``"scheffe_linear"`` (``"main_effects"``
        maps here), ``"scheffe_quadratic"`` (``"interactions"`` and ``"quadratic"`` map
        here), ``"scheffe_special_cubic"`` or ``"scheffe_cubic"`` (``"cubic"`` maps here).
        For components in groups (``Factor(group=...)``), each group held to a fixed
        total, one Scheffé model per group joined by ``*`` is the crossed model of
        :func:`~process_improve.experiments.designs_mixture_of_mixtures.mixture_of_mixtures_design`,
        which builds the design: D-optimal, of the model's number of terms plus 3 runs
        without a budget.
    random_state : int, numpy.random.Generator or None
        Seed for the exchange of a D-optimal design.

    Returns
    -------
    tuple[np.ndarray, dict]
        Design matrix (in proportions, not coded) and metadata.
    """

    k = len(factors)
    if k < 2:
        raise ValueError("Mixture designs require at least 2 components.")
    if any(f.type != FactorType.mixture for f in factors):
        raise ValueError("A mixture design needs every factor to be a mixture component (type='mixture').")
    if "*" in model_type:  # a crossed model, one Scheffé model per group of components
        from process_improve.experiments.designs_constrained import ConstrainedOptions  # noqa: PLC0415
        from process_improve.experiments.designs_mixture_of_mixtures import (  # noqa: PLC0415
            mixture_of_mixtures_design,
        )

        return mixture_of_mixtures_design(factors, budget, constraints, ConstrainedOptions(model_type), random_state)
    model = scheffe_model(model_type)
    bounded = any(
        (f.low or 0.0) > 0.0 or (f.high if f.high is not None else 1.0) < 1.0 or f.min_when_used is not None
        for f in factors
    )
    blend_size = SCHEFFE_DEGREE[model]
    if model == "scheffe_cubic":
        n_default = math.comb(k + 2, 3) + (k > 3)
    else:
        n_default = sum(math.comb(k, r) for r in range(1, min(blend_size, k) + 1)) + (blend_size < k)
    if bounded or constraints or (budget is not None and budget < n_default):
        from process_improve.experiments.designs_constrained import ConstrainedOptions  # noqa: PLC0415
        from process_improve.experiments.designs_mixture_constrained import (  # noqa: PLC0415
            constrained_mixture_design,
        )

        return constrained_mixture_design(factors, budget, constraints, ConstrainedOptions(model), random_state)

    if model == "scheffe_cubic":
        lattice = _simplex_lattice(k, 3)
        if k > 3:  # the centroid, 1/k of each, is not a blend in thirds
            return np.vstack([lattice, np.full((1, k), 1.0 / k)]), {
                "method": "simplex_lattice_degree_3_plus_centroid",
                "model_type": model,
            }
        return lattice, {"method": "simplex_lattice_degree_3", "model_type": model}
    matrix = _simplex_centroid(k, max_components=blend_size)
    method = "simplex_centroid" if blend_size >= k - 1 else _DEFAULT_METHOD[blend_size]
    return matrix, {"method": method, "model_type": model}


def _simplex_lattice(k: int, degree: int = 2) -> np.ndarray:
    """Generate a {k, degree} simplex-lattice design.

    The lattice consists of all points where each component takes values
    from {0, 1/degree, 2/degree, ..., 1} and all components sum to 1. They are
    listed directly, as the ways of sharing ``degree`` equal parts among the ``k``
    components, so the work grows with the ``C(k + degree - 1, degree)`` points, not
    with ``(degree + 1) ** k``.

    Parameters
    ----------
    k : int
        Number of mixture components.
    degree : int
        Degree of the lattice (typically 2 or 3).

    Returns
    -------
    np.ndarray
        Design matrix of shape (n_points, k) with rows summing to 1.

    Raises
    ------
    ValueError
        If ``k`` exceeds ``settings.max_factors_combinatorial``, or the lattice has
        more than 1,000,000 points (SEC-19 #268).
    """
    from process_improve.config import settings  # noqa: PLC0415

    if k > settings.max_factors_combinatorial:
        raise ValueError(
            f"_simplex_lattice: k={k} exceeds the SEC-19 cap of "
            f"{settings.max_factors_combinatorial}. "
            "Increase settings.max_factors_combinatorial if intentional."
        )
    n_points = math.comb(k + degree - 1, degree)
    if n_points > 1_000_000:
        raise ValueError(
            f"_simplex_lattice: the {{{k}, {degree}}} lattice has {n_points} points, "
            "more than the 1M cap. Reduce k or degree."
        )
    points = np.zeros((n_points, k))
    for row, parts in enumerate(itertools.combinations_with_replacement(range(k), degree)):
        np.add.at(points[row], list(parts), 1.0 / degree)
    return points


def _simplex_centroid(k: int, max_components: int | None = None) -> np.ndarray:
    """Generate a simplex-centroid design for *k* components.

    Includes:
    - k vertices (pure components)
    - k*(k-1)/2 binary midpoints
    - k*(k-1)*(k-2)/6 ternary centroids
    - ... up to the overall centroid (1/k, ..., 1/k)

    Parameters
    ----------
    k : int
        Number of mixture components.
    max_components : int or None
        Keep only the blends of at most this many components, plus the overall
        centroid. ``None`` keeps every blend: the full design.

    Returns
    -------
    np.ndarray
        Design matrix of shape (2^k - 1, k) for the full design.

    Raises
    ------
    ValueError
        If the full design is asked for with ``k`` above
        ``settings.max_factors_combinatorial`` (SEC-19 #268): it has ``2**k - 1``
        rows, and ``k=40`` would allocate ~1 TiB. A partial design is refused
        above 1,000,000 rows instead.
    """
    from process_improve.config import settings  # noqa: PLC0415

    sizes = list(range(1, k + 1))
    if max_components is not None and max_components < k - 1:
        sizes = [*range(1, max_components + 1), k]
        n_rows = sum(math.comb(k, r) for r in sizes)
        if n_rows > 1_000_000:
            raise ValueError(f"_simplex_centroid: {n_rows} rows exceed the 1M cap. Reduce k or max_components.")
    elif k > settings.max_factors_combinatorial:
        raise ValueError(
            f"_simplex_centroid: k={k} exceeds the SEC-19 cap of "
            f"{settings.max_factors_combinatorial}. A k={k} centroid design "
            f"has 2**{k} - 1 rows. Increase settings.max_factors_combinatorial "
            "if intentional."
        )
    points: list[list[float]] = []

    # Generate the non-empty subsets of {0, 1, ..., k-1} of the sizes kept
    for r in sizes:
        for subset in itertools.combinations(range(k), r):
            point = [0.0] * k
            proportion = 1.0 / r
            for idx in subset:
                point[idx] = proportion
            points.append(point)

    return np.array(points)


def _simplex_of_lower_bounds(
    factors: list[Factor], constraints: list[Constraint] | None, design: str
) -> tuple[np.ndarray, float]:
    """Return the lower bounds and ``1 - sum(low)``, the simplex a design built in L-pseudocomponents fills.

    A blend ``z`` of that simplex is ``low + (1 - sum(low)) z`` in the proportions.

    Raises
    ------
    ValueError
        If a factor is not a mixture component, the lower bounds leave no room to vary the blend, or an
        upper bound, a ``min_when_used`` or *constraints* make a region that is not that simplex.
    """
    if any(f.type != FactorType.mixture for f in factors):
        raise ValueError(f"{design} needs every factor to be a mixture component (type='mixture').")
    low = np.array([f.low or 0.0 for f in factors])
    span = 1.0 - low.sum()
    if span <= 1e-9:  # lower bounds that use up the whole blend leave one blend only
        raise ValueError(
            f"The lower bounds of the components sum to {low.sum():g}, which leaves no room to vary the blend: "
            f"{design[0].lower()}{design[1:]} needs them to sum to less than 1."
        )
    if reason := _cut_by(factors, constraints):
        raise ValueError(
            f"{design} covers the simplex, or the smaller simplex that lower bounds leave; "
            f"{reason} make another region. Use design_type='mixture', which builds a design inside it."
        )
    return low, float(span)


def _cut_by(factors: list[Factor], constraints: list[Constraint] | None) -> str | None:
    """Return what makes the region other than the simplex that the lower bounds leave; None when it is that simplex."""
    low = np.array([f.low or 0.0 for f in factors])
    span = 1.0 - low.sum()
    cut = [f.name for f, least in zip(factors, low, strict=True) if f.high is not None and f.high < least + span - 1e-9]
    if constraints:
        return "constraints"
    if cut:
        return f"the upper bounds of {cut}"
    return "min_when_used" if any(f.min_when_used is not None for f in factors) else None


def refuse_model_the_blends_cannot_fit(
    blends: np.ndarray,
    model_type: str,
    design: str,
    region: tuple[list[Factor], list[Constraint] | None] | None = None,
) -> tuple[str, np.ndarray, list[str]]:
    """Return the Scheffé model for ``model_type``, after checking that ``blends`` can estimate it.

    With the *region* the blends are from, its components and constraints, the blends need only
    estimate the columns of the model that the region leaves estimable: limits that hold a
    component, or the total of some, at one value cost the model a column or more whatever the
    design. ``design_type="mixture"`` judges its regions in the same way.

    Returns
    -------
    tuple[str, np.ndarray, list[str]]
        The model, the columns of :func:`scheffe_matrix` that the blends estimate, and the labels
        of the columns the region leaves inestimable.

    Raises
    ------
    ValueError
        If the blends' model matrix has a rank below the number of terms to estimate.
    """
    model = scheffe_model(model_type)
    columns = scheffe_matrix(blends, model)
    kept = np.arange(columns.shape[1])
    lost: list[str] = []
    rank = np.linalg.matrix_rank(columns)
    if rank < len(kept) and region is not None:
        kept, lost = _estimable_columns(region[0], candidate_blends(*region), model)
        rank = np.linalg.matrix_rank(columns[:, kept])
    if rank < len(kept):
        raise ValueError(
            f"The model matrix of the {len(blends)} blends has rank {rank}, fewer than the {len(kept)} terms "
            f"of the {model} model{' that the region can estimate' if lost else ''}, so "
            f"{design[0].lower()}{design[1:]} cannot estimate them all. "
            "Use a smaller model, or design_type='mixture', which sizes the design to the model."
        )
    return model, kept, lost


def simplex_centroid_design(
    factors: list[Factor], constraints: list[Constraint] | None = None, model_type: str = "interactions"
) -> tuple[np.ndarray, dict]:
    """Scheffé's (1963) simplex-centroid design: every blend of ``r`` components in equal proportions.

    With ``q`` components the design has ``2^q - 1`` blends: for each ``r`` from 1 to ``q`` and each
    set of ``r`` components, the blend with ``1 / r`` of each of them (Box and Draper 2007, Section
    16.6). It estimates every term of the Scheffé canonical polynomial, the ``x_i``, ``x_i x_j``,
    ``x_i x_j x_k``, up to the product of all ``q`` components, so it fits any Scheffé model up to the
    special cubic; ``design_type="mixture"`` keeps only the blends of at most three components that a
    special cubic model needs, plus the centroid. Lower bounds on the components make the region a
    smaller simplex, and the design is built in L-pseudocomponents, as for
    :func:`mixture_screening_design`.

    Parameters
    ----------
    factors : list[Factor]
        Two or more mixture components; the design has ``2^q - 1`` blends, so ``q`` is held to
        ``settings.max_factors_combinatorial``.
    constraints : list[Constraint] or None
        Must be empty: linear constraints are refused, with the reason.
    model_type : str
        The Scheffé model the design is checked against; a full cubic model needs the blends in
        thirds that this design does not have, and is refused.

    Returns
    -------
    tuple[np.ndarray, dict]
        The blends, in proportions, the pure blends first and the overall centroid last, and
        metadata (``method``, ``model_type``).

    References
    ----------
    Scheffé, H. (1963), "The simplex-centroid design for experiments with mixtures", Journal of the
    Royal Statistical Society B 25(2), 235-263.
    """
    from process_improve.config import settings  # noqa: PLC0415

    if len(factors) < 2:
        raise ValueError("A simplex-centroid design needs at least 2 components.")
    if len(factors) > settings.max_factors_combinatorial:
        raise ValueError(
            f"A simplex-centroid design of {len(factors)} components has 2^{len(factors)} - 1 = "
            f"{2 ** len(factors) - 1:,} blends; it takes at most {settings.max_factors_combinatorial} components "
            "(settings.max_factors_combinatorial). Use design_type='mixture', which sizes the design to the model."
        )
    low, span = _simplex_of_lower_bounds(factors, constraints, "A simplex-centroid design")
    blends = low + span * _simplex_centroid(len(factors))
    model, *_ = refuse_model_the_blends_cannot_fit(blends, model_type, "A simplex-centroid design")
    return blends, {"method": "simplex_centroid", "model_type": model}


def _checked_face_dimension(face_dimension: object, n_components: int) -> int:
    """Return *face_dimension* as an int, or raise if it is not a whole number from 0 to ``n_components - 1``.

    Raises
    ------
    ValueError
        If *face_dimension* is a bool, not a whole number, or outside that range.
    """
    try:
        whole = int(face_dimension)  # type: ignore[call-overload]
        fits = not isinstance(face_dimension, (bool, np.bool_)) and whole == face_dimension
    except (TypeError, ValueError, OverflowError):
        fits = False
    if not fits or not 0 <= whole < n_components:
        raise ValueError(
            f"face_dimension={face_dimension!r} is the largest dimension of the faces whose centroids the design "
            f"takes: a whole number from 0 (the vertices alone) to {n_components - 1}, the dimension of a region "
            f"of {n_components} components."
        )
    return whole


def extreme_vertices_design(
    factors: list[Factor],
    constraints: list[Constraint] | None = None,
    model_type: str = "interactions",
    face_dimension: int | None = None,
) -> tuple[np.ndarray, dict]:
    """McLean and Anderson's (1966) extreme-vertices design: the vertices, the facet centroids and the centroid.

    The component bounds and *constraints* cut the simplex to a polytope. The design takes every
    vertex of it, the centroid of each facet (a face of dimension ``q - 2``, on which one bound or
    constraint holds with equality), as the average of the vertices on that facet, and the overall
    centroid, the average of all the vertices (Box and Draper 2007, Section 17.4). ``design_type="mixture"``
    without a budget takes the edge midpoints in place of the facet centroids, the blends a
    quadratic Scheffé model's ``x_i x_j`` terms need.

    With *face_dimension*, the design takes the vertices and the centroids of every face of
    dimension 1 to *face_dimension* (edges, 2-faces, ...), each the average of the face's
    vertices (Piepel 1988). ``face_dimension=q - 1`` adds the overall centroid, the centroid of
    the whole region. Commercial software calls this design's ``face_dimension + 1`` its
    degree: its degree 1 is the vertices alone, and degree 2 adds the edge centroids. Piepel's
    programs number the faces as here, and add the overall centroid at every dimension.

    Parameters
    ----------
    factors : list[Factor]
        Mixture components; ``low`` and ``high`` are the component bounds as proportions.
    constraints : list[Constraint] or None
        Linear inequalities in the proportions, e.g. ``"x1 + x2 <= 0.7"``. A ``count_nonzero``
        limit, like a ``min_when_used``, makes a region in pieces with no single set of vertices,
        and is refused.
    model_type : str
        The Scheffé model the design is checked against.
    face_dimension : int or None
        The largest dimension of the faces whose centroids the design takes, from 0 (the vertices
        alone) to ``q - 1``. ``None`` takes McLean and Anderson's facet centroids and centroid.

    Returns
    -------
    tuple[np.ndarray, dict]
        The blends, in proportions, the vertices first, then the facet centroids, then the overall
        centroid, and metadata (``method``, ``model_type``, ``n_vertices``, ``n_facets``). With
        *face_dimension*, the vertices, then the face centroids by dimension, and
        ``n_faces_by_dimension``, the number of faces of each dimension from 1 to *face_dimension*,
        in place of ``n_facets``. For limits that hold a component, or the total of some, at one
        value, ``inestimable_columns`` names the columns of the model the region cannot estimate:
        those of the component held.

    Raises
    ------
    ValueError
        If the region is empty or one blend, has too many vertices to list, is in pieces, or its blends cannot
        estimate the model; if *face_dimension* is not a whole number from 0 to ``q - 1``, or its
        faces and the vertices are more than ``2 ** settings.max_factors_combinatorial``.

    References
    ----------
    McLean, R. A. and Anderson, V. L. (1966), "Extreme vertices design of mixture experiments",
    Technometrics 8(3), 447-454.

    Piepel, G. F. (1988), "Programs for generating extreme vertices and centroids of linearly
    constrained experimental regions", Journal of Quality Technology 20(2), 125-139.
    """
    from process_improve.config import settings  # noqa: PLC0415
    from process_improve.experiments._count_rules import count_rules, without_count_rules  # noqa: PLC0415
    from process_improve.experiments.designs_mixture_constrained import (  # noqa: PLC0415
        TooManyVertices,
        _centroids_by_dimension,
        _unique_rows,
        extreme_vertices,
        facets,
        mixture_inequalities,
    )

    if any(f.type != FactorType.mixture for f in factors):
        raise ValueError("An extreme-vertices design needs every factor to be a mixture component (type='mixture').")
    if len(factors) < 2:
        raise ValueError("An extreme-vertices design needs at least 2 components.")
    if face_dimension is not None:
        face_dimension = _checked_face_dimension(face_dimension, len(factors))
    if count_rules(constraints, factors) or any(f.min_when_used is not None for f in factors):
        raise ValueError(
            "A count_nonzero limit or a min_when_used makes a region in pieces, with no single set of vertices: "
            "an extreme-vertices design is for one polytope. Use design_type='mixture', which builds a design "
            "over the pieces."
        )
    a_mat, b_vec = mixture_inequalities(factors, without_count_rules(constraints))
    try:
        vertices = extreme_vertices(a_mat, b_vec)
    except TooManyVertices as error:
        raise ValueError(
            f"{error} An extreme-vertices design takes every vertex: use design_type='mixture' with a budget."
        ) from error
    if len(vertices) == 0:
        raise ValueError("No mixture satisfies all the constraints; check them for conflicts.")
    if len(vertices) == 1:
        raise ValueError(
            f"The bounds and constraints leave one blend only, {vertices[0].round(6).tolist()}, so there is no room "
            "to vary it: an extreme-vertices design needs a region of more than one blend."
        )
    q = len(factors)
    active = np.abs(vertices @ a_mat.T - b_vec) <= 1e-9
    if face_dimension is not None:
        most = 2**settings.max_factors_combinatorial
        by_dimension = _centroids_by_dimension(vertices, active, a_mat, face_dimension, most)
        blends = _unique_rows(np.vstack([vertices, *by_dimension]))
        design = f"An extreme-vertices design of face_dimension={face_dimension}"
        model, _, lost = refuse_model_the_blends_cannot_fit(blends, model_type, design, (factors, constraints))
        return blends, {
            "method": "extreme_vertices_face_centroids_by_dimension",
            "face_dimension": face_dimension,
            "model_type": model,
            "n_vertices": len(vertices),
            "n_faces_by_dimension": [len(centroids) for centroids in by_dimension],
            "constraints": [c.expression for c in constraints or []],
            "constraints_enforced": True,
            **({"inestimable_columns": lost} if lost else {}),
        }
    middles = _unique_rows(np.array([vertices[on].mean(axis=0) for on in facets(active, a_mat)]).reshape(-1, q))
    # With two components a facet is a single vertex: only the centroids that are not vertices are new blends.
    middles = middles[~(np.abs(middles[:, None] - vertices[None]).max(axis=2) <= 1e-9).any(axis=1)]
    blends = _unique_rows(np.vstack([vertices, middles, vertices.mean(axis=0, keepdims=True)]))
    model, _, lost = refuse_model_the_blends_cannot_fit(
        blends, model_type, "An extreme-vertices design", (factors, constraints)
    )
    return blends, {
        "method": "extreme_vertices_facet_centroids",
        "model_type": model,
        "n_vertices": len(vertices),
        "n_facets": len(middles),
        "constraints": [c.expression for c in constraints or []],
        "constraints_enforced": True,
        **({"inestimable_columns": lost} if lost else {}),
    }


#: The fewest components a screening design is for; with two, each end-effect blend is a pure blend.
_SCREENING_MIN_COMPONENTS = 3


def mixture_screening_design(
    factors: list[Factor],
    constraints: list[Constraint] | None = None,
    budget: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """Screen the components of a mixture: Snee and Marquardt's (1976) screening designs.

    On the simplex, with ``q`` components, the design has ``3q + 1`` blends: the ``q`` pure blends, the ``q`` axial
    check blends midway between the centroid and each pure blend (``(q + 1) / 2q`` of one component
    and ``1 / 2q`` of each other), the overall centroid, and the ``q`` end-effect blends, each leaving
    one component out and giving the others ``1 / (q - 1)``. Four of the blends lie on each component's
    Cox direction through the centroid (the line on which the other components keep equal proportions):
    its end effect, the centroid, its axial check blend and its pure blend. The linear Scheffé model then
    has ``2q + 1`` degrees of freedom to spare, which show curvature along the directions, and
    ``analysis_type="effects"`` reports each component's effect over its whole range, from left out to
    pure, with its standard error. (Under lower bounds the Cox direction in the proportions leaves the
    region part of the way, and ``effect_range`` gives the span. ``effect_direction="piepel"`` reads the
    effect along the Cox direction in the pseudocomponents, over the component's whole range.)

    Lower bounds on the components make the region a smaller simplex, and the design is built in
    L-pseudocomponents: a blend ``z`` becomes ``low + (1 - sum(low)) z``.

    An upper bound that cuts that simplex, or *constraints*, make another region. One that is a simplex
    itself, with as many vertices as components (upper bounds can leave an inverted one, and a constraint
    can be a lower bound), takes the ``3q + 1`` blends in that simplex's own coordinates. A region with
    more vertices than components is not a simplex. The design is then the paper's extreme-vertices
    screening design (its section 5): the
    distinct vertices of the region whose ``X'X`` has the largest determinant for the linear Scheffé
    model, and their centroid, which checks for curvature. It has *budget* runs, and ``q + 10``
    without one, the paper's rule of thumb; a region with fewer vertices gives them all. The centroid
    is that of the design's vertices, so it is the reference blend the effects are read through. The
    metadata carries the two statistics the paper judges such a design by, over the region's vertices,
    where the prediction variance of a linear model is largest: ``max_prediction_variance`` in units of
    the error variance (the paper looks for 1.0 or less) and ``g_efficiency`` in percent, ``100 q``
    over the runs times that variance (50 or more).

    Parameters
    ----------
    factors : list[Factor]
        Three or more mixture components.
    constraints : list[Constraint] or None
        Linear inequalities in the proportions, e.g. ``"x1 + x2 <= 0.7"``. A ``count_nonzero`` limit,
        like a ``min_when_used``, makes a region in pieces, and is refused.
    budget : int or None
        The runs of the design for a region that upper bounds or constraints cut: ``q + 2`` or more,
        the centroid and one vertex more than the model has coefficients. None gives ``q + 10``. The
        simplex design has ``3q + 1`` runs whatever the budget.
    random_state : int, np.random.Generator or None
        Seeds the starts of the search for the vertices of a cut region. The simplex design uses none.

    Returns
    -------
    tuple[np.ndarray, dict]
        The blends, in proportions, and metadata. The simplex design's blends are in the order above
        (``method="simplex_screening"``). The blends for a cut region that is not a simplex are its
        chosen vertices, then the centroid
        (``method="extreme_vertices_screening"``, with ``n_vertices``, the vertices the region has,
        ``vertices_sampled``, ``max_prediction_variance`` and ``g_efficiency``). For limits that
        hold a component, or the total of some, at one value, ``inestimable_columns`` names the
        components whose coefficients the region cannot estimate, the held component among them, and
        the design is that of the others: ``q`` above is then their number.

    Raises
    ------
    ValueError
        For fewer than three components, a factor that is not a mixture component, a region that is
        empty, one blend or in pieces, one whose limits leave fewer than three components free to
        vary, or a budget below ``q + 2`` for a cut region.

    References
    ----------
    Snee, R. D. and Marquardt, D. W. (1976), "Screening concepts and designs for experiments with
    mixtures", Technometrics 18(1), 19-29.
    """
    q = len(factors)
    if q < _SCREENING_MIN_COMPONENTS and all(f.type == FactorType.mixture for f in factors):
        raise ValueError(
            f"A mixture screening design is for 3 components or more; got {q}. With 2 components each end-effect "
            "blend is a pure blend: use design_type='mixture'."
        )
    in_pieces = any(f.min_when_used is not None for f in factors) or count_rules(constraints, factors)
    if _cut_by(factors, constraints) and not in_pieces and all(f.type == FactorType.mixture for f in factors):
        return _vertex_screening_design(factors, constraints, budget, check_random_state(random_state))
    low, span = _simplex_of_lower_bounds(factors, constraints, "A mixture screening design")
    return low + span * _simplex_screening_blends(q), {"method": "simplex_screening", "model_type": "scheffe_linear"}


def _simplex_screening_blends(q: int) -> np.ndarray:
    """Return the ``3q + 1`` blends of the simplex screening design, in the coordinates of the simplex's vertices."""
    eye = np.eye(q)
    return np.vstack([eye, (eye * q + 1.0) / (2.0 * q), np.full((1, q), 1.0 / q), (1.0 - eye) / (q - 1.0)])


#: The runs beyond one per component of an extreme-vertices screening design: Snee and Marquardt's rule of thumb.
_SCREENING_EXTRA_RUNS = 10
#: Random starts of the exchange that chooses the vertices of a screening design: the fewest, the most, and the
#: points times chosen points that all the starts together work through. The search has many local optima within
#: about 1% of each other in the criterion, and more starts find the better ones.
_SCREENING_STARTS = (10, 200)
_SCREENING_WORK = 600_000


def _vertex_screening_design(
    factors: list[Factor], constraints: list[Constraint] | None, budget: int | None, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    """Snee and Marquardt's extreme-vertices screening design: see :func:`mixture_screening_design`."""
    from process_improve.experiments.designs_mixture_constrained import (  # noqa: PLC0415
        TooManyVertices,
        extreme_vertices,
        mixture_inequalities,
        sampled_vertices,
    )

    q = len(factors)
    a_mat, b_vec = mixture_inequalities(factors, constraints)
    try:
        vertices, sampled = extreme_vertices(a_mat, b_vec), False
    except TooManyVertices:  # too many to list: the vertices that linear programs reach
        vertices, sampled = sampled_vertices(a_mat, b_vec), True
    if len(vertices) == 0:
        raise ValueError("No mixture satisfies all the constraints; check them for conflicts.")
    if len(vertices) == 1:
        raise ValueError(
            f"The bounds and constraints leave one blend only, {vertices[0].round(6).tolist()}, so there is no room "
            "to vary it: a mixture screening design needs a region of more than one blend."
        )
    _, kept, lost = refuse_model_the_blends_cannot_fit(
        vertices, "scheffe_linear", "A mixture screening design", (factors, constraints)
    )
    region: dict = {"constraints": [c.expression for c in constraints or []], "constraints_enforced": True}
    points = vertices
    if lost:  # a component, or a total of some, is held at one value: the design is that of the others
        region["inestimable_columns"] = lost
        q, points = len(kept), vertices[:, kept]
        if q < _SCREENING_MIN_COMPONENTS:
            raise ValueError(
                f"A mixture screening design is for 3 components or more, and the limits leave {q} of the "
                f"{len(factors)} free to vary: {', '.join(lost)} cannot be told from the others. Remove a component "
                "that is held at one value, and give the others as fractions of what it leaves; use "
                "design_type='mixture' for two components."
            )
    if len(vertices) == q:  # the region is a simplex itself: the simplex design, in its own coordinates
        blends = _simplex_screening_blends(q) @ vertices
        return blends, {"method": "simplex_screening", "model_type": "scheffe_linear", **region}
    n_runs = q + _SCREENING_EXTRA_RUNS if budget is None else budget
    if n_runs < q + 2:
        raise ValueError(
            f"A mixture screening design of a region that upper bounds or constraints cut needs {q + 2} runs or "
            f"more for {q} components: the centroid, and one vertex more than the linear model has coefficients, "
            f"which leaves a check of its fit; got budget={budget}."
        )
    chosen = vertices[_distinct_d_optimal(points, min(n_runs - 1, len(vertices)), rng)]
    blends = np.vstack([chosen, chosen.mean(axis=0, keepdims=True)])
    refuse_model_the_blends_cannot_fit(
        blends, "scheffe_linear", "A mixture screening design", (factors, constraints) if lost else None
    )
    rows = blends[:, kept] if lost else blends
    variance = float(np.einsum("ij,jk,ik->i", points, np.linalg.inv(rows.T @ rows), points).max())
    return blends, {
        "method": "extreme_vertices_screening",
        "model_type": "scheffe_linear",
        "n_vertices": len(vertices),
        "vertices_sampled": sampled,
        "max_prediction_variance": variance,
        "g_efficiency": 100.0 * q / (len(blends) * variance),
        **region,
    }


def _distinct_d_optimal(points: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return the rows of the ``n`` distinct *points* whose ``X'X`` has the largest determinant, in order.

    Fedorov's (1972) exchange over subsets that hold no point twice. At each step the swap of a chosen
    point for one not chosen that raises the determinant most is made, until none raises it; the best
    of 10 to 200 random starts is kept, fewer for a larger problem. A small ridge keeps a start whose ``X'X`` is
    singular usable: the swaps that raise its rank are then the ones that gain most. A swap is kept only
    when the determinant, worked out again, is larger, so the search ends however thin the region is.
    """
    if n == len(points):
        return np.arange(n)
    ridge = 1e-10 * np.eye(points.shape[1])

    def information(rows: np.ndarray) -> np.ndarray:
        gram = points[rows].T @ points[rows]
        return gram + np.trace(gram) * ridge

    best, best_value = np.empty(0, dtype=int), -np.inf
    for _ in range(int(np.clip(_SCREENING_WORK // (len(points) * n), *_SCREENING_STARTS))):
        rows = rng.choice(len(points), n, replace=False)
        value = float(np.linalg.slogdet(information(rows))[1])
        while True:
            inverse = np.linalg.inv(information(rows))
            leverage = np.einsum("ij,jk,ik->i", points, inverse, points)
            shared = points[rows] @ inverse @ points.T
            # The determinant grows by the factor 1 + gain when chosen point i gives way to point j.
            gain = leverage - (leverage[rows, None] * leverage - shared**2) - leverage[rows, None]
            gain[:, rows] = -np.inf
            i, j = np.unravel_index(_first_of_best(np.arange(gain.size), gain.ravel()), gain.shape)
            swapped = rows.copy()
            swapped[i] = j
            swapped_value = float(np.linalg.slogdet(information(swapped))[1])
            # In a thin region the gain is rounding: only a determinant that did grow keeps the search going.
            if not (gain[i, j] > 1e-9 and swapped_value > value):
                break
            rows, value = swapped, swapped_value
        if _improves(value, best_value):  # of starts that tie to within rounding, the first (#1169)
            best, best_value = np.sort(rows), value
    return best
