"""The exact region average of the prediction variance over a mixture or a constrained region (#1568).

Every exact value here is checked against a reference worked another way than the code works it:

- the closed form of a monomial's average over a simplex (the Dirichlet moments), used directly
  on the whole simplex and, through :func:`monomial_average`, on any simplex given by its corners;
- a region with upper bounds as the simplex less its corners, each corner a small simplex;
- the moments of a process factor, uniform on its coded range, and of a categorical factor's
  levels, each as likely as the others.

The model's columns are written out in each test, so nothing of the reference comes from the code.
"""

from __future__ import annotations

import ast
import itertools
import math
import types

import numpy as np
import pandas as pd
import patsy
import pytest

from process_improve.experiments import evaluate as evaluate_module
from process_improve.experiments import evaluate_design, generate_design
from process_improve.experiments._polytope_quadrature import _compositions, box_rule, grundmann_moeller, polytope_rule
from process_improve.experiments.factor import Factor
from process_improve.experiments.region import DesignRegion

# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------


def simplex_moment(powers: tuple[int, ...]) -> float:
    """Average of ``x1^a1 ... xq^aq`` over the simplex of ``q`` proportions: ``(q-1)! a1! ... aq! / (q-1+sum a)!``."""
    q = len(powers)
    return math.factorial(q - 1) * math.prod(math.factorial(a) for a in powers) / math.factorial(q - 1 + sum(powers))


def monomial_average(corners: np.ndarray, powers: tuple[int, ...]) -> float:
    """Average of ``x1^p1 ... xk^pk`` over the simplex with these corners (one a row), exactly.

    A point is ``x = sum_i w_i corner_i`` with the weights ``w`` uniform on the simplex, so the
    monomial is a polynomial in ``w``: the product of ``(sum_i w_i corner_ik)^pk``. It is
    multiplied out term by term, and each term takes :func:`simplex_moment`.
    """
    n_corners = len(corners)
    polynomial = {(0,) * n_corners: 1.0}  # powers of the weights -> coefficient
    for k, power in enumerate(powers):
        for _ in range(power):
            product: dict[tuple[int, ...], float] = {}
            for exponents, coefficient in polynomial.items():
                for i in range(n_corners):
                    raised = (*exponents[:i], exponents[i] + 1, *exponents[i + 1 :])
                    product[raised] = product.get(raised, 0.0) + coefficient * corners[i, k]
            polynomial = product
    return sum(coefficient * simplex_moment(exponents) for exponents, coefficient in polynomial.items())


def monomials(k: int, degree: int) -> list[tuple[int, ...]]:
    """Every monomial of exactly this degree in ``k`` variables, as its powers."""
    return [tuple(powers) for powers in _compositions(degree, k)]


def scheffe_quadratic_rows(x: np.ndarray) -> np.ndarray:
    """Return the Scheffe quadratic model's columns: each component, then each product of two."""
    pairs = itertools.combinations(range(x.shape[1]), 2)
    return np.column_stack([x, *(x[:, i] * x[:, j] for i, j in pairs)])


def scheffe_quadratic_powers(q: int) -> list[tuple[int, ...]]:
    """Return the powers of the components in each column of :func:`scheffe_quadratic_rows`."""
    linear = [tuple(int(i == j) for j in range(q)) for i in range(q)]
    products = [tuple(int(j in pair) for j in range(q)) for pair in itertools.combinations(range(q), 2)]
    return linear + products


def moment_matrix(powers: list[tuple[int, ...]], average) -> np.ndarray:
    """Return the matrix of ``average(column_i x column_j)`` for columns that are monomials with these powers."""
    return np.array([[average(tuple(a + b for a, b in zip(p, r, strict=True))) for r in powers] for p in powers])


def components(names: str, low: float = 0.0, high: float = 1.0) -> list[Factor]:
    return [Factor(name=name, type="mixture", low=low, high=high) for name in names]


LATTICE = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [1 / 3, 1 / 3, 1 / 3]]
)


def exact_average(design: pd.DataFrame, **options) -> dict:
    return evaluate_design(design, metric="average_prediction_variance", integration="exact", **options)


# ---------------------------------------------------------------------------
# The rule on a simplex
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("total", "parts"), [(0, 3), (1, 1), (3, 2), (4, 4)])
def test_the_compositions_are_every_ordered_sum(total, parts):
    found = [tuple(c) for c in _compositions(total, parts)]
    assert len(found) == len(set(found)) == math.comb(total + parts - 1, parts - 1)
    assert all(sum(c) == total and min(c) >= 0 and len(c) == parts for c in found)


@pytest.mark.parametrize("dimension", [1, 2, 3, 5])
@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5])
def test_the_simplex_rule_is_exact_to_its_degree_and_no_further(dimension, index):
    points, weights = grundmann_moeller(dimension, index)
    assert points.sum(axis=1) == pytest.approx(1.0, abs=1e-14)
    assert points.min() > 0
    for degree in range(2 * index + 2):
        for powers in monomials(dimension + 1, degree):
            found = float((weights * np.prod(points ** np.array(powers), axis=1)).sum())
            assert found == pytest.approx(simplex_moment(powers), rel=1e-11), powers
    one_above = (2 * index + 2, *[0] * dimension)
    missed = float((weights * points[:, 0] ** one_above[0]).sum())
    assert abs(missed / simplex_moment(one_above) - 1) > 1e-7  # rounding is near 1e-14


def test_the_simplex_rule_of_index_zero_is_the_centroid():
    points, weights = grundmann_moeller(2, 0)
    assert points == pytest.approx(np.full((1, 3), 1 / 3))
    assert weights == pytest.approx([1.0])


# ---------------------------------------------------------------------------
# The rule on a polytope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dimension", [2, 3, 4, 5])
def test_a_cube_cut_into_simplices_has_the_cubes_moments(dimension):
    """The corners of a cube lie on one sphere, the case a Delaunay triangulation finds hardest."""
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=dimension)))
    points, weights = polytope_rule(corners, 4, 10**6)
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert points.min() > 0
    assert points.max() < 1
    for powers in [(9, *[0] * (dimension - 1)), (3, 3, *[1] * (dimension - 2)), (4, 5, *[0] * (dimension - 2))]:
        found = float((weights * np.prod(points ** np.array(powers), axis=1)).sum())
        assert found == pytest.approx(math.prod(1 / (p + 1) for p in powers), rel=1e-10), powers


@pytest.mark.parametrize(("q", "upper"), [(3, 0.6), (3, 0.5), (4, 0.6), (5, 0.7)])
def test_a_mixture_with_upper_bounds_is_the_simplex_less_its_corners(q, upper):
    """Components of at most ``upper`` (a half or more): the corners cut off are small simplices that do not meet."""
    region = DesignRegion(components("ABCDE"[:q], high=upper))
    points, weights = region.quadrature(4, 10**6)
    assert region.feasible(points).all()
    corner_volume = (1 - upper) ** (q - 1)
    left = 1 - q * corner_volume

    def average(powers):
        corners_part = 0.0
        for i in range(q):
            corner = upper * np.eye(q)[i] + (1 - upper) * np.eye(q)  # component i at `upper` or more
            corners_part += corner_volume * monomial_average(corner, powers)
        return (simplex_moment(powers) - corners_part) / left

    for powers in [(1, *[0] * (q - 1)), (2, 2, *[0] * (q - 2)), (4, 3, 2, *[0] * (q - 3)), (0, 0, 9, *[0] * (q - 3))]:
        found = float((weights * np.prod(points ** np.array(powers), axis=1)).sum())
        assert found == pytest.approx(average(powers), rel=1e-10), powers


def test_a_polytope_in_a_plane_is_integrated_in_that_plane():
    """A triangle of blends in three components lies in the plane where they add up to 1."""
    corners = np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    points, weights = polytope_rule(corners, 3, 10**6)
    assert points.sum(axis=1) == pytest.approx(1.0, abs=1e-14)
    for powers in [(1, 0, 0), (2, 1, 0), (3, 2, 2)]:
        found = float((weights * np.prod(points ** np.array(powers), axis=1)).sum())
        assert found == pytest.approx(monomial_average(corners, powers), rel=1e-12)


def test_a_segment_and_a_single_point():
    points, weights = polytope_rule(np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]), 2, 100)  # three blends on a line
    assert float((weights * points[:, 0] ** 4).sum()) == pytest.approx(1 / 5, rel=1e-13)
    points, weights = polytope_rule(np.array([[0.2, 0.8], [0.2, 0.8]]), 4, 100)
    assert points == pytest.approx(np.array([[0.2, 0.8]]))
    assert weights == pytest.approx([1.0])


def test_a_simplex_of_many_dimensions_needs_no_triangulation():
    points, weights = polytope_rule(np.eye(10), 2, 10**6)
    assert float((weights * points[:, 0] ** 2 * points[:, 9] ** 3).sum()) == pytest.approx(
        simplex_moment((2, 0, 0, 0, 0, 0, 0, 0, 0, 3)), rel=1e-11
    )


def test_no_rule_without_vertices_past_the_points_allowed_or_in_too_many_dimensions():
    square = np.array(list(itertools.product([0.0, 1.0], repeat=2)))
    assert polytope_rule(np.empty((0, 3)), 4, 100) is None
    assert polytope_rule(square, 4, 69) is None  # two triangles of 35 points each
    assert polytope_rule(square, 4, 70) is not None
    assert polytope_rule(np.vstack([square, [[0.5, 1.5]]]), 4, 70) is None  # at least three triangles
    assert polytope_rule(np.array(list(itertools.product([0.0, 1.0], repeat=7))), 0, 10**9) is None


def test_points_that_cannot_be_triangulated_give_no_rule(monkeypatch):
    """Simplices whose volumes do not add up to the hull's are not used."""
    square = np.array(list(itertools.product([0.0, 1.0], repeat=2)))

    class OneTriangle:
        def __init__(self, _points):
            self.simplices = np.array([[0, 1, 2]])

    monkeypatch.setattr("process_improve.experiments._polytope_quadrature.Delaunay", OneTriangle)
    assert polytope_rule(square, 2, 10**6) is None


def test_a_failed_triangulation_gives_no_rule(monkeypatch):
    from scipy.spatial import QhullError

    def fails(_points):
        raise QhullError("no triangulation")

    monkeypatch.setattr("process_improve.experiments._polytope_quadrature.Delaunay", fails)
    assert polytope_rule(np.array(list(itertools.product([0.0, 1.0], repeat=2))), 2, 10**6) is None


def test_the_rule_on_a_box():
    points, weights = box_rule(2, 4, 25)
    assert weights.sum() == pytest.approx(1.0, abs=1e-14)
    assert float((weights * points[:, 0] ** 8 * points[:, 1] ** 6).sum()) == pytest.approx(1 / 9 / 7, rel=1e-12)
    assert abs(float((weights * points[:, 0] ** 10).sum()) * 11 - 1) > 1e-4  # one even degree past its nine
    assert box_rule(2, 4, 24) is None
    points, weights = box_rule(0, 4, 1)
    assert points.shape == (1, 0)
    assert weights == pytest.approx([1.0])


# ---------------------------------------------------------------------------
# The rule of a region
# ---------------------------------------------------------------------------


def test_a_constrained_box_is_integrated_over_what_the_constraint_leaves():
    """The docstring example of ``centroid``: ``A + B >= 1`` leaves the triangle with centroid (2/3, 2/3)."""
    factors = [Factor(name="A", low=-1, high=1), Factor(name="B", low=-1, high=1)]
    region = DesignRegion(factors, ["A + B >= 1"])
    points, weights = region.quadrature(4, 10**6)
    assert region.feasible(points).all()
    assert weights @ points == pytest.approx([2 / 3, 2 / 3], abs=1e-13)
    triangle = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert float((weights * points[:, 0] ** 3 * points[:, 1] ** 4).sum()) == pytest.approx(
        monomial_average(triangle, (3, 4)), rel=1e-12
    )


def test_a_box_in_actual_units_is_integrated_in_coded_units():
    factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    points, weights = DesignRegion(factors).quadrature(4, 10**6)
    assert len(points) == 25
    assert float((weights * points[:, 0] ** 2 * points[:, 1] ** 4).sum()) == pytest.approx(1 / 3 / 5, rel=1e-13)
    cut = DesignRegion(factors, ["T <= 150"])  # coded T from -1 to 0
    points, weights = cut.quadrature(4, 10**6)
    assert weights @ points == pytest.approx([-0.5, 0.0], abs=1e-13)


def test_a_mixture_process_region_is_each_blend_at_each_setting():
    factors = [*components("ABC", high=0.7), Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
    region = DesignRegion(factors, ["T + 20*P <= 280"])
    points, weights = region.quadrature(4, 10**6)
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert region.feasible(points).all()
    blends, blend_weights = DesignRegion(factors[:3]).quadrature(4, 10**6)
    settings, setting_weights = DesignRegion(factors[3:], ["T + 20*P <= 280"]).quadrature(4, 10**6)
    assert len(points) == len(blends) * len(settings)
    found = float((weights * points[:, 0] ** 2 * points[:, 2] * points[:, 3] ** 3 * points[:, 4]).sum())
    separately = float((blend_weights * blends[:, 0] ** 2 * blends[:, 2]).sum()) * float(
        (setting_weights * settings[:, 0] ** 3 * settings[:, 1]).sum()
    )
    assert found == pytest.approx(separately, rel=1e-11)


@pytest.mark.parametrize(
    "region",
    [
        DesignRegion([Factor(name="A", low=0, high=1), Factor(name="B", low=0, high=1)], ["A * B <= 0.5"]),
        DesignRegion([Factor(name="A", low=0, high=10, min_when_used=2), Factor(name="B", low=0, high=1)]),
        DesignRegion(
            [Factor(name="A", low=0, high=1), Factor(name="K", type="categorical", levels=["a", "b"])],
            ["not (K == 'a' and A > 0.5)"],
        ),
        DesignRegion(components("ABCD"), ["count_nonzero(A, B, C, D) <= 3"]),
        DesignRegion([Factor(name="A", low=0, high=1), Factor(name="B", low=0, high=1)], ["A + B >= 3"]),
        DesignRegion(
            [*components("ABC"), Factor(name="T", low=0, high=1), Factor(name="P", low=0, high=1)], ["T*P <= 0.5"]
        ),
    ],
    ids=["curved", "left out", "rule on a level", "count rule", "empty", "curved process part"],
)
def test_a_region_that_is_no_polytope_has_no_rule(region):
    assert region.quadrature(4, 10**6) is None


def test_a_region_with_more_points_than_allowed_has_no_rule():
    region = DesignRegion([*components("ABC"), Factor(name="T", low=0, high=1)])
    assert region.quadrature(4, 35 * 5) is not None
    assert region.quadrature(4, 35 * 5 - 1) is None
    assert region.quadrature(4, 34) is None


def test_a_mixture_with_too_many_vertices_to_list_has_no_rule(monkeypatch):
    monkeypatch.setattr("process_improve.experiments.designs_mixture_constrained.MAX_VERTEX_SUBSETS", 2)
    assert DesignRegion(components("ABCD", high=0.6)).quadrature(4, 10**6) is None


# ---------------------------------------------------------------------------
# The exact average of the prediction variance
# ---------------------------------------------------------------------------


def test_the_scheffe_quadratic_on_the_simplex_has_the_closed_form():
    """``trace((X'X)^-1 W)`` with ``W`` from the moments of the simplex, for the lattice with its centroid."""
    design = pd.DataFrame(LATTICE, columns=list("ABC"))
    rows = scheffe_quadratic_rows(LATTICE)
    moments = moment_matrix(scheffe_quadratic_powers(3), simplex_moment)
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moments))
    found = exact_average(design, model="quadratic", region=DesignRegion(components("ABC")))
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-12)
    assert "notes" not in found


def test_a_design_made_by_the_package_carries_its_region():
    design = generate_design(components("ABC"), design_type="mixture", model_type="quadratic")
    rows = scheffe_quadratic_rows(design.design[list("ABC")].to_numpy())
    moments = moment_matrix(scheffe_quadratic_powers(3), simplex_moment)
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moments))
    assert exact_average(design, model="quadratic")["average_prediction_variance"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(("q", "upper"), [(3, 0.6), (4, 0.7)])
def test_the_scheffe_quadratic_with_upper_bounds_has_the_closed_form(q, upper):
    names = "ABCD"[:q]
    factors = components(names, high=upper)
    design = generate_design(factors, design_type="mixture", model_type="quadratic", budget=3 * q, random_state=1)
    rows = scheffe_quadratic_rows(design.design[list(names)].to_numpy())
    corner_volume = (1 - upper) ** (q - 1)

    def average(powers):
        corners = sum(
            corner_volume * monomial_average(upper * np.eye(q)[i] + (1 - upper) * np.eye(q), powers) for i in range(q)
        )
        return (simplex_moment(powers) - corners) / (1 - q * corner_volume)

    moments = moment_matrix(scheffe_quadratic_powers(q), average)
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moments))
    found = exact_average(design, model="quadratic")
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-10)
    sampled = evaluate_design(design, model="quadratic", metric="average_prediction_variance")
    assert sampled["average_prediction_variance"] == pytest.approx(expected, rel=0.01)


def test_lower_bounds_leave_a_smaller_simplex():
    factors = [Factor(name=n, type="mixture", low=low, high=1) for n, low in zip("ABC", (0.1, 0.2, 0.3), strict=True)]
    corners = np.array([[0.5, 0.2, 0.3], [0.1, 0.6, 0.3], [0.1, 0.2, 0.7]])
    blends = np.vstack([corners, (corners[[0, 0, 1]] + corners[[1, 2, 2]]) / 2])
    rows = scheffe_quadratic_rows(blends)
    moments = moment_matrix(scheffe_quadratic_powers(3), lambda powers: monomial_average(corners, powers))
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moments))
    found = exact_average(pd.DataFrame(blends, columns=list("ABC")), model="quadratic", region=DesignRegion(factors))
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-11)


def test_the_issues_mixture_with_a_three_level_factor():
    """The six-blend lattice at each of three levels: 37/90, where the sample gives 0.4107 to 0.4112 (#1568).

    The model is each component at each level, and the three products of two components. A
    column for a level is that level's indicator, so its moments are the simplex's times the
    chance of the level, 1/3.
    """
    lattice = LATTICE[:6]
    design = pd.DataFrame(np.repeat(lattice, 3, axis=0), columns=list("ABC")).assign(K=np.tile(["a", "b", "c"], 6))
    region = DesignRegion([*components("ABC"), Factor(name="K", type="categorical", levels=["a", "b", "c"])])
    found = exact_average(design, model="quadratic", region=region)
    assert found["average_prediction_variance"] == pytest.approx(37 / 90, abs=1e-12)
    assert "notes" not in found

    blends, levels = design[list("ABC")].to_numpy(), design["K"].to_numpy()
    at_level = [(component, level) for component in range(3) for level in "abc"]
    rows = np.column_stack(
        [
            *(blends[:, component] * (levels == level) for component, level in at_level),
            scheffe_quadratic_rows(blends)[:, 3:],
        ]
    )
    powers = [scheffe_quadratic_powers(3)[component] for component, _ in at_level] + scheffe_quadratic_powers(3)[3:]
    column_level = [level for _, level in at_level] + [None] * 3
    moments = np.empty((12, 12))
    for a, b in itertools.product(range(12), repeat=2):
        both = {column_level[a], column_level[b]} - {None}
        chance = 0.0 if len(both) == 2 else (1 / 3 if both else 1.0)
        moments[a, b] = chance * simplex_moment(tuple(p + r for p, r in zip(powers[a], powers[b], strict=True)))
    assert float(np.trace(np.linalg.inv(rows.T @ rows) @ moments)) == pytest.approx(37 / 90, abs=1e-12)


def test_a_mixture_process_design_has_the_closed_form():
    """A blend and a process factor ``T``: the moments are the simplex's times those of ``T``, uniform on [-1, 1].

    The model is the Scheffe quadratic, each component times ``T``, and ``T`` squared.
    """
    factors = [*components("ABC"), Factor(name="T", low=100, high=200)]
    design = generate_design(factors, budget=16, model_type="quadratic", random_state=0)
    assert design.metadata["formula"] == "-1 + A + B + C + A:B + A:C + B:C + A:T + B:T + C:T + I(T ** 2)"
    found = exact_average(design)
    assert "notes" not in found

    blends = design.design[list("ABC")].to_numpy()
    coded = design.design["T"].to_numpy()  # the design holds a process factor in coded units
    rows = np.column_stack([scheffe_quadratic_rows(blends), blends * coded[:, None], coded**2])
    blend_powers = [*scheffe_quadratic_powers(3), *scheffe_quadratic_powers(3)[:3], (0, 0, 0)]
    process_power = [0] * 6 + [1] * 3 + [2]
    of_the_factor = {0: 1.0, 1: 0.0, 2: 1 / 3, 3: 0.0, 4: 1 / 5}  # the average of T^k over [-1, 1]
    moments = np.array(
        [
            [
                of_the_factor[process_power[a] + process_power[b]]
                * simplex_moment(tuple(p + r for p, r in zip(blend_powers[a], blend_powers[b], strict=True)))
                for b in range(10)
            ]
            for a in range(10)
        ]
    )
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moments))
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-11)


def test_a_constrained_box_has_the_closed_form():
    """Main effects of two factors over the triangle ``A + B >= 1``, from the moments of that triangle."""
    factors = [Factor(name="A", low=-1, high=1), Factor(name="B", low=-1, high=1)]
    runs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
    triangle = runs[:3]
    rows = np.column_stack([np.ones(4), runs])
    moments = moment_matrix([(0, 0), (1, 0), (0, 1)], lambda powers: monomial_average(triangle, powers))
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moments))
    found = exact_average(
        pd.DataFrame(runs, columns=["A", "B"]), model="main_effects", region=DesignRegion(factors, ["A + B >= 1"])
    )
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-12)


def test_a_numeric_factor_outside_the_region_takes_its_values_in_the_design():
    """As the sample does: ``z`` is at -1 or 1 with equal weight, so ``z^2`` averages 1."""
    design = pd.DataFrame(np.vstack([LATTICE[:3], LATTICE[:3]]), columns=list("ABC")).assign(z=[-1.0] * 3 + [1.0] * 3)
    found = exact_average(design, model="0 + A + B + C + A:z + B:z + C:z", region=DesignRegion(components("ABC")))
    # each of the six columns has two runs at 1 or -1 and the columns are orthogonal: (X'X)^-1 = I / 2.
    # trace(W) = E[A^2] + E[B^2] + E[C^2], once for the components and once for their products with z.
    assert found["average_prediction_variance"] == pytest.approx(6 * simplex_moment((2, 0, 0)) / 2, rel=1e-12)


# ---------------------------------------------------------------------------
# When the average is not exact, it is sampled and a note says why
# ---------------------------------------------------------------------------


def sampled_average(design: pd.DataFrame, **options) -> float:
    return evaluate_design(design, metric="average_prediction_variance", **options)["average_prediction_variance"]


def test_a_model_of_degree_four_is_exact_and_one_of_degree_five_is_sampled():
    design = pd.DataFrame(np.vstack([LATTICE, [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2]]]), columns=list("ABC"))
    region = DesignRegion(components("ABC"))
    quartic = "0 + A + B + C + A:B + A:C + B:C + I(A**2 * B**2)"
    rows = np.column_stack([scheffe_quadratic_rows(design.to_numpy()), design["A"] ** 2 * design["B"] ** 2])
    moments = moment_matrix([*scheffe_quadratic_powers(3), (2, 2, 0)], simplex_moment)
    found = exact_average(design, model=quartic, region=region)
    assert found["average_prediction_variance"] == pytest.approx(
        float(np.trace(np.linalg.inv(rows.T @ rows) @ moments)), rel=1e-11
    )

    quintic = quartic.replace("A**2 * B**2", "A**3 * B**2")
    found = exact_average(design, model=quintic, region=region)
    assert "polynomial of degree four or less" in found["notes"]["average_prediction_variance"]
    assert found["average_prediction_variance"] == sampled_average(design, model=quintic, region=region)


@pytest.mark.parametrize(
    ("code", "degree"),
    [
        ("A", 1),
        ("z", 0),
        ("3.5", 0),
        ("C(z)", 0),
        ("np.log(z) * A", 1),
        ("-A", 1),
        ("+A", 1),
        ("A * B", 2),
        ("A + B * T", 2),
        ("A - B * T * A", 3),
        ("A ** 3", 3),
        ("A ** 0", 0),
        ("(A - B) ** 2 * T", 3),
        ("I(A ** 2 * B ** 2)", 4),
        ("(A - 50) / 10", 1),
        ("A * B / z", 2),
        ("1 / A", None),
        ("A ** 0.5", None),
        ("A ** -1", None),
        ("A ** True", None),
        ("A ** B", None),
        ("2 ** A", None),
        ("A // 2", None),
        ("A % 2", None),
        ("A > 0.5", None),
        ("np.log(A)", None),
        ("np.log(A) * B", None),
        ("B * np.log(A)", None),
        ("np.log(A) ** 2", None),
        ("I(A, B)", None),
        ('Q("A")', 1),
        ('Q("A") ** 3 * B', 4),
        ('Q("z") ** 3', 0),
        ("Q(A)", None),
        ("C(z, Treatment(reference='A'))", 0),  # a level's label that is also a factor's name
        ('np.power(Q("A"), 2)', None),
        ("I(A, k=B)", None),
    ],
)
def test_the_degree_of_an_expression_is_read_from_its_code(code, degree):
    found = evaluate_module._expression_degree(ast.parse(code, mode="eval").body, {"A", "B", "T"})
    assert found == degree


@pytest.mark.parametrize(
    ("formula", "degree"),
    [
        ("1", 0),
        ("0 + A + B", 1),
        ("A + B + A:B", 2),
        ("0 + A + B + A:B + A:B:T", 3),
        ("A + I(A ** 2):B:T", 4),
        ("A + g + g:A", 1),  # a factor that is not one of the names adds nothing
        ("A + I(z ** 5):A", 1),
        ("A + np.sqrt(B)", None),
        ("Q('A') + I(Q('A') ** 2):B", 3),
    ],
)
def test_the_degree_of_a_model_is_its_highest_term(formula, degree):
    data = pd.DataFrame({"A": [0.1, 0.5, 0.9, 0.3], "B": [0.9, 0.5, 0.1, 0.7], "T": [-1.0, 1.0, 0.0, 0.5]})
    data["z"], data["g"] = [1.0, 2.0, 3.0, 4.0], ["a", "b", "a", "b"]
    info = patsy.dmatrix(formula, data).design_info
    assert evaluate_module._model_degree(info, {"A", "B", "T"}) == degree


def test_a_model_column_with_no_code_has_no_degree():
    info = types.SimpleNamespace(terms=[types.SimpleNamespace(factors=[object()])])
    assert evaluate_module._model_degree(info, {"A"}) is None


@pytest.mark.parametrize(
    "powers",
    [
        [(1, 0, 0), (0, 1, 0), (0, 0, 1)],  # degree 1
        [*scheffe_quadratic_powers(3), (1, 1, 1)],  # the special cubic, degree 3
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 1, 0), (0, 1, 2)],  # degree 3 with squares
        [*scheffe_quadratic_powers(3), (3, 1, 0)],  # degree 4
    ],
)
def test_a_model_of_each_degree_has_the_closed_form_on_the_simplex(powers):
    blends = np.vstack([LATTICE, [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]])
    design = pd.DataFrame(blends, columns=list("ABC"))
    model = "0 + " + " + ".join(
        "I(" + " * ".join(f"{name} ** {power}" for name, power in zip("ABC", term, strict=True) if power) + ")"
        for term in powers
    )
    rows = np.column_stack([np.prod(blends ** np.array(term), axis=1) for term in powers])
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moment_matrix(powers, simplex_moment)))
    found = exact_average(design, model=model, region=DesignRegion(components("ABC")))
    assert "notes" not in found
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-10)


def test_a_high_power_of_a_factor_outside_the_region_keeps_the_average_exact():
    # ``z`` takes its two values in the design, so its fifth power is not integrated over: the model
    # has degree 1 in the blends. With z = -1 or 1 the columns are A, B, C and A z, and A z averages
    # to nothing against the others.
    design = pd.DataFrame(np.vstack([LATTICE, LATTICE]), columns=list("ABC"))
    design["z"] = np.repeat([-1.0, 1.0], len(LATTICE))
    blends = design[list("ABC")].to_numpy()
    rows = np.column_stack([blends, blends[:, 0] * design["z"]])
    moments = np.zeros((4, 4))
    moments[:3, :3] = moment_matrix([(1, 0, 0), (0, 1, 0), (0, 0, 1)], simplex_moment)
    moments[3, 3] = simplex_moment((2, 0, 0))
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moments))
    found = exact_average(design, model="0 + A + B + C + A:I(z ** 5)", region=DesignRegion(components("ABC")))
    assert "notes" not in found
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(("q", "upper"), [(6, 0.5), pytest.param(7, 0.5, marks=pytest.mark.slow)])
def test_a_bounded_mixture_of_six_or_seven_components_is_exact(q, upper):
    # No two components can pass 0.5 together, so the region is the simplex less one corner each.
    names = "ABCDEFG"[:q]
    rng = np.random.default_rng(3)
    blends = rng.dirichlet(np.ones(q), size=400)
    blends = blends[(blends <= upper).all(axis=1)][: 2 * q * q]
    design = pd.DataFrame(blends, columns=list(names))
    corner_volume = (1 - upper) ** (q - 1)

    def average(powers):
        corners = sum(
            corner_volume * monomial_average(upper * np.eye(q)[i] + (1 - upper) * np.eye(q), powers) for i in range(q)
        )
        return (simplex_moment(powers) - corners) / (1 - q * corner_volume)

    rows = scheffe_quadratic_rows(blends)
    expected = float(np.trace(np.linalg.inv(rows.T @ rows) @ moment_matrix(scheffe_quadratic_powers(q), average)))
    found = exact_average(design, model="quadratic", region=DesignRegion(components(names, high=upper)))
    assert "notes" not in found
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-9)


def test_flat_simplices_take_no_points_of_the_rule():
    # Two corners cut from a box of six factors: the vertices lie on common planes, so the
    # triangulation holds many simplices with no volume. Counted in, the rule would pass 250,000 points.
    factors = [Factor(name=name, low=-1, high=1) for name in "TUVWXY"]
    region = DesignRegion(factors, ["T + U <= 1", "V + W <= 1"])
    points, weights = region.quadrature(3, 250_000)
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    # The square less the corner past T + U = 1 (area 1/2, centroid 2/3): T averages -(1/3) / (7/2).
    means = weights @ points
    np.testing.assert_allclose(means, [-2 / 21, -2 / 21, -2 / 21, -2 / 21, 0.0, 0.0], atol=1e-12)
    assert weights @ (points[:, 0] * points[:, 2]) == pytest.approx((2 / 21) ** 2, abs=1e-12)
    # T squared over the square is 4/3; over the corner it is the average of t^2 on the triangle (1,0), (0,1), (1,1).
    corner = monomial_average(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), (2, 0))
    assert weights @ points[:, 0] ** 2 == pytest.approx((4 / 3 - corner / 2) / 3.5, abs=1e-12)


def test_a_polytope_that_spans_every_dimension_keeps_its_axes():
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    points, weights = polytope_rule(corners, 1, 10_000)
    assert len(points) % len(grundmann_moeller(3, 1)[1]) == 0
    # Each point is a blend of corners with weights 1/6 and 1/2 (or 1/4): kept to the last digit, no rotation.
    assert np.abs(points * 12 - np.round(points * 12)).max() < 1e-13
    assert weights @ points == pytest.approx(np.full(3, 0.5), abs=1e-14)


def test_a_column_that_is_in_no_term_of_the_model_is_not_crossed(monkeypatch):
    monkeypatch.setattr(evaluate_module, "_QUADRATURE_MOST_POINTS", 20)  # the rule has 10 points
    design = pd.DataFrame(LATTICE, columns=list("ABC"))
    region = DesignRegion(components("ABC"))
    expected = exact_average(design, model="quadratic", region=region)["average_prediction_variance"]
    design["minutes"] = [3.0, 5.0, 8.0, 13.0, 21.0, 34.0, 55.0]  # seven values: crossed, they would leave 2 points
    found = exact_average(design, model="0 + A + B + C + A:B + A:C + B:C", region=region)
    assert "notes" not in found
    assert found["average_prediction_variance"] == pytest.approx(expected, rel=1e-12)


def test_a_level_named_as_a_component_does_not_count_as_the_component():
    region = DesignRegion([Factor(name=name, type="mixture") for name in "XYZ"])
    design = pd.DataFrame(np.vstack([LATTICE, LATTICE, LATTICE]), columns=list("XYZ"))
    design["grade"] = np.repeat(["X", "W", "V"], len(LATTICE))
    found = [
        exact_average(design, model=f"0 + X + Y + Z + X:Y + C(grade, Treatment(reference='{level}'))", region=region)
        for level in ("X", "W")
    ]
    # No note that the average was sampled (the notes say that a column is redundant, which it is).
    assert all("average_prediction_variance" not in each.get("notes", {}) for each in found)
    # The reference level does not change the span of the model's columns, so the average is the same.
    assert found[0]["average_prediction_variance"] == pytest.approx(found[1]["average_prediction_variance"], rel=1e-10)


def test_a_bounded_mixture_of_eight_components_is_sampled():
    names = "ABCDEFGH"
    rng = np.random.default_rng(3)
    blends = rng.dirichlet(np.ones(8), size=2000)
    design = pd.DataFrame(blends[(blends <= 0.5).all(axis=1)][:120], columns=list(names))
    region = DesignRegion(components(names, high=0.5))
    found = exact_average(design, model="quadratic", region=region)
    assert "250,000 points" in found["notes"]["average_prediction_variance"]


def test_a_model_that_is_no_polynomial_is_sampled():
    design = pd.DataFrame(LATTICE, columns=list("ABC"))
    region = DesignRegion(components("ABC"))
    model = "0 + A + B + C + I(1 / (A + 0.5))"
    found = exact_average(design, model=model, region=region)
    assert "polynomial of degree four or less" in found["notes"]["average_prediction_variance"]
    assert found["average_prediction_variance"] == sampled_average(design, model=model, region=region)


def test_a_region_that_is_no_polytope_is_sampled():
    factors = [Factor(name="A", low=-1, high=1), Factor(name="B", low=-1, high=1)]
    region = DesignRegion(factors, ["A * B <= 0.5"])
    design = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=2)), columns=["A", "B"])
    found = exact_average(design, model="main_effects", region=region)
    assert "straight limits" in found["notes"]["average_prediction_variance"]
    assert found["average_prediction_variance"] == sampled_average(design, model="main_effects", region=region)


def test_a_quadrature_past_the_points_allowed_is_sampled(monkeypatch):
    monkeypatch.setattr(evaluate_module, "_QUADRATURE_MOST_POINTS", 5)  # the rule of index 2 has 10 points
    design = pd.DataFrame(LATTICE, columns=list("ABC"))
    region = DesignRegion(components("ABC"))
    found = exact_average(design, model="quadratic", region=region)
    assert "250,000 points" in found["notes"]["average_prediction_variance"]
    assert found["average_prediction_variance"] == sampled_average(design, model="quadratic", region=region)


def test_a_region_that_names_a_factor_the_design_lacks_is_still_refused():
    design = pd.DataFrame(LATTICE[:, :2], columns=list("AB"))
    with pytest.raises(ValueError, match="not columns of the design"):
        exact_average(design, model="0 + A + B", region=DesignRegion(components("ABC")))
