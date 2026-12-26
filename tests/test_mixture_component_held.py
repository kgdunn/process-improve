"""A component that every blend holds in one amount: the three mixture design types treat it alike.

The region ``x1 = 0.2`` of the simplex is a smaller simplex in the other components. Its vertices are found here by
linear programs, and what a design can estimate over it by the rank of the others' own model matrix.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import linprog

from process_improve.experiments import Constraint, Factor, generate_design
from process_improve.experiments.designs_constrained import independent_columns
from process_improve.experiments.designs_mixture import mixture_screening_design
from process_improve.experiments.designs_mixture_constrained import scheffe_matrix

DESIGN_TYPES = ("mixture", "extreme_vertices", "mixture_screening")


def blend(q: int) -> list[Factor]:
    return [Factor(name=f"x{i + 1}", type="mixture") for i in range(q)]


def vertices(q: int, held: dict[int, float], more: list[tuple[list[float], float]]) -> set[tuple[float, ...]]:
    """Return the blends at which 400 random directions are least over the region, each a vertex of it."""
    bounds = [(held.get(i, 0.0), held.get(i, 1.0)) for i in range(q)]
    limits = {"A_ub": np.array([a for a, _ in more]), "b_ub": np.array([b for _, b in more])} if more else {}
    found = set()
    for direction in np.random.default_rng(0).normal(size=(400, q)):
        best = linprog(direction, A_eq=np.ones((1, q)), b_eq=[1.0], bounds=bounds, **limits)
        found.add(tuple((best.x.round(9) + 0.0).tolist()))
    return found


@pytest.mark.parametrize("design_type", DESIGN_TYPES)
@pytest.mark.parametrize("held", [0, 1, 3])
def test_the_component_held_is_the_one_named(design_type: str, held: int) -> None:
    name = f"x{held + 1}"
    made = generate_design(
        blend(4),
        design_type=design_type,
        model_type="scheffe_linear",
        constraints=[f"0.2 <= {name} <= 0.2"],
        random_state=1,
    )
    assert made.metadata["inestimable_columns"] == [name]
    x = made.design[[f"x{i + 1}" for i in range(4)]].to_numpy(dtype=float)
    np.testing.assert_allclose(x[:, held], 0.2, atol=1e-12)
    others = x[:, [i for i in range(4) if i != held]]
    assert np.linalg.matrix_rank(others) == 3, "the others are all estimated"
    corners = vertices(4, {held: 0.2}, [])
    assert len(corners) == 3
    assert corners <= {tuple(row) for row in (x.round(9) + 0.0).tolist()}


@pytest.mark.parametrize("model", ["scheffe_linear", "scheffe_quadratic", "scheffe_special_cubic", "scheffe_cubic"])
def test_every_column_of_the_component_held_is_left_out_and_no_other(model: str) -> None:
    """What is left is the same Scheffé model of the other components, which the blends estimate in full."""
    made = generate_design(
        blend(4), design_type="mixture", model_type=model, constraints=["0.2 <= x1 <= 0.2"], random_state=1
    )
    others = made.design[["x2", "x3", "x4"]].to_numpy(dtype=float)
    n_others = scheffe_matrix(others, model).shape[1]
    lost = made.metadata["inestimable_columns"]
    assert all("x1" in column for column in lost)
    assert len(lost) == scheffe_matrix(np.full((1, 4), 0.25), model).shape[1] - n_others
    assert np.linalg.matrix_rank(scheffe_matrix(others, model)) == n_others


@pytest.mark.parametrize("held", [0, 1, 3])
def test_naming_the_component_held_leaves_the_search_its_columns(held: int) -> None:
    """The search keeps the first columns that add rank, as before the name was put right: no run of a seed moves.

    Any columns that span the model give designs as good as each other. The determinant a design reports is of
    the columns its search used, so it shows which they were.
    """
    name, model = f"x{held + 1}", "scheffe_quadratic"
    made = generate_design(
        blend(4), design_type="mixture", model_type=model, constraints=[f"0.2 <= {name} <= 0.2"], random_state=0
    )
    x = scheffe_matrix(made.design[["x1", "x2", "x3", "x4"]].to_numpy(dtype=float), model)
    first = x[:, independent_columns(x)]
    assert made.metadata["log_det_information"] == pytest.approx(np.linalg.slogdet(first.T @ first)[1])
    assert all(name in column for column in made.metadata["inestimable_columns"])


def test_the_extreme_vertices_of_the_smaller_simplex_with_its_edges_and_centroid() -> None:
    """Three components beside the one held: 3 vertices, 3 edge midpoints for facets, and the centroid."""
    made = generate_design(blend(4), design_type="extreme_vertices", constraints=["0.2 <= x1 <= 0.2"])
    assert (made.metadata["n_vertices"], made.metadata["n_facets"], made.n_runs) == (3, 3, 7)
    corners = np.array(sorted(vertices(4, {0: 0.2}, [])))
    edges = [(a + b) / 2 for a, b in itertools.combinations(corners, 2)]
    expected = np.vstack([corners, edges, corners.mean(axis=0)])
    x = made.design[["x1", "x2", "x3", "x4"]].to_numpy(dtype=float)
    np.testing.assert_allclose(np.unique(x.round(9), axis=0), np.unique(expected.round(9), axis=0))
    assert made.metadata["inestimable_columns"] == ["x1", "x1:x2", "x1:x3", "x1:x4"]
    by_dimension = generate_design(
        blend(4), design_type="extreme_vertices", constraints=["0.2 <= x1 <= 0.2"], face_dimension=2
    )
    assert by_dimension.metadata["n_faces_by_dimension"] == [3, 1]
    assert by_dimension.metadata["inestimable_columns"] == ["x1", "x1:x2", "x1:x3", "x1:x4"]


def test_the_screening_design_of_a_cut_region_with_a_component_held() -> None:
    """Its two statistics, recomputed from the runs in the components that vary."""
    limits = ["0.1 <= x5 <= 0.1", "x1 + x2 <= 0.5"]
    made = generate_design(blend(5), design_type="mixture_screening", constraints=limits, random_state=3)
    assert made.metadata["method"] == "extreme_vertices_screening"
    assert made.metadata["inestimable_columns"] == ["x5"]
    corners = vertices(5, {4: 0.1}, [([1, 1, 0, 0, 0], 0.5)])
    assert made.metadata["n_vertices"] == len(corners)
    x = made.design[["x1", "x2", "x3", "x4"]].to_numpy(dtype=float)
    points = np.array(sorted(corners))[:, :4]
    worst = max(float(row @ np.linalg.solve(x.T @ x, row)) for row in points)
    assert made.metadata["max_prediction_variance"] == pytest.approx(worst)
    assert made.metadata["g_efficiency"] == pytest.approx(100 * 4 / (len(x) * worst))


def test_a_total_held_at_one_value_is_treated_alike_too() -> None:
    """``x1 + x2 = 0.5``: one of the four linear terms is lost, whichever design type is asked."""
    limits = ["x1 + x2 <= 0.5", "x1 + x2 >= 0.5"]
    for design_type in DESIGN_TYPES:
        made = generate_design(
            blend(4), design_type=design_type, model_type="scheffe_linear", constraints=limits, random_state=1
        )
        assert made.metadata["inestimable_columns"] == ["x4"]
        assert np.linalg.matrix_rank(made.design[["x1", "x2", "x3", "x4"]].to_numpy(dtype=float)) == 3


def test_a_screening_design_needs_three_components_that_vary() -> None:
    with pytest.raises(ValueError, match=r"leave 2 of the 3 free to vary: x1 .*Remove a component that is held"):
        mixture_screening_design(blend(3), [Constraint(expression="0.2 <= x1 <= 0.2")])


def test_a_component_declared_at_one_value_is_refused_with_what_to_do() -> None:
    with pytest.raises(ValueError, match=r"'low' \(0.2\) must be less than") as refused:
        Factor(name="x1", type="mixture", low=0.2, high=0.2)
    message = str(refused.value)
    assert "remove it, and give the others as fractions of the 0.8 it leaves" in message
    assert "'0.2 <= x1 <= 0.2'" in message
