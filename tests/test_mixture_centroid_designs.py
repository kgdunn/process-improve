"""The simplex-centroid design (Scheffé 1963) and the extreme-vertices design (McLean and Anderson 1966)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from process_improve.experiments import Constraint, Factor, generate_design
from process_improve.experiments import designs_mixture_constrained as constrained
from process_improve.experiments.designs_mixture import extreme_vertices_design
from process_improve.experiments.designs_mixture_constrained import scheffe_matrix
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call


def blend(names: str, low: dict | None = None, high: dict | None = None, **kwargs) -> list[Factor]:
    low, high = low or {}, high or {}
    return [
        Factor(name=n, type="mixture", low=low.get(n, 0.0), high=high.get(n, 1.0), **kwargs.get(n, {})) for n in names
    ]


def runs(result, names: str) -> np.ndarray:
    return result.design_actual[list(names)].to_numpy(float)


def same_rows(found: np.ndarray, expected: np.ndarray) -> bool:
    return sorted(map(tuple, found.round(6))) == sorted(map(tuple, np.asarray(expected).round(6)))


# ---------------------------------------------------------------------------
# The simplex-centroid design
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [2, 3, 4, 5, 6])
def test_every_set_of_components_in_equal_proportions(q):
    names = "ABCDEF"[:q]
    found = generate_design(blend(names), design_type="simplex_centroid")
    expected = [
        [1.0 / len(chosen) if i in chosen else 0.0 for i in range(q)]
        for r in range(1, q + 1)
        for chosen in itertools.combinations(range(q), r)
    ]
    assert found.n_runs == 2**q - 1
    assert same_rows(runs(found, names), expected)
    assert found.metadata["method"] == "simplex_centroid"


def test_five_components_take_every_blend_where_the_mixture_design_keeps_those_of_three_or_fewer():
    names = "ABCDE"
    full = generate_design(blend(names), design_type="simplex_centroid", model_type="scheffe_special_cubic")
    sized = generate_design(blend(names), design_type="mixture", model_type="scheffe_special_cubic")
    assert (full.n_runs, sized.n_runs) == (31, 26)
    assert set(map(tuple, runs(sized, names).round(6))) < set(map(tuple, runs(full, names).round(6)))


def test_lower_bounds_give_the_design_in_pseudocomponents():
    """A blend z of the simplex is low + (1 - sum(low)) z in the proportions."""
    low = {"A": 0.2, "B": 0.1}
    found = generate_design(blend("ABC", low), design_type="simplex_centroid")
    pure = generate_design(blend("ABC"), design_type="simplex_centroid")
    expected = np.array([0.2, 0.1, 0.0]) + 0.7 * runs(pure, "ABC")
    assert same_rows(runs(found, "ABC"), expected)
    assert np.allclose(runs(found, "ABC").sum(axis=1), 1.0)


@pytest.mark.parametrize(
    ("factors", "kwargs", "message"),
    [
        (blend("ABC", high={"A": 0.5}), {}, r"the upper bounds of \['A'\] make another region"),
        (blend("ABC"), {"constraints": [Constraint(expression="A + B <= 0.7")]}, "constraints make another region"),
        (blend("ABC", A={"min_when_used": 0.1}), {}, "min_when_used make another region"),
        (blend("ABC", {"A": 0.5, "B": 0.5}), {}, "lower bounds of the components sum to 1"),
        (
            blend("ABC"),
            {"model_type": "scheffe_cubic"},
            "7 blends has rank 7, fewer than the 10 terms of the scheffe_cubic",
        ),
        (blend("ABCDEFGHIJKLMNOP"), {}, "16 components has 2.16 - 1 = 65,535 blends; it takes at most 15 components"),
    ],
)
def test_a_simplex_centroid_design_refuses_what_it_cannot_make(factors, kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_design(factors, design_type="simplex_centroid", **kwargs)


def test_its_size_is_fixed():
    with pytest.raises(ValueError, match=r"\d"):
        generate_design(blend("ABCD"), design_type="simplex_centroid", budget=10)


# ---------------------------------------------------------------------------
# The extreme-vertices design
# ---------------------------------------------------------------------------

#: Box and Draper (2007), Table 17.3: the flare's eight vertices, the centroids of its six facets and its centroid.
FLARE = np.array(
    [
        [0.4, 0.1, 0.47, 0.03],
        [0.4, 0.1, 0.42, 0.08],
        [0.6, 0.1, 0.27, 0.03],
        [0.6, 0.1, 0.22, 0.08],
        [0.4, 0.47, 0.1, 0.03],
        [0.4, 0.42, 0.1, 0.08],
        [0.6, 0.27, 0.1, 0.03],
        [0.6, 0.22, 0.1, 0.08],
        [0.5, 0.1, 0.345, 0.055],
        [0.5, 0.345, 0.1, 0.055],
        [0.4, 0.2725, 0.2725, 0.055],
        [0.6, 0.1725, 0.1725, 0.055],
        [0.5, 0.235, 0.235, 0.03],
        [0.5, 0.21, 0.21, 0.08],
        [0.5, 0.2225, 0.2225, 0.055],
    ]
)


def flare_components() -> list[Factor]:
    return blend("ABCD", {"A": 0.4, "B": 0.1, "C": 0.1, "D": 0.03}, {"A": 0.6, "B": 0.5, "C": 0.5, "D": 0.08})


def test_the_flare_design_of_box_and_draper():
    found = generate_design(flare_components(), design_type="extreme_vertices")
    assert found.n_runs == 15
    assert same_rows(runs(found, "ABCD"), FLARE)
    meta = found.metadata
    assert (meta["n_vertices"], meta["n_facets"], meta["method"]) == (8, 6, "extreme_vertices_facet_centroids")
    assert meta["model_type"] == "scheffe_quadratic"


def test_the_runs_come_in_order_vertices_facets_centroid():
    from process_improve.experiments.designs_mixture import extreme_vertices_design

    blends, _ = extreme_vertices_design(flare_components())
    assert same_rows(blends[:8], FLARE[:8])
    assert same_rows(blends[8:14], FLARE[8:14])
    assert np.allclose(blends[14], FLARE[14])


def test_on_the_whole_simplex_the_facets_leave_one_component_out():
    """Four components: the pure blends, the four blends of three in thirds, and the centroid.

    Their quadratic Scheffé model matrix has rank 8, below its ten terms, so that model is refused.
    """
    found = generate_design(blend("ABCD"), design_type="extreme_vertices", model_type="scheffe_linear")
    eye = np.eye(4)
    assert same_rows(runs(found, "ABCD"), np.vstack([eye, (1 - eye) / 3, np.full((1, 4), 0.25)]))
    with pytest.raises(ValueError, match="9 blends has rank 8, fewer than the 10 terms of the scheffe_quadratic model"):
        generate_design(blend("ABCD"), design_type="extreme_vertices")


def test_three_components_have_edges_for_facets():
    """In three components a facet is an edge: the design is the seven-blend simplex centroid."""
    found = generate_design(blend("ABC"), design_type="extreme_vertices")
    centroid = generate_design(blend("ABC"), design_type="simplex_centroid")
    assert same_rows(runs(found, "ABC"), runs(centroid, "ABC"))


def test_a_constraint_s_facet_centroid_lies_on_it():
    """A + B >= 0.4 cuts the corner of C: a quadrilateral, whose cut edge has its midpoint in the design."""
    cap = Constraint(expression="A + B >= 0.4")
    found = generate_design(blend("ABC"), design_type="extreme_vertices", constraints=[cap])
    vertices = constrained.extreme_vertices(*constrained.mixture_inequalities(blend("ABC"), [cap]))
    assert same_rows(vertices, [[1, 0, 0], [0, 1, 0], [0.4, 0, 0.6], [0, 0.4, 0.6]])
    assert (found.metadata["n_vertices"], found.metadata["n_facets"], found.n_runs) == (4, 4, 9)
    assert [0.2, 0.2, 0.6] in runs(found, "ABC").round(6).tolist()
    assert found.metadata["constraints"] == ["A + B >= 0.4"]


def test_a_bound_that_touches_the_region_on_an_edge_is_no_facet():
    """With A + B <= 0.5, the bound A <= 0.5 holds only on the edge where B = 0: it adds no facet centroid."""
    factors = blend("ABCD", high={"A": 0.5})
    found = generate_design(
        factors, design_type="extreme_vertices", constraints=[Constraint(expression="A + B <= 0.5")]
    )
    x = runs(found, "ABCD")
    assert (found.metadata["n_vertices"], found.metadata["n_facets"]) == (6, 5)  # A, B, C, D = 0 and A + B = 0.5
    assert [0.5, 0.0, 0.25, 0.25] not in x.round(6).tolist()
    assert np.linalg.matrix_rank(scheffe_matrix(x, "scheffe_quadratic")) == 10


@pytest.mark.parametrize(
    ("factors", "kwargs", "message"),
    [
        (blend("ABC", A={"min_when_used": 0.1}), {}, "a region in pieces"),
        (blend("ABC"), {"constraints": [Constraint(expression="count_nonzero(A, B, C) <= 2")]}, "a region in pieces"),
        (blend("ABC", {"A": 0.6, "B": 0.6}), {}, "lower bounds sum to 1.2"),
        (blend("A"), {}, "at least 2 components"),
        (
            blend("ABC"),
            {"constraints": [Constraint(expression="A + B >= 0.9"), Constraint(expression="C >= 0.5")]},
            "No mixture satisfies all the constraints",
        ),
        (blend("ABC", {"A": 0.5, "B": 0.3, "C": 0.2}), {}, r"leave one blend only, \[0.5, 0.3, 0.2\]"),
        (blend("ABC", high={"A": 0.5, "B": 0.3, "C": 0.2}), {}, r"leave one blend only, \[0.5, 0.3, 0.2\]"),
        (flare_components(), {"model_type": "scheffe_cubic"}, "15 blends has rank 15, fewer than the 20 terms"),
    ],
)
def test_an_extreme_vertices_design_refuses_what_it_cannot_make(factors, kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_design(factors, design_type="extreme_vertices", **kwargs)


def test_an_extreme_vertices_design_is_of_mixture_components_alone():
    """generate_design sends a process variable to an optimal design first; the function refuses one too."""
    with pytest.raises(ValueError, match="needs every factor to be a mixture component"):
        extreme_vertices_design([*blend("AB"), Factor(name="T", low=0, high=1)])


def test_a_count_rule_that_never_binds_is_no_constraint():
    """Every component has a lower bound above 0, so all three are always used and the rule leaves the region whole."""
    factors = blend("ABC", {"A": 0.1, "B": 0.1, "C": 0.1})
    found = generate_design(
        factors, design_type="extreme_vertices", constraints=[Constraint(expression="count_nonzero(A, B, C) <= 3")]
    )
    assert same_rows(runs(found, "ABC"), runs(generate_design(factors, design_type="extreme_vertices"), "ABC"))


def test_two_components_have_vertices_for_facets():
    """A facet of a line segment is one of its ends: no facet centroid is a new blend, nor is counted."""
    found = generate_design(blend("AB", {"A": 0.2}, {"A": 0.8}), design_type="extreme_vertices")
    assert same_rows(runs(found, "AB"), [[0.8, 0.2], [0.2, 0.8], [0.5, 0.5]])
    assert (found.metadata["n_vertices"], found.metadata["n_facets"]) == (2, 0)


def test_a_region_with_too_many_vertices_to_list_is_refused(monkeypatch):
    monkeypatch.setattr(constrained, "MAX_VERTEX_SUBSETS", 1)
    with pytest.raises(ValueError, match="use design_type='mixture' with a budget"):
        generate_design(flare_components(), design_type="extreme_vertices")


@pytest.mark.parametrize(("design_type", "n_runs"), [("simplex_centroid", 15), ("extreme_vertices", 9)])
def test_both_are_made_through_the_tool(design_type, n_runs):
    components = [{"name": n, "type": "mixture"} for n in "ABCD"]
    asked = {"factors": components, "design_type": design_type, "model_type": "main_effects"}
    result = execute_tool_call("generate_design", asked)
    assert "error" not in result
    assert result["n_runs"] == n_runs


# ---------------------------------------------------------------------------
# The extreme-vertices design up to a face dimension
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("face_dimension", "n_runs", "n_faces"), [(0, 8, []), (1, 20, [12]), (2, 26, [12, 6]), (3, 27, [12, 6, 1])]
)
def test_the_flare_up_to_each_face_dimension(face_dimension, n_runs, n_faces):
    """The flare is a hexahedron: 8 vertices, 12 edges, 6 facets and the region itself."""
    model = "main_effects" if face_dimension == 0 else "interactions"
    found = generate_design(
        flare_components(), design_type="extreme_vertices", face_dimension=face_dimension, model_type=model
    )
    assert found.n_runs == n_runs
    meta = found.metadata
    assert (meta["n_vertices"], meta["n_faces_by_dimension"], meta["face_dimension"]) == (8, n_faces, face_dimension)
    assert meta["method"] == "extreme_vertices_face_centroids_by_dimension"


def test_the_facets_and_the_region_give_mclean_and_anderson_s_design():
    """Face dimension q - 2 adds the facet centroids, and q - 1 the overall centroid, of Table 17.3."""
    facets = runs(generate_design(flare_components(), design_type="extreme_vertices", face_dimension=2), "ABCD")
    assert same_rows(np.unique(np.vstack([facets, FLARE[:14]]).round(6), axis=0), facets)
    assert not (np.abs(facets - FLARE[14]).max(axis=1) < 1e-6).any()
    whole = runs(generate_design(flare_components(), design_type="extreme_vertices", face_dimension=3), "ABCD")
    assert same_rows(np.unique(np.vstack([whole, FLARE]).round(6), axis=0), whole)


@pytest.mark.parametrize(
    ("high_x1", "n_runs", "n_faces", "centroid"),
    [(0.24, 21, [9, 5, 1], None), (0.25, 15, [6, 4, 1], [0.0625, 0.3125, 0.3125, 0.3125])],
)
def test_gorman_s_region_of_exercise_17_3(high_x1, n_runs, n_faces, centroid):
    """Box and Draper (2007), Exercise 17.3 (Gorman 1966): six vertices, nine edges and five faces, 21 blends.

    With ``x1 <= 0.25`` a vertex lies on four constraints in a region of dimension three, and the region has
    four vertices, six edges and four faces (pages 732-733).
    """
    factors = blend("ABCD", {"B": 0.25, "C": 0.25, "D": 0.25}, {"A": high_x1, "B": 0.75, "C": 0.75, "D": 0.75})
    found = generate_design(factors, design_type="extreme_vertices", face_dimension=3, model_type="main_effects")
    assert (found.n_runs, found.metadata["n_faces_by_dimension"]) == (n_runs, n_faces)
    if centroid is not None:
        assert (np.abs(runs(found, "ABCD") - centroid).max(axis=1) < 1e-9).any()


@pytest.mark.parametrize("q", [3, 4, 5])
def test_on_the_whole_simplex_each_face_centroid_is_an_equal_blend(q):
    """A face of dimension d of the simplex holds d + 1 components, so dimension q - 1 gives the simplex centroid."""
    names = "ABCDE"[:q]
    found = generate_design(
        blend(names), design_type="extreme_vertices", face_dimension=q - 1, model_type="main_effects"
    )
    centroid = generate_design(blend(names), design_type="simplex_centroid", model_type="main_effects")
    assert same_rows(runs(found, names), runs(centroid, names))
    expected = [len(list(itertools.combinations(range(q), d + 1))) for d in range(1, q)]
    assert found.metadata["n_faces_by_dimension"] == expected


@pytest.mark.parametrize("seed", range(6))
def test_every_face_is_found_once(seed):
    """Each set of constraints made active picks out one face; the search finds the same faces of each dimension."""
    rng = np.random.default_rng(seed)
    q = int(rng.integers(3, 6))
    low = rng.uniform(0, 0.15, q)
    factors = blend(
        "ABCDE"[:q],
        dict(zip("ABCDE", low, strict=False)),
        dict(zip("ABCDE", np.minimum(low + rng.uniform(0.3, 0.8, q), 1), strict=False)),
    )
    constraints = [Constraint(expression="A + B <= 0.6")] if seed % 2 else None
    a_mat, b_vec = constrained.mixture_inequalities(factors, constraints)
    vertices = constrained.extreme_vertices(a_mat, b_vec)
    active = np.abs(vertices @ a_mat.T - b_vec) <= 1e-9
    faces: dict[int, set] = {}
    for size in range(a_mat.shape[0] + 1):
        for chosen in itertools.combinations(range(a_mat.shape[0]), size):
            members = active[:, list(chosen)].all(axis=1)
            if members.any():
                dimension = q - constrained._face_rank(a_mat, active[members].all(axis=0))
                faces.setdefault(dimension, set()).add(members.tobytes())
    found = constrained._centroids_by_dimension(vertices, active, a_mat, q - 1, 10_000)
    assert [len(centroids) for centroids in found] == [len(faces.get(d, ())) for d in range(1, q)]
    # Euler's relation for a polytope of dimension q - 1: the face counts alternate to 1 - (-1)^(q - 1).
    counts = [len(vertices)] + [len(centroids) for centroids in found]
    assert sum((-1) ** d * n for d, n in enumerate(counts)) == 1


def test_too_many_faces_are_refused(monkeypatch):
    """The cap is ``2 ** settings.max_factors_combinatorial`` blends: the flare's 8 vertices and 12 edges pass 16."""
    from process_improve.config import settings

    monkeypatch.setattr(settings, "max_factors_combinatorial", 4)
    asked = {"design_type": "extreme_vertices", "model_type": "main_effects"}
    assert generate_design(flare_components(), face_dimension=0, **asked).n_runs == 8
    with pytest.raises(ValueError, match="more than 16 vertices and faces of dimension 1 to 1"):
        generate_design(flare_components(), face_dimension=1, **asked)


@pytest.mark.parametrize(
    ("face_dimension", "message"),
    [
        (4, "from 0 .* to 3"),
        (-1, "from 0"),
        (1.5, "a whole number"),
        (True, "a whole number"),
        (np.True_, "a whole number"),
        ("1", "a whole number"),
        (float("nan"), "a whole number"),
        (float("inf"), "a whole number"),
        ([1], "a whole number"),
    ],
)
def test_a_face_dimension_outside_the_region_s_dimensions_is_refused(face_dimension, message):
    with pytest.raises(ValueError, match=message):
        extreme_vertices_design(flare_components(), face_dimension=face_dimension)


def test_a_face_dimension_is_refused_for_any_other_design_type():
    with pytest.raises(ValueError, match=r"does not use it\. Use design_type='extreme_vertices'"):
        generate_design(flare_components(), design_type="mixture", face_dimension=1)


def test_a_model_the_vertices_cannot_fit_names_the_face_dimension():
    with pytest.raises(ValueError, match=r"face_dimension=0 cannot estimate them all"):
        generate_design(flare_components(), design_type="extreme_vertices", face_dimension=0)


def test_the_face_dimension_is_taken_through_the_tool():
    components = [{"name": n, "type": "mixture"} for n in "ABC"]
    asked = {"factors": components, "design_type": "extreme_vertices", "face_dimension": 1}
    result = execute_tool_call("generate_design", {**asked, "model_type": "interactions"})
    assert "error" not in result
    assert result["n_runs"] == 6
    for refused, message in (
        ({**asked, "face_dimension": True}, "valid integer"),
        ({**asked, "design_type": "mixture"}, "needs design_type='extreme_vertices'"),
    ):
        with pytest.raises(ToolInputInvalidError, match=message):
            execute_tool_call("generate_design", refused)
