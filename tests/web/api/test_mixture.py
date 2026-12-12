"""Mixture designs: ``api_make_design`` for a blend's components, and the analysis, simulation and pictures after it.

In a mixture the factors are the proportions of a blend's components: each lies between its
lower and upper bounds, 0 and 1 unless the reader sets others, and the proportions of every run
sum to 1. The page makes three kinds of mixture design (a simplex lattice, a simplex centroid,
and extreme vertices for a mixture with bounds) and analyzes their results with a Scheffé model,
which has no intercept. A design's run sheet lists the proportions as they are weighed out.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, generate_design
from tests.web._support import ALL_MIXTURES, held_of, run_sheet, sheets_of


def components(*names: str, **bounds: tuple[float, float]) -> list[dict]:
    """Return a mixture's components as the brief sends them: blank bounds, 0 and 1, unless ``bounds`` gives some."""
    return [
        {"name": n, "low": bounds.get(n, (None, None))[0], "high": bounds.get(n, (None, None))[1], "units": ""}
        for n in names
    ]


#: Bounds that cut the triangle of three components down to a hexagon, and the four components' tetrahedron
#: down to a smaller solid.
BOUNDED = {
    3: components("A", "B", "C", A=(0.2, 0.7), B=(0.1, 0.6), C=(0.0, 0.5)),
    4: components("A", "B", "C", "D", A=(0.1, 0.5), B=(0.1, 0.5), C=(0.0, 0.4), D=(0.05, 0.4)),
}

#: Each kind of design, as the brief asks for it, and the runs it makes in three and in four components.
KINDS = {
    "simplex lattice, degree 1": ({"design_type": "simplex_lattice", "lattice_degree": 1}, {3: 4, 4: 5}),
    "simplex lattice, degree 2": ({"design_type": "simplex_lattice", "lattice_degree": 2}, {3: 7, 4: 11}),
    "simplex centroid": ({"design_type": "simplex_centroid"}, {3: 7, 4: 15}),
    "extreme vertices, linear": ({"design_type": "extreme_vertices", "mixture_model": "scheffe_linear"}, {}),
    "extreme vertices, quadratic": ({"design_type": "extreme_vertices", "mixture_model": "scheffe_quadratic"}, {}),
}


def make(api, kind: str, q: int, **change: object) -> dict:
    """Make one kind of mixture design in ``q`` components, the bounded components for extreme vertices."""
    request, _ = KINDS[kind]
    names = "ABCDEF"[:q]
    factors = BOUNDED[q] if request["design_type"] == "extreme_vertices" else components(*names)
    return api.ok("api_make_design", {**request, "factors": factors, **change})


def proportions(design: dict) -> pd.DataFrame:
    """Return a design's runs as their proportions, a column per component."""
    return run_sheet(design)[[f["name"] for f in design["spec"]["factors"]]].astype(float)


def test_every_mixture_the_page_offers_is_tested_here(bootstrap):
    assert list(bootstrap.MIXTURES) == list(ALL_MIXTURES)
    # A mixture with process variables has factors that are no components: test_mixture_process.py is its own.
    assert {request["design_type"] for request, _ in KINDS.values()} == set(ALL_MIXTURES) - {bootstrap.BLEND_PROCESS}
    assert not set(bootstrap.MIXTURES) & set(bootstrap.DESIGNS), "the comparison never tries a mixture"


# --------------------------------------------------------------------------- the designs
@pytest.mark.parametrize("q", [3, 4])
@pytest.mark.parametrize("kind", KINDS)
def test_every_run_is_a_blend_within_its_bounds(api, kind, q):
    design = make(api, kind, q)
    blends = proportions(design)
    np.testing.assert_allclose(blends.sum(axis=1), 1.0, atol=1e-9)
    for f in design["spec"]["factors"]:
        assert (blends[f["name"]] >= f["low"] - 1e-9).all(), f["name"]
        assert (blends[f["name"]] <= f["high"] + 1e-9).all(), f["name"]
    expected = KINDS[kind][1].get(q)
    if expected is not None:
        assert design["n_runs"] == expected
    assert design["columns"] == ["Std order", "Run order", *"ABCD"[:q], "y"]
    assert design["facts"]["notes"][0] == "Each run is a blend: its proportions sum to 1."
    assert design["outside_range"] == []


@pytest.mark.parametrize("q", [3, 4])
def test_a_simplex_lattice_holds_the_pure_components_and_the_50_50_blends(api, q):
    blends = proportions(make(api, "simplex lattice, degree 2", q)).to_numpy()
    expected = [np.eye(q)[i] for i in range(q)]
    expected += [(np.eye(q)[i] + np.eye(q)[j]) / 2 for i, j in itertools.combinations(range(q), 2)]
    expected.append(np.full(q, 1 / q))  # the overall centroid, to check the fit
    assert sorted(map(tuple, blends.round(9))) == sorted(map(tuple, np.array(expected).round(9)))


@pytest.mark.parametrize("q", [3, 4])
def test_a_simplex_centroid_is_every_blend_of_equal_parts(api, q):
    blends = proportions(make(api, "simplex centroid", q)).to_numpy()
    expected = [
        np.isin(np.arange(q), subset) / len(subset)
        for r in range(1, q + 1)
        for subset in itertools.combinations(range(q), r)
    ]
    assert len(blends) == 2**q - 1
    assert sorted(map(tuple, blends.round(9))) == sorted(map(tuple, np.array(expected, dtype=float).round(9)))


def test_extreme_vertices_place_runs_at_the_corners_of_the_bounded_region(api):
    """The hexagon the bounds leave of the triangle: its six corners, the midpoints of its edges, and its centroid."""
    design = make(api, "extreme vertices, quadratic", 3)
    blends = proportions(design).round(9)
    corners = {(0.2, 0.6, 0.2), (0.4, 0.6, 0.0), (0.7, 0.3, 0.0), (0.7, 0.1, 0.2), (0.4, 0.1, 0.5), (0.2, 0.3, 0.5)}
    assert corners <= set(map(tuple, blends.to_numpy()))
    assert design["n_runs"] == 13
    assert design["model"] == "scheffe_quadratic"
    assert "The 6 extreme vertices of the blends your bounds allow" in design["facts"]["notes"][1]


@pytest.mark.parametrize(
    ("q", "dimension", "runs", "said"),
    [
        (3, 0, 6, "The 6 extreme vertices of the blends your bounds allow."),
        (3, 1, 12, "The 6 extreme vertices of the blends your bounds allow, with the midpoints of their 6 edges."),
        (
            4,
            3,
            33,
            (
                "The 9 extreme vertices of the blends your bounds allow, with the midpoints of their 15 edges, the "
                "centroids of their 8 two-dimensional faces and the overall centroid."
            ),
        ),
    ],
)
def test_a_face_dimension_names_the_blends_extreme_vertices_take(api, q, dimension, runs, said):
    """#973: the library's extreme vertices design up to that dimension, with its seed; the Python code names it."""
    design = make(api, "extreme vertices, linear", q, face_dimension=str(dimension))
    factors = [Factor(name=f["name"], type="mixture", low=f["low"], high=f["high"]) for f in BOUNDED[q]]
    made = generate_design(factors, design_type="extreme_vertices", **design["spec"]["options"])
    np.testing.assert_allclose(proportions(design), made.design_actual[[f.name for f in factors]], atol=1e-11)
    assert design["n_runs"] == runs
    assert design["spec"]["options"]["face_dimension"] == dimension
    assert design["facts"]["notes"][1] == said


def test_a_blank_face_dimension_leaves_the_blends_to_the_model(api):
    assert make(api, "extreme vertices, linear", 3, face_dimension="") == make(api, "extreme vertices, linear", 3)


def test_the_run_sheet_is_the_library_s_design_in_its_randomised_order(api):
    """The design the page makes is ``generate_design(design_type="mixture")``, with the seed it stores."""
    design = make(api, "simplex lattice, degree 2", 4)
    factors = [Factor(name=n, type="mixture", low=0, high=1) for n in "ABCD"]
    made = generate_design(factors, design_type="mixture", **design["spec"]["options"])
    np.testing.assert_allclose(proportions(design), made.design_actual[list("ABCD")].to_numpy(float), atol=1e-11)
    assert run_sheet(design)["Std order"].tolist() == made.run_order
    assert design["spec"]["options"] == {"random_state": 42, "model_type": "scheffe_quadratic"}


@pytest.mark.parametrize(
    ("kind", "model"),
    [
        ("simplex lattice, degree 1", "scheffe_linear"),
        ("simplex lattice, degree 2", "scheffe_quadratic"),
        ("simplex centroid", "scheffe_quadratic"),
        ("extreme vertices, linear", "scheffe_linear"),
    ],
)
def test_each_design_is_analysed_with_the_model_it_supports(api, kind, model):
    """A lattice of degree 2 or a centroid is analyzed with the quadratic model, which leaves runs for the error."""
    assert make(api, kind, 3)["model"] == model


def test_a_replicated_mixture_makes_each_blend_again(api):
    once, twice = make(api, "simplex centroid", 3), make(api, "simplex centroid", 3, n_replicates=2)
    assert twice["n_runs"] == 2 * once["n_runs"]
    assert "Each blend appears 2 times, so the repeats estimate the pure error." in twice["facts"]["notes"]
    assert sorted(map(tuple, proportions(twice).to_numpy())) == sorted(
        2 * list(map(tuple, proportions(once).to_numpy()))
    )


def test_a_component_s_bounds_are_kept_as_proportions(api):
    design = make(api, "extreme vertices, linear", 3)
    assert [(f["low"], f["high"]) for f in design["spec"]["factors"]] == [(0.2, 0.7), (0.1, 0.6), (0.0, 0.5)]
    blank = make(api, "simplex centroid", 3)
    assert [(f["low"], f["high"]) for f in blank["spec"]["factors"]] == [(0.0, 1.0)] * 3, "blank boxes are 0 and 1"


# --------------------------------------------------------------------------- the analysis
#: A blend's true response: each pure component's, a synergy between A and B, and an antagonism between B and C.
TRUE_BLEND = {"A": 30.0, "B": 25.0, "C": 20.0, "D": 22.0, "A:B": 15.0, "A:C": 0.0, "B:C": -12.0}

#: The same blend in three components.
TRUE_THREE = {term: value for term, value in TRUE_BLEND.items() if "D" not in term}


def blended(blends: pd.DataFrame, terms: dict[str, float]) -> np.ndarray:
    """Return a Scheffé model's response at each blend."""
    return sum(value * blends[term.split(":")].prod(axis=1) for term, value in terms.items()).to_numpy()


@pytest.mark.parametrize(("kind", "q"), [("simplex lattice, degree 2", 3), ("simplex lattice, degree 2", 4)])
def test_the_scheffe_fit_recovers_a_known_blend_exactly(api, kind, q):
    design = make(api, kind, q)
    truth = {t: v for t, v in TRUE_BLEND.items() if all(n in "ABCD"[:q] for n in t.split(":"))}
    y = blended(proportions(design), truth)
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist()})
    fitted = {c["term"]: c["coefficient"] for c in analysis["coefficients"]}
    assert "Intercept" not in fitted, "a Scheffé model has no intercept"
    assert len(fitted) == q + math.comb(q, 2)
    for term, value in fitted.items():
        assert value == pytest.approx(truth.get(term, 0.0), abs=1e-9), term
    assert analysis["model"] == analysis["formula"] == "scheffe_quadratic"
    assert analysis["lenth"] is None
    assert analysis["equation"].startswith("y = 30·A + 25·B + 20·C")
    assert "A·B" in analysis["equation"]


def test_a_mixture_analysis_tests_the_linear_blending_together(api):
    design = make(api, "simplex centroid", 3, n_replicates=2)
    noise = np.random.default_rng(1).normal(0, 0.5, design["n_runs"])
    y = blended(proportions(design), TRUE_THREE) + noise
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist()})
    sources = [row["source"] for row in analysis["anova"]]
    assert sources == ["Linear blending", "A·B", "A·C", "B·C", "Residual"]
    assert analysis["anova"][0]["df"] == 2
    assert analysis["lack_of_fit"]["df_pure_error"] == 7, "each of the 7 blends made twice"
    assert any(
        note.startswith("Lenth's method and the effects of two-level factors do not apply")
        for note in analysis["notes"]
    )
    effects = {e["component"]: e for e in analysis["effects"]}
    assert set(effects) == {"A", "B", "C"}
    assert effects["A"]["reference"] == pytest.approx(1 / 3)
    assert (effects["A"]["low"], effects["A"]["high"]) == pytest.approx((0.0, 1.0))


@pytest.mark.parametrize(
    ("kind", "q", "model", "fits"),
    [
        ("simplex centroid", 3, "scheffe_special_cubic", True),
        ("simplex centroid", 4, "scheffe_special_cubic", True),
        ("simplex lattice, degree 2", 4, "scheffe_special_cubic", False),
        ("simplex lattice, degree 1", 3, "scheffe_quadratic", False),
        ("simplex lattice, degree 2", 3, "scheffe_linear", True),
    ],
)
def test_the_reader_chooses_any_model_the_design_can_estimate(api, kind, q, model, fits):
    design = make(api, kind, q)
    y = blended(proportions(design), {n: 10.0 + i for i, n in enumerate("ABCD"[:q])}).tolist()
    reply = api.reply("api_analyze_runs", {**held_of(design), "responses": y, "model": model})
    assert reply["ok"] == fits, reply.get("error")
    if not fits:
        assert reply["error"].startswith(f"This design cannot fit the {model[8:].replace('_', ' ')} blending model")


def test_the_true_values_beside_a_simulated_mixture_s_coefficients(api):
    design = make(api, "simplex lattice, degree 2", 3)
    simulation = api.ok("api_simulate", {**held_of(design), "seed": 3})
    analysis = api.ok(
        "api_analyze_runs", {**held_of(design), "responses": simulation["responses"], "truth": simulation["truth"]}
    )
    truth = {t["term"]: t["coefficient"] for t in simulation["truth"]}
    for c in analysis["coefficients"]:
        assert c["true_value"] == pytest.approx(truth.get(c["term"], 0.0)), c["term"]


# --------------------------------------------------------------------------- the simulation
def test_the_blend_process_has_a_synergy_and_an_antagonism(api, bootstrap):
    design = make(api, "simplex lattice, degree 2", 4)
    simulation = api.ok("api_simulate", {**held_of(design), "seed": 1})
    truth = {t["term"]: t["coefficient"] for t in simulation["truth"]}
    assert simulation["scenario"] == "blend"
    assert simulation["label"] == bootstrap.MIXTURE_SCENARIOS["blend"]["label"]
    assert truth == {"A": 54.0, "B": 48.0, "C": 51.0, "D": 50.0, "A:B": 12.0, "B:C": -10.0}
    assert simulation["equation"] == "y = 54·A + 48·B + 51·C + 50·D + 12·A·B - 10·B·C"
    assert simulation["inactive"] == []


def test_a_mixture_s_process_follows_the_reader_s_typical_value_and_noise(api):
    info = {"label": "Hardness", "typical": 80.0, "noise": 2.0}
    design = make(api, "simplex lattice, degree 2", 3, response_info=info)
    truth = {t["term"]: t["coefficient"] for t in api.ok("api_simulate", {**held_of(design)})["truth"]}
    assert truth == {"A": 88.0, "B": 76.0, "C": 82.0, "A:B": 24.0, "B:C": -20.0}


def test_a_mixture_is_simulated_in_its_proportions(api):
    design = make(api, "simplex centroid", 3)
    simulation = api.ok("api_simulate", {**held_of(design), "sigma": 0.01, "seed": 4})
    truth = {t["term"]: t["coefficient"] for t in simulation["truth"]}
    np.testing.assert_allclose(simulation["responses"], blended(proportions(design), truth), atol=0.05)


# --------------------------------------------------------------------------- the pictures
@pytest.fixture
def plotly():
    return pytest.importorskip("plotly", reason="the page installs plotly for its first chart")


def test_three_components_are_drawn_on_a_triangle(api, plotly):
    design = make(api, "simplex lattice, degree 2", 3, n_replicates=2)
    simulation = api.ok("api_simulate", {**held_of(design), "seed": 1})
    request = {**held_of(design), "responses": simulation["responses"], "truth": simulation["truth"]}
    charts = api.ok("api_plots", request)
    ternary = charts["ternary"]
    assert ternary["components"] == ["A", "B", "C"]
    grid = pd.DataFrame({n: ternary["grid"][key] for n, key in zip("ABC", "abc", strict=True)})
    assert len(grid) == 41 * 42 // 2
    np.testing.assert_allclose(grid.sum(axis=1), 1.0, atol=1e-9)
    fitted = {c["term"]: c["coefficient"] for c in api.ok("api_analyze_runs", request)["coefficients"]}
    np.testing.assert_allclose(ternary["grid"]["fitted"], blended(grid, fitted), rtol=1e-5)
    truth = {t["term"]: t["coefficient"] for t in simulation["truth"]}
    np.testing.assert_allclose(ternary["grid"]["true"], blended(grid, truth), rtol=1e-5)
    assert ternary["runs"]["y"] == simulation["responses"]
    assert set(charts["figures"]) == {"residuals"}
    assert "cox" not in charts


def test_a_bounded_triangle_is_drawn_only_where_the_bounds_allow_and_up_to_each_bound(api, plotly):
    """Each upper bound falls between two steps of the lattice, which starts from the lower bounds (#1531)."""
    design = make(api, "extreme vertices, quadratic", 3)
    y = blended(proportions(design), TRUE_THREE).tolist()
    grid = api.ok("api_plots", {**held_of(design), "responses": y})["ternary"]["grid"]
    for key, (low, high) in zip("abc", [(0.2, 0.7), (0.1, 0.6), (0.0, 0.5)], strict=True):
        assert min(grid[key]) == pytest.approx(low), key
        assert max(grid[key]) == pytest.approx(high), key
    np.testing.assert_allclose(np.add(np.add(grid["a"], grid["b"]), grid["c"]), 1.0, atol=1e-9)
    assert len(set(zip(grid["a"], grid["b"], grid["c"], strict=True))) == len(grid["a"]), "no blend twice"
    drawn = np.column_stack([grid["a"], grid["b"], grid["c"]])
    corners = [(0.2, 0.6, 0.2), (0.7, 0.1, 0.2), (0.2, 0.3, 0.5), (0.7, 0.3, 0.0), (0.4, 0.1, 0.5), (0.4, 0.6, 0.0)]
    for corner in corners:  # a linear model's best blend is at a corner, which the star then sits on
        assert np.abs(drawn - corner).max(axis=1).min() < 1e-9, corner


def corners_of(low: np.ndarray, high: np.ndarray, total: float) -> list[np.ndarray]:
    """Return the corners of the region of three proportions summing to ``total``: two on a bound, one the rest."""
    found = []
    for i, j in itertools.combinations(range(3), 2):
        for at_i, at_j in itertools.product((low[i], high[i]), (low[j], high[j])):
            corner = np.empty(3)
            corner[[i, j]], corner[3 - i - j] = (at_i, at_j), total - at_i - at_j
            if low[3 - i - j] - 1e-9 <= corner[3 - i - j] <= high[3 - i - j] + 1e-9:
                found.append(corner)
    return found


@pytest.mark.parametrize(
    ("low", "high", "total", "off"),
    [
        ((0.05, 0.0, 0.1), (0.4, 0.3, 0.6), 0.8, 0.0),  # of three of four components, the fourth held at 0.2
        ((0.0, 0.1558, 0.0), (0.837, 1.0, 1.0), 1.0, 0.0036),  # two corners less than a step apart, at the tip
    ],
    ids=["three sharing 0.8", "two corners at the lattice's tip"],
)
def test_the_lattice_of_a_triangle_reaches_its_bounds_and_its_corners(bootstrap, low, high, total, off):
    """Each blend sums to the total within its bounds, and each corner of the region is on the grid or near it (#1531).

    At the lattice's tip the one blend past an upper bound has two corners within a step of it, where the upper bound
    meets each lower bound: it is moved between them, less than half a step from each, as one point can be.
    """
    low, high = np.array(low), np.array(high)
    grid, places = bootstrap._lattice(low, high, total)
    assert len(places) == len(grid)
    np.testing.assert_allclose(grid.sum(axis=1), total, atol=1e-9)
    assert (grid >= low - 1e-9).all()
    assert (grid <= high + 1e-9).all()
    np.testing.assert_allclose(grid.max(axis=0), np.minimum(high, total - (low.sum() - low)), atol=1e-9)
    step = (total - low.sum()) / bootstrap.TERNARY_STEPS
    misses = [np.abs(grid - corner).max(axis=1).min() for corner in corners_of(low, high, total)]
    assert max(misses) == pytest.approx(off, abs=1e-4)
    assert max(misses) < step / 2


def test_four_components_are_traced_along_their_cox_directions(api, plotly):
    design = make(api, "simplex lattice, degree 2", 4, n_replicates=2)
    y = blended(proportions(design), TRUE_BLEND).tolist()
    cox = api.ok("api_plots", {**held_of(design), "responses": y})["cox"]
    assert [t["component"] for t in cox["traces"]] == ["A", "B", "C", "D"]
    assert cox["reference"] == pytest.approx(dict.fromkeys("ABCD", 0.25))
    at_reference = blended(pd.DataFrame([cox["reference"]]), TRUE_BLEND)[0]
    for trace in cox["traces"]:
        assert [trace["change"][0], trace["change"][-1]] == pytest.approx([-0.25, 0.75]), "from 0 to 1"
        middle = int(np.argmin(np.abs(trace["change"])))
        assert trace["change"][middle] == pytest.approx(0.0, abs=1e-9)
        assert trace["fitted"][middle] == pytest.approx(at_reference, rel=1e-5), "every trace crosses the others there"
        assert trace["true"] is None


def test_four_components_are_drawn_over_a_triangle_of_three_the_others_held_at_the_reference_blend(api, plotly):
    design = make(api, "simplex lattice, degree 2", 4, n_replicates=2)
    y = blended(proportions(design), TRUE_BLEND).tolist()
    charts = api.ok("api_plots", {**held_of(design), "responses": y})
    triangle = charts["ternary"]
    # By default the three whose Cox traces move the fitted response most; here B moves it least, and is held.
    span = {t["component"]: np.ptp(t["fitted"]) for t in charts["cox"]["traces"]}
    assert min(span, key=span.get) == "B"
    assert (triangle["components"], triangle["held"], triangle["chosen"]) == (["A", "C", "D"], {"B": 0.25}, False)
    assert triangle["sum"] == pytest.approx(0.75), "the three share what B leaves: real proportions, not rescaled"
    grid = pd.DataFrame({n: triangle["grid"][key] for n, key in zip("ACD", "abc", strict=True)})
    np.testing.assert_allclose(grid.sum(axis=1), 0.75, atol=1e-9)
    assert len(grid) == 41 * 42 // 2
    np.testing.assert_allclose(triangle["grid"]["fitted"], blended(grid.assign(B=0.25), TRUE_BLEND), rtol=1e-5)
    assert triangle["runs"]["y"] == [], "a run of four components is not on this triangle"
    assert "cox" in charts, "the Cox traces stay beside it"


def test_the_reader_picks_the_three_and_the_best_blend_holds_the_others(api, plotly):
    design = make(api, "simplex lattice, degree 2", 4, n_replicates=2)
    y = blended(proportions(design), TRUE_BLEND).tolist()
    best = {"A": 0.4, "B": 0.1, "C": 0.2, "D": 0.3}
    request = {**held_of(design), "responses": y, "best": best, "triangle": ["D", "B", "A"]}
    triangle = api.ok("api_plots", request)["ternary"]
    assert (triangle["components"], triangle["chosen"]) == (["D", "B", "A"], True), "in the order picked"
    assert triangle["held"] == {"C": 0.2}
    assert triangle["sum"] == pytest.approx(0.8)
    for bad in (["A", "B"], ["A", "A", "B"], ["A", "B", "E"], "ABC"):
        refusal = api.error("api_plots", {**request, "triangle": bad})
        assert refusal == "Pick three different components of the study to draw the triangle over."


def test_no_triangle_when_the_held_components_leave_the_three_nothing_to_share(api, plotly):
    design = make(api, "simplex lattice, degree 2", 4, n_replicates=2)
    y = blended(proportions(design), TRUE_BLEND).tolist()
    request = {**held_of(design), "responses": y, "best": {"A": 0.0, "B": 0.0, "C": 0.0, "D": 1.0}}
    charts = api.ok("api_plots", {**request, "triangle": ["A", "B", "C"]})
    assert "ternary" not in charts
    assert "cox" in charts


def test_an_overlay_of_four_components_has_no_triangle_without_a_blend_or_with_nothing_left_to_share(bootstrap):
    spec = {"design_type": "simplex_lattice", "factors": components(*"ABCD", **dict.fromkeys("ABCD", (0.0, 1.0)))}
    assert bootstrap._picture_blends(spec, None, None) is None, "no blend found to hold the others at"
    held_all = np.array([0.0, 0.0, 0.0, 1.0])
    assert bootstrap._picture_blends(spec, held_all, ["A", "B", "C"]) is None, "D leaves the three nothing"
    blends, grid, _, three, held = bootstrap._picture_blends(spec, np.array([0.1, 0.2, 0.3, 0.4]), None)
    assert (three, held) == (["B", "C", "D"], {"A": 0.1}), "the three with the largest fractions"
    np.testing.assert_allclose(blends.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(grid.sum(axis=1), 0.9, atol=1e-9)
    model = [{"term": name, "coefficient": 1.0} for name in "ABCD"]
    assert bootstrap._blend_picture(spec, {"y": model}, lambda _, z: (z > 0, [1.0]), None) is None, "the picture too"


# --------------------------------------------------------------------------- the workbook and renaming
def test_a_mixture_comes_back_from_its_workbook_as_a_mixture(api):
    design = make(api, "extreme vertices, quadratic", 3)
    held = held_of(design)
    simulation = api.ok("api_simulate", {**held, "seed": 2})
    responses = simulation["responses"]
    sources = ["simulated"] * len(responses)
    book = api.ok("api_workbook", {**held, "responses": responses, "sources": sources, "model": "scheffe_linear"})
    stored = sheets_of(book["xlsx_base64"])["Runs"]
    np.testing.assert_allclose(stored[["A", "B", "C"]].sum(axis=1), 1.0, atol=1e-9)
    back = api.ok("api_read_workbook", {"xlsx_base64": book["xlsx_base64"]})
    assert back["spec"]["design_type"] == "extreme_vertices"
    assert back["spec"]["factors"] == design["spec"]["factors"]
    assert back["spec"]["analysis_model"] == "scheffe_linear", "the model the reader analyzed with"
    assert back["responses"] == responses
    assert back["sources"] == sources
    np.testing.assert_allclose(proportions(back), proportions(design))
    whole = api.ok("api_analyze", {"xlsx_base64": book["xlsx_base64"]})
    runs = api.ok("api_analyze_runs", {**held, "responses": responses, "model": "scheffe_linear"})
    assert [c["coefficient"] for c in whole["coefficients"]] == pytest.approx(
        [c["coefficient"] for c in runs["coefficients"]]
    )


def test_renaming_a_mixture_s_components_keeps_its_runs_and_its_notes(api):
    design = make(api, "simplex lattice, degree 2", 3)
    held = held_of(design)
    simulation = api.ok("api_simulate", {**held, "seed": 1})
    names = {"A": "Water", "B": "Oil", "C": "Wax"}
    factors = [{**f, "name": names[f["name"]]} for f in design["spec"]["factors"]]
    sent = {**held, "facts": design["facts"], "outside_range": []}
    renamed = api.ok("api_relabel", {"design": sent, "factors": factors, "simulation": simulation})
    assert renamed["spec"]["design_type"] == "simplex_lattice"
    assert renamed["columns"] == ["Std order", "Run order", "Water", "Oil", "Wax", "y"]
    assert renamed["facts"] == design["facts"], "no note names a component"
    assert renamed["simulation"]["equation"] == "y = 54·Water + 48·Oil + 51·Wax + 12·Water·Oil - 10·Oil·Wax"
    made = api.ok("api_make_design", {"design_type": "simplex_lattice", "factors": factors})
    assert made["rows"] == held["rows"], "renaming gives what making the design under the new names gives"
    analysed = api.ok(
        "api_analyze_runs",
        {
            "spec": renamed["spec"],
            "columns": renamed["columns"],
            "rows": held["rows"],
            "responses": simulation["responses"],
        },
    )
    assert [c["label"] for c in analysed["coefficients"]] == [
        "Water",
        "Oil",
        "Wax",
        "Water·Oil",
        "Water·Wax",
        "Oil·Wax",
    ]


# --------------------------------------------------------------------------- with the other parts of Learn
def two_responses(api) -> tuple[dict, dict]:
    """Make a simplex lattice measuring a hardness to maximize and a cost to minimize; simulate both."""
    responses = [{"name": "Hardness", "goal": "maximize", "units": "HV"}, {"name": "Cost", "goal": "minimize"}]
    design = make(api, "simplex lattice, degree 2", 3, n_replicates=2, responses=responses)
    return held_of(design), api.ok("api_simulate", {**held_of(design), "seed": 2})


def test_a_mixture_measures_several_responses_each_from_its_own_process(api):
    held, simulation = two_responses(api)
    assert held["columns"][-2:] == ["Hardness", "Cost"]
    first = {t["term"]: t["coefficient"] for t in simulation["truth"]}
    second = {t["term"]: t["coefficient"] for t in simulation["more"]["Cost"]["truth"]}
    # The second process is the first turned one component along: B takes A's part, C takes B's, A takes C's.
    assert first == {"A": 54.0, "B": 48.0, "C": 51.0, "A:B": 12.0, "B:C": -10.0}
    assert second == {"A": 51.0, "B": 54.0, "C": 48.0, "B:C": 12.0, "A:C": -10.0}
    assert simulation["more"]["Cost"]["seed"] != simulation["seed"]


def test_each_response_of_a_mixture_is_fitted_and_drawn_on_its_own(api, plotly):
    held, simulation = two_responses(api)
    results = {
        "responses": simulation["responses"],
        "more_responses": {"Cost": simulation["more"]["Cost"]["responses"]},
    }
    cost = {**held, **results, "response": "Cost", "truth": simulation["more"]["Cost"]["truth"]}
    analysis = api.ok("api_analyze_runs", cost)
    assert analysis["equation"].startswith("Cost = ")
    for c in analysis["coefficients"]:
        assert c["true_value"] == pytest.approx(
            {t["term"]: t["coefficient"] for t in simulation["more"]["Cost"]["truth"]}.get(c["term"], 0.0)
        )
    assert "ternary" in api.ok("api_plots", cost)


def test_each_response_of_a_mixture_has_its_own_best_blend_and_they_are_balanced(api):
    """Each response's best blend is the peak of its own fitted model: Hardness's without C, Cost's without B."""
    held, simulation = two_responses(api)
    results = {
        "responses": simulation["responses"],
        "more_responses": {"Cost": simulation["more"]["Cost"]["responses"]},
    }
    for response, (kept, left_out) in {"Hardness": ("AB", "C"), "Cost": ("AC", "B")}.items():
        sent = {**held, **results, "response": response}
        best = api.ok("api_best_settings", sent)
        blend = {s["name"]: s["value"] for s in best["settings"]}
        assert sum(blend.values()) == pytest.approx(1.0), response
        assert blend[left_out] == 0.0, response
        fitted = {c["term"]: c["coefficient"] for c in api.ok("api_analyze_runs", sent)["coefficients"]}
        first, second, both = fitted[kept[0]], fitted[kept[1]], fitted[f"{kept[0]}:{kept[1]}"]
        # Along the edge, the response is second + (first - second + both) x - both x^2, at x of the first component.
        sign = 1 if best["goal"] == "maximize" else -1
        assert sign * both > 0, "the fitted edge curves the way that puts its best inside the edge"
        assert blend[kept[0]] == pytest.approx((first - second + both) / (2 * both), abs=1e-4), response
    balance = api.ok("api_balance", {**held, **results})
    assert balance["balanced"] is True, "the two goals are balanced over the blends"
    assert balance["aimed"] == ["Hardness", "Cost"]
    assert sum(s["value"] for s in balance["settings"]) == pytest.approx(1.0)


# --------------------------------------------------------------------------- what if: a blend's prediction
def test_what_if_predicts_a_blend_from_the_scheffe_fit_with_its_intervals(api, bootstrap):
    """Each component's column is its proportion as it is, so the page predicts any blend from the numbers sent."""
    design = make(api, "simplex centroid", 3, n_replicates=2)
    noise = np.random.default_rng(1).normal(0, 0.5, design["n_runs"])
    y = blended(proportions(design), TRUE_THREE) + noise
    reply = api.ok("api_predictors", {**held_of(design), "responses": y.tolist()})
    assert reply["mixture"] is True
    assert reply["factors"] == [{"name": n, "kind": "component", "low": 0.0, "high": 1.0} for n in "ABC"]
    [fit] = reply["responses"]
    assert fit["formula"] == "scheffe_quadratic"
    assert "Intercept" not in [":".join(t) for t in fit["terms"]], "a Scheffé model has no intercept"
    blend = {"A": 0.5, "B": 0.3, "C": 0.2}
    row = np.array([np.prod([blend[p] for p in parts]) for parts in fit["terms"]])
    predicted = row @ np.array(fit["coefficients"])
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist()})
    coefficients = {c["term"]: c["coefficient"] for c in analysis["coefficients"]}
    expected = sum(v * np.prod([blend[p] for p in t.split(":")]) for t, v in coefficients.items())
    assert predicted == pytest.approx(expected, rel=1e-9), "the analysis's own model"
    assert fit["df"] == design["n_runs"] - 6
    assert fit["max_leverage"] < 1


def test_what_if_codes_a_process_variable_from_its_range_beside_the_blend(api):
    factors = [*components("A", "B"), {"name": "T", "low": 40, "high": 80, "units": "C", "process": True}]
    design = api.ok("api_make_design", {"design_type": "mixture_process", "factors": factors})
    blends = proportions_and_process(design)
    y = 10 * blends["A"] + 4 * blends["B"] + 2 * blends["A"] * (blends["T"] - 60) / 20
    reply = api.ok("api_predictors", {**held_of(design), "responses": y.tolist()})
    assert [f["kind"] for f in reply["factors"]] == ["component", "component", "numeric"]
    assert reply["factors"][2] == {"name": "T", "kind": "numeric", "low": 40, "high": 80}
    assert reply["responses"][0]["coefficients"], "the model of both is fitted"


def test_what_if_says_why_a_response_cannot_be_fitted_and_waits_for_one_without_results(api):
    design = make(api, "simplex lattice, degree 1", 3)
    reply = api.ok("api_predictors", {**held_of(design), "responses": [None] * design["n_runs"]})
    assert reply["responses"][0]["waiting"] is True
    y = blended(proportions(design), TRUE_THREE)
    reply = api.ok("api_predictors", {**held_of(design), "responses": y.tolist(), "models": {"y": "scheffe_cubic"}})
    assert "error" in reply["responses"][0]


def proportions_and_process(design: dict) -> pd.DataFrame:
    """Return a design's runs as their proportions and process settings, a column per factor."""
    return run_sheet(design)[[f["name"] for f in design["spec"]["factors"]]].astype(float)
