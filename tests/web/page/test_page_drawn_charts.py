"""The charts the page draws itself, each beside the library's own chart of the same thing, for one study.

Most charts are the library's figures. ``web/charts.js`` builds the others in JavaScript from numbers Python sends, so
two programs draw the same thing: these tests hold the two to each other, by the bars, the points and the ends of the
intervals. Where the two are meant to differ, the test says in what, so that a new difference fails here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline

from process_improve.experiments import analyze_experiment
from tests.web._support import FACTORS, coded, factors_named, held_of, quadratic, run_sheet
from tests.web.api.test_balance import TWO, balanced, design_of, results_of
from tests.web.api.test_mixture import TRUE_BLEND, TRUE_THREE, blended, make, proportions
from tests.web.page.test_true_sentences import written

#: The page's colors, which a figure reads from the document when it is not given them.
COLOURS = {
    "fg": "#1d1d1f",
    "muted": "#5f6368",
    "line": "#dcd8ce",
    "accent": "#2c5f7c",
    "warn": "#a35f00",
    "ok": "#1e7b3a",
    "error": "#b3261e",
    "panel": "#ffffff",
}


def drawn(node: str, name: str, *args: object) -> dict:
    """Return the figure that one of the page's functions builds."""
    (figure,) = written(node, "charts.js", [(name, [*args, COLOURS])])
    return figure


def of_library(plot_type: str, X: pd.DataFrame, y: object = None, analysis: dict | None = None, **options: object):
    """Return the library's chart of the runs, as its specification: its layers, and what its metadata says."""
    plots = pytest.importorskip("process_improve.experiments.visualization.plots")
    runs = X if y is None else X.assign(y=np.asarray(y, dtype=float))
    measured = {} if y is None else {"response_column": "y"}
    plot = plots.create_plot(
        plot_type, analysis_results=analysis or {}, design_data=runs.to_dict("records"), **measured, **options
    )
    return plot.to_spec()


def layer(spec, name: str):
    """Return the named layer of a chart of one panel."""
    (found,) = [one for one in spec.panels[0].layers if one.name == name]
    return found


def fitted_by_library(X: pd.DataFrame, y: object, model: str, *kinds: str) -> dict:
    return analyze_experiment(X, pd.Series(np.asarray(y, dtype=float), name="y"), model=model, analysis_type=[*kinds])


def pretty(term: str) -> str:
    """Write a term as both sides label it."""
    return term.replace("I(", "").replace(" ** 2)", "²").replace(":", "·")


def bars_of(figure: dict) -> dict[str, tuple[float, float | None]]:
    """Return each bar of a page's figure by its term, from the top: its length and half its interval."""
    found = {}
    for trace in figure["data"]:
        if trace["type"] == "bar":
            halves = trace["error_x"].get("array") or [None] * len(trace["x"])
            found |= dict(zip(trace["y"], zip(trace["x"], halves, strict=True), strict=True))
    return {term: found[term] for term in figure["layout"]["yaxis"]["categoryarray"]}


# ------------------------------------------------------------------------------------------ the size of each term
@pytest.fixture(scope="module")
def curved(api) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Make a central composite design of three factors: its coded runs, results with noise, and the page's analysis."""
    design = api.ok("api_make_design", {"design_type": "ccd", "factors": FACTORS, "n_center_points": 4})
    x = coded(run_sheet(design), FACTORS)
    y = (quadratic(run_sheet(design)) + np.random.default_rng(0).normal(0, 1, len(x))).round(2)
    request = {**held_of(design), "responses": y.tolist(), "model": "quadratic"}
    return x, y, api.ok("api_analyze_runs", request)


def test_the_effects_are_the_bars_of_the_library_s_pareto_chart_in_its_order(node, curved):
    """The same bars. The page's interval is the study's; the library draws one standard error."""
    x, y, analysis = curved
    bars = bars_of(drawn(node, "effectsFigure", analysis["coefficients"], {}))
    spec = of_library("pareto", x, y, fitted_by_library(x, y, "quadratic", "coefficients", "effects"), rank_by="effect")
    terms = spec.metadata["terms"]
    assert list(bars) == [pretty(t["term"]) for t in terms]
    np.testing.assert_allclose([size for size, _ in bars.values()], [t["effect"] for t in terms], rtol=1e-9)

    errors = fitted_by_library(x, y, "quadratic", "effects")["effect_std_errors"]
    times = stats.t.ppf(0.975, len(y) - 10)  # the intercept, 3 factors, 3 squares and 3 interactions
    np.testing.assert_allclose(
        [half for _, half in bars.values()], [times * errors[t["term"]] for t in terms], rtol=1e-9
    )


def test_the_pareto_plot_ranks_coefficients_where_the_library_s_ranks_effects(node, curved):
    """A factor's effect is twice its coefficient and a square's is once, so with squares the orders can differ.

    Here T² has the largest coefficient and T the largest effect: the page's plot starts with the first and the
    library's chart with the second.
    """
    x, y, analysis = curved
    bars = bars_of(drawn(node, "paretoFigure", analysis["coefficients"], False, None))
    spec = of_library("pareto", x, y, fitted_by_library(x, y, "quadratic", "coefficients", "effects"), rank_by="effect")
    effects = {pretty(t["term"]): abs(t["effect"]) for t in spec.metadata["terms"]}
    halves = {term: size / (1 if term.endswith("²") else 2) for term, size in effects.items()}
    assert {term: size for term, (size, _) in bars.items()} == pytest.approx(halves, rel=1e-9)
    assert list(bars) == sorted(halves, key=halves.get, reverse=True)
    assert (list(bars)[0], list(effects)[0]) == ("T²", "T")  # noqa: RUF015 - a call to next is refused here


def test_the_pareto_plot_of_a_fit_that_uses_every_run_is_the_library_s_at_half_its_scale(api, node):
    """No square in the model, so the order is the library's, and Lenth's two margins stand at the same places."""
    factors = factors_named(*"ABCDEFG")
    design = api.ok(
        "api_make_design",
        {"design_type": "fractional_factorial", "factors": factors, "resolution": 3, "n_center_points": 0},
    )
    x = coded(run_sheet(design), factors)
    y = (50 + 6 * x["A"] - 3 * x["C"] + np.random.default_rng(1).normal(0, 1, len(x))).round(2)
    assert len(x) == 8, "seven factors and the intercept use every run"
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist(), "model": "main_effects"})
    figure = drawn(node, "paretoFigure", analysis["coefficients"], False, analysis["lenth"])
    kinds = ("coefficients", "effects", "lenth_method")
    spec = of_library("pareto", x, y, fitted_by_library(x, y, "main_effects", *kinds))
    bars = bars_of(figure)
    assert list(bars) == [t["term"] for t in spec.metadata["terms"]]
    np.testing.assert_allclose(
        [2 * size for size, _ in bars.values()], [abs(t["effect"]) for t in spec.metadata["terms"]], rtol=1e-9
    )
    margins = [note.value for note in spec.panels[0].annotations if note.axis == "y"]
    assert len(margins) == 2
    assert [2 * shape["x0"] for shape in figure["layout"]["shapes"]] == pytest.approx(margins, rel=1e-6)


def test_the_runs_at_each_level_and_their_averages_are_the_library_s_main_effects_plot(api, node):
    """The page adds each average's interval, from its own level's runs, which the library's plot does not have."""
    factor = FACTORS[:1]
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factor, "n_replicates": 4})
    x = run_sheet(design)[["T"]]
    y = (50 + 0.1 * x["T"] + np.random.default_rng(3).normal(0, 1, len(x))).round(2)
    comparison = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist()})["comparison"]
    runs, averages = drawn(node, "levelsFigure", comparison, {"response": "y"})["data"]
    points, line = of_library("main_effects", x, y).panels[0].layers

    def places(pairs: object) -> list[tuple[float, float]]:
        return sorted((float(level), value) for level, value in pairs)

    ours = places(zip([level for _, level in runs["customdata"]], runs["y"], strict=True))
    assert ours == places((one["level"], one["mean_response"]) for one in points.data)
    assert [float(level) for level in averages["customdata"]] == [float(one["level"]) for one in line.data]
    assert averages["y"] == pytest.approx([one["mean_response"] for one in line.data], rel=1e-12)
    for level, value, half in zip(averages["customdata"], averages["y"], averages["error_y"]["array"], strict=True):
        at = y[x["T"] == float(level)]
        assert value + half == pytest.approx(stats.t.interval(0.95, len(at) - 1, at.mean(), stats.sem(at))[1])


# ------------------------------------------------------------------------------------------------- a mixture
def test_the_triangle_is_the_library_s_surface_with_its_runs(api, node):
    """The page colors a grid of blends and the library draws contours: each lies where the grid has its level."""
    design = make(api, "simplex lattice, degree 2", 3, n_replicates=2)
    x = proportions(design)
    y = (blended(x, TRUE_THREE) + np.random.default_rng(2).normal(0, 0.5, len(x))).round(2)
    charts = api.ok("api_plots", {**held_of(design), "responses": y.tolist()})
    surface, runs = drawn(node, "ternaryFigure", charts["ternary"], {"response": "y"})["data"]
    analysis = fitted_by_library(x, y, "scheffe_quadratic", "coefficients", "effects")
    spec = of_library("ternary", x, y, analysis)
    assert spec.metadata["components"] == charts["ternary"]["components"]

    def blends(points: list[dict]) -> np.ndarray:
        """Return the first and the third proportion of points on the library's picture, a triangle of side 1."""
        up = np.array([p["y"] for p in points]) / (np.sqrt(3) / 2)
        return np.column_stack([up, np.array([p["x"] for p in points]) - up / 2])

    on_page = LinearNDInterpolator(np.column_stack([surface["a"], surface["c"]]), surface["customdata"])
    reach = np.ptp(surface["customdata"])
    assert len(spec.metadata["levels"]) >= 4
    for level in spec.metadata["levels"]:
        contour = [p for p in layer(spec, f"y = {level:g}").data if p["y"] is not None]
        at = np.clip(blends(contour), 0, 1)
        np.testing.assert_allclose(on_page(at), level, atol=2e-3 * reach)
    drawn_runs = np.round(np.column_stack([runs["a"], runs["c"]]), 9)
    np.testing.assert_allclose(
        sorted(drawn_runs.tolist()), sorted(blends(layer(spec, "Runs").data).tolist()), atol=1e-9
    )


def test_the_cox_traces_are_the_library_s_lines(api, node):
    """The page rounds the response to six figures, which is all that is between the two."""
    design = make(api, "simplex lattice, degree 2", 4, n_replicates=2)
    x = proportions(design)
    y = (blended(x, TRUE_BLEND) + np.random.default_rng(2).normal(0, 0.5, len(x))).round(2)
    cox = api.ok("api_plots", {**held_of(design), "responses": y.tolist()})["cox"]
    lines = drawn(node, "coxFigure", cox, {"response": "y"})["data"]
    analysis = fitted_by_library(x, y, "scheffe_quadratic", "coefficients", "effects")
    spec = of_library("cox_trace", x, y, analysis)
    assert [line["name"] for line in lines] == ["A", "B", "C", "D"]
    for line in lines:
        theirs = pd.DataFrame(layer(spec, line["name"]).data)
        np.testing.assert_allclose(line["x"], theirs["change"], atol=1e-9)
        np.testing.assert_allclose(line["y"], theirs["response"], rtol=5e-6)


# --------------------------------------------------------------------------------------------- the design's own
def test_the_correlation_map_holds_the_library_s_correlations(api, node):
    """The page lists the squares before the interactions, and the library after them: each pair is the same."""
    settings = [[-1, 1, -1], [1, -1, 1], [1, 0, -1], [-1, -1, 1], [0, 1, 1], [1, 1, 0], [-1, 0, 0], [0, -1, -1]]
    asked = {"design_type": "given", "factors": factors_named(*"ABC"), "runs": settings}
    found = api.ok("api_correlations", held_of(api.ok("api_make_design", asked)))
    (heat,) = drawn(node, "correlationFigure", found["terms"], found["matrix"], 3)["data"]
    x = pd.DataFrame(settings, columns=list("ABC"), dtype=float)
    style = of_library("correlation_map", x, model="main_effects").panels[0].layers[0].style
    theirs = pd.DataFrame(style["z_matrix"], index=style["y_grid"], columns=style["x_grid"], dtype=float)
    ours = pd.DataFrame(heat["z"], index=heat["y"], columns=heat["x"], dtype=float)
    assert ours.index.tolist() == ["A", "B", "C", "A²", "B²", "C²", "A·B", "A·C", "B·C"]
    assert set(ours.index) == set(theirs.index)
    assert ours.to_numpy().min() < -0.2, "a pair that moves opposite ways, for its sign"
    np.testing.assert_allclose(ours, theirs.loc[ours.index, ours.columns], atol=1e-9)


def test_the_fds_curve_is_the_library_s_in_units_of_the_noise_variance(api, node, curved):
    """The library's plot multiplies the prediction variance by the number of runs. The page does not, and says so."""
    x, _, _ = curved
    design = api.ok("api_make_design", {"design_type": "ccd", "factors": FACTORS, "n_center_points": 4})
    compared = api.ok("api_compare", {"model": "main_quadratic", "designs": [{"label": "CCD", **held_of(design)}]})
    (figure,) = written(node, "charts.js", [("fdsFigure", [compared["fds"]])])
    (curve,) = figure["data"]
    assert figure["layout"]["yaxis"]["title"]["text"] == "Prediction variance / σ²"
    asked = compared["fds_asked"]
    sampled = {"n_samples": asked["n_samples"], "random_state": asked["random_state"]}
    theirs = pd.DataFrame(of_library("fds_plot", x, model=asked["model"], **sampled).panels[0].layers[0].data)
    np.testing.assert_allclose(curve["x"], theirs["fraction"], atol=1e-12)
    np.testing.assert_allclose(np.array(curve["y"]) * len(x), theirs["spv"], rtol=1e-6)


# --------------------------------------------------------------------------------------------- two factors
def between(style: dict, across: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Return the surface a library's layer draws at points between those of its grid: a cubic, so exact for these."""
    surface = RectBivariateSpline(style["y_grid"], style["x_grid"], np.asarray(style["z_matrix"], dtype=float))
    return surface.ev(up.ravel(), across.ravel())


def test_the_overlay_shades_the_library_s_sweet_spot_and_draws_its_limits(api, node):
    held = design_of(api, TWO)
    results = results_of(held)
    reply = balanced(api, held, {"Yield": {"low": 58}, "Cost": {"high": 22}})
    overlay = reply["overlay"]
    figure = drawn(node, "overlayFigure", overlay, reply["responses"], {})
    shaded, *lines = [trace for trace in figure["data"] if trace["type"] == "contour"]

    x = coded(run_sheet(held), FACTORS[:2])
    fits = {
        "Yield": fitted_by_library(x, results["responses"], "quadratic", "coefficients"),
        "Cost": fitted_by_library(x, results["more_responses"]["Cost"], "quadratic", "coefficients"),
    }
    models = [{"name": name, "coefficients": fit["coefficients"]} for name, fit in fits.items()]
    limits = [{"low": 58.0, "goal": "maximize"}, {"high": 22.0, "goal": "minimize"}]
    bounded = [{**one, **limit} for one, limit in zip(models, limits, strict=True)]
    pair = [overlay["x"], overlay["y"]]
    spec = of_library("overlay", x, None, {"optimization": {"responses": bounded}}, factors_to_plot=pair)

    grid = np.array(overlay["grid"])
    across, up = np.meshgrid(grid, grid)
    for trace, name, limit in zip(lines, fits, (58, 22), strict=True):
        style = layer(spec, name).style
        assert trace["contours"]["start"] == style["contours"]["start"] == limit
        theirs = between(style, across, up)
        np.testing.assert_allclose(np.ravel(trace["z"]), theirs, rtol=1e-5)
    margins = between(layer(spec, "Sweet spot").style, across, up)
    clear = np.abs(margins) > 0.01  # not on the edge, where a grid of 50 and one of 51 can read either way
    acceptable = np.array(shaded["z"])[1:-1, 1:-1].ravel()  # inside the border of zeros
    assert 0 < acceptable.sum() < acceptable.size
    np.testing.assert_array_equal(acceptable[clear], (margins > 0)[clear])


def test_the_what_if_map_is_the_library_s_contour_plot(api, node):
    design = api.ok("api_make_design", {"design_type": "ccd", "factors": FACTORS, "n_center_points": 4})
    x = coded(run_sheet(design), FACTORS)
    y = quadratic(run_sheet(design)).round(2)
    reply = api.ok("api_predictors", {**held_of(design), "responses": y.tolist(), "models": {"y": "quadratic"}})
    settings = {"T": 175, "P": 2.5, "F": 12}
    fit = reply["responses"][0]
    (surface,) = written(node, "best.js", [("surfaceOf", [fit, reply["factors"], settings, ["T", "P"]])])
    words = {"label": "y", "axes": [{"name": "T"}, {"name": "P"}], "at": [175, 2.5]}
    drawn_map = drawn(node, "mapFigure", surface, words)["data"][0]
    analysis = fitted_by_library(x, y, "quadratic", "coefficients")
    held = {"F": (12 - 15) / 5}
    spec = of_library("contour", x, y, analysis, factors_to_plot=["T", "P"], hold_values=held)
    (style,) = [one.style for one in spec.panels[0].layers if "z_matrix" in (one.style or {})]
    across, up = np.meshgrid((np.array(drawn_map["x"]) - 175) / 25, np.array(drawn_map["y"]) - 2)
    theirs = between(style, across, up)
    np.testing.assert_allclose(np.ravel(drawn_map["z"]), theirs, rtol=1e-6)
