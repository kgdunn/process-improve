# (c) Kevin Dunn, 2010-2026. MIT License.
"""Each plot of a fitted model draws that model's own prediction.

The oracle is statsmodels, called on the same formula and the same runs in their own units: its
``predict`` at a setting is what a plot must draw there, whatever the terms, the contrasts or the scale
the coefficients are on.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization.plots import create_plot, surfaces
from process_improve.visualization.spec import ChartSpec

#: Two factors in their own units, with the settings at coded -1 and +1.
RANGES = {"Temp": (150.0, 200.0), "Time": (10.0, 30.0)}


def _runs() -> pd.DataFrame:
    """Return a replicated 4 x 3 x 3 factorial: Temp, Time and a catalyst of three labels, in five blocks."""
    rows = list(itertools.product((150.0, 165.0, 185.0, 200.0), (10.0, 20.0, 30.0), "uvw")) * 2
    runs = pd.DataFrame(rows, columns=["Temp", "Time", "Cat"])
    x, z = (runs["Temp"] - 175) / 25, (runs["Time"] - 20) / 10
    cat = runs["Cat"].map({"u": 0.0, "v": 4.0, "w": -7.0})
    slope = runs["Cat"].map({"u": 1.0, "v": -3.0, "w": 6.0})
    runs["Block"] = np.arange(len(runs)) % 5 + 1
    noise = np.random.default_rng(3).normal(0, 0.4, len(runs))
    runs["y"] = 60 + 2 * x + 3 * z + 4 * x**2 * z - 5 * x**2 + cat + slope * x + 0.8 * runs["Block"] + noise
    return runs


def _actual(name: str, coded: float | np.ndarray) -> float | np.ndarray:
    """Return the setting in its own units of a coded one."""
    low, high = RANGES[name]
    return (low + high) / 2 + (high - low) / 2 * coded


#: The model fitted, the same model as statsmodels reads it, and the setting of each factor not drawn, for both.
MODELS = {
    "a square times a factor": ("Temp * Time + I(Temp ** 2) + I(Temp ** 2):Time", None, {}, [{}]),
    "a cube": ("Temp + I(Temp ** 2) + I(Temp ** 3) + Time", None, {}, [{}]),
    "labels, held at the last": ("Temp * Cat + Time", None, {"Cat": "w"}, [{"Cat": "w"}]),
    "labels, held at the first": ("Temp * Cat + Time", None, {"Cat": "u"}, [{"Cat": "u"}]),
    "labels written C()": ("Temp + C(Cat) + Time", None, {"Cat": "v"}, [{"Cat": "v"}]),
    "labels, not held": ("Temp * Cat + Time", None, {}, [{"Cat": c} for c in "uvw"]),
    "a named model of labels": (
        "interactions",
        "C(Block) + (Temp + Time + Cat) ** 2",
        {"Cat": "w"},
        [{"Cat": "w", "Block": b} for b in range(1, 6)],
    ),
    "a named model, labels not held": (
        "interactions",
        "C(Block) + (Temp + Time + Cat) ** 2",
        {},
        [{"Cat": c, "Block": b} for c in "uvw" for b in range(1, 6)],
    ),
    "blocks": ("Temp + Time + Block", "Temp + Time + C(Block)", {}, [{"Block": b} for b in range(1, 6)]),
    "blocks written C()": ("Temp + Time + C(Block)", None, {}, [{"Block": b} for b in range(1, 6)]),
}


@pytest.fixture(params=list(MODELS))
def fitted(request: pytest.FixtureRequest) -> tuple[dict[str, Any], Any, dict[str, Any], list[dict[str, Any]]]:
    """Return the analysis, what statsmodels predicts at coded settings, and the plot's options."""
    model, same, held, over = MODELS[request.param]
    runs = _runs()
    if "Block" not in (same or model) and model != "interactions":
        runs = runs.drop(columns="Block")
    analysis = analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients")
    oracle = smf.ols(f"y ~ {same or model}", runs).fit()

    def predict(temp: np.ndarray, time: np.ndarray) -> np.ndarray:
        """Return the prediction at coded settings, averaged over the levels of what is not held."""
        at = pd.DataFrame({"Temp": _actual("Temp", np.ravel(temp)), "Time": _actual("Time", np.ravel(time))})
        return np.mean([oracle.predict(at.assign(**other)).to_numpy() for other in over], axis=0)

    return analysis, predict, held, runs.to_dict("records")


def _draw(kind: str, fitted: tuple, **options: Any) -> Any:  # noqa: ANN401
    analysis, _, held, runs = fitted
    options = {"factors_to_plot": ["Temp", "Time"], "hold_values": held, **options}
    labels = [{"Cat": run["Cat"]} for run in runs]  # what names the levels, and no run to draw
    return create_plot(kind, analysis_results=analysis, design_data=labels, **options).to_spec()


@pytest.mark.parametrize("kind", ["contour", "surface_3d", "overlay"])
def test_a_grid_is_the_fitted_models_prediction(fitted: tuple, kind: str) -> None:
    style = next(layer.style for layer in _draw(kind, fitted).panels[0].layers if "z_matrix" in layer.style)
    x, y = np.meshgrid(style["x_grid"], style["y_grid"])
    np.testing.assert_allclose(np.ravel(style["z_matrix"]), fitted[1](x, y), rtol=1e-8)


def test_the_corners_and_traces_are_the_fitted_models_prediction(fitted: tuple) -> None:
    predict = fitted[1]
    corners = _draw("square_plot", fitted).metadata["vertices"]
    levels = np.array([corner["levels"] for corner in corners], dtype=float)
    np.testing.assert_allclose([c["value"] for c in corners], predict(levels[:, 0], levels[:, 1]), rtol=1e-8)

    temp, time = _draw("perturbation", fitted).panels[0].layers
    at = np.array([row["coded_level"] for row in temp.data])
    np.testing.assert_allclose([row["predicted"] for row in temp.data], predict(at, 0 * at), rtol=1e-8)
    np.testing.assert_allclose([row["predicted"] for row in time.data], predict(0 * at, at), rtol=1e-8)

    path = _draw("steepest_ascent_path", fitted)
    response, (along_temp, along_time) = path.panels[0].layers[0].data, path.panels[1].layers
    coded = [np.array([row["coded_level"] for row in layer.data]) for layer in (along_temp, along_time)]
    np.testing.assert_allclose([row["predicted"] for row in response], predict(*coded), rtol=1e-8)


def test_the_cube_holds_a_factor_of_labels_and_draws_the_fitted_prediction() -> None:
    runs = _runs().drop(columns="Block")
    runs["pH"] = np.where(np.arange(len(runs)) % 2, 7.0, 5.0)
    runs["y"] += 2.0 * (runs["pH"] - 6)
    model = "Temp * Cat + Time * pH"
    analysis = analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients")
    drawn = create_plot(
        "cube_plot", analysis_results=analysis, design_data=runs.to_dict("records"), hold_values={"Cat": "w"}
    ).to_spec()
    assert drawn.metadata["factors"] == ["Temp", "Time", "pH"]  # the factor of three labels has no range to draw
    levels = np.array([corner["levels"] for corner in drawn.metadata["vertices"]], dtype=float)
    at = pd.DataFrame({"Temp": _actual("Temp", levels[:, 0]), "Time": _actual("Time", levels[:, 1])})
    expected = smf.ols(f"y ~ {model}", runs).fit().predict(at.assign(pH=6 + levels[:, 2], Cat="w"))
    np.testing.assert_allclose([corner["value"] for corner in drawn.metadata["vertices"]], expected, rtol=1e-8)


def test_two_labels_are_held_by_name_or_by_their_code() -> None:
    runs = _runs().query("Cat != 'v'").drop(columns="Block")
    analysis = analyze_experiment(runs, response_column="y", model="Temp * Cat + Time", analysis_type="coefficients")
    oracle = smf.ols("y ~ Temp * Cat + Time", runs).fit()
    for held, label in (("w", "w"), (1.0, "w"), ("u", "u"), (-1.0, "u")):
        square = create_plot(
            "square_plot", analysis_results=analysis, factors_to_plot=["Temp", "Time"], hold_values={"Cat": held}
        ).to_spec()
        expected = float(oracle.predict(pd.DataFrame({"Temp": [200.0], "Time": [30.0], "Cat": [label]})).iloc[0])
        assert square.metadata["vertices"][-1]["value"] == pytest.approx(expected, rel=1e-9)


def test_the_response_drawn_is_on_the_scale_the_model_was_fitted_on() -> None:
    runs = _runs().drop(columns="Block")
    analysis = analyze_experiment(
        runs, response_column="y", model="Temp * Cat + Time", analysis_type="coefficients", transform="log"
    )
    square = create_plot(
        "square_plot",
        analysis_results=analysis,
        design_data=[{"Cat": label} for label in "uvw"],
        factors_to_plot=["Temp", "Time"],
        hold_values={"Cat": "w"},
    ).to_spec()
    oracle = smf.ols("np.log(y) ~ Temp * Cat + Time", runs).fit()
    expected = float(oracle.predict(pd.DataFrame({"Temp": [200.0], "Time": [30.0], "Cat": ["w"]})).iloc[0])
    assert square.metadata["vertices"][-1]["value"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("kind", ["contour", "surface_3d", "square_plot", "perturbation", "steepest_ascent_path"])
def test_a_term_that_cannot_be_evaluated_is_refused_by_name(kind: str) -> None:
    terms = {"Intercept": 1.0, "A": 2.0, "B": 1.0, "np.log(A)": 3.0}
    coefficients = [{"term": term, "coefficient": value} for term, value in terms.items()]
    with pytest.raises(ValueError, match=r"np\.log\(A\)"):
        create_plot(kind, analysis_results={"coefficients": coefficients}, factors_to_plot=["A", "B"]).to_spec()


@pytest.mark.parametrize(
    ("held", "message"),
    [
        ({"Cat": "z"}, r"'z'; hold it at one of \['u', 'v', 'w'\]\."),
        ({"Cat": 1.0}, r"1\.0; hold it at one of \['u', 'v', 'w'\]\."),
        ({"Time": "hot"}, "hold it at a number, in coded units"),
        ({"Block": 9}, r"9; hold it at one of \[1, 2, 3, 4, 5\]\."),
    ],
)
def test_a_setting_a_factor_does_not_have_is_refused(held: dict, message: str) -> None:
    analysis = analyze_experiment(_runs(), response_column="y", model="interactions", analysis_type="coefficients")
    for kind in ("perturbation", "profiler"):
        plot = create_plot(kind, analysis_results=analysis, factors_to_plot=["Temp"], hold_values=held)
        with pytest.raises(ValueError, match=message):
            plot.to_spec()


def test_a_factor_of_three_labels_has_no_range_to_draw_along() -> None:
    analysis = analyze_experiment(_runs(), response_column="y", model="interactions", analysis_type="coefficients")
    with pytest.raises(ValueError, match=r"has the labels \['u', 'v', 'w'\] and no coded range"):
        create_plot("contour", analysis_results=analysis, factors_to_plot=["Temp", "Cat"]).to_spec()


def test_a_run_is_on_the_surface_when_it_has_the_label_held() -> None:
    runs = _runs().drop(columns="Block")
    coded = runs.assign(Temp=(runs["Temp"] - 175) / 25, Time=(runs["Time"] - 20) / 10)
    analysis = analyze_experiment(coded, response_column="y", model="Temp * Cat + Time", analysis_type="coefficients")
    options = {
        "analysis_results": analysis,
        "design_data": coded.to_dict("records"),
        "response_column": "y",
        "factors_to_plot": ["Temp", "Time"],
    }
    held = create_plot("surface_3d", hold_values={"Cat": "v"}, **options).to_spec()
    assert held.metadata["n_runs"] == (runs["Cat"] == "v").sum()
    assert "n_runs" not in create_plot("surface_3d", **options).to_spec().metadata, "no run is at the average catalyst"


def test_the_best_settings_are_on_the_slice_held_at_their_label() -> None:
    """An optimizer sets a factor of two labels at -1 or +1, and the plot holds it by its name."""
    terms = {"Intercept": 10.0, "A": 1.0, "B": 2.0, "C": 3.0}
    response = {
        "name": "y",
        "goal": "maximize",
        "low": 5.0,
        "high": 16.0,
        "coefficients": [{"term": term, "coefficient": value} for term, value in terms.items()],
        "factor_coding": {"C": {"low": "hi", "high": "lo"}},
    }
    found = {"desirability": {"responses": [response], "optimal_coded": {"A": 1.0, "B": 1.0, "C": 1.0}}}
    for label, drawn in (("lo", True), ("hi", False)):
        spec = create_plot(
            "overlay", analysis_results=found, factors_to_plot=["A", "B"], hold_values={"C": label}
        ).to_spec()
        assert spec.metadata["best_settings"]["drawn"] is drawn
        surface = next(layer for layer in spec.panels[0].layers if layer.name == "y")
        assert surface.style["z_matrix"][-1][-1] == pytest.approx(16.0 if drawn else 10.0)


def test_the_runs_are_marked_where_the_model_draws_their_labels() -> None:
    """Two labels in ``C()``, True and False, and numbers for labels: each run is at its own level's place."""
    for low, high, dtype in (("new", "old", None), (False, True, None), (10, 9, "category")):
        runs = pd.DataFrame(list(itertools.product((-1.0, 1.0), (-1.0, 1.0), (low, high))) * 2, columns=["A", "B", "L"])
        runs["y"] = 50 + 5 * runs["A"] + 20 * (runs["L"] == high) + np.random.default_rng(0).normal(0, 0.1, len(runs))
        runs["L"] = runs["L"].astype(dtype) if dtype else runs["L"]
        for coding in ("auto", "actual"):
            analysis = analyze_experiment(
                runs, response_column="y", model="A + B + C(L)", analysis_type="coefficients", coding=coding
            )
            options = {"analysis_results": analysis, "design_data": runs.to_dict("records"), "response_column": "y"}
            contour, marked = create_plot("contour", factors_to_plot=["A", "L"], **options).to_spec().panels[0].layers
            corner = contour.style["z_matrix"][-1][-1]
            at_corner = [row["response"] for row in marked.data if row["x"] > 0.9 and row["y"] > 0.9]
            assert at_corner == pytest.approx([corner] * 4, abs=1.0)
            held = create_plot("surface_3d", factors_to_plot=["A", "B"], hold_values={"L": high}, **options).to_spec()
            assert held.metadata["n_runs"] == 8
            surface, on_slice = held.panels[0].layers
            assert max(row["z"] for row in on_slice.data) == pytest.approx(surface.style["z_matrix"][-1][-1], abs=1.0)


def test_a_formula_from_a_tools_caller_is_not_run() -> None:
    results = {
        "coefficients": [{"term": "Intercept", "coefficient": 1.0}, {"term": "A", "coefficient": 2.0}],
        "model_summary": {"formula": "y ~ A + I(__import__('os').getpid())"},
    }
    with pytest.raises(ValueError, match="dunder access"):
        create_plot("perturbation", analysis_results=results, factors_to_plot=["A"]).to_spec()


def test_a_log_in_the_formula_is_drawn() -> None:
    """The model keeps the actual scale, and the settings are put on it."""
    runs = _runs().drop(columns="Block")
    analysis = analyze_experiment(
        runs, response_column="y", model="np.log(Temp) + Time * Cat", analysis_type="coefficients"
    )
    oracle = smf.ols("y ~ np.log(Temp) + Time * Cat", runs).fit()
    trace = create_plot("perturbation", analysis_results=analysis, factors_to_plot=["Temp"], hold_values={"Cat": "v"})
    drawn = trace.to_spec().panels[0].layers[0].data
    at = pd.DataFrame({"Temp": [_actual("Temp", row["coded_level"]) for row in drawn], "Time": 20.0, "Cat": "v"})
    np.testing.assert_allclose([row["predicted"] for row in drawn], oracle.predict(at), rtol=1e-9)


def test_a_run_at_a_label_the_fit_does_not_have_is_not_drawn() -> None:
    for labels in ("uv", "uvw"):
        runs = _runs().drop(columns="Block")
        runs = runs[runs["Cat"].isin(list(labels))]
        analysis = analyze_experiment(
            runs, response_column="y", model="Temp * Cat + Time", analysis_type="coefficients"
        )
        rows = [*runs.to_dict("records"), {"Temp": 150.0, "Time": 10.0, "Cat": "new", "y": 50.0}]
        spec = create_plot(
            "surface_3d",
            analysis_results=analysis,
            design_data=rows,
            response_column="y",
            factors_to_plot=["Temp", "Time"],
            hold_values={"Cat": "u"},
        ).to_spec()
        assert spec.metadata["n_runs"] == (runs["Cat"] == "u").sum()


@pytest.mark.parametrize("names", [("I", "C", "Q"), ("Treatment", "Sum", "I"), ("Block1", "np", "C")])
def test_a_factor_named_as_a_function_of_the_formula(names: tuple[str, str, str]) -> None:
    runs = _runs().drop(columns="Block")
    renamed = runs.rename(columns=dict(zip(("Temp", "Time", "Cat"), names, strict=True)))
    oracle = smf.ols("y ~ (Temp + Time + Cat) ** 2 + I(Temp ** 2) + I(Time ** 2)", runs).fit()
    expected = oracle.predict(pd.DataFrame({"Temp": [150.0, 200.0], "Time": [10.0, 30.0], "Cat": "w"})).tolist()
    for coding in ("auto", "actual"):
        analysis = analyze_experiment(
            renamed, response_column="y", model="quadratic", analysis_type="coefficients", coding=coding
        )
        square = create_plot(
            "square_plot", analysis_results=analysis, factors_to_plot=list(names[:2]), hold_values={names[2]: "w"}
        ).to_spec()
        corners = [corner["value"] for corner in square.metadata["vertices"]]
        assert [corners[0], corners[-1]] == pytest.approx(expected, rel=1e-8)


def _by_hand(**terms: float) -> dict[str, Any]:
    names = {"Intercept": 1.0, "A": 2.0, "B": 1.0, **terms}
    return {"coefficients": [{"term": term, "coefficient": value} for term, value in names.items()]}


def _three_values() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return runs with a number at 1, 2 and 3, and the analysis of a model that takes it as a category."""
    runs = pd.DataFrame(list(itertools.product((-1.0, 1.0), (-1.0, 1.0), (1, 2, 3))) * 2, columns=["A", "B", "x"])
    runs["y"] = 50 + 2 * runs["A"] + 3 * runs["B"] + runs["x"] ** 2 + np.random.default_rng(0).normal(0, 0.1, 24)
    return runs, analyze_experiment(runs, response_column="y", model="A + B + C(x)", analysis_type="coefficients")


def test_a_number_taken_as_a_category_has_no_setting_between_its_values() -> None:
    _, analysis = _three_values()
    with pytest.raises(ValueError, match=r"takes 'x' at the 3 values \[1\.0, 2\.0, 3\.0\] and no others"):
        create_plot(
            "square_plot", analysis_results=analysis, factors_to_plot=["A", "B"], hold_values={"x": 0.4}
        ).to_spec()


@pytest.mark.parametrize("coding", ["auto", "actual"])
def test_a_result_saved_before_the_levels_were_named_takes_them_from_the_runs(coding: str) -> None:
    runs, _ = _three_values()
    runs["L"] = np.tile(["u", "v", "w"], 8)[np.random.default_rng(1).permutation(24)]
    runs["Block"] = np.tile([1, 2, 3, 4], 6)
    for model in ("A + B + C(x)", "A + B + L", "A + B + C(x) + C(Block)", "A + B + Block"):
        new = analyze_experiment(
            runs if "Block" in model else runs.drop(columns="Block"),
            response_column="y",
            model=model,
            analysis_type="coefficients",
            coding=coding,
        )
        old = {key: value for key, value in new.items() if key not in ("factor_levels", "numeric_levels")}
        coded = runs.assign(x=runs["x"] - 2.0)
        asked = {"factors_to_plot": ["A", "B"], "hold_values": {"Block": 3} if "Block" in model else {}}
        expected = create_plot("square_plot", analysis_results=new, **asked).to_spec().metadata["vertices"]
        for rows in (runs, coded) if coding == "auto" else (runs,):
            drawn = create_plot(
                "square_plot", analysis_results=old, design_data=rows.to_dict("records"), response_column="y", **asked
            ).to_spec()
            assert [c["value"] for c in drawn.metadata["vertices"]] == pytest.approx([c["value"] for c in expected])
        if model == "A + B + Block":
            with pytest.raises(ValueError, match="'Block' cannot be held at 3"):
                create_plot("square_plot", analysis_results=old, **asked).to_spec()
            continue
        some = runs[runs["x"] != 3].to_dict("records") if model == "A + B + C(x)" else None  # not every level
        for rows in (None, some):
            with pytest.raises(ValueError, match="pass the runs it was fitted to as design_data, or run the analysis"):
                create_plot("square_plot", analysis_results=old, design_data=rows, **asked).to_spec()


def test_a_contrast_written_by_hand_is_refused_and_a_number_so_named_is_drawn() -> None:
    rows = [{"A": 1.0, "B": 1.0, "L": label} for label in "uvw"]
    asked = {"factors_to_plot": ["A", "B"], "design_data": rows}
    with pytest.raises(ValueError, match=r"\['L\[T\.v\]'\]: they are contrasts"):
        create_plot("square_plot", analysis_results=_by_hand(**{"L[T.v]": 3.0}), **asked).to_spec()
    number = create_plot("square_plot", analysis_results=_by_hand(L=3.0), hold_values={"L": 1.0}, **asked).to_spec()
    assert number.metadata["vertices"][-1]["value"] == 7.0


def test_a_formula_that_is_not_the_coefficients_does_not_lend_them_its_columns() -> None:
    _, analysis = _three_values()
    renamed = [{**row, "term": "other" if row["term"] == "B" else row["term"]} for row in analysis["coefficients"]]
    with pytest.raises(ValueError, match="they are contrasts between a factor's levels"):
        create_plot(
            "contour", analysis_results={**analysis, "coefficients": renamed}, factors_to_plot=["A", "B"]
        ).to_spec()
    polynomial = {**_by_hand(), "model_summary": {"formula": "y ~ A + B + A:B"}}
    square = create_plot("square_plot", analysis_results=polynomial, factors_to_plot=["A", "B"]).to_spec()
    assert [corner["value"] for corner in square.metadata["vertices"]] == [-2.0, 0.0, 2.0, 4.0]


def test_a_response_without_a_model_counts_as_zero_in_the_desirability() -> None:
    goal = {"goal": "maximize", "low": -4.0, "high": 4.0}
    responses = [{"name": "p", **_by_hand(), **goal}, {"name": "q", "coefficients": [], **goal}]
    spec = create_plot(
        "desirability_contour",
        analysis_results={"optimization": {"responses": responses}},
        factors_to_plot=["A", "B"],
    ).to_spec()
    # At (+1, +1) the first is at its high limit, 4, and the second at 0, half of its ramp: sqrt(1 * 1/2).
    assert spec.panels[0].layers[0].style["z_matrix"][-1][-1] == pytest.approx(np.sqrt(0.5))


def test_the_desirability_is_worked_out_on_the_grid_of_the_surfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second copy of the grid's size read the wrong points of each surface when the two differed."""
    goal = {"goal": "maximize", "low": -4.0, "high": 4.0}
    asked = {"optimization": {"responses": [{"name": "p", **_by_hand(), **goal}]}}

    def drawn() -> np.ndarray:
        spec = create_plot("desirability_contour", analysis_results=asked, factors_to_plot=["A", "B"]).to_spec()
        return np.array(spec.panels[0].layers[0].style["z_matrix"])

    full = drawn()  # the plot's module is loaded before the size changes
    monkeypatch.setattr(surfaces, "N_GRID", 5)
    coarse = drawn()
    assert coarse.shape == (5, 5)
    # 1 + 2 A + B runs from -2 to 4 over the box: the ramp from -4 to 4 gives 1/4 and 1 at the two corners.
    assert [coarse[0, 0], coarse[-1, -1]] == pytest.approx([0.25, 1.0])
    assert [full[0, 0], full[-1, -1]] == pytest.approx([0.25, 1.0])


def test_the_profiler_holds_two_labels_at_one_of_them_and_needs_no_residual_variance() -> None:
    runs, _ = _three_values()
    runs = runs.assign(x=np.where(runs["x"] > 1, "hi", "lo"))
    analysis = analyze_experiment(runs, response_column="y", model="A + B + x", analysis_type="coefficients")
    with pytest.raises(ValueError, match=r"held at 0\.5; hold it at one of \['hi', 'lo'\]"):
        create_plot("profiler", analysis_results=analysis, hold_values={"x": 0.5}).to_spec()
    by_hand = create_plot("profiler", analysis_results=_by_hand(), factors_to_plot=["A", "B"]).to_spec()
    assert by_hand.metadata["predicted"] == {"Response": 1.0}
    assert by_hand.metadata["interval"] == {"Response": None}


def test_a_run_without_a_response_is_on_the_surface() -> None:
    spec = create_plot(
        "surface_3d", analysis_results=_by_hand(), factors_to_plot=["A", "B"], design_data=[{"A": 1.0, "B": -1.0}]
    ).to_spec()
    assert [row["z"] for row in spec.panels[0].layers[-1].data] == [2.0]


def test_a_block_held_is_the_analysis_s_own_prediction_in_that_block() -> None:
    asked = {"response_column": "y", "model": "interactions"}
    analysis = analyze_experiment(_runs(), analysis_type="coefficients", **asked)
    points = pd.DataFrame({"Temp": 200.0, "Time": 30.0, "Cat": "v", "Block": [1, 3, 5]})
    found = analyze_experiment(_runs(), analysis_type="prediction", new_points=points, **asked)["predictions"]
    for block, expected in zip(points["Block"].tolist(), found, strict=True):
        square = create_plot(
            "square_plot",
            analysis_results=analysis,
            factors_to_plot=["Temp", "Time"],
            hold_values={"Cat": "v", "Block": block},
        ).to_spec()
        assert square.metadata["vertices"][-1]["value"] == pytest.approx(expected["predicted"], rel=1e-9)


#: The plots that draw a model from its coefficients, each with the number of factors it needs.
_OF_COEFFICIENTS = {
    "contour": 2, "surface_3d": 2, "square_plot": 2, "cube_plot": 3, "perturbation": 2, "profiler": 2,
    "ridge_trace": 2, "steepest_ascent_path": 2, "desirability_contour": 2, "overlay": 2,
}  # fmt: skip


def _pass_or_fail(kind: str, *, separated: bool) -> ChartSpec:
    """Draw a logistic model of 24 runs in which A decides every outcome, or all but every fifth."""
    names = list("ABC")[: _OF_COEFFICIENTS[kind]]
    runs = pd.DataFrame(
        list(itertools.product((-1.0, 1.0), repeat=len(names))) * (24 // 2 ** len(names)), columns=names
    )
    runs["y"] = (runs["A"] > 0).astype(float)
    if not separated:
        runs.loc[::5, "y"] = 1 - runs.loc[::5, "y"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the analysis warns that the results separate
        found = analyze_experiment(
            runs, response_column="y", model="main_effects", analysis_type="glm", family="binomial"
        )["glm"]
    goal = {"goal": "maximize", "low": -2.0, "high": 2.0}
    several = kind in ("desirability_contour", "overlay")
    results = {"optimization": {"responses": [{**found, "name": "y", **goal}]}} if several else found
    return create_plot(
        kind, analysis_results=results, design_data=runs.to_dict("records"), response_column="y", factors_to_plot=names
    ).to_spec()


@pytest.mark.parametrize("kind", _OF_COEFFICIENTS)
def test_a_model_with_a_term_that_has_no_estimate_is_refused_by_name(kind: str) -> None:
    """It stopped with "float() argument must be a string or a real number, not 'NoneType'"."""
    with pytest.raises(ValueError, match=r"no estimate of Intercept, A, B.*the note under 'separation' says why"):
        _pass_or_fail(kind, separated=True)


@pytest.mark.parametrize("kind", _OF_COEFFICIENTS)
def test_a_logistic_model_with_every_estimate_is_drawn(kind: str) -> None:
    assert _pass_or_fail(kind, separated=False).panels


def test_a_blend_with_a_term_that_has_no_estimate_is_refused_by_name() -> None:
    blends = [{"x1": a, "x2": b, "x3": 1 - a - b} for a, b in ((1, 0), (0, 1), (0, 0), (0.5, 0.5), (0.5, 0), (0, 0.5))]
    results = {
        "factor_names": ["x1", "x2", "x3"],
        "coefficients": [{"term": "x1", "coefficient": None}, *({"term": x, "coefficient": 1.0} for x in ("x2", "x3"))],
    }
    with pytest.raises(ValueError, match="The model has no estimate of x1"):
        create_plot("ternary", analysis_results=results, design_data=blends).to_spec()
