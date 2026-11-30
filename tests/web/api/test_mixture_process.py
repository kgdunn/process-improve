"""A mixture with process variables: ``api_make_design`` for a blend made at settings of a process, and its fit.

Some factors are the components of a blend, in proportions that sum to 1, and the others are process variables,
such as a temperature, each with a low and a high value in its own units. The page marks a process variable with
``process`` on its factor. The library chooses the runs (D-optimal) for the blending model with the process
variables crossed with it or added to it, and the fit is of that model, each process variable coded.

What the page does not offer such a study yet (the best settings, What if, a target) is refused in one sentence:
``test_errors.py`` holds each refusal's words.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments.designs_mixture_process import mixture_process_model
from tests.web._support import edit_workbook, held_of, run_sheet, workbook_of

#: Three components, two of them with bounds, and one process variable in its own units.
COMPONENTS = [
    {"name": "Zinc", "low": 0.2, "high": 0.6, "units": ""},
    {"name": "Binder", "low": 0.2, "high": 0.6, "units": ""},
    {"name": "Filler", "low": None, "high": 0.4, "units": ""},
]
THICKNESS = {"name": "Thickness", "low": 40, "high": 80, "units": "um", "process": True}
SPEED = {"name": "Speed", "low": 100, "high": 300, "units": "rpm", "process": True}

#: The coefficients of each model in three components: with one process variable, and with two.
TERMS = {
    ("scheffe_quadratic", "crossed"): (12, 18),
    ("scheffe_quadratic", "added"): (7, 8),
    ("scheffe_linear", "crossed"): (6, 9),
    ("scheffe_linear", "added"): (4, 5),
}


def make(api, *process: dict, **settings: object) -> dict:
    """Make the design of the three components with the process variables given, the thickness when none is."""
    factors = [*COMPONENTS, *(process or (THICKNESS,))]
    return api.ok("api_make_design", {"design_type": "mixture_process", "factors": factors, **settings})


def test_every_run_is_a_blend_within_its_bounds_at_a_setting_of_the_process(api):
    design = make(api)
    runs = run_sheet(design)
    assert list(runs.columns) == ["Std order", "Run order", "Zinc", "Binder", "Filler", "Thickness", "y"]
    blends = runs[["Zinc", "Binder", "Filler"]]
    assert np.allclose(blends.sum(axis=1), 1.0, atol=1e-9), "each run's proportions sum to 1"
    assert blends["Zinc"].between(0.2, 0.6).all()
    assert blends["Binder"].between(0.2, 0.6).all()
    assert blends["Filler"].between(0.0, 0.4).all()
    assert set(runs["Thickness"]) == {40.0, 80.0}, "in its own units, at its low and its high value"
    assert sorted(runs["Std order"]) == list(range(1, design["n_runs"] + 1))
    assert list(runs["Run order"]) == list(range(1, design["n_runs"] + 1))


def test_the_spec_keeps_which_factors_are_process_variables(api):
    spec = make(api)["spec"]
    assert spec["design_type"] == "mixture_process"
    assert [f.get("process", False) for f in spec["factors"]] == [False, False, False, True]
    assert spec["factors"][2] == {"name": "Filler", "low": 0.0, "high": 0.4, "units": ""}, "a blank bound is 0 or 1"
    assert spec["factors"][3] == {"name": "Thickness", "low": 40.0, "high": 80.0, "units": "um", "process": True}


@pytest.mark.parametrize(("blending", "enters"), list(TERMS))
def test_the_design_is_made_for_the_blending_model_and_how_the_process_enters_it(api, blending, enters):
    sign = {"crossed": "*", "added": "+"}[enters]
    for process, terms in zip(((THICKNESS,), (THICKNESS, SPEED)), TERMS[blending, enters], strict=True):
        design = make(api, *process, mixture_model=blending, process_model=enters)
        assert design["model"] == design["spec"]["model"] == f"{blending} {sign} main_effects"
        assert design["n_runs"] == terms + 4, "the model's coefficients and four more, unless the reader says"
        assert f"The model has {terms} coefficients." in design["facts"]["notes"][1]
        assert f"with the process variables {enters}" in design["facts"]["notes"][1]


def test_the_reader_gives_the_number_of_runs(api):
    design = make(api, budget=20)
    assert design["n_runs"] == 20
    assert design["spec"]["options"]["budget"] == 20
    assert make(api, budget=12)["n_runs"] == 12, "as few as the model's coefficients"


def test_the_run_sheet_is_the_library_s_design_in_its_randomised_order(api):
    design = make(api, random_state=11)
    factors = [
        Factor(name="Zinc", type="mixture", low=0.2, high=0.6),
        Factor(name="Binder", type="mixture", low=0.2, high=0.6),
        Factor(name="Filler", type="mixture", low=0.0, high=0.4),
        Factor(name="Thickness", low=40, high=80, units="um"),
    ]
    model = "scheffe_quadratic * main_effects"
    library = generate_design(factors, design_type="d_optimal", model_type=model, budget=16, random_state=11)
    names = ["Zinc", "Binder", "Filler", "Thickness"]
    assert np.allclose(run_sheet(design)[names], library.design_actual[names].to_numpy(float), atol=1e-9)


def test_the_components_may_have_no_bounds_at_all(api):
    blank = [{"name": n, "low": None, "high": None, "units": ""} for n in "ABC"]
    design = api.ok("api_make_design", {"design_type": "mixture_process", "factors": [*blank, THICKNESS]})
    assert np.allclose(run_sheet(design)[["A", "B", "C"]].sum(axis=1), 1.0)


def test_two_components_and_a_process_variable_are_enough(api):
    two = [{"name": "Zinc", "low": None, "high": None, "units": ""}, {"name": "Binder", "low": None, "high": None}]
    design = api.ok("api_make_design", {"design_type": "mixture_process", "factors": [*two, THICKNESS]})
    assert design["n_runs"] == 6 + 4, "Zinc, Binder and their blend, each with the thickness"


def simulated(design: dict, truth: dict[str, float], noise: float = 0.0) -> list[float]:
    """Return results of a known model over the runs: each proportion as it is, the thickness coded."""
    runs = run_sheet(design)
    frame = runs[["Zinc", "Binder", "Filler"]].assign(Thickness=(runs["Thickness"] - 60) / 20)
    y = sum(c * frame[term.split(":")].prod(axis=1) for term, c in truth.items())
    return (y + np.random.default_rng(4).normal(0, noise, len(runs))).tolist() if noise else y.tolist()


#: A blend whose binder gains from thickness, and whose zinc and binder blend in synergy.
TRUTH = {"Zinc": 60.0, "Binder": 80.0, "Filler": 40.0, "Zinc:Binder": 30.0, "Binder:Thickness": 6.0}


def test_the_fit_recovers_a_known_model_exactly(api):
    design = make(api)
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": simulated(design, TRUTH)})
    fitted = {c["term"]: c["coefficient"] for c in analysis["coefficients"]}
    assert len(fitted) == 12
    assert "Intercept" not in fitted, "the proportions sum to 1"
    for term, value in fitted.items():
        assert value == pytest.approx(TRUTH.get(term, 0.0), abs=1e-7), term
    assert analysis["model"] == "scheffe_quadratic * main_effects"
    assert analysis["formula"].startswith("-1 + Zinc + Zinc:Thickness + Binder")
    # Every term of the model is in the equation, in the model's order: a term the blend lacks reads 0.
    assert analysis["equation"].startswith(
        "y = 60·Zinc + 0·Zinc·Thickness + 80·Binder + 6·Binder·Thickness + 40·Filler"
    )
    assert (analysis["lenth"], analysis["effects"], analysis["not_estimable"]) == (None, [], [])


def test_runs_of_pure_components_alone_are_fitted_on_their_proportions_too(api):
    """A linear blending model's design is the pure components, each 0 or 1 in every run: the fit is of those."""
    pure = [{"name": name, "low": None, "high": None, "units": ""} for name in ("A", "B", "C")]
    request = {"design_type": "mixture_process", "factors": [*pure, THICKNESS], "mixture_model": "scheffe_linear"}
    design = api.ok("api_make_design", request)
    runs = run_sheet(design)
    assert set(np.unique(runs[["A", "B", "C"]])) == {0.0, 1.0}
    truth = {"A": 10.0, "B": 20.0, "C": 35.0, "C:Thickness": 8.0}
    frame = runs[["A", "B", "C"]].assign(Thickness=(runs["Thickness"] - 60) / 20)
    y = sum(c * frame[term.split(":")].prod(axis=1) for term, c in truth.items()).tolist()
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y})
    fitted = {c["term"]: c["coefficient"] for c in analysis["coefficients"]}
    assert fitted == pytest.approx({term: truth.get(term, 0.0) for term in fitted}, abs=1e-9)
    assert analysis["equation"].startswith("y = 10·A + 0·A·Thickness + 20·B")


def test_the_fit_tests_each_term_and_says_how_to_read_a_coefficient(api):
    design = make(api, budget=20)
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": simulated(design, TRUTH, noise=0.1)})
    assert analysis["summary"]["df_residual"] == 8
    assert analysis["summary"]["r_squared"] > 0.98
    sources = [row["source"] for row in analysis["anova"]]
    assert sources[:3] == ["Zinc", "Zinc·Thickness", "Binder"]
    assert sources[-1] == "Residual"
    by_label = {c["label"]: c for c in analysis["coefficients"]}
    assert by_label["Binder·Thickness"]["p_value"] < 0.05, "the effect that is there is found"
    assert analysis["notes"][0].startswith("A component's coefficient is the response predicted for that component")
    assert "the variable is coded, -1 at its low value and +1 at its high value" in analysis["notes"][1]
    assert analysis["notes"][2].startswith("The best settings, What if, the settings for a target")


def test_runs_still_to_do_are_left_out_of_the_fit(api, bootstrap):
    design = make(api, budget=20)
    y = simulated(design, TRUTH, noise=0.5)
    # Which runs can wait depends on the design the search found, which differs from one machine to another: three
    # are left out whose loss still leaves the model its 12 coefficients.
    frame = bootstrap._blend_process_frame(run_sheet(design), design["spec"])
    model = mixture_process_model(["Zinc", "Binder", "Filler"], ["Thickness"], design["model"])
    columns = model.matrix({name: frame[name].to_numpy() for name in frame})
    done = list(range(len(y)))
    for run in reversed(range(len(y))):
        rest = [i for i in done if i != run]
        if len(done) > 17 and np.linalg.matrix_rank(columns[rest]) == model.n_parameters:
            done = rest
    waiting = [run for run in range(len(y)) if run not in done]
    assert len(waiting) == 3
    responses = [None if run in waiting else value for run, value in enumerate(y)]
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": responses})
    assert (analysis["n_completed"], analysis["pending_runs"]) == (17, [run + 1 for run in waiting])


def test_a_fit_that_uses_every_run_says_that_nothing_can_be_tested(api):
    design = make(api, budget=12)
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": simulated(design, TRUTH)})
    assert analysis["summary"]["df_residual"] == 0, "12 runs for 12 coefficients"
    assert analysis["notes"][-1] == (
        "The model uses every run, so no degrees of freedom are left to estimate the error and nothing can "
        "be tested. Add runs."
    )
    assert {c["term"]: c["coefficient"] for c in analysis["coefficients"]}["Binder:Thickness"] == pytest.approx(6.0)


def test_a_workbook_without_its_process_variable_is_refused(api):
    """A process variable's column deleted from the Runs sheet in Excel is named in the refusal."""
    book = edit_workbook(workbook_of(api, make(api)), lambda sheets: sheets["Runs"].pop("Thickness"))
    assert api.error("api_analyze", {"xlsx_base64": book}) == "The Runs sheet is missing column(s): Thickness."


def test_practice_results_come_from_the_blend_with_a_part_for_each_process_variable(api):
    design = make(api, THICKNESS, SPEED)
    practice = api.ok("api_simulate", {**held_of(design), "seed": 3})
    truth = {t["term"]: t["coefficient"] for t in practice["truth"]}
    assert {"Zinc", "Binder", "Filler", "Zinc:Binder"} <= set(truth), "the blend's own process"
    process = {term: value for term, value in truth.items() if "Thickness" in term or "Speed" in term}
    # Each process variable raises one component's response and lowers the next one's, a pair of its own.
    assert process == {"Zinc:Thickness": 6.0, "Binder:Thickness": -3.0, "Binder:Speed": 6.0, "Filler:Speed": -3.0}
    assert len(practice["responses"]) == design["n_runs"]
    assert "Thickness" in practice["equation"]
    assert practice["inactive"] == []


def test_after_practice_each_coefficient_has_its_true_value(api):
    design = make(api)
    held = held_of(design)
    practice = api.ok("api_simulate", held)
    analysis = api.ok("api_analyze_runs", {**held, "responses": practice["responses"], "truth": practice["truth"]})
    true = {c["term"]: c["true_value"] for c in analysis["coefficients"]}
    expected = {t["term"]: t["coefficient"] for t in practice["truth"]}
    assert true == {term: pytest.approx(expected.get(term, 0.0), abs=1e-6) for term in true}
    assert true["Zinc:Thickness"] == pytest.approx(6.0)
    assert true["Zinc:Binder:Thickness"] == 0.0, "a term the process does not have"


def test_the_residuals_are_drawn_and_no_picture_over_the_blends(api):
    pytest.importorskip("plotly", reason="the page installs plotly for its first chart")
    design = make(api, budget=20)
    held = {**held_of(design), "responses": simulated(design, TRUTH, noise=0.5)}
    plots = api.ok("api_plots", held)
    assert list(plots["figures"]) == ["residuals"]
    assert "ternary" not in plots
    assert "cox" not in plots
    assert (plots["contour_factors"], plots["held_best"]) == ([], False)


def test_a_fit_that_uses_every_run_has_no_residuals_to_draw(api):
    pytest.importorskip("plotly", reason="the page installs plotly for its first chart")
    design = make(api, budget=12)
    plots = api.ok("api_plots", {**held_of(design), "responses": simulated(design, TRUTH)})
    assert plots["figures"] == {}, "12 runs for 12 coefficients leave no error to draw"


@pytest.mark.parametrize(
    ("fn", "what"),
    [
        ("api_target_settings", "The settings that meet a target are"),
        ("api_specification", "The settings inside a specification are"),
        ("api_balance", "The settings that balance several responses are"),
    ],
)
def test_what_is_not_offered_yet_is_refused_in_one_sentence(api, fn, what):
    design = make(api)
    held = {**held_of(design), "responses": simulated(design, TRUTH)}
    assert api.error(fn, held) == f"{what} not yet offered for a mixture with process variables."


# --------------------------------------------------------------------------- the best settings
def best(api, design: dict, goal: str = "maximize", target: float | None = None, noise: float = 0.0, **more) -> dict:
    """Return the best blend and process settings the page finds for a goal, on results of the known model."""
    info = {"goal": goal, **({} if target is None else {"target": target})}
    held = {**held_of(design), "spec": {**design["spec"], "response_info": info}}
    return api.ok("api_best_settings", {**held, "responses": simulated(design, TRUTH, noise), **more})


def at(found: dict) -> dict[str, float]:
    """Return each factor's best setting, in its own units, to the thousandth a blend is weighed out to."""
    return {s["name"]: round(s["value"], 3) for s in found["settings"]}


def test_the_best_settings_are_a_blend_and_a_setting_of_each_process_variable(api):
    # At the high thickness the binder's coefficient is 80 + 6, so the blend takes all the binder its bound allows,
    # and the zinc, which blends with it in synergy, takes the rest: 60(0.4) + 86(0.6) + 30(0.4)(0.6) = 82.8.
    found = best(api, make(api, budget=20))
    assert at(found) == {"Zinc": 0.4, "Binder": 0.6, "Filler": 0.0, "Thickness": 80.0}
    assert found["predicted"] == pytest.approx(82.8)
    assert [s["kind"] for s in found["settings"]] == ["component", "component", "component", "numeric"]
    assert found["coded"] == pytest.approx({"Zinc": 0.4, "Binder": 0.6, "Filler": 0.0, "Thickness": 1.0})
    binder, thickness = found["settings"][1], found["settings"][3]
    assert (binder["end"], binder["beyond"]) == ("high", True), "more binder would give more, past the bound set"
    assert (thickness["end"], thickness["beyond"], thickness["units"]) == ("high", True, "um")
    assert found["settings"][2]["beyond"] is False, "no proportion goes below 0"
    assert (found["flat"], found["limits"], found["stationary"], found["ascent"]) == (False, [], None, None)


def test_the_lowest_response_is_at_the_other_end_of_the_process(api):
    # At the low thickness the binder's coefficient is 80 - 6: 60(0.4) + 74(0.2) + 40(0.4) + 30(0.4)(0.2) = 57.2.
    found = best(api, make(api, budget=20), "minimize")
    assert at(found) == {"Zinc": 0.4, "Binder": 0.2, "Filler": 0.4, "Thickness": 40.0}
    assert found["predicted"] == pytest.approx(57.2)
    assert found["settings"][3]["end"] == "low"


def test_a_target_between_the_two_is_reached(api):
    found = best(api, make(api, budget=20), "target", 70.0)
    assert found["reached"] is True
    assert found["predicted"] == pytest.approx(70.0, abs=1e-3)
    blend = [s["value"] for s in found["settings"][:3]]
    assert sum(blend) == pytest.approx(1.0)
    assert 40.0 <= found["settings"][3]["value"] <= 80.0


def test_the_prediction_has_its_intervals_and_the_runs_reach_it(api):
    found = best(api, make(api, budget=20), noise=0.3)
    low, high = found["confidence"]
    assert low < found["predicted"] < high
    assert found["prediction"][0] < low, "one new run is less sure than the mean"
    assert found["extrapolating"] is False, "a corner of the region, where the design has a run"
    assert found["leverage"] == pytest.approx(found["max_leverage"], rel=0.5)


def test_each_factor_is_moved_to_say_how_tightly_to_hold_it(api):
    found = best(api, make(api, budget=20))
    moved = {s["name"]: s for s in found["sensitivity"]}
    assert list(moved) == ["Zinc", "Binder", "Filler", "Thickness"]
    # The thickness alone, the blend as found: 6 a coded unit for each part of binder, 0.6 of it, over a tenth.
    thickness = moved["Thickness"]
    assert thickness["step"] == pytest.approx(2.0), "a twentieth of its range, in its own units"
    assert (thickness["down"], thickness["up"]) == pytest.approx((-0.36, 0.36))
    assert (thickness["down_runnable"], thickness["up_runnable"]) == (True, False), "it is at its high value"
    # A component along its Cox direction, the thickness as found: 2% more filler takes 0.8% of zinc and 1.2% of binder.
    after = 60 * 0.392 + 86 * 0.588 + 40 * 0.02 + 30 * 0.392 * 0.588
    assert moved["Filler"]["up"] == pytest.approx(after - 82.8)
    assert moved["Filler"]["down_runnable"] is False


def test_the_confirmation_runs_are_at_the_blend_weighed_out_and_the_process_as_set(api):
    design = make(api, budget=20)
    found = best(api, design)
    assert found["confirm_at"] == {"Zinc": 0.4, "Binder": 0.6, "Filler": 0.0, "Thickness": 80.0}
    assert found["rounding"] == {"decimals": 3, "adjusted": None}
    # Three confirmation runs there, two with a result, as the page adds them to the run sheet.
    columns = [*design["columns"], "Confirmation run"]
    rows = [[*row, None] for row in design["rows"]]
    cells = {"Confirmation run": "yes", **found["confirm_at"]}
    rows += [[{**cells, "Run order": len(rows) + i + 1}.get(c) for c in columns] for i in range(3)]
    responses = [*simulated(design, TRUTH, 0.3), 82.6, 83.1, None]
    held = {"spec": {**design["spec"], "response_info": {"goal": "maximize"}}, "columns": columns, "rows": rows}
    [group] = api.ok("api_best_settings", {**held, "responses": responses})["confirmation"]
    assert (group["runs"], group["done"], group["mean"]) == (3, 2, pytest.approx(82.85))
    assert group["at"]["Thickness"] == 80.0
    assert group["predicted"] == pytest.approx(82.8, abs=0.6), "the model's own prediction there, the thickness coded"
    assert group["inside"] is True


def test_a_model_that_predicts_the_same_everywhere_has_no_best_settings(api):
    design = make(api, budget=20)
    held = {**held_of(design), "spec": {**design["spec"], "response_info": {"goal": "maximize"}}}
    assert api.ok("api_best_settings", {**held, "responses": [50.0] * 20}) == {
        "goal": "maximize",
        "target": None,
        "flat": True,
        "confirmation": [],
    }


def test_a_goal_of_learning_asks_for_no_search(api):
    design = make(api)
    assert api.ok("api_best_settings", {**held_of(design), "responses": simulated(design, TRUTH)}) == {"goal": "learn"}


def test_two_process_variables_are_each_set(api):
    design = make(api, THICKNESS, SPEED, budget=24)
    runs = run_sheet(design)
    # A known model in which the speed lowers what the zinc gives: the best is at the low speed.
    frame = runs[["Zinc", "Binder", "Filler"]].assign(
        Thickness=(runs["Thickness"] - 60) / 20, Speed=(runs["Speed"] - 200) / 100
    )
    truth = {**TRUTH, "Zinc:Speed": -4.0}
    y = sum(c * frame[term.split(":")].prod(axis=1) for term, c in truth.items()).tolist()
    held = {**held_of(design), "spec": {**design["spec"], "response_info": {"goal": "maximize"}}}
    found = api.ok("api_best_settings", {**held, "responses": y})
    assert at(found) == {"Zinc": 0.4, "Binder": 0.6, "Filler": 0.0, "Thickness": 80.0, "Speed": 100.0}
    assert found["predicted"] == pytest.approx(82.8 + 4 * 0.4)


def test_a_design_that_comes_back_is_checked_as_it_was_stored(api, bootstrap):
    spec = make(api, mixture_model="scheffe_linear", process_model="added")["spec"]
    checked = bootstrap._checked_spec(spec)
    assert checked["model"] == "scheffe_linear + main_effects"
    assert checked["factors"] == spec["factors"], "a process variable stays one"
    unnamed = {key: value for key, value in spec.items() if key != "model"}
    assert bootstrap._checked_spec(unnamed)["model"] == "scheffe_quadratic * main_effects", (
        "a study that names no model is fitted with quadratic blending, the process crossed with it"
    )
    frame = bootstrap._blend_process_frame(
        pd.DataFrame({"Zinc": [0.5], "Binder": [0.3], "Filler": [0.2], "Thickness": [70]}), spec
    )
    assert frame.loc[0].tolist() == [0.5, 0.3, 0.2, 0.5], (
        "the thickness coded: halfway from the middle to the high value"
    )


def test_a_renamed_process_variable_stays_one(api):
    design = make(api)
    factors = [*COMPONENTS, {**THICKNESS, "name": "Coat", "units": "mm"}]
    renamed = api.ok("api_relabel", {"design": design, "factors": factors})
    assert renamed["columns"][2:6] == ["Zinc", "Binder", "Filler", "Coat"]
    assert renamed["spec"]["factors"][3] == {"name": "Coat", "low": 40.0, "high": 80.0, "units": "mm", "process": True}
    assert [f.get("process", False) for f in renamed["spec"]["factors"]] == [False, False, False, True]


def test_the_workbook_brings_the_study_back_with_its_process_variable(api):
    design = make(api)
    held = {**held_of(design), "responses": simulated(design, TRUTH)}
    book = api.ok("api_workbook", held)["xlsx_base64"]
    analysis = api.ok("api_analyze", {"xlsx_base64": book})
    assert [f.get("process", False) for f in analysis["spec"]["factors"]] == [False, False, False, True]
    assert analysis["summary"]["r_squared"] == pytest.approx(1.0)
    assert len(analysis["coefficients"]) == 12
