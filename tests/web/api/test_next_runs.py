"""Runs added to a study: ``api_next_runs`` lists the ways Learn offers, ``api_add_runs`` adds one's runs.

A study learns in steps. A screening fraction whose main effects are aliased with two-factor interactions
is folded over; a two-level design that needs curvature gains axial runs and becomes a central composite
design; a design with no run at the center gains some; runs chosen for the model the study aims to learn
fill what no other way can; a design that leaves too few runs for the noise is made again. The runs made
so far keep their places and their cells, so the results the page holds still belong to them, and the
runs added follow as a block of their own, except center runs, whose shift from the others is the
curvature they test.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from statsmodels.formula import api as smf

from process_improve.experiments import TrueProcess
from tests.web._support import FACTORS, coded, factors_named, held_of, run_sheet

#: Seven factors from -1 to +1, which a resolution III fraction screens in 8 runs.
SEVEN = factors_named(*"ABCDEFG")


def offers(api, design: dict) -> dict[str, dict]:
    """Return the ways Learn offers to add runs to a design the page made, by their kind, in the order listed."""
    return {o["kind"]: o for o in api.ok("api_next_runs", held_of(design))["offers"]}


def added(api, design: dict, kind: str) -> dict:
    """Add one way's runs to a design the page made, and return the design the study then holds."""
    return api.ok("api_add_runs", {**held_of(design), "kind": kind})


def make(api, **spec: object) -> dict:
    """Make a design as Design does, its response named y."""
    return api.ok("api_make_design", {"response": "y", **spec})


def mains_clear(design: dict) -> bool:
    """Say whether the design's runs keep every main effect uncorrelated with every two-factor interaction."""
    x = coded(run_sheet(design), design["spec"]["factors"]).to_numpy(dtype=float)
    products = np.column_stack([x[:, i] * x[:, j] for i, j in itertools.combinations(range(x.shape[1]), 2)])
    centred = [m - m.mean(axis=0) for m in (x, products)]
    return bool(np.allclose(centred[0].T @ centred[1], 0, atol=1e-9))


# --------------------------------------------------------------------------- what is offered
def test_a_box_behnken_design_is_offered_no_runs(api, held):
    """The worked example fits its full quadratic model with runs to spare: no way of adding runs applies."""
    nothing = {"offers": [], "notes": [], "recommendation": None, "waiting": None, "failed_limit": None}
    assert api.ok("api_next_runs", held) == nothing


def test_a_resolution_three_fraction_is_offered_its_fold_over_first(api):
    fraction = make(api, design_type="fractional_factorial", factors=SEVEN, resolution=3, n_center_points=0)
    offered = offers(api, fraction)
    assert next(iter(offered)) == "foldover"
    fold = offered["foldover"]
    assert fold["runs"] == 8
    assert fold["blocked"] is True
    assert fold["label"] == "Fold the design over: 8 runs"
    assert "separates every main effect from the two-factor interactions" in fold["why"]


def test_a_factorial_that_fits_the_interactions_is_offered_axial_runs(api):
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=3, aim="quadratic")
    axial = offers(api, cube)["axial"]
    assert axial["label"] == "Add 6 axial runs and 2 center runs"  # the library tops the center runs up to five
    assert axial["runs"] == 8
    assert axial["model"] == "quadratic"
    assert "face-centered central composite design" in axial["why"]


def test_a_move_s_runs_are_sent_before_they_are_made_each_with_what_it_is_for(api):
    """The page shows a move's runs and its price before a reader pays it: the runs are ``add_runs``'s own."""
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=3, aim="quadratic")
    axial = offers(api, cube)["axial"]
    assert len(axial["added"]) == len(axial["reasons"]) == axial["runs"] == 8
    ends = {f["name"]: {"low": f["low"], "high": f["high"]} for f in FACTORS}
    center = {f["name"]: (f["low"] + f["high"]) / 2 for f in FACTORS}
    moved = []
    for run, reason in zip(axial["added"], axial["reasons"], strict=True):
        if run == center:
            assert reason == "At the center: it ties these runs to the runs made before."
            continue
        [name] = [n for n in run if run[n] != center[n]]
        end = "low" if run[name] == ends[name]["low"] else "high"
        assert run[name] == ends[name][end], "an axial run is on a face of the ranges"
        assert reason == f"{name} at its {end} end, the others at their center: it shows how {name} curves."
        moved.append((name, end))
    assert sorted(moved) == sorted((f["name"], end) for f in FACTORS for end in ("low", "high"))
    grown = added(api, cube, "axial")
    names = [f["name"] for f in FACTORS]
    made = sorted(tuple(row[n] for n in names) for row in run_sheet(grown).iloc[11:][names].to_dict("records"))
    assert made == sorted(tuple(run[n] for n in names) for run in axial["added"]), "the runs shown are the runs added"


def test_a_fold_over_s_runs_and_the_runs_made_again_each_say_what_they_are_for(api):
    fraction = make(api, design_type="fractional_factorial", factors=SEVEN, n_center_points=0, resolution=3)
    fold = offers(api, fraction)["foldover"]
    assert set(fold["reasons"]) == {"A run made before, with every setting switched to its other end."}
    assert len(fold["added"]) == fold["runs"]


def test_center_runs_are_offered_to_a_two_level_design_without_any(api):
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=0)
    center = offers(api, cube)["center"]
    assert center == {
        "kind": "center",
        "label": "Add 3 center runs",
        "why": (
            "No run is at the center of the ranges. Runs there show whether the response curves between the low and "
            "high settings, and their repeats estimate the noise. If they are made on another day than the runs "
            "before, a shift of the process since then looks the same as curvature: make one or two of the runs before "
            "again beside them, and see whether their results have moved too."
        ),
        "model": "interactions",
        "blocked": False,
        "runs": 3,
        "added": [{f["name"]: (f["low"] + f["high"]) / 2 for f in FACTORS}] * 3,
        "reasons": ["At the center of the ranges: it shows curvature, and how much runs differ."] * 3,
    }


def test_runs_for_the_aim_are_offered_when_no_other_way_fits_it(api):
    """A resolution III fraction aiming at the interactions: a fold-over keeps them aliased, so runs are chosen."""
    fraction = make(
        api, design_type="fractional_factorial", factors=SEVEN, resolution=3, n_center_points=0, aim="interactions"
    )
    optimal = offers(api, fraction)["optimal"]
    # 29 coefficients, 8 of them spanned by the fraction, and 4 runs to spare for the noise.
    assert optimal["runs"] == 29 - 8 + 4
    assert optimal["model"] == "interactions"
    assert optimal["label"] == "Add 25 runs for the main effects and two-factor interactions model"


def test_a_saturated_design_is_offered_its_runs_again(api):
    fraction = make(api, design_type="fractional_factorial", factors=SEVEN, resolution=3, n_center_points=0)
    replicate = offers(api, fraction)["replicate"]
    assert replicate["runs"] == 8
    assert replicate["why"].startswith("The main effects model leaves 0 runs to estimate the noise.")


@pytest.mark.parametrize(("k", "n_blocks"), [(3, 1), (3, 2), (4, 4)])
def test_the_runs_left_for_the_noise_are_those_the_analysis_counts(api, k, n_blocks):
    """The shifts between the blocks are fitted too: a 2^3 in 2 blocks has no run left beside the interactions."""
    plan = {"design_type": "full_factorial", "n_center_points": 0, "aim": "interactions", "n_blocks": n_blocks}
    design = make(api, factors=factors_named(*"ABCD"[:k]), **plan)
    y = np.random.default_rng(5).normal(50, 1, len(design["rows"])).round(3).tolist()
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y, "model": design["model"]})
    x = coded(run_sheet(design), design["spec"]["factors"]).to_numpy(dtype=float)
    pairs = [x[:, i] * x[:, j] for i, j in itertools.combinations(range(k), 2)]
    shifts = pd.get_dummies(run_sheet(design)["Block"], dtype=float).to_numpy()[:, 1:] if n_blocks > 1 else x[:, :0]
    left = len(x) - np.linalg.matrix_rank(np.column_stack([np.ones(len(x)), x, *pairs, shifts]))
    assert analysis["summary"]["df_residual"] == left
    found = offers(api, design)
    assert ("replicate" in found) == (left < 3), "offered when the runs left are too few to judge the noise by"
    if "replicate" in found:
        assert f" leaves {left} run{'' if left == 1 else 's'} to estimate the noise." in found["replicate"]["why"]


def test_a_categorical_factor_rules_out_runs_between_its_levels(api):
    """A supplier has no center and no axial setting; a fold-over swaps its two labels, which it can."""
    factors = [*FACTORS[:2], {"name": "S", "low": "A", "high": "B", "units": ""}]
    pb = make(api, design_type="plackett_burman", factors=factors, n_center_points=0)
    offered = offers(api, pb)
    assert "axial" not in offered
    assert "center" not in offered
    assert "optimal" not in offered
    assert "foldover" in offered


def test_a_way_that_breaks_a_limit_is_noted_and_not_offered(api):
    half = make(
        api,
        design_type="given",
        factors=factors_named("A", "B", "C"),
        runs=[[-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, 1]],
        constraints=[{"expression": "A + B + C >= -2"}],
    )
    reply = api.ok("api_next_runs", held_of(half))
    assert "foldover" not in {o["kind"] for o in reply["offers"]}
    assert "center" in {o["kind"] for o in reply["offers"]}  # the center meets the limit
    assert reply["notes"] == [
        "The runs of a fold-over would fall outside your limits on the settings, so [Learn] does not offer them."
    ]


def test_a_mixture_is_offered_nothing(api, bootstrap):
    blends = [{"name": n, "low": None, "high": None, "units": ""} for n in "ABC"]
    lattice = make(api, design_type="simplex_lattice", factors=blends)
    assert api.ok("api_next_runs", held_of(lattice)) == {
        "offers": [],
        "notes": [bootstrap.MIXTURE_EXTENSIONS],
        "recommendation": None,
        "waiting": None,
        "failed_limit": None,
    }


# --------------------------------------------------------------------------- what the results call for
#: A process with a maximum inside the ranges of A and B, which a 2^3 with center runs sees only as curvature.
CURVED = TrueProcess({"Intercept": 60, "A": 2, "B": -1.5, "I(A ** 2)": -6, "I(B ** 2)": -4, "A:B": 1}, sigma=0.7)


def results(design: dict, truth: TrueProcess, seed: int, start: int = 0) -> list[float]:
    """Return the truth's results for a design's runs from place ``start`` on, rounded as a reader types them."""
    sheet = run_sheet(design).iloc[start:]
    return truth.simulate(coded(sheet, design["spec"]["factors"]), random_state=seed).round(3).tolist()


def curved_study(api) -> tuple[dict, list[float]]:
    """Return a 2^3 with three center runs, aiming to maximize y, and its results on the curved process."""
    cube = make(
        api, design_type="full_factorial", factors=FACTORS_ABC, n_center_points=3, response_info={"goal": "maximize"}
    )
    return cube, results(cube, CURVED, 2)


FACTORS_ABC = factors_named("A", "B", "C")


def test_the_results_call_for_axial_runs_where_the_center_shows_curvature(api):
    cube, y = curved_study(api)
    reply = api.ok("api_next_runs", {**held_of(cube), "responses": y})
    called = reply["recommendation"]
    assert called["action"] == "augment_to_rsm"
    assert called["does"] == "runs"
    assert called["label"] == "Add these 8 runs"
    assert called["headline"].startswith("Add 8 axial and center runs in A, B, C")
    assert reply["waiting"] is None
    assert reply["offers"][0]["kind"] == "axial", "the ways of adding runs are still offered beside it"


def test_the_runs_the_results_call_for_are_added_as_a_block(api):
    cube, y = curved_study(api)
    grown = api.ok("api_add_runs", {**held_of(cube), "responses": y, "kind": "recommended"})
    assert grown["added"] == 8
    sheet = run_sheet(grown)
    assert list(sheet["Block"]) == [1] * 11 + [2] * 8
    assert grown["facts"]["notes"][0].startswith("Runs 12 to 19 are the runs the results called for.")
    axial = coded(sheet.iloc[11:], FACTORS_ABC).to_numpy()
    assert sorted(map(tuple, axial[(abs(axial) > 0).sum(axis=1) == 1])) == sorted(
        [(s, 0, 0) for s in (-1, 1)] + [(0, s, 0) for s in (-1, 1)] + [(0, 0, s) for s in (-1, 1)]
    )


def test_a_study_followed_round_by_round_stops_at_its_confirmed_optimum(api):
    """Axial runs, then confirmation runs at the optimum, made as the page makes them, then the study stops."""
    cube, y = curved_study(api)
    grown = api.ok("api_add_runs", {**held_of(cube), "responses": y, "kind": "recommended"})
    y = y + results(grown, CURVED, 3, start=len(y))
    called = api.ok("api_next_runs", {**held_of(grown), "responses": y})["recommendation"]
    assert called["action"] == "confirm"
    assert called["does"] == "confirm"
    assert called["settings"]["A"] == pytest.approx(0.15, abs=0.15)  # the true maximum is at A = 0.15, B = -0.17
    assert called["settings"]["B"] == pytest.approx(-0.17, abs=0.15)
    columns = [*grown["columns"], "Confirmation run"]
    rows = [[*row, None] for row in grown["rows"]]
    last = max(row[columns.index("Run order")] for row in rows)
    marked = {"Confirmation run": "yes", **called["settings"]}  # as best.js withConfirmationRuns adds them
    rows.extend([last + i if c == "Run order" else marked.get(c) for c in columns] for i in range(1, 4))
    settings = pd.DataFrame([called["settings"]] * 3)[["A", "B", "C"]]
    y = y + CURVED.simulate(settings, random_state=4).round(3).tolist()
    done = api.ok("api_next_runs", {"spec": grown["spec"], "columns": columns, "rows": rows, "responses": y})
    assert done["recommendation"]["action"] == "stop"
    assert done["recommendation"]["does"] is None


def test_results_no_quadratic_fits_call_for_runs_where_a_model_of_every_run_expects_most(api):
    """A cubic in A and B on a face-centred design: the full quadratic misses the repeats; a Gaussian process leads."""
    design = make(
        api,
        design_type="ccd",
        factors=factors_named("A", "B"),
        alpha="face_centered",
        n_center_points=5,
        response_info={"goal": "maximize"},
    )
    x = coded(run_sheet(design), design["spec"]["factors"])
    a, b = x["A"].to_numpy(dtype=float), x["B"].to_numpy(dtype=float)
    noise = np.random.default_rng(0).normal(0, 0.5, len(a))
    y = (50 + 3 * a - 8 * a**2 + 6 * a**2 * b - 5 * b**2 + 6 * a * b**2 + noise).round(3).tolist()
    called = api.ok("api_next_runs", {**held_of(design), "responses": y})["recommendation"]
    assert called["action"] == "add_runs_by_expected_improvement"
    assert called["does"] == "runs"
    assert called["label"] == "Add these 3 runs"
    grown = api.ok("api_add_runs", {**held_of(design), "responses": y, "kind": "recommended"})
    assert grown["added"] == 3


def test_the_worked_example_calls_for_a_new_study_further_along(api, held, simulated):
    called = api.ok("api_next_runs", {**held, "responses": simulated["responses"]})["recommendation"]
    assert called["action"] == "move_region"
    assert called["does"] == "study"
    assert called["label"] == "Start a new study with these ranges"
    ranges = {r["name"]: (r["low"], r["high"]) for r in called["ranges"]}
    assert ranges["T"] == (175.0, 225.0)
    assert ranges["F"] == (10.0, 20.0), "F has no part in the path"


def test_the_move_lists_the_path_s_runs_in_order_with_what_the_model_predicts_there(api, held, simulated):
    called = api.ok("api_next_runs", {**held, "responses": simulated["responses"]})["recommendation"]
    path = called["path"]
    assert len(path) == called["n_runs"] == 4
    temperatures = [run["settings"]["T"] for run in path]
    assert temperatures == sorted(temperatures), "each run further along than the one before"
    assert temperatures[0] > 200, "past the range the study ran"
    assert all(run["settings"]["F"] == path[0]["settings"]["F"] for run in path), "F has no part in the path"
    assert all(round(run["settings"]["T"], 1) == run["settings"]["T"] for run in path), "as a plant sets it"
    predicted = [run["predicted"] for run in path]
    assert all(isinstance(value, float) for value in predicted)
    assert predicted[1] > predicted[0], "the goal is to maximize: the model predicts more further along at first"


def test_the_path_s_runs_on_the_run_sheet_are_no_part_of_the_fit_or_of_the_step(api, held, simulated):
    """Marked "path", as best.js withPathRuns adds them: made or not, the analysis and the step are as before."""
    before = api.ok("api_next_runs", {**held, "responses": simulated["responses"]})["recommendation"]
    columns = [*held["columns"], "Confirmation run"]
    rows = [[*row, None] for row in held["rows"]]
    last = max(row[columns.index("Run order")] for row in rows)
    for i, run in enumerate(before["path"], start=1):
        marked = {"Confirmation run": "path", "Run order": last + i, **run["settings"]}
        rows.append([marked.get(c) for c in columns])
    sheet = {"spec": held["spec"], "columns": columns, "rows": rows}
    for made in ([None] * 4, [70.0, 75.0, None, None], [70.0, 75.0, 60.0, 20.0]):
        y = [*simulated["responses"], *made]
        after = api.ok("api_next_runs", {**sheet, "responses": y})["recommendation"]
        assert after == before, made
    fit = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    grown = api.ok("api_analyze_runs", {**sheet, "responses": [*simulated["responses"], 70.0, 75.0, 60.0, 20.0]})
    assert grown["summary"] == fit["summary"]


def test_a_path_that_breaks_a_limit_on_the_settings_lists_no_runs(api, held, simulated):
    asked = {"factors": held["spec"]["factors"], "constraints": [{"expression": "T <= 205"}]}
    limits = api.ok("api_limits", asked)["constraints"]
    spec = {**held["spec"], "constraints": limits}
    called = api.ok("api_next_runs", {**held, "spec": spec, "responses": simulated["responses"]})["recommendation"]
    assert called is None or called["path"] is None


def test_a_run_without_its_result_waits_for_it(api, held, simulated):
    partial = list(simulated["responses"])
    partial[3] = None
    reply = api.ok("api_next_runs", {**held, "responses": partial})
    assert reply["recommendation"] is None
    assert reply["waiting"] == "Once every run has its result, the results say what to run next."


def test_a_run_that_failed_is_not_waited_for(api, held, simulated):
    """Marked "failed", as best.js withFailed marks it: it has no result, and the step is judged without it."""
    partial = list(simulated["responses"])
    partial[3] = None
    columns = [*held["columns"], "Confirmation run"]
    rows = [[*row, "failed" if i == 3 else None] for i, row in enumerate(held["rows"])]
    reply = api.ok("api_next_runs", {"spec": held["spec"], "columns": columns, "rows": rows, "responses": partial})
    assert reply["waiting"] is None
    assert reply["recommendation"] is not None
    fit = api.ok("api_analyze_runs", {"spec": held["spec"], "columns": columns, "rows": rows, "responses": partial})
    assert fit["n_completed"] == 14, "the fit goes without it, as without a run still to do"


def failed(design: dict, out: Callable[[dict], bool]) -> dict:
    """Return the study's run sheet with the runs ``out`` picks marked failed, as best.js withFailed marks them.

    Each other run has a result.
    """
    sheet = held_of(design)
    names = [f["name"] for f in design["spec"]["factors"]]
    at = [sheet["columns"].index(n) for n in names]
    marks = [out(dict(zip(names, (row[j] for j in at), strict=True))) for row in sheet["rows"]]
    return {
        **sheet,
        "columns": [*sheet["columns"], "Confirmation run"],
        "rows": [[*row, "failed" if bad else None] for row, bad in zip(sheet["rows"], marks, strict=True)],
        "responses": [None if bad else 10.0 + i for i, bad in enumerate(marks)],
    }


def cube_aiming_at_interactions(api) -> dict:
    """Make a 2^3 factorial aiming at the interactions: 8 runs for its 7 coefficients."""
    return make(api, design_type="full_factorial", factors=factors_named(*"ABC"), n_center_points=0, aim="interactions")


def test_the_runs_that_failed_propose_the_limit_that_rules_them_out(api):
    """Two runs fail at high A and high B: the cut between them and the six that gave a result is a limit on A + B."""
    sheet = failed(cube_aiming_at_interactions(api), lambda run: run["A"] > 0 and run["B"] > 0)
    proposed = api.ok("api_next_runs", sheet)["failed_limit"]
    orders = [row[1] for row in sheet["rows"] if row[-1] == "failed"]
    assert proposed["runs"] == orders
    assert proposed["expression"] == "A + B <= 1"
    assert proposed["removed"] == pytest.approx(0.125)
    note = f"Runs {orders[0]}, {orders[1]} failed"
    assert proposed["constraints"] == [{"expression": "A + B <= 1", "type": "linear", "note": note}]


def test_a_limit_the_study_holds_is_not_proposed_again(api):
    sheet = failed(cube_aiming_at_interactions(api), lambda run: run["A"] > 0 and run["B"] > 0)
    limits = api.ok("api_next_runs", sheet)["failed_limit"]["constraints"]
    assert api.ok("api_next_runs", {**sheet, "spec": {**sheet["spec"], "constraints": limits}})["failed_limit"] is None


def test_a_run_that_failed_between_runs_that_gave_a_result_has_no_straight_limit(api):
    """The center of a face-centered design fails while every corner gives a result: no straight cut parts them."""
    ccd = make(api, design_type="ccd", factors=factors_named("A", "B"), alpha="face_centered", n_center_points=1)
    sheet = failed(ccd, lambda run: run["A"] == 0 and run["B"] == 0)
    proposed = api.ok("api_next_runs", sheet)["failed_limit"]
    assert proposed["problem"].startswith("No straight limit rules out the runs that failed")
    assert "expression" not in proposed


def test_runs_for_the_model_leave_out_the_runs_that_failed_and_keep_to_the_limit(api):
    """Six runs gave a result, too few for the 7 coefficients: the runs chosen make them up, inside A + B <= 1."""
    sheet = failed(cube_aiming_at_interactions(api), lambda run: run["A"] > 0 and run["B"] > 0)
    limits = api.ok("api_next_runs", sheet)["failed_limit"]["constraints"]
    limited = {**sheet, "spec": {**sheet["spec"], "constraints": limits}}
    optimal = {o["kind"]: o for o in api.ok("api_next_runs", limited)["offers"]}["optimal"]
    assert optimal["runs"] == 7 - 6 + 4  # the coefficients less the rank of the six runs, and 4 to spare for the noise
    assert all(run["A"] + run["B"] <= 1 + 1e-9 for run in optimal["added"])
    grown = api.ok("api_add_runs", {**limited, "kind": "optimal"})
    assert grown["added"] == optimal["runs"]
    block = grown["columns"].index("Block")  # the runs added are a block of their own, the runs before block 1
    before = [[*row[:block], *row[block + 1 :]] for row in grown["rows"][: len(sheet["rows"])]]
    assert before == sheet["rows"], "the runs before, the failed ones too, keep their cells"


def keeps(expression: str, sheet: dict, row: list) -> bool:
    """Say whether a limit, in the factors' names, keeps a run of the run sheet."""
    names = [f["name"] for f in sheet["spec"]["factors"]]
    return bool(eval(expression, {}, {n: row[sheet["columns"].index(n)] for n in names}))  # noqa: S307


@pytest.mark.parametrize("out", [lambda run: run["A"] > 1.2, lambda run: run["A"] > 0 and run["B"] > 0])
def test_a_star_run_past_the_ranges_is_cut_off_too(api, out):
    """A rotatable design's star runs lie past the ranges: a failure there, or at a corner beside them, gets a limit."""
    ccd = make(api, design_type="ccd", factors=factors_named("A", "B"), alpha="rotatable", n_center_points=1)
    sheet = failed(ccd, out)
    limit = api.ok("api_next_runs", sheet)["failed_limit"]["expression"]
    assert all(keeps(limit, sheet, row) is (row[-1] != "failed") for row in sheet["rows"])


def test_a_run_set_aside_was_made_and_the_limit_keeps_it(api):
    """Run (1, 1, 1) failed and run (1, 1, -1) is set aside: it was made, so the limit must not rule it out."""
    sheet = failed(cube_aiming_at_interactions(api), lambda run: run["A"] > 0 and run["B"] > 0 and run["C"] > 0)
    names = sheet["columns"]
    aside = next(
        r for r in sheet["rows"] if (r[names.index("A")], r[names.index("B")], r[names.index("C")]) == (1, 1, -1)
    )
    sheet["responses"][sheet["rows"].index(aside)] = None  # the page holds a set-aside run's result back
    proposed = api.ok("api_next_runs", {**sheet, "set_aside": [aside[1]]})["failed_limit"]
    assert eval(proposed["expression"], {}, {"A": 1, "B": 1, "C": -1})  # noqa: S307
    assert not eval(proposed["expression"], {}, {"A": 1, "B": 1, "C": 1})  # noqa: S307


def test_a_study_that_holds_all_the_limits_it_can_is_proposed_none(api, bootstrap):
    sheet = failed(cube_aiming_at_interactions(api), lambda run: run["A"] > 0 and run["B"] > 0)
    orders = [row[1] for row in sheet["rows"] if row[-1] == "failed"]
    wide = [{"expression": f"A <= {1 + k}", "type": "linear"} for k in range(bootstrap.MAX_CONSTRAINTS)]
    proposed = api.ok("api_next_runs", {**sheet, "spec": {**sheet["spec"], "constraints": wide}})["failed_limit"]
    assert proposed == {
        "runs": orders,
        "problem": f"A study can have at most {bootstrap.MAX_CONSTRAINTS} limits on its settings.",
    }


def test_a_run_that_failed_with_a_setting_left_blank_has_no_limit_written(api):
    sheet = failed(cube_aiming_at_interactions(api), lambda run: run["A"] > 0 and run["B"] > 0)
    orders = [row[1] for row in sheet["rows"] if row[-1] == "failed"]
    at = sheet["columns"].index("C")
    rows = [[*row[:at], None, *row[at + 1 :]] if row[-1] == "failed" else row for row in sheet["rows"]]
    proposed = api.ok("api_next_runs", {**sheet, "rows": rows})["failed_limit"]
    problem = "No limit can be written for these runs here. Type a limit in [Plan]."
    assert proposed == {"runs": orders, "problem": problem}


def test_runs_without_a_run_order_name_none_still_to_run_or_failed(bootstrap):
    runs = pd.DataFrame({"A": [-1.0, 1.0]})
    assert bootstrap._without_result(runs, pd.Series([True, False]), {2}) == ([], [])


def test_runs_for_the_model_in_a_study_without_limits_say_why_they_cannot_be_chosen(bootstrap):
    """Only limits that leave too little room give no runs: any other refusal is the reader's to see."""
    with pytest.raises(ValueError, match="positive whole number"):
        bootstrap._optimal_runs(pd.DataFrame({"A": [-1.0, 1.0]}), "A", 0, None)


def test_limits_that_leave_too_little_room_offer_no_runs_for_the_model(api):
    """The runs for the model cannot fit inside the limits: the next step offers none, and adding them is refused."""
    half = make(api, design_type="fractional_factorial", factors=factors_named(*"ABC"), n_center_points=0,
                resolution=3, aim="interactions")  # fmt: skip
    sheet = {**held_of(half), "responses": [10.0, 12.0, 11.0, 14.0]}
    tight = {**sheet, "spec": {**sheet["spec"], "constraints": [{"expression": "A + B + C <= -2.5", "type": "linear"}]}}
    assert "optimal" not in {o["kind"] for o in api.ok("api_next_runs", tight)["offers"]}
    assert "room enough inside your limits" in api.error("api_add_runs", {**tight, "kind": "optimal"})


def test_when_every_run_failed_only_a_run_of_ones_own_is_added(api):
    sheet = failed(make(api, design_type="full_factorial", factors=factors_named("A", "B"), n_center_points=0),
                   lambda _run: True)  # fmt: skip
    assert api.ok("api_next_runs", sheet)["offers"] == []
    refused = api.error("api_add_runs", {**sheet, "kind": "optimal"})
    assert refused == "Every run of the design failed, so no runs can be chosen from them."
    own = api.ok("api_add_runs", {**sheet, "kind": "own", "settings": {"A": 0, "B": 0}})
    assert own["added"] == 1


def test_learn_names_the_runs_that_failed_apart_from_the_runs_still_to_do(api):
    sheet = failed(cube_aiming_at_interactions(api), lambda run: run["A"] > 0 and run["B"] > 0)
    orders = [row[1] for row in sheet["rows"] if row[-1] == "failed"]
    sheet["responses"][0] = None  # the first run is still to do
    fit = api.ok("api_analyze_runs", {**sheet, "model": "main_effects"})
    assert (fit["pending_runs"], fit["failed_runs"]) == ([sheet["rows"][0][1]], orders)
    refused = api.error("api_analyze_runs", {**sheet, "model": "interactions"})
    assert refused.endswith(f"Still to run: {sheet['rows'][0][1]}. Failed: {orders[0]}, {orders[1]}.")


def test_a_goal_of_learning_calls_for_nothing(api, held, simulated):
    spec = {**held["spec"], "response_info": {**held["spec"]["response_info"], "goal": "learn"}}
    reply = api.ok("api_next_runs", {**held, "spec": spec, "responses": simulated["responses"]})
    assert (reply["recommendation"], reply["waiting"]) == (None, None)


def test_a_widened_study_in_which_nothing_stands_out_stops(api):
    """Nothing stood out before its ranges were widened, and nothing does now: no factor moves the response."""
    cube = make(
        api,
        design_type="full_factorial",
        factors=factors_named(*"ABCD"),
        n_center_points=3,
        response_info={"goal": "maximize"},
    )
    y = results(cube, TrueProcess({"Intercept": 20}, sigma=2), 5)
    first = api.ok("api_next_runs", {**held_of(cube), "responses": y})["recommendation"]
    assert first["action"] == "widen_ranges"
    assert [(r["low"], r["high"]) for r in first["ranges"]] == [(-1.5, 1.5)] * 4
    widened = {**cube["spec"], "options": {**cube["spec"]["options"], "widened": True}}
    again = api.ok("api_next_runs", {**held_of(cube), "spec": widened, "responses": y})["recommendation"]
    assert again["action"] == "stop"
    assert again["headline"] == "Stop: no factor moves the response by more than the noise."


# --------------------------------------------------------------------------- the runs added
def test_the_fold_over_clears_every_main_effect_and_blocks_its_runs(api):
    fraction = make(api, design_type="fractional_factorial", factors=SEVEN, resolution=3, n_center_points=0)
    assert not mains_clear(fraction)
    folded = added(api, fraction, "foldover")
    assert folded["added"] == 8
    assert folded["n_runs"] == 16
    assert mains_clear(folded)
    sheet = run_sheet(folded)
    assert folded["columns"][:3] == ["Std order", "Run order", "Block"]
    assert sheet["Block"].tolist() == [1] * 8 + [2] * 8
    assert sheet["Run order"].tolist() == list(range(1, 17))
    assert sorted(sheet["Std order"][8:]) == list(range(9, 17))
    # Every run added is a run made before, every setting switched to its other end.
    names = [f["name"] for f in SEVEN]
    before = {tuple(-v for v in run) for run in sheet[names][:8].to_numpy().tolist()}
    assert {tuple(run) for run in sheet[names][8:].to_numpy().tolist()} == before
    assert folded["spec"]["design_type"] == "given"
    assert folded["spec"]["options"] == {"grown": True, "random_state": 42, "n_blocks": 2}
    notes = folded["facts"]["notes"]
    assert notes[0] == "Runs 9 to 16 fold the design over: each is a run made before, every setting switched."
    assert notes[1].startswith("Main effects are clear of two-factor interactions")
    assert notes[2].startswith("The runs are made in 2 blocks of 8 runs each")


def test_the_runs_before_keep_their_places_and_their_cells(api):
    """The results the page holds are by place: the runs before come back as they went, a Block cell apart."""
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=3, aim="quadratic")
    sent = held_of(cube)
    columns = [*sent["columns"], "Confirmation run"]
    at = {"T": 200, "P": 3, "F": 15}
    confirmation = [{"Run order": 12, "Confirmation run": "yes", **at}.get(c) for c in columns]
    rows = [*([*row, None] for row in sent["rows"]), confirmation, confirmation]
    grown = api.ok("api_add_runs", {**sent, "columns": columns, "rows": rows, "kind": "axial"})
    block = grown["columns"].index("Block")
    assert [[*row[:block], *row[block + 1 :]] for row in grown["rows"][: len(rows)]] == rows
    assert [row[block] for row in grown["rows"][: len(rows)]] == [1] * 11 + [None, None]
    sheet = run_sheet(grown)
    assert sheet["Run order"][len(rows) :].tolist() == list(range(13, 21))  # after the confirmation runs
    assert sheet["Confirmation run"][len(rows) :].isna().all()


def test_axial_runs_make_a_face_centred_central_composite_design(api):
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=3, aim="quadratic")
    grown = added(api, cube, "axial")
    assert grown["model"] == "quadratic"
    new = coded(run_sheet(grown)[11:], FACTORS).to_numpy()
    axial = new[np.abs(new).sum(axis=1) > 0]
    assert sorted(map(tuple, axial)) == sorted(
        tuple(s if j == i else 0.0 for j in range(3)) for i in range(3) for s in (-1.0, 1.0)
    )
    assert (np.abs(new).sum(axis=1) == 0).sum() == 2
    assert grown["outside_range"] == []  # on the faces: inside the ranges
    assert grown["facts"]["center_runs"] == 5


def test_a_grown_study_is_analysed_with_its_blocks(api):
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=3, aim="quadratic")
    grown = held_of(added(api, cube, "axial"))
    simulated = api.ok("api_simulate", {**grown, "scenario": "reactor", "seed": 3})
    analysis = api.ok("api_analyze_runs", {**grown, "responses": simulated["responses"]})
    terms = {c["term"] for c in analysis["coefficients"]}
    assert {"I(T ** 2)", "I(P ** 2)", "I(F ** 2)", "T:P"} <= terms
    assert len([c for c in analysis["coefficients"] if c["block"]]) == 1  # the shift between the two blocks


def test_center_runs_are_no_block_of_their_own(api):
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=0)
    grown = added(api, cube, "center")
    assert "Block" not in grown["columns"]
    assert grown["spec"]["options"] == {"grown": True, "random_state": 42}
    sheet = run_sheet(grown)
    assert sheet[["T", "P", "F"]][8:].to_numpy().tolist() == [[175.0, 2.0, 15.0]] * 3
    note = grown["facts"]["notes"][0]
    assert note.startswith("Runs 9 to 11 are at the center of the ranges, to test for curvature. If they are made on")


def test_center_runs_made_later_are_said_to_show_a_shift_as_curvature(api):
    """A flat process that reads 3 units higher on the day of the center runs fails the lack-of-fit test."""
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=0)
    (offer,) = [o for o in api.ok("api_next_runs", held_of(cube))["offers"] if o["kind"] == "center"]
    grown = added(api, cube, "center")
    x = coded(run_sheet(grown), FACTORS)
    later = np.r_[np.zeros(8), np.full(3, 3.0)]
    y = 50 + 2 * x["T"] + later + np.random.default_rng(5).normal(0, 0.3, len(x))
    analysis = api.ok("api_analyze_runs", {**held_of(grown), "responses": y.round(2).tolist()})
    assert analysis["lack_of_fit"]["significant"], "the shift, which is no curvature"
    # The step the results of four corners call for says it too, and so does the note on the runs it adds.
    info = {"response_info": {"goal": "maximize"}}
    corners = make(api, design_type="full_factorial", factors=FACTORS[:2], n_center_points=0, **info)
    request = {**held_of(corners), "responses": [4.1, 8.3, 2.2, 7.6]}
    step = api.ok("api_next_runs", request)["recommendation"]
    assert step["action"] == "add_center_points"
    called = api.ok("api_add_runs", {**request, "kind": "recommended"})
    for said in (offer["why"], grown["facts"]["notes"][0], step["reasons"][-1], called["facts"]["notes"][0]):
        assert "a shift of the process since then looks the same as curvature" in said


def test_runs_chosen_for_the_aim_let_its_model_be_fitted(api, bootstrap):
    fraction = make(
        api, design_type="fractional_factorial", factors=SEVEN, resolution=3, n_center_points=0, aim="interactions"
    )
    grown = added(api, fraction, "optimal")
    assert grown["added"] == 25
    assert grown["model"] == "interactions"
    x = coded(run_sheet(grown), SEVEN).to_numpy(dtype=float)
    assert bootstrap.estimable_models(x, ["numeric"] * 7)["interactions"]


#: What a study can aim to learn.
AIMS = ("main_effects", "interactions", "main_quadratic", "quadratic")


def curved_in_a(design: dict, seed: int) -> list[float]:
    """Return results of 50 + 3 A - 6 A^2 at the design's runs, coded, with noise of 0.3."""
    a = coded(run_sheet(design), design["spec"]["factors"])["A"]
    return (50 + 3 * a - 6 * a**2 + np.random.default_rng(seed).normal(0, 0.3, len(a))).tolist()


@pytest.mark.parametrize("n_center_points", [0, 3])
@pytest.mark.parametrize(
    "start",
    [{"design_type": "plackett_burman"}, {"design_type": "fractional_factorial", "resolution": 3}],
    ids=["a Plackett-Burman design", "a 2^(5-2)"],
)
def test_runs_chosen_for_main_effects_and_squares_are_analyzed_with_them(api, start, n_center_points):
    """The study's default analysis is the model the runs were chosen for, and keeps the runs to spare it promised.

    The coefficients are those of statsmodels' own fit of the main effects, the squares and the block.
    """
    names, words = list("ABCDE"), "with runs to spare to estimate the noise"
    design = make(api, factors=factors_named(*names), aim="main_quadratic", n_center_points=n_center_points, **start)
    offer = offers(api, design)["optimal"]
    assert words in offer["why"]
    grown = added(api, design, "optimal")
    assert offer["model"] == grown["model"] == grown["spec"]["model"] == "main_quadratic"
    responses = curved_in_a(grown, 7)
    fit = api.ok("api_analyze_runs", {**held_of(grown), "responses": responses})
    sheet = coded(run_sheet(grown), grown["spec"]["factors"]).assign(y=responses)
    sheet["Later"] = np.where(run_sheet(grown)["Block"] == 2, 1, -1)  # the two blocks, each side of their average
    own = smf.ols(" + ".join(["y ~ Later", *names, *(f"I({n} ** 2)" for n in names)]), sheet).fit()
    assert fit["summary"]["df_residual"] == own.df_resid == len(sheet) - 12
    assert own.df_resid >= 4, words
    found = {c["term"]: c for c in fit["coefficients"]}
    for term in [*names, *(f"I({n} ** 2)" for n in names)]:
        assert found[term]["coefficient"] == pytest.approx(own.params[term], abs=1e-8), term
        assert found[term]["std_error"] == pytest.approx(own.bse[term], rel=1e-6), term
    for term, true in (("A", 3), ("I(A ** 2)", -6)):
        assert abs(found[term]["coefficient"] - true) < 3 * found[term]["std_error"], term
    # A later round of the study keeps the model: it aims at the squares still.
    again = added(api, grown, "replicate") if "replicate" in offers(api, grown) else None
    own_run = api.ok("api_add_runs", {**held_of(grown), "kind": "own", "settings": dict.fromkeys(names, 0.5)})
    assert {design["model"] for design in (again, own_run) if design} == {"main_quadratic"}


def test_runs_that_fit_the_full_quadratic_model_are_analyzed_with_it(api):
    """From a 2^3 the runs for main effects and squares fit the interactions too, and the model holds both."""
    cube = make(
        api, design_type="full_factorial", factors=factors_named(*"ABC"), n_center_points=0, aim="main_quadratic"
    )
    assert offers(api, cube)["optimal"]["model"] == added(api, cube, "optimal")["model"] == "quadratic"


def test_a_study_that_aims_at_squares_its_runs_do_not_fit_keeps_the_largest_model_they_do(api, bootstrap):
    fraction = make(
        api, design_type="fractional_factorial", factors=SEVEN, resolution=3, n_center_points=0, aim="main_quadratic"
    )
    assert added(api, fraction, "foldover")["model"] == "main_effects", "two levels fit no square"
    cross = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=float)  # fits squares, and no interaction
    kinds = ["numeric"] * 2
    models = {aim: bootstrap._grown_model({"aim": aim, "model": "main_quadratic"}, cross, kinds) for aim in AIMS}
    assert models == {**dict.fromkeys(AIMS, "main_quadratic"), "interactions": "main_effects"}


def test_the_runs_made_again_are_the_runs_before(api):
    fraction = make(api, design_type="fractional_factorial", factors=SEVEN, resolution=3, n_center_points=0)
    grown = added(api, fraction, "replicate")
    sheet = run_sheet(grown)
    names = [f["name"] for f in SEVEN]
    assert sorted(map(tuple, sheet[names][8:].to_numpy().tolist())) == sorted(
        map(tuple, sheet[names][:8].to_numpy().tolist())
    )
    assert sheet["Block"].tolist() == [1] * 8 + [2] * 8


def test_the_results_before_are_simulated_again_as_they_were(api):
    """A practice study's runs added are simulated from the same process and seed, the results before unchanged."""
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=3, aim="quadratic")
    before = api.ok("api_simulate", {**held_of(cube), "scenario": "reactor", "seed": 4})["responses"]
    grown = held_of(added(api, cube, "axial"))
    after = api.ok("api_simulate", {**grown, "scenario": "reactor", "seed": 4})["responses"]
    assert after[: len(before)] == before


def test_a_grown_study_made_again_keeps_its_blocks(api):
    """Runs as given come in blocks: a grown study keeps them when the reader makes its runs again."""
    runs = [[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0], [0, 0]]
    made = make(api, design_type="given", factors=factors_named("A", "B"), runs=runs, blocks=[1, 1, 1, 1, 2, 2])
    assert made["columns"][:3] == ["Std order", "Run order", "Block"]
    assert made["spec"]["options"] == {"n_blocks": 2}
    assert made["facts"]["notes"][-1].startswith("The runs are made in 2 blocks of 4 and 2 runs")


@pytest.mark.parametrize("blocks", [None, [1, 1, 1, 1]])
def test_runs_as_given_in_one_block_are_in_none(api, blocks):
    runs = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    made = make(api, design_type="given", factors=factors_named("A", "B"), runs=runs, blocks=blocks)
    assert "Block" not in made["columns"]
    assert made["spec"]["options"] == {}


# --------------------------------------------------------------------------- the study's seed
def test_the_runs_added_are_drawn_with_the_studys_seed_plus_the_runs_before(api):
    """Each set of runs added has an order of its own, drawn from the study's seed, which the study keeps."""
    cube = make(api, design_type="full_factorial", factors=FACTORS, n_center_points=0, random_state=1792419802)
    grown = added(api, cube, "center")
    assert grown["spec"]["options"] == {"grown": True, "random_state": 1792419802}
    std = run_sheet(grown)["Std order"][8:].to_numpy() - 9
    assert std.tolist() == np.random.default_rng(1792419802 + 8).permutation(3).tolist()
    again = added(api, grown, "axial")
    assert again["spec"]["options"]["random_state"] == 1792419802
    std = run_sheet(again)["Std order"][11:].to_numpy() - 12
    assert std.tolist() == np.random.default_rng(1792419802 + 11).permutation(len(std)).tolist()


def test_a_study_saved_without_a_seed_draws_the_runs_added_with_the_pages_seed(api):
    """A study saved before each study had a seed keeps the one seed its report names, and gains none."""
    runs = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    given = make(api, design_type="given", factors=factors_named("A", "B"), runs=runs)
    grown = added(api, given, "center")
    assert grown["spec"]["options"] == {"grown": True}
    std = run_sheet(grown)["Std order"][4:].to_numpy() - 5
    assert std.tolist() == np.random.default_rng(42).permutation(len(std)).tolist()


def test_runs_as_given_keep_the_studys_seed(api):
    runs = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    made = make(api, design_type="given", factors=factors_named("A", "B"), runs=runs, random_state=1792419802)
    assert made["spec"]["options"] == {"random_state": 1792419802}
