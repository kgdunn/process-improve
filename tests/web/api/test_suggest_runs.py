"""Runs from a model of every run: ``api_suggest_runs``, and ``api_add_runs`` with the kind ``suggested`` (#1374).

A Gaussian process of every run with a result proposes where the most is expected to gain over the best so far. The
worked example's goal is to make the yield as large as it can be; a target is a goal too.
"""

from __future__ import annotations

import itertools
import re

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.formula import api as smf

from process_improve.experiments import Factor, suggest_next_runs
from tests.web._support import FACTORS, coded, held_of, run_sheet


def suggested(api, held: dict, simulated: dict, **more: object) -> dict:
    """Return the runs suggested for the worked example's results."""
    return api.ok("api_suggest_runs", {**held, "responses": simulated["responses"], **more})


def inside(settings: dict) -> bool:
    """Say whether a run's settings are inside the worked example's ranges."""
    return all(f["low"] <= settings[f["name"]] <= f["high"] for f in FACTORS)


def test_the_runs_suggested_are_inside_the_ranges_each_with_why(api, held, simulated):
    found = suggested(api, held, simulated, n_runs=4)
    assert held["spec"]["response_info"]["goal"] == "maximize"
    assert len(found["runs"]) + found["repeated"] == 4, "runs that round to a run above are counted, not shown"
    for run in found["runs"]:
        assert inside(run["settings"])
        assert run["expected_improvement"] >= 0
        assert run["why"] in ("it looks better than the best so far", "little is known there")
    assert found["runs"][0]["settings"]["T"] == round(found["runs"][0]["settings"]["T"], 1), "as a plant sets it"
    assert found == suggested(api, held, simulated, n_runs=4), "the same results suggest the same runs"


def test_the_runs_suggested_are_added_as_they_were_shown(api, held, simulated):
    found = suggested(api, held, simulated, n_runs=2)
    grown = api.ok("api_add_runs", {**held, "responses": simulated["responses"], "kind": "suggested", "n_runs": 2})
    assert grown["added"] == 2
    names = [f["name"] for f in FACTORS]
    added = [dict(zip(grown["columns"], row, strict=True)) for row in grown["rows"][-2:]]
    assert sorted(tuple(run[n] for n in names) for run in added) == sorted(
        tuple(run["settings"][n] for n in names) for run in found["runs"]
    )
    assert grown["spec"]["design_type"] == "given"


def test_a_target_is_a_goal_and_its_best_is_nearest_it(api, held, simulated):
    """A goal of a target: the best so far is the prediction at a run nearest it, and a run looks better nearer it."""
    results = [r for r in simulated["responses"] if r is not None]
    target = sorted(results)[len(results) // 2]  # a result in the middle: neither the largest nor the smallest
    info = {**held["spec"]["response_info"], "goal": "target", "target": target}
    found = suggested(api, {**held, "spec": {**held["spec"], "response_info": info}}, simulated, n_runs=2)
    largest = suggested(api, held, simulated, n_runs=1)["best"]
    assert abs(found["best"] - target) < simulated["sigma"] < abs(largest - target)
    for run in found["runs"]:
        nearer = abs(run["predicted"] - target) < abs(found["best"] - target)
        assert run["why"] == ("it looks better than the best so far" if nearer else "little is known there")


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"goal": "learn"}, "for a goal of making the response as large or as small"),
        ({"goal": "target"}, "or of bringing it to a target"),
        ({"n_runs": 9}, "Ask for 1 to 8 runs."),
        ({"n_runs": True}, "Ask for 1 to 8 runs."),
    ],
)
def test_what_a_model_of_every_run_cannot_suggest_for_is_refused(api, held, simulated, change, refusal):
    spec = held["spec"]
    if "goal" in change:
        spec = {**spec, "response_info": {**spec["response_info"], "goal": change.pop("goal")}}
    request = {**held, "spec": spec, "responses": simulated["responses"], **change}
    assert refusal in api.error("api_suggest_runs", request)


def test_too_few_results_are_refused(api, held, simulated):
    few = [*simulated["responses"][:4], *([None] * (len(simulated["responses"]) - 4))]
    assert "needs at least 6 runs with a result here; this study has 4" in api.error(
        "api_suggest_runs", {**held, "responses": few}
    )


def test_a_categorical_factor_is_refused(api):
    factors = [*FACTORS[:2], {"name": "Supplier", "low": "A", "high": "B", "units": ""}]
    made = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors})
    spec = {**made["spec"], "response_info": {**(made["spec"].get("response_info") or {}), "goal": "maximize"}}
    request = {**held_of(made), "spec": spec, "responses": [float(i) for i in range(len(made["rows"]))]}
    assert "numeric factors only" in api.error("api_suggest_runs", request)


def test_a_run_rounding_would_take_past_a_limit_keeps_its_setting_unrounded(
    api, bootstrap, held, simulated, monkeypatch
):
    """Rounded as a plant sets it, a run on a limit's edge can land outside it: such a run keeps its setting."""
    asked = {"factors": held["spec"]["factors"], "constraints": [{"expression": "T + 25*P <= 260"}]}
    spec = {**held["spec"], "constraints": api.ok("api_limits", asked)["constraints"]}
    monkeypatch.setattr(bootstrap, "_plant_setting", lambda factor, _value: 10 * factor["high"])  # far past the limit
    found = suggested(api, {**held, "spec": spec}, simulated, n_runs=1)
    settings = found["runs"][0]["settings"]
    assert settings["T"] + 25 * settings["P"] <= 260 + 1e-6
    assert settings["T"] != 10 * 200, "the setting the model chose, not the rounded one"


def test_runs_kept_unrounded_at_a_limit_are_still_suggested_once(api, bootstrap, held, simulated):
    """A run kept unrounded on a limit's edge is still one run with another that the plant sets alike (#1374)."""
    asked = {"factors": held["spec"]["factors"], "constraints": [{"expression": "T + 25*P <= 224.97"}]}
    spec = {**held["spec"], "constraints": api.ok("api_limits", asked)["constraints"]}
    found = suggested(api, {**held, "spec": spec}, simulated, n_runs=8)
    factors = spec["factors"]
    plant = [tuple(bootstrap._plant_setting(f, run["settings"][f["name"]]) for f in factors) for run in found["runs"]]
    assert found["repeated"] > 0, "the case this guards: runs held unrounded at the limit that the plant sets alike"
    assert len(set(plant)) == len(plant) == 8 - found["repeated"]


# --------------------------------------------------------------------------- the windows typed in Learn
#: A yield to make as large as it can be, and a cost the windows typed in Learn hold.
TWO = [
    {"name": "Yield", "label": "Yield", "units": "%", "goal": "maximize"},
    {"name": "Cost", "label": "Cost", "units": "$/kg", "goal": "minimize"},
]

#: Known surfaces over the coded T and P: the yield peaks inside the ranges, where the cost is above 22.
SURFACES = {
    "Yield": lambda t, p: 60 + 4 * t + 2 * p - 3 * t**2 - 2 * p**2,
    "Cost": lambda t, p: 20 + 3 * t + 1 * p + 0.5 * t**2,
}


@pytest.fixture
def two(api) -> dict:
    """Return a face-centered CCD in T and P with both responses' results, as the page sends them."""
    made = held_of(api.ok("api_make_design", {"design_type": "ccd", "factors": FACTORS[:2], "responses": TWO}))
    x = coded(run_sheet(made), made["spec"]["factors"])
    values = {n: surface(x["T"], x["P"]).tolist() for n, surface in SURFACES.items()}
    return {**made, "responses": values["Yield"], "more_responses": {"Cost": values["Cost"]}}


def cost_at(settings: dict) -> float:
    """Return the cost the known surface gives at a run's settings."""
    t, p = ((settings[f["name"]] - (f["low"] + f["high"]) / 2) / ((f["high"] - f["low"]) / 2) for f in FACTORS[:2])
    return SURFACES["Cost"](t, p)


def test_a_window_on_another_response_holds_the_runs_inside_it(api, two):
    free = api.ok("api_suggest_runs", {**two, "n_runs": 2})
    found = api.ok("api_suggest_runs", {**two, "n_runs": 2, "windows": {"Cost": [None, 22]}})
    assert free["held"] == []
    assert all(run["within_windows"] is None for run in free["runs"])
    assert cost_at(free["runs"][0]["settings"]) > 22, "the yield's best is past the window"
    assert found["held"] == ["Cost"]
    assert cost_at(found["runs"][0]["settings"]) <= 22
    assert all(0 <= run["within_windows"] <= 1 for run in found["runs"])
    assert found["best"] is not None
    assert found["runs"][0]["expected_improvement"] > 0


def test_a_window_on_the_response_improved_is_not_held(api, two):
    free = api.ok("api_suggest_runs", {**two, "n_runs": 1})
    assert api.ok("api_suggest_runs", {**two, "n_runs": 1, "windows": {"Yield": [50, None]}}) == free


def test_with_no_run_inside_the_windows_the_runs_go_where_they_are_likeliest_met(api, two):
    found = api.ok("api_suggest_runs", {**two, "n_runs": 2, "windows": {"Cost": [None, 10]}})
    assert found["best"] is None
    assert found["improvement_ratio"] is None
    assert found["stop"] is None
    for run in found["runs"]:
        assert run["expected_improvement"] is None
        assert run["why"] == "the windows are likeliest to be met there"


def test_a_later_run_found_once_an_earlier_one_is_taken_inside_the_windows_says_so(bootstrap):
    """In a batch, a run after one the model takes to be inside the windows has a gain, and is not the likeliest."""
    words = bootstrap._suggested_why(gain=0.5, nearer=True, none_inside=True)
    assert words == "it may do better than the runs above it"


def test_the_runs_added_with_the_windows_are_the_runs_shown(api, two):
    windows = {"Cost": [None, 22]}
    found = api.ok("api_suggest_runs", {**two, "n_runs": 2, "windows": windows})
    grown = api.ok("api_add_runs", {**two, "kind": "suggested", "n_runs": 2, "windows": windows})
    added = [dict(zip(grown["columns"], row, strict=True)) for row in grown["rows"][-2:]]
    assert sorted((run["T"], run["P"]) for run in added) == sorted(
        (run["settings"]["T"], run["settings"]["P"]) for run in found["runs"]
    )
    assert any("the models put Cost inside the windows" in note for note in grown["facts"]["notes"])


def test_one_run_added_is_named_alone_and_a_label_with_braces_is_kept(api, two):
    responses = [TWO[0], {**TWO[1], "label": "Cost {per kg}"}]
    spec = {**two["spec"], "responses": responses}
    grown = api.ok(
        "api_add_runs", {**two, "spec": spec, "kind": "suggested", "n_runs": 1, "windows": {"Cost": [None, 22]}}
    )
    first = len(two["rows"]) + 1
    said = f"Run {first} is where a model of every run expected the most to gain, weighted by the chance"
    assert any(note.startswith(said) and "Cost {per kg}" in note for note in grown["facts"]["notes"])


def test_a_run_without_a_result_for_a_held_response_is_left_out(api, two):
    costs = [*two["more_responses"]["Cost"][:4], *([None] * (len(two["responses"]) - 4))]
    request = {**two, "more_responses": {"Cost": costs}, "windows": {"Cost": [None, 22]}}
    refused = api.error("api_suggest_runs", request)
    assert "needs at least 5 runs with a result for Yield and Cost; this study has 4" in refused
    assert api.ok("api_suggest_runs", {**request, "windows": {}})["held"] == [], "with no window, the cost is not read"


def test_a_window_that_runs_backwards_is_refused(api, two):
    request = {**two, "windows": {"Cost": [25, 20]}}
    assert "must run from a lower value to a higher one" in api.error("api_suggest_runs", request)


def test_runs_that_round_to_one_run_are_suggested_once_and_added_once(api, two):
    """On a smooth yield the batch gathers near the best, closer together than a plant sets two runs apart (#1374).

    Rounded as a plant sets them, two such runs are one run on the run sheet: the first is kept, the others are left
    out and counted, and the runs added are the runs shown.
    """
    found = api.ok("api_suggest_runs", {**two, "n_runs": 8})
    settings = [tuple(run["settings"].values()) for run in found["runs"]]
    assert found["repeated"] > 0, "the case this guards: the batch of 8 has runs that round to one run"
    assert len(set(settings)) == len(settings) == 8 - found["repeated"], "each run once, and the rest counted"
    assert found["runs"][0] == api.ok("api_suggest_runs", {**two, "n_runs": 1})["runs"][0], "the first run is kept"
    grown = api.ok("api_add_runs", {**two, "kind": "suggested", "n_runs": 8})
    assert grown["added"] == len(settings)
    added = [tuple(row[grown["columns"].index(name)] for name in found["runs"][0]["settings"]) for row in grown["rows"]]
    assert sorted(added[-len(settings) :]) == sorted(settings), "the runs added are the runs shown, in a run order"
    assert api.ok("api_suggest_runs", {**two, "n_runs": 2})["repeated"] == 0, (
        "nothing left out of a batch that holds no repeat"
    )


# --------------------------------------------------------------------------- a study run in blocks
#: A square of 0 to 10, its response as large as it can be.
SQUARE = [{"name": name, "low": 0, "high": 10, "units": ""} for name in "AB"]

#: The first block covers the square; the second is five runs near its low corner, where a plane that rises is low.
CORNERS_AND_CENTER = [[0, 0], [0, 10], [10, 0], [10, 10], [5, 5]]
LOW_CORNER = [[1, 2], [2, 1], [3, 3], [5, 2], [2, 5]]


def plane(a: float, b: float) -> float:
    """Return a response that is largest, 70, at the corner (10, 10)."""
    return 50 + a + b


def dome(a: float, b: float) -> float:
    """Return a response that is largest, 60, inside the square, at (7, 6)."""
    return 60 - 0.4 * (a - 7) ** 2 - 0.4 * (b - 6) ** 2


def in_two_blocks(api, truth, shift: float, seed: int, **more: object) -> dict:
    """Return the study of ten runs in two blocks, the second reading ``shift`` higher, with noise of 0.3."""
    runs = [*CORNERS_AND_CENTER, *LOW_CORNER]
    study = {"design_type": "given", "factors": SQUARE, "runs": runs, "response_info": {"goal": "maximize"}}
    made = api.ok("api_make_design", {**study, "blocks": [1] * 5 + [2] * 5, "response": "y"})
    noise = np.random.default_rng(seed).normal(0, 0.3, len(runs))
    responses = [truth(*run) + shift * (i >= 5) + e for i, (run, e) in enumerate(zip(runs, noise, strict=True))]
    return {**held_of(made), "responses": responses, **more}


@pytest.mark.parametrize("seed", range(6))
def test_a_shift_between_the_blocks_moves_no_suggestion(api, seed):
    """The second block reads 30 higher where the plane is low: the runs still go to the true best corner."""
    even = api.ok("api_suggest_runs", in_two_blocks(api, plane, 0, seed, n_runs=2))
    shifted = api.ok("api_suggest_runs", in_two_blocks(api, plane, 30, seed, n_runs=2))
    assert [run["settings"] for run in shifted["runs"]] == [run["settings"] for run in even["runs"]]
    assert shifted["runs"][0]["settings"] == {"A": 10, "B": 10}
    assert shifted["best"] == pytest.approx(even["best"] + 15, abs=1e-3), "the average block reads half the shift more"
    assert shifted["best"] == pytest.approx(70 + 15, abs=1), "the corner's own result, and none of the high block's"
    assert "shifts between the blocks are taken out" in shifted["blocks"]


@pytest.mark.parametrize("seed", range(3))
def test_the_curvature_of_the_response_is_not_taken_for_a_shift(api, bootstrap, seed):
    """The second block's runs lie on the slope of the dome: what they read lower is the dome's, not the block's.

    Fitted beside main effects alone, the shift of these runs is 10 too large, and the blocks' averages give 4 too
    much.
    """
    study = in_two_blocks(api, dome, 30, seed)
    y, block = np.array(study["responses"]), np.repeat([1, 2], 5)
    x = coded(run_sheet(study), SQUARE).to_numpy()
    left = bootstrap._without_block_shifts(x, y, block, np.full(10, True))
    taken = (y - left)[5] - (y - left)[0]
    assert taken == pytest.approx(30, abs=1.2)
    assert y[5:].mean() - y[:5].mean() == pytest.approx(34, abs=1), "the averages of the blocks alone"
    main = np.column_stack([np.ones(10), x, block == 2])
    assert np.linalg.lstsq(main, y, rcond=None)[0][-1] == pytest.approx(40, abs=1), "beside main effects alone"
    best = api.ok("api_suggest_runs", study)["runs"][0]["settings"]
    assert dome(**{k.lower(): v for k, v in best.items()}) > 59, "within 1 of the most the dome gives"


#: The dome of the studies below, where a curve and a shift between the blocks can be one: 60 at 6.5 in each factor.
def peak(x: np.ndarray) -> np.ndarray:
    return 60 - 6 * ((x - 0.3) ** 2).sum(axis=1)


def cube_and_axial(api, kind: str, *, centers: bool) -> tuple[dict, np.ndarray]:
    """Return a cube in one block and axial runs in another, and which runs have a result, its center runs or not."""
    factors = [{"name": name, "low": 0, "high": 10, "units": ""} for name in "ABD"[: 2 if kind == "ccd 2" else 3]]
    asked = {"factors": factors, "response": "y", "response_info": {"goal": "maximize"}}
    if kind == "axial round":
        made = held_of(api.ok("api_make_design", {**asked, "design_type": "full_factorial", "n_center_points": 0}))
        study = held_of(api.ok("api_add_runs", {**made, "kind": "axial"}))
        middle = (run_sheet(study)[[f["name"] for f in factors]] == 5).all(axis=1).to_numpy()
        assert middle.any(), "the page's axial round has center runs"
        return study, ~middle | centers
    asked |= {"design_type": "ccd", "n_blocks": 2, "n_center_points": 2 if centers else 0}
    study = held_of(api.ok("api_make_design", asked))
    return study, np.full(len(study["rows"]), True)


def results_with(study: dict, done: np.ndarray, shift: float, seed: int) -> list[float | None]:
    """Return the dome's results, the second block ``shift`` higher, with noise of 0.3; none for a run still to do."""
    sheet = run_sheet(study)
    noise = np.random.default_rng(seed).normal(0, 0.3, len(sheet))
    y = peak(coded(sheet, study["spec"]["factors"]).to_numpy()) + shift * (sheet["Block"] == 2).to_numpy() + noise
    return [float(v) if there else None for v, there in zip(y, done, strict=True)]


LAYOUTS = ("ccd 3", "ccd 2", "axial round")


@pytest.mark.parametrize("shift", [0, 15])
@pytest.mark.parametrize("kind", LAYOUTS)
def test_a_curve_that_is_one_with_the_shift_is_not_picked_in_silence(api, kind, shift):
    """Without center runs the squares together are the difference between the blocks: the reply says so."""
    study, done = cube_and_axial(api, kind, centers=False)
    for seed in range(8):
        said = api.error("api_suggest_runs", {**study, "responses": results_with(study, done, shift, seed)})
        assert said.startswith("These runs cannot tell whether the response curves or the blocks differ")
        # What settles it, of what this study has: results to come, every run again, or a new plan.
        settles = {
            "ccd 3": "Center runs in every block of the next study would settle it.",
            "ccd 2": '"Make the 8 runs again", above, settles it: every run once more, in a block of its own.',
            "axial round": "Enter the results still to come, those of the center runs among them, to settle it.",
        }
        assert said.endswith(settles[kind])


@pytest.mark.slow
@pytest.mark.parametrize("shift", [0, 15])
@pytest.mark.parametrize("kind", LAYOUTS)
def test_with_the_center_runs_in_the_runs_suggested_lie_at_the_true_best(api, bootstrap, kind, shift):
    study, done = cube_and_axial(api, kind, centers=True)
    factors, block = study["spec"]["factors"], run_sheet(study)["Block"].astype(float).to_numpy()
    x = coded(run_sheet(study), factors).to_numpy()
    # The shift's standard error, by hand: its element of (X'X)^-1 beside the full quadratic model.
    pairs = [x[:, i] * x[:, j] for i in range(x.shape[1]) for j in range(i, x.shape[1])]
    matrix = np.column_stack([np.ones(len(x)), x, *pairs, block == 2])
    error = 0.3 * np.sqrt(np.linalg.inv(matrix.T @ matrix)[-1, -1])
    for seed in range(8):
        y = results_with(study, done, shift, seed)
        found = api.ok("api_suggest_runs", {**study, "responses": y})
        assert "The shifts between the blocks are taken out" in found["blocks"]
        at = coded(pd.DataFrame([found["runs"][0]["settings"]]), factors).to_numpy()
        assert peak(at)[0] > 60 - 0.5, "within half a unit of the most the dome gives, of a range of 30"
        taken = np.array(y) - bootstrap._without_block_shifts(x, np.array(y), block, done)
        assert taken[block == 2][0] - taken[block == 1][0] == pytest.approx(shift, abs=3 * error)


def textbook(api, design: str, factors: int, blocks: int, **more: object) -> dict:
    """Return a two-level design in blocks, with no center runs, its factors 0 to 10."""
    names = [{"name": name, "low": 0, "high": 10, "units": ""} for name in "ABDEG"[:factors]]
    asked = {"design_type": design, "factors": names, "n_blocks": blocks, "n_center_points": 0, "response": "y"}
    return held_of(api.ok("api_make_design", {**asked, "response_info": {"goal": "maximize"}, **more}))


def leaning(study: dict, seed: int = 0) -> np.ndarray:
    """Return 50 + 3 a + 2 b + ... in coded units, the second block 15 higher, with noise of 0.3."""
    sheet = run_sheet(study)
    x = coded(sheet, study["spec"]["factors"]).to_numpy()
    noise = np.random.default_rng(seed).normal(0, 0.3, len(x))
    return 50 + x @ np.array([3, 2, 1.5, 1, 0.7])[: x.shape[1]] + 15 * (sheet["Block"] == 2).to_numpy() + noise


AGAIN = '"Make the {} runs again", above, settles it: every run once more, in a block of its own.'
PLAN = "Center runs in every block of the next study would settle it."


@pytest.mark.parametrize(
    ("design", "pairs", "settles"),
    [
        (("full_factorial", 3, 4), "A and B, A and D or B and D", AGAIN.format(8)),
        (("full_factorial", 4, 4), "B and D", PLAN),
        (("full_factorial", 5, 8), "B and G or D and E", PLAN),
        (("full_factorial", 2, 4, {"n_replicates": 2}), "A and B", AGAIN.format(8)),
        (("fractional_factorial", 5, 2, {"resolution": 5}), "E and G", AGAIN.format(16)),
        (
            ("fractional_factorial", 4, 2, {"resolution": 4}),
            "A and B or D and E",
            AGAIN.format(8).replace("settles it", "parts them from the shift"),
        ),
    ],
    ids=["2^3 in 4", "2^4 in 4", "2^5 in 8", "2^2 twice in 4", "2^(5-1) in 2", "2^(4-1) in 2"],
)
def test_the_interactions_the_blocks_are_one_with_are_named_and_the_rest_answers(api, design, pairs, settles):
    """The design's own blocking puts each block at one level of these interactions, as the correlation map lists."""
    *shape, more = design if isinstance(design[-1], dict) else (*design, {})
    study = textbook(api, *shape, **more)
    found = api.ok("api_suggest_runs", {**study, "responses": leaning(study).tolist()})
    assert found["unsure"] == (
        f"Whether {pairs} act together cannot be told from the shift between the blocks in these runs: the suggestion "
        f"takes it that they do not. {settles}"
    )
    offered = [offer["label"] for offer in api.ok("api_next_runs", study)["offers"]]
    assert any(label in settles for label in offered) == ("Make the" in settles), "what it points to is above"
    listed = {tuple(pair["a"].split(":")) for pair in api.ok("api_correlations", study)["pairs"] if pair["blocks"]}
    named = {tuple(pair.split(" and ")) for pair in pairs.replace(" or ", ", ").split(", ")}
    assert listed <= named, "each term of the model that the map lists with the blocks"
    assert found["runs"][0]["settings"]["A"] > 5, "toward the largest effect, which the blocks leave alone"


def typed_at(study: dict, x: np.ndarray) -> dict:
    """Return a study with its settings typed as these, in coded units."""
    rows = [list(row) for row in study["rows"]]
    for f, column in zip(study["spec"]["factors"], x.T, strict=True):
        for row, at in zip(rows, column, strict=True):
            row[study["columns"].index(f["name"])] = f["low"] + (f["high"] - f["low"]) * (float(at) + 1) / 2
    return {**study, "rows": rows}


def settings_of(study: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return a study's settings in coded units, and the block of each run."""
    sheet = run_sheet(study)
    return coded(sheet, study["spec"]["factors"]).to_numpy().copy(), sheet["Block"].astype(float).to_numpy()


def blocked_by_the_pair(study: dict) -> dict:
    """Return a study of two factors with each block at one level of A:B: blocks chosen by hand.

    The package's own two blocks of a replicated design are its replicates, which the pair is clear of.
    """
    x, _ = settings_of(study)
    at = study["columns"].index("Block")
    rows = [[*row[:at], 1 if a * b > 0 else 2, *row[at + 1 :]] for row, (a, b) in zip(study["rows"], x, strict=True)]
    return {**study, "rows": rows}


def beside_the_terms(bootstrap, study: dict, y: np.ndarray) -> tuple[float, float]:
    """Return statsmodels' shift of the second block beside the terms the page fits, and the page's own."""
    x, block = settings_of(study)
    terms = bootstrap._terms_matrix(x, bootstrap._shift_model(x, block).terms)
    later = (block[:, None] == np.unique(block)[1:]).astype(float)
    # Without the columns that are exactly sums of the others, so that statsmodels has one answer to give.
    _, first = np.unique(terms.round(12), axis=1, return_index=True)
    fit = sm.OLS(y, np.column_stack([later, terms[:, np.sort(first)]])).fit()
    taken = y - bootstrap._without_block_shifts(x, y, block, np.full(len(y), True))
    return float(fit.params[0]), float(taken[block == 2][0] - taken[block == 1][0])


def off_plan(study: dict, off: float, where: str) -> dict:
    """Return a study with settings typed as they were measured, ``off`` their level by that fraction of the range.

    ``where`` says which: ``all`` settings, at random; or the first factor's in ``one`` or ``two`` runs where it is
    high, or in a ``center`` run.
    """
    x, _ = settings_of(study)
    if where == "all":
        return typed_at(study, x + np.random.default_rng(9).normal(0, 2 * off, x.shape))
    high = np.flatnonzero(np.abs(x).max(axis=1) < 1e-9 if where == "center" else x[:, 0] > 0.5)
    x[high[: 2 if where == "two" else 1], 0] += 2 * off
    return typed_at(study, x)


#: Layouts whose plan answers, with settings a little off it: the design, its blocks, center runs and replicates; and
#: the interactions the plan's blocks are one with. Two replicates in two blocks are a replicate each, and lose none.
OFF_PLAN = {
    "2^2 twice in 2": ((2, 2), {"n_replicates": 2}, []),
    "2^2 twice in 4": ((2, 4), {"n_replicates": 2}, ["A:B"]),
    "2^3 in 2": ((3, 2), {}, []),
    "2^3 in 4": ((3, 4), {}, ["A:B", "A:D", "B:D"]),
    "2^3 in 4, centers": ((3, 4), {"n_center_points": 4}, []),
    "2^2 in 2, centers": ((2, 2), {"n_center_points": 2}, []),
    "2^4 in 4": ((4, 4), {}, ["B:D"]),
}


@pytest.mark.parametrize("off", [0.001, 0.01])
@pytest.mark.parametrize(
    ("layout", "where"),
    [
        ("2^2 twice in 2", "all"),
        ("2^2 twice in 2", "two"),
        ("2^2 twice in 4", "all"),
        ("2^2 twice in 4", "two"),
        ("2^3 in 2", "one"),
        ("2^3 in 2", "all"),
        ("2^3 in 4", "two"),
        ("2^3 in 4", "all"),
        ("2^3 in 4, centers", "center"),
        ("2^2 in 2, centers", "one"),
        ("2^2 in 2, centers", "center"),
        ("2^4 in 4", "all"),
    ],
)
def test_settings_a_little_off_the_plan_are_answered_as_the_plan_is(api, bootstrap, layout, where, off):
    """The shift is statsmodels' own beside the plan's terms; a term known only by the settings' error is not fitted.

    By rank alone such a term was fitted, or a curve was seen where every run is at an end: the shift came out tens of
    units off, a study was refused, or a pair the runs tell plainly was said to be one with the shift.
    """
    (factors, blocks), more, lost = OFF_PLAN[layout]
    plan = textbook(api, "full_factorial", factors, blocks, **more)
    study = off_plan(plan, off, where)
    names = [f["name"] for f in study["spec"]["factors"]]
    x, block = coded(run_sheet(study), study["spec"]["factors"]), run_sheet(study)["Block"].astype(float).to_numpy()
    curve = " + I(A ** 2)" if (np.abs(x.to_numpy()).max(axis=1) < 0.5).any() else ""
    kept = [f"{a}:{b}" for i, a in enumerate(names) for b in names[i + 1 :] if f"{a}:{b}" not in lost]
    for seed in range(2):
        y = leaning(study, seed) - (0 if lost else 4) * (x["A"] * x["B"]).to_numpy()
        fit = smf.ols(f"y ~ {' + '.join([*names, *kept])}{curve} + C(Run_block)", x.assign(y=y, Run_block=block)).fit()
        own = fit.params["C(Run_block)[T.2.0]"]
        taken = y - bootstrap._without_block_shifts(x.to_numpy(), y, block, np.full(len(y), True))
        assert own == pytest.approx(15, abs=1.6), "main effects, and the interaction where the plan can tell it"
        assert taken[block == 2][0] - taken[block == 1][0] == pytest.approx(own, abs=0.05)
        found = api.ok("api_suggest_runs", {**study, "responses": y.tolist()})
        ends = [np.array(at) for at in itertools.product((-1.0, 1.0), repeat=factors)]
        high = max(50 + at @ [3, 2, 1.5, 1][:factors] - (0 if lost else 4) * at[0] * at[1] for at in ends)
        assert found["best"] == pytest.approx(high + 15 / blocks, abs=1.2), "the best corner, in the average block"
        if not lost:
            assert found["unsure"] is None
            continue
        pairs = [term.replace(":", " and ") for term in lost]
        named = f"{', '.join(pairs[:-1])} or {pairs[-1]}" if len(pairs) > 1 else pairs[0]
        # Two settings off by the same amount in both blocks leave the pair one with the shift, exactly.
        beside = np.column_stack([np.ones(len(x)), x, *(block == b for b in np.unique(block)[1:])])
        columns = np.column_stack([x[term.split(":")].prod(axis=1) for term in lost])
        left = columns - beside @ np.linalg.lstsq(beside, columns, rcond=None)[0]
        told = "can hardly" if np.abs(left).max() > 1e-9 else "cannot"
        assert found["unsure"].startswith(
            f"Whether {named} act together {told} be told from the shift between the blocks in these runs: the "
            "suggestion takes it that they do not. "
        )


@pytest.mark.slow
@pytest.mark.parametrize("layout", OFF_PLAN)
@pytest.mark.parametrize("off", [0.03, 0.1])
def test_no_shift_known_only_by_the_settings_own_error_goes_without_a_word(api, bootstrap, layout, off):
    """Ten sets of settings, each off by 3 or 10% of the range: a shift much less sure than the plan's is said to be."""
    (factors, blocks), more, _ = OFF_PLAN[layout]
    plan = textbook(api, "full_factorial", factors, blocks, **more)
    x, block = settings_of(plan)

    def spread(at: np.ndarray) -> float:
        """Return the standard error of the second block's shift, in units of the noise, beside the terms kept."""
        shifts = (block[:, None] == np.unique(block)[1:]).astype(float)
        terms = bootstrap._terms_matrix(at, bootstrap._shift_model(at, block).terms)
        later = terms.shape[1]
        return float(np.linalg.norm(np.linalg.pinv(np.column_stack([terms, shifts]))[later]))

    for seed in range(10):
        typed = x + np.random.default_rng(seed).normal(0, 2 * off, x.shape)
        study = typed_at(plan, typed)
        said = api.ok("api_suggest_runs", {**study, "responses": leaning(study, seed).tolist()})["unsure"] or ""
        if "known only roughly" not in said and "so the shift may hold" not in said:
            assert spread(typed) < 2 * spread(x)


@pytest.mark.parametrize(
    ("design", "terms", "seed"),
    [
        ("2^2 twice", "A * B", 0),
        ("2^2 twice, a corner set nearer the middle", "A * B + I(B ** 2)", 9),
        ("a central composite design on its plan", "(A + B + D) ** 2 + I(A ** 2) + I(B ** 2) + I(D ** 2)", None),
    ],
)
def test_how_roughly_a_shift_is_known_is_its_widest_interval(api, design, terms, seed):
    """At 10% of the range the pair the blocks are one with joins the fit; a plan can know a square no better."""
    if seed is None:
        study = textbook(api, "ccd", 3, 2, n_center_points=1)
    else:
        study = blocked_by_the_pair(textbook(api, "full_factorial", 2, 2, n_replicates=2))
        x, _ = settings_of(study)
        study = typed_at(study, x + np.random.default_rng(seed).normal(0, 0.2, x.shape))
    x, block = coded(run_sheet(study), study["spec"]["factors"]), run_sheet(study)["Block"].astype(float).to_numpy()
    y = leaning(study)
    fit = smf.ols(f"y ~ {terms} + Later", x.assign(y=y, Later=(block == 2) * 1.0)).fit()
    half = float(np.diff(fit.conf_int().loc["Later"])[0]) / 2
    found = api.ok("api_suggest_runs", {**study, "responses": y.tolist()})
    assert found["unsure"] == (
        f"The shift between the blocks is known only roughly, to within {half:.2g} either way: at these settings the "
        "runs hardly tell it from what the factors do. The best so far and the predictions share that doubt."
    )


@pytest.mark.parametrize("off", [0.001, 0.01])
def test_a_curve_known_only_by_the_settings_own_error_is_refused_as_the_plan_is(api, off):
    """A cube and its axial runs with no center runs, each run a little off its level."""
    study, _ = cube_and_axial(api, "ccd 3", centers=False)
    study = off_plan(study, off, "all")
    y = 60 - 6 * ((coded(run_sheet(study), study["spec"]["factors"]).to_numpy() - 0.3) ** 2).sum(axis=1)
    said = api.error("api_suggest_runs", {**study, "responses": y.tolist()})
    assert "a shift between the blocks give nearly the same results" in said


@pytest.mark.parametrize("off", [0.03, 0.05])
def test_a_curve_the_settings_barely_tell_from_the_shift_is_refused_or_said_to_be_known_roughly(api, off):
    """Settings off by more tell the two apart, and leave the shift with a standard error of several times the noise."""
    study, _ = cube_and_axial(api, "ccd 3", centers=False)
    x, block = settings_of(study)
    said = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        typed = x + rng.normal(0, 2 * off, x.shape)
        y = 60 - 6 * ((typed - 0.3) ** 2).sum(axis=1) + 15 * (block == 2) + rng.normal(0, 0.3, len(x))
        reply = api.reply("api_suggest_runs", {**typed_at(study, typed), "responses": y.tolist()})
        said.append(reply["result"]["unsure"] if reply["ok"] else reply["error"])
    assert all(
        one.startswith(("The shift between the blocks is known only roughly, to within", "These runs cannot tell"))
        for one in said
    )


@pytest.mark.parametrize("shift", [0, 15])
@pytest.mark.parametrize(
    ("layout", "at"),
    [
        *((layout, at) for layout in ("2^3 in 4, centers", "2^2 in 2, centers") for at in (5.6, 6, 7.3)),
        *(("2^3 in 2", at) for at in (10.6, 12)),
    ],
)
def test_one_setting_typed_far_off_its_level_gives_up_no_term_the_runs_tell(api, bootstrap, layout, at, shift):
    """A center run made at A = 5.6 for 5: every pair is known as on the plan, and so is the shift.

    Past a twentieth of the range the page went back to the rank, fitted squares that differ by that one run, and gave
    the pairs up for them: a shift of -7 where there was none.
    """
    (factors, blocks), more, _ = OFF_PLAN[layout]
    plan = textbook(api, "full_factorial", factors, blocks, **more)
    x, block = settings_of(plan)
    x[np.argmin(np.abs(x).max(axis=1)) if "centers" in layout else np.argmax(x[:, 0]), 0] = at / 5 - 1
    study = typed_at(plan, x)
    kept = bootstrap._shift_model(x, block)
    pairs = set(itertools.combinations(range(factors), 2))
    assert (pairs <= set(kept.terms), kept.left_out, kept.together) == (True, [], False)
    names = [f["name"] for f in study["spec"]["factors"]]
    for seed in range(3):
        y = leaning(study, seed) + (shift - 15) * (block == 2) - 4 * x[:, 0] * x[:, 1]
        own, page = beside_the_terms(bootstrap, study, y)
        assert page == pytest.approx(own, abs=1e-9)
        assert page == pytest.approx(shift, abs=1.6)
        told = smf.ols(
            f"y ~ ({' + '.join(names)}) ** 2 + C(Run_block)",
            coded(run_sheet(study), study["spec"]["factors"]).assign(y=y, Run_block=block),
        ).fit()
        assert told.params["A:B"] == pytest.approx(-4, abs=1), "statsmodels tells the pair too"
        assert api.ok("api_suggest_runs", {**study, "responses": y.tolist()})["unsure"] is None


@pytest.mark.parametrize("at", [10.6, 11])
def test_a_curve_stays_refused_where_one_corner_is_typed_off_its_level(api, at):
    """It was answered without a word at A = 10.6 for 10, with a shift of -12.6 to 4.1 where there was none."""
    study, _ = cube_and_axial(api, "ccd 3", centers=False)
    x, _ = settings_of(study)
    x[np.argmax((x[:, 0] > 0.5) & (np.abs(x[:, 1]) > 0.5)), 0] = at / 5 - 1
    study = typed_at(study, x)
    y = 60 - 6 * ((x - 0.3) ** 2).sum(axis=1)
    said = api.error("api_suggest_runs", {**study, "responses": y.tolist()})
    assert "a shift between the blocks give nearly the same results" in said


def test_settings_scattered_by_a_tenth_of_the_range_leave_the_plan_s_model(api, bootstrap):
    """Center runs give three squares one column; only the scatter parts them, which is no reason to give up pairs."""
    plan = textbook(api, "full_factorial", 3, 4, n_center_points=4)
    x, block = settings_of(plan)
    pairs = {(0, 1), (0, 2), (1, 2)}
    typings = (x + np.random.default_rng(seed).normal(0, 0.2, x.shape) for seed in itertools.count())
    kept = [typed for typed in itertools.islice(typings, 30) if ((np.abs(typed) > 0.5) == (np.abs(x) > 0.5)).all()]
    for typed in kept[:5]:
        found = bootstrap._shift_model(typed, block)
        assert (pairs <= set(found.terms), found.left_out, found.together) == (True, [], False)
        study = typed_at(plan, typed)
        own, page = beside_the_terms(bootstrap, study, leaning(study) - 4 * typed[:, 0] * typed[:, 1])
        assert page == pytest.approx(own, abs=1e-9)
        assert page == pytest.approx(15, abs=1.6)
    assert len(kept) >= 5


@pytest.mark.parametrize(("factors", "blocks"), [(7, 2), (7, 4), (8, 2)])
def test_one_center_run_among_many_corners_keeps_its_curve(bootstrap, factors, blocks):
    """A full factorial of seven factors with one center run has its curve fitted, as one of three factors has.

    What the other columns leave of a square is a fraction of the column's size, and one center run among 128 corners
    leaves 1 part in 129 of it, less than the line for a column that is nearly a sum of the others. The run says as
    much of the curve there as it does among 8 corners. Without the square its 20 units went to the block it was run
    in: a shift of 15.3 where there was 15.
    """
    corners = np.array(list(itertools.product([-1.0, 1.0], repeat=factors)))
    words = [corners[:, :-1].prod(axis=1), corners[:, 1:].prod(axis=1)][: blocks // 2]
    x = np.vstack([corners, np.zeros(factors)])
    block = np.append(1.0 + sum((word > 0) * 2**i for i, word in enumerate(words)), 1.0)
    squares = {(i, i) for i in range(factors)}
    assert squares <= set(bootstrap._shift_model(x, block).terms)
    y = 50 + x @ np.arange(1.0, factors + 1) - 20 * (np.abs(x).max(axis=1) == 0) + 15 * (block == 2)
    taken = y - bootstrap._without_block_shifts(x, y, block, np.full(len(y), True))
    assert taken[block == 2][0] - taken[block == 1][0] == pytest.approx(15.0, abs=1e-9)


def test_pairs_given_up_for_a_curve_are_said_to_be_that(api, bootstrap):
    """Two settings crossed half-way, so each square has a column of its own: 13 columns for 12 runs.

    "Whether two factors act together cannot be told" was false: without the squares statsmodels tells every pair.
    """
    plan = textbook(api, "full_factorial", 3, 4, n_center_points=4)
    x, _ = settings_of(plan)
    typed = x + np.random.default_rng(3).normal(0, 0.2, x.shape)
    assert ((np.abs(typed) > 0.5) != (np.abs(x) > 0.5)).sum() == 2
    study = typed_at(plan, typed)
    x, block = settings_of(study)
    y = leaning(study) - 4 * x[:, 0] * x[:, 1]
    fit = smf.ols(
        "y ~ (A + B + D) ** 2 + C(Run_block)",
        coded(run_sheet(study), study["spec"]["factors"]).assign(y=y, Run_block=block),
    ).fit()
    assert max(fit.bse[["A:B", "A:D", "B:D"]] / np.sqrt(fit.mse_resid)) < 1
    assert api.ok("api_suggest_runs", {**study, "responses": y.tolist()})["unsure"] == (
        "Beside a curve over A, B and D, these runs cannot tell which factors act together from the shift between the "
        "blocks, so the shift may hold some of that: the suggestion fits the curve, and takes it that no two factors "
        "act together. " + AGAIN.format(12)
    )
    own, page = beside_the_terms(bootstrap, study, y)
    assert page == pytest.approx(own, abs=1e-9)


def test_the_curve_that_pairs_are_given_up_for_is_of_the_factors_that_have_one(api):
    """One corner of a 2^3 in 2 blocks made at A = 7 for 10 is in the middle: B and D are still at their ends."""
    study = textbook(api, "full_factorial", 3, 2)
    x, _ = settings_of(study)
    x[np.argmax(x[:, 0]), 0] = 7 / 5 - 1
    study = typed_at(study, x)
    said = api.ok("api_suggest_runs", {**study, "responses": leaning(study).tolist()})["unsure"]
    assert said.startswith("Beside a curve over A, these runs cannot tell which factors act together from the shift ")


def test_a_fit_too_full_is_thinned_for_scattered_settings_and_not_on_a_plan(api, bootstrap):
    """The square of 1 center run in 13 has 8% of its own; scatter gives as much to one that is no more than that."""
    names = [{"name": name, "low": 0, "high": 10, "units": ""} for name in "ABDEGHJK"]
    asked = {"design_type": "plackett_burman", "factors": names, "n_blocks": 2, "n_center_points": 1, "response": "y"}
    plan = held_of(api.ok("api_make_design", asked))
    found = bootstrap._shift_model(*settings_of(plan))
    assert ((0, 0) in found.terms, found.together) == (True, True)
    x, block = settings_of(textbook(api, "full_factorial", 4, 4))
    found = bootstrap._shift_model(x + np.random.default_rng(3).normal(0, 0.1, x.shape), block)
    assert (found.together, found.left_out) == (False, [(1, 2)]), "the pair the plan's blocks are one with"


@pytest.mark.parametrize("scale", [1, 3, 7, 0.1])
def test_a_setting_half_way_to_an_end_is_in_the_middle_in_any_units(bootstrap, scale):
    """So own runs at -1, -0.5, 0.5 and 1 see a curve in A; B, at its two ends, sees none."""
    low, high = 400 * scale, 440 * scale
    runs = np.array([[a, b] for a in (low, low + 10 * scale, low + 30 * scale, high) for b in (low, high)])
    assert bootstrap._with_own_curve((runs - (low + high) / 2) / ((high - low) / 2)) == [0]


def test_every_run_made_again_settles_which_interactions_there_are(api):
    study = textbook(api, "full_factorial", 3, 4)
    grown = held_of(api.ok("api_add_runs", {**study, "kind": "replicate"}))
    found = api.ok("api_suggest_runs", {**grown, "responses": leaning(grown).tolist()})
    assert found["unsure"] is None


@pytest.mark.parametrize("scale", [1e-3, 1, 1e3])
@pytest.mark.parametrize("shift", [0, 15])
def test_no_model_the_runs_separate_from_the_shift_is_passed_over(api, bootstrap, shift, scale):
    """A 2^2 in 2 blocks with a center run in each: the full model uses every run, and its shift is statsmodels' own.

    Main effects and squares leave a run to spare, and took the interaction, -4 A B, for a shift of 5.
    """
    factors = [{"name": name, "low": 0, "high": 10 * scale, "units": ""} for name in "AB"]
    asked = {"design_type": "full_factorial", "factors": factors, "n_blocks": 2, "n_center_points": 2, "response": "y"}
    study = held_of(api.ok("api_make_design", {**asked, "response_info": {"goal": "maximize"}}))
    x, block = coded(run_sheet(study), factors), run_sheet(study)["Block"].astype(float).to_numpy()
    for seed in range(8):
        noise = np.random.default_rng(seed).normal(0, 0.3, 6)
        y = scale * (50 + 3 * x["A"] + 2 * x["B"] - 4 * x["A"] * x["B"] + shift * (block == 2) + noise).to_numpy()
        own = smf.ols("y ~ A * B + Later", x.assign(y=y, Later=(block == 2) * 1.0)).fit().params["Later"]
        taken = y - bootstrap._without_block_shifts(x.to_numpy(), y, block, np.full(6, True))
        assert taken[block == 2][0] - taken[block == 1][0] == pytest.approx(own, abs=1e-6 * scale)
        found = api.ok("api_suggest_runs", {**study, "responses": y.tolist()})
        assert found["unsure"] is None
        a, b = (found["runs"][0]["settings"][name] / (5 * scale) - 1 for name in "AB")
        assert 50 + 3 * a + 2 * b - 4 * a * b > 54.1, "near the true best, 55 at (10, 0); the shift of 5 left it at 54"


@pytest.mark.parametrize(
    ("design", "early"), [("full_factorial", "Whether A and B act"), ("box_behnken", "Beside a curve over A, B and D")]
)
def test_a_block_partly_typed_says_that_its_shift_may_hold_an_interaction(api, design, early):
    """With two or three results of the second block in, an interaction can stand in for its shift: at four none can."""
    study = textbook(
        api, design, 3, 2, **({"n_center_points": 2} if design == "full_factorial" else {"n_center_points": 3})
    )
    y = leaning(study).tolist()
    second = [i for i, block in enumerate(run_sheet(study)["Block"]) if block == 2]
    for n in range(2, len(second) + 1):
        results = [None if i in second[n:] else v for i, v in enumerate(y)]
        said = api.ok("api_suggest_runs", {**study, "responses": results})["unsure"]
        if n >= 4:
            assert said is None
            continue
        assert re.search(r"cannot (be told|tell which factors act together) from the shift between the blocks", said)
        assert said.startswith("Enter the results still to come", said.rindex(". ") + 2)
        assert n != 2 or said.startswith(early)


@pytest.mark.parametrize(("low", "high"), [(0, 0.01), (0, 10), (400, 440), (0, 10000)])
@pytest.mark.parametrize("off", [0, 0.01, 0.05])
def test_more_interactions_than_the_runs_can_hold_are_said_as_a_group(api, bootstrap, off, low, high):
    """A Plackett-Burman design grown for main effects and squares: 17 runs hold no ten interactions and a shift.

    Nor do they with every setting off its level by 1 or 5% of the range: each pair alone is told from the shift.
    """
    factors = [{"name": name, "low": low, "high": high, "units": ""} for name in "ABDEG"]
    asked = {"design_type": "plackett_burman", "factors": factors, "n_center_points": 0, "aim": "main_quadratic"}
    made = held_of(api.ok("api_make_design", {**asked, "response": "y", "response_info": {"goal": "maximize"}}))
    grown = held_of(api.ok("api_add_runs", {**made, "kind": "optimal"}))
    x, block = settings_of(grown)
    grown = typed_at(grown, x + np.random.default_rng(4).normal(0, 2 * off, x.shape)) if off else grown
    found = bootstrap._shift_model(settings_of(grown)[0], block)
    assert (found.together, len(found.left_out)) == (True, 10)
    assert api.ok("api_suggest_runs", {**grown, "responses": leaning(grown).tolist()})["unsure"] == (
        "Whether two factors act together cannot be told from the shift between the blocks in these runs, so the "
        "shift may hold it: the suggestion takes it that they do not. More runs in the blocks of the "
        "next study would settle it."
    )


def test_blocks_of_one_result_each_say_nothing_of_the_shifts(api):
    study = in_two_blocks(api, plane, 0, 0)
    rows = [
        [i if c == "Block" else v for c, v in zip(study["columns"], row, strict=True)]
        for i, row in enumerate(study["rows"], 1)
    ]
    spec = {**study["spec"], "options": {**study["spec"]["options"], "n_blocks": 10}}
    assert "cannot be told apart from what A and B do" in api.error(
        "api_suggest_runs", {**study, "spec": spec, "rows": rows}
    )


def test_the_first_result_of_a_second_block_changes_no_run_suggested(api):
    """It fits its block's own shift, so whatever it reads the runs of the first block alone say where the best is."""
    study = textbook(api, "full_factorial", 2, 2, n_center_points=4, n_replicates=2)
    y, block = leaning(study), run_sheet(study)["Block"].to_numpy()
    first = np.flatnonzero(block == 2)[0]
    results = [float(v) if b == 1 else None for v, b in zip(y, block, strict=True)]
    found = []
    for off in (0, 40):
        results[first] = float(y[first]) + off
        found.append(api.ok("api_suggest_runs", {**study, "responses": results}))
    assert [one["unsure"] for one in found] == [None, None]
    assert "Block 2 has one result" in found[0]["blocks"]
    settings = [[run["settings"][name] for name in "AB"] for one in found for run in one["runs"]]
    assert settings[0] == pytest.approx(settings[1], abs=0.5)
    assert found[1]["best"] - found[0]["best"] == pytest.approx(20, abs=0.5), "the average of the two blocks"


def test_a_round_added_later_is_a_block_whose_shift_is_taken_out(api):
    """The page puts the runs of a later round in a block of their own: made a day that reads 30 higher, say."""
    asked = {"design_type": "full_factorial", "factors": SQUARE, "n_center_points": 3, "response": "y"}
    made = held_of(api.ok("api_make_design", {**asked, "response_info": {"goal": "maximize"}}))
    grown = held_of(api.ok("api_add_runs", {**made, "kind": "axial"}))
    sheet = run_sheet(grown)
    assert sorted(set(sheet["Block"])) == [1, 2]
    noise = np.random.default_rng(3).normal(0, 0.3, len(sheet))
    even = plane(sheet["A"], sheet["B"]) + noise
    shifted = even + 30 * (sheet["Block"] == 2)
    first = [
        api.ok("api_suggest_runs", {**grown, "responses": y.tolist()})["runs"][0]["settings"] for y in (even, shifted)
    ]
    assert first == [{"A": 10, "B": 10}] * 2


def test_a_study_with_one_block_is_modeled_on_its_results_as_they_are(api, held, simulated):
    """What the library's own call gives on the results as typed, with no block's shift taken out."""
    info, sheet = held["spec"], run_sheet(held)
    names = [f["name"] for f in FACTORS]
    runs = sheet[names].astype(float).assign(y=simulated["responses"])
    factors = [Factor(name=f["name"], low=f["low"], high=f["high"]) for f in FACTORS]
    seed = info["options"].get("random_state", 1) + len(runs)
    own = suggest_next_runs(factors, runs, "y", n_runs=2, random_state=seed)
    found = suggested(api, held, simulated, n_runs=2)
    assert found["blocks"] is None
    assert found["best"] == own.best
    assert [run["predicted"] for run in found["runs"]] == own.runs["predicted"].tolist()


def test_a_block_of_one_run_is_named_for_what_it_cannot_say(api):
    study = in_two_blocks(api, plane, 30, 0)
    grown = held_of(api.ok("api_add_runs", {**study, "kind": "suggested", "n_runs": 1}))
    found = [api.ok("api_suggest_runs", {**grown, "responses": [*study["responses"], y]}) for y in (71.0, 171.0)]
    assert "Block 3 has one result: it cannot be told apart from the shift of its block" in found[0]["blocks"]
    first, second = (reply["runs"][0]["predicted"] for reply in found)
    # Its result moves the average block, as in every prediction of the page, by a third of its change, and no more.
    assert second - first == pytest.approx(100 / 3, abs=0.1)
    assert found[0]["runs"][0]["settings"] == found[1]["runs"][0]["settings"]


def test_a_confirmation_run_belongs_to_the_block_made_before_it(api, bootstrap):
    """A confirmation run is in no block of the run sheet: its result takes the shift of the block above it."""
    study = in_two_blocks(api, plane, 30, 0)
    columns = [*study["columns"], bootstrap.CONFIRMATION]
    last = {"Std order": 11, "Run order": 11, "A": 10, "B": 10, bootstrap.CONFIRMATION: bootstrap.CONFIRMS}
    rows = [*([*row, None] for row in study["rows"]), [last.get(c) for c in columns]]
    found = api.ok(
        "api_suggest_runs", {**study, "columns": columns, "rows": rows, "responses": [*study["responses"], 100.0]}
    )
    assert found["runs"][0]["settings"] == {"A": 10, "B": 10}
    assert found["best"] == pytest.approx(85, abs=1)
    assert found["blocks"].endswith("average block."), "it is no block of one run"


def test_blocks_that_differ_only_by_their_shift_leave_nothing_to_model(api):
    study = in_two_blocks(api, lambda _a, _b: 50.0, 0, 0)
    responses = [50.1] * 5 + [80.3] * 5
    assert "the same in every run" in api.error("api_suggest_runs", {**study, "responses": responses})


def test_past_the_factors_with_interactions_the_shift_is_fitted_beside_the_main_effects(bootstrap):
    k = bootstrap.MAX_INTERACTION_FACTORS + 1
    x = np.random.default_rng(0).uniform(-1, 1, (20, k))
    block = np.repeat([1, 2], 10)
    y = x @ np.arange(k) + 7.0 * (block == 2)
    left = bootstrap._without_block_shifts(x, y, block, np.full(20, True))
    assert left - x @ np.arange(k) == pytest.approx(np.full(20, 3.5))
