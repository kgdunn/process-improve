"""Runs from a model of every run: ``api_suggest_runs``, and ``api_add_runs`` with the kind ``suggested`` (#1374).

A Gaussian process of every run with a result proposes where the most is expected to gain over the best so far. The
worked example's goal is to make the yield as large as it can be; a target is a goal too.
"""

from __future__ import annotations

import pytest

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
