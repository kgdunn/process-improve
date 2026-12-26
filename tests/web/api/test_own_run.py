"""A run the reader made at settings of their own: ``api_add_runs`` with the kind ``own``.

A chemist's first runs are often exploratory: made before the design, at settings no design holds. Such a run joins
the end of the run sheet, as it was made, and the model is fitted on it with the design's runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.web._support import FACTORS, coded, held_of, run_sheet

MADE = {"T": 163, "P": 1.4, "F": 12.5}


def test_a_run_made_at_other_settings_joins_the_end_of_the_run_sheet(api, held):
    grown = api.ok("api_add_runs", {**held, "kind": "own", "settings": MADE})
    assert grown["added"] == 1
    assert grown["n_runs"] == len(held["rows"]) + 1
    sheet = run_sheet(grown)
    last = sheet.iloc[-1]
    assert {name: last[name] for name in MADE} == MADE, "as it was made, not rounded to the design's settings"
    assert last["Run order"] == len(held["rows"]) + 1
    assert last["Std order"] == len(held["rows"]) + 1
    assert sheet.iloc[:-1].to_numpy().tolist() == run_sheet(held).to_numpy().tolist(), (
        "the runs before are as they were"
    )
    assert grown["spec"]["design_type"] == "given", "the plan is then the runs as they are"
    assert f"Run {len(held['rows']) + 1} was made at settings of your own" in grown["facts"]["notes"][0]


def test_the_model_is_fitted_on_it_with_the_design_s_runs(api, held, simulated):
    grown = api.ok("api_add_runs", {**held, "responses": simulated["responses"], "kind": "own", "settings": MADE})
    responses = [*simulated["responses"], 61.0]
    fit = api.ok("api_analyze_runs", {**held_of(grown), "responses": responses})
    assert len(fit["diagnostics"]) == len(responses), "a run of the fit like any other"
    assert fit["diagnostics"][-1]["run"] == len(responses)


def test_the_study_keeps_its_model_and_the_runs_added_are_what_the_noise_is_judged_by(api):
    """Four runs fit the interaction model with nothing over; two exploratory runs leave two to judge the noise by."""
    factors = [{"name": "pH", "low": 4, "high": 6}, {"name": "Temp", "low": 15, "high": 30, "units": "degC"}]
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors, "n_center_points": 0})
    assert design["n_runs"] == 4
    grown = held_of(design)
    for settings in ({"pH": 4.8, "Temp": 18}, {"pH": 5.4, "Temp": 26}):
        grown = held_of(api.ok("api_add_runs", {**grown, "kind": "own", "settings": settings}))
    assert grown["spec"]["model"] == design["spec"]["model"] == "interactions", "not a larger model"
    by_settings = {(4, 15): 61, (6, 15): 67, (4, 30): 69, (6, 30): 83, (4.8, 18): 66, (5.4, 26): 75}
    sheet = run_sheet(grown)
    responses = [by_settings[(row["pH"], row["Temp"])] for _, row in sheet.iterrows()]
    fit = api.ok("api_analyze_runs", {**grown, "responses": responses})
    assert fit["summary"]["df_residual"] == 2


def test_an_exploratory_run_may_lie_outside_a_factor_s_range_and_the_sheet_says_so(api, held):
    grown = api.ok("api_add_runs", {**held, "kind": "own", "settings": {**MADE, "T": 140}})
    assert grown["outside_range"] == ["T"]
    assert run_sheet(grown).iloc[-1]["T"] == 140


def test_a_categorical_factor_takes_the_level_the_run_was_made_at(api):
    factors = [*FACTORS[:2], {"name": "S", "type": "categorical", "levels": ["old", "new"]}]
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors})
    grown = api.ok("api_add_runs", {**held_of(design), "kind": "own", "settings": {"T": 170, "P": 2.5, "S": "new"}})
    last = run_sheet(grown).iloc[-1]
    assert (last["T"], last["P"], last["S"]) == (170, 2.5, "new")


@pytest.mark.parametrize("settings", [None, {}, {"T": 160, "P": 2}, {**MADE, "F": "fast"}, {**MADE, "F": True}])
def test_a_setting_that_is_no_number_is_asked_for_by_its_factor_s_name(api, held, settings):
    error = api.error("api_add_runs", {**held, "kind": "own", "settings": settings})
    missing = "T" if not settings else "F"
    assert error == f"Type the setting of {missing} the run was made at, as a number."


def test_a_run_past_a_limit_on_the_settings_is_refused(api):
    spec = {"design_type": "d_optimal", "factors": FACTORS, "constraints": [{"expression": "T + 25*P <= 250"}]}
    design = api.ok("api_make_design", spec)
    error = api.error("api_add_runs", {**held_of(design), "kind": "own", "settings": {"T": 200, "P": 3, "F": 15}})
    assert error == "A run at these settings would fall outside your limits on the settings."


@pytest.mark.parametrize(
    "more",
    [{"kind": "own", "settings": MADE}, {"kind": "suggested", "n_runs": 1}],
    ids=["a run of the reader's own", "a run a model of every run suggests"],
)
def test_in_a_study_run_in_blocks_a_run_added_later_is_a_block_of_its_own_and_the_model_still_fits(api, more):
    """A run of the design with no block could not be fitted: made at another time, it is in a block of its own."""
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": FACTORS, "n_blocks": 2})
    held = held_of(design)
    held["spec"] = {**held["spec"], "response_info": {"goal": "maximize"}}
    results = [60.0 + (i * 7) % 11 for i in range(len(held["rows"]))]
    grown = api.ok("api_add_runs", {**held, "responses": results, **more})
    assert run_sheet(grown).iloc[-1]["Block"] == 3
    assert grown["spec"]["options"]["n_blocks"] == 3
    fit = api.ok("api_analyze_runs", {**held_of(grown), "responses": [*results, 70.0]})
    assert len(fit["diagnostics"]) == len(results) + 1
    assert "It is a block of its own, so it will change no effect of a factor" in grown["facts"]["notes"][1]
    assert not any("fitted on it with the rest" in note for note in grown["facts"]["notes"])


def in_blocks(api, n_blocks: int = 2) -> dict:
    """Return a 2^3 in blocks with a center run in each, and results of main effects, a shift and noise."""
    asked = {"design_type": "full_factorial", "factors": FACTORS, "n_blocks": n_blocks, "n_center_points": 2}
    made = held_of(api.ok("api_make_design", {**asked, "response_info": {"goal": "maximize"}}))
    sheet = run_sheet(made)
    x = coded(sheet, FACTORS)
    noise = np.random.default_rng(5).normal(0, 0.3, len(sheet))
    return {
        **made,
        "responses": (50 + 2 * x["T"] - x["P"] + 2 * sheet["Block"] + noise).tolist(),
        "model": "main_effects",
    }


@pytest.mark.parametrize("off", [6.0, -3.0, 450.0])
def test_a_block_of_one_run_moves_every_prediction_by_the_rule_the_page_gives_and_nothing_else(api, off):
    """Its result minus the prediction there without it, over the number of blocks; no effect moves, nor the noise."""
    held = in_blocks(api)
    before = api.ok("api_analyze_runs", held)
    assert before["lone_blocks"] is None
    grown = api.ok("api_add_runs", {**held, "kind": "own", "settings": MADE})
    at = coded(pd.DataFrame([MADE]), FACTORS).iloc[0]
    term = {c["term"]: c["coefficient"] for c in before["coefficients"]}
    there = term["Intercept"] + sum(term[name] * at[name] for name in at.index)
    request = {**held, **held_of(grown), "responses": [*held["responses"], there + off]}
    after = api.ok("api_analyze_runs", request)
    now = {c["term"]: c for c in after["coefficients"]}
    for c in before["coefficients"]:
        if not c["block"] and c["term"] != "Intercept":
            assert now[c["term"]]["coefficient"] == pytest.approx(c["coefficient"], abs=1e-9)
            assert now[c["term"]]["std_error"] == pytest.approx(c["std_error"])
    assert now["Intercept"]["coefficient"] - term["Intercept"] == pytest.approx(off / 3)
    assert after["summary"]["df_residual"] == before["summary"]["df_residual"]
    best = [api.ok("api_best_settings", one)["predicted"] for one in ({**request}, held)]
    assert best[0] - best[1] == pytest.approx(off / 3), "the prediction at the best settings, as every other"
    assert after["lone_blocks"].startswith("Block 3 has one result. It only sets how far that block is shifted,")
    assert after["lone_blocks"].endswith("by its result minus the prediction there without it, divided by 3.")
    assert after["lone_blocks"] in after["notes"]


def test_a_block_whose_first_result_is_in_is_not_called_one_run(api):
    """The second block has five runs, and one result so far: the page speaks of the result."""
    held = in_blocks(api)
    second = [i for i, block in enumerate(run_sheet(held)["Block"]) if block == 2]
    assert len(second) == 5
    results = [None if i in second[1:] else v for i, v in enumerate(held["responses"])]
    said = api.ok("api_analyze_runs", {**held, "responses": results})["lone_blocks"]
    assert said.startswith("Block 2 has one result. It only sets how far that block is shifted,")
    assert "one run" not in said
    results[second[1]] = held["responses"][second[1]]
    assert api.ok("api_analyze_runs", {**held, "responses": results})["lone_blocks"] is None


def test_two_blocks_of_one_run_are_named_together(api):
    held = in_blocks(api)
    grown = held
    for t in (160, 180):
        added = api.ok("api_add_runs", {**grown, "kind": "own", "settings": {**MADE, "T": t}})
        grown = {**grown, **held_of(added), "responses": [*grown["responses"], 55.0]}
    said = api.ok("api_analyze_runs", grown)["lone_blocks"]
    assert said.startswith("Blocks 3 and 4 have one result each. These only set")
    assert "the average of the 4 blocks" in said


def test_runs_suggested_together_are_one_block_that_is_no_lone_run(api):
    held = in_blocks(api)
    grown = api.ok("api_add_runs", {**held, "kind": "suggested", "n_runs": 4})
    assert grown["added"] > 1
    assert not any("It is a block of its own" in note for note in grown["facts"]["notes"])
