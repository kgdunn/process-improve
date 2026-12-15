"""A result that is pass and fail, or a count, fitted as the Python code shown fits it: by a generalized linear model.

A pass and fail result is how many of the units a run tests passed, fitted by the binomial family with the
number tested in each run; a count is fitted by the Poisson family. Each is fitted on the factors in coded units,
to the terms the design can estimate, and Learn's numbers are the library's.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from process_improve import experiments as doe
from tests.web._support import fill_workbook

#: Two factors, each at two levels: the runs of a 2^2 factorial, with center points.
FACTORS = [{"name": "T", "low": 150, "high": 200, "units": "degC"}, {"name": "P", "low": 1, "high": 3, "units": "bar"}]

#: A pass and fail response of 20 units a run.
PASSED = {"label": "Passed", "goal": "maximize", "kind": "pass_fail", "trials": 20}


def _held(api, info: dict, **options: object) -> dict:
    design = api.ok(
        "api_make_design",
        {"design_type": "full_factorial", "factors": FACTORS, "response": "y", "response_info": info, **options},
    )
    return {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}


def _by(held: dict, rule) -> list[float]:
    """Return a result for each run from its coded settings: ``rule(t, p)``."""
    at = {name: held["columns"].index(name) for name in ("T", "P")}
    coded = [((r[at["T"]] - 175) / 25, (r[at["P"]] - 2) / 1) for r in held["rows"]]
    return [rule(t, p) for t, p in coded]


def _coded(held: dict) -> pd.DataFrame:
    """Return the runs in coded units, as the page fits them and as the Python code shown builds X."""
    at = {name: held["columns"].index(name) for name in ("T", "P")}
    return pd.DataFrame(
        {"T": [(r[at["T"]] - 175) / 25 for r in held["rows"]], "P": [(r[at["P"]] - 2) / 1 for r in held["rows"]]}
    )


def test_a_pass_and_fail_result_is_fitted_as_the_code_shown_fits_it(api):
    held = _held(api, PASSED)
    passed = _by(held, lambda t, p: 15 + 3 * t - (p > 0))
    reply = api.ok("api_analyze_runs", {**held, "responses": passed})
    assert reply["family"] == "binomial"
    assert reply["trials"] == 20
    library = doe.analyze_experiment(
        _coded(held), pd.Series(passed, name="y"), model=reply["formula"], analysis_type="glm",
        family="binomial", trials=20, coding="actual",
    )["glm"]  # fmt: skip
    for page, own in zip(reply["coefficients"], library["coefficients"], strict=True):
        assert page["coefficient"] == pytest.approx(own["coefficient"], abs=1e-12)
        assert page["ratio"] == pytest.approx(own["exp_coefficient"])
        assert page["p_value"] == pytest.approx(own["p_value"])
    assert [f["predicted"] for f in reply["fitted"]] == pytest.approx([f["predicted"] for f in library["fitted"]])
    assert [f["observed"] for f in reply["fitted"]] == pytest.approx([v / 20 for v in passed])
    assert reply["equation"].startswith("logit(p) = ")


def test_the_leading_factor_is_said_as_the_chance_of_passing_at_its_low_and_high(api):
    held = _held(api, PASSED)
    reply = api.ok("api_analyze_runs", {**held, "responses": _by(held, lambda t, _: 12 + 6 * (t > 0) + 3 * (t == 0))})
    leads = reply["findings"][0]
    assert leads["kind"] == "leads_mean"
    assert (leads["factor"], leads["up"], leads["chance"]) == ("T", True, True)
    intercept, slope = (c["coefficient"] for c in reply["coefficients"][:2])
    chance = lambda eta: 1 / (1 + math.exp(-eta))  # noqa: E731
    assert leads["from"] == pytest.approx(chance(intercept - slope))
    assert leads["to"] == pytest.approx(chance(intercept + slope))


def test_a_count_is_fitted_by_the_poisson_family_with_its_rate_ratios(api):
    held = _held(api, {"label": "Defects", "kind": "count"})
    counts = _by(held, lambda t, _: [9, 3][t > 0] if t else 5)
    reply = api.ok("api_analyze_runs", {**held, "responses": counts})
    assert (reply["family"], reply["trials"]) == ("poisson", None)
    assert reply["equation"].startswith("ln(μ) = ")
    for c in reply["coefficients"]:
        assert c["ratio"] == pytest.approx(math.exp(c["coefficient"]))
    leads = reply["findings"][0]
    assert (leads["kind"], leads["factor"], leads["up"], leads["chance"]) == ("leads_mean", "T", False, False)


def test_runs_that_vary_more_than_the_family_allows_are_said_to(api):
    held = _held(api, PASSED, n_replicates=2)
    passed = [2 if i % 2 else 18 for i in range(len(held["rows"]))]  # replicates far apart: not binomial noise
    reply = api.ok("api_analyze_runs", {**held, "model": "main_effects", "responses": passed})
    assert reply["fit"]["goodness_of_fit"]["pearson"]["p_value"] < 0.05
    assert {"kind": "overdispersed", "chance": True, "terms": [], "picture": None} in reply["findings"]


def test_a_pass_and_fail_result_of_one_unit_is_one_or_none(api):
    held = _held(api, {"kind": "pass_fail"}, n_replicates=4)
    passed = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0] * 10
    reply = api.ok("api_analyze_runs", {**held, "model": "main_effects", "responses": passed[: len(held["rows"])]})
    assert reply["trials"] == 1
    assert not any(f["kind"] == "overdispersed" for f in reply["findings"]), "one unit cannot vary more than it does"


def test_each_response_is_fitted_by_its_own_kind(api):
    responses = [{"name": "Yield", "label": "Yield"}, {"name": "Defects", "label": "Defects", "kind": "count"}]
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": FACTORS, "responses": responses})
    held = {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}
    sent = {
        **held,
        "responses": _by(held, lambda t, p: 60 + 4 * t + p),
        "more_responses": {"Defects": _by(held, lambda t, _: 3 + 2 * (t > 0))},
    }
    assert "family" not in api.ok("api_analyze_runs", sent), "a measured amount keeps its least-squares fit"
    assert api.ok("api_analyze_runs", {**sent, "response": "Defects"})["family"] == "poisson"


def test_a_workbook_keeps_the_kind_and_reads_a_result_typed_as_the_run_sheet_takes_it(api):
    held = _held(api, PASSED)
    blank = api.ok("api_workbook", held)["xlsx_base64"]
    typed = ["18 of 20", "18/20", 17, "", "maybe", *[10] * (len(held["rows"]) - 5)]
    back = api.ok("api_read_workbook", {"xlsx_base64": fill_workbook(blank, lambda _: typed)})
    assert back["spec"]["response_info"] == {**PASSED, "trials": 20}
    assert back["responses"][:5] == [18, 18, 17, None, None], "text that is no result is a run still to make"
    assert api.ok("api_analyze_runs", {**held, "responses": back["responses"]})["pending_runs"] == [4, 5]


def test_a_fit_with_no_runs_to_spare_is_not_judged_by_lenth_s_method(api):
    held = _held(api, PASSED, n_center_points=0)
    reply = api.ok("api_analyze_runs", {**held, "model": "interactions", "responses": [10, 12, 15, 18]})
    assert reply["fit"]["df_residual"] == 0
    assert not any("Lenth" in note for note in reply["notes"]), "a binomial model fixes its dispersion"


def test_a_factor_that_acts_only_with_another_is_said_to_act_through_their_interaction(api):
    held = _held(api, {"kind": "count"}, n_replicates=3)
    defects = _by(held, lambda t, p: 5 if t == 0 else 12 if t * p > 0 else 2)
    reply = api.ok("api_analyze_runs", {**held, "model": "interactions", "responses": defects})
    assert reply["findings"] == [
        {"kind": "leads_through", "factor": "T", "through": ["T·P"], "terms": ["T:P"], "picture": None}
    ]
