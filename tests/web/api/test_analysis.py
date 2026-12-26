"""Analyzing the results: ``api_analyze_runs``, which Learn calls, and ``api_analyze`` for a workbook.

Factors are coded to -1 and +1 from their ranges. Terms a design cannot tell apart are
estimated once, as their sum; a saturated two-level fit is judged with Lenth's method; and
when the results were simulated, each coefficient carries the true value of what it estimates.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from statsmodels.formula import api as smf

from tests.web._support import FACTORS, coded, factors_named, fill_workbook, held_of, quadratic, run_sheet, workbook_of

if TYPE_CHECKING:
    from collections.abc import Callable


def analyse(api, spec: dict, model: str = "") -> dict:
    """Generate a design, fill its workbook with the ``quadratic`` response, and return the analysis reply."""
    design = api.ok("api_make_design", spec)
    return api.reply("api_analyze", {"xlsx_base64": fill_workbook(workbook_of(api, design), quadratic), "model": model})


def by_label(result: dict) -> dict:
    """Index a result's coefficients by the label the page shows."""
    return {c["label"]: c for c in result["coefficients"]}


# --------------------------------------------------------------------------- the runs the page holds
def test_the_worked_example_recovers_the_true_process(api, held, simulated):
    analysis = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    truth = {t["term"]: t["coefficient"] for t in simulated["truth"]}
    for c in analysis["coefficients"]:
        assert c["ci_low"] <= truth.get(c["term"], 0.0) <= c["ci_high"], c["term"]
    assert analysis["model"] == "quadratic"


# --------------------------------------------------------------------------- what the results say
def kinds(findings: list[dict]) -> list[str]:
    """Name the kind of each finding, in the order the page says them."""
    return [f["kind"] for f in findings]


def test_the_findings_are_what_the_worked_example_found(api, held, simulated):
    """Python finds; the page writes the sentences (logic.findingWords, in tests/web/js/logic.test.mjs)."""
    findings = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})["findings"]
    assert kinds(findings) == ["leads", "also", "no_sign", "verdict", "verdict", "verdict", "depends", "curves", "fit"]
    leads, also, _, matters, cannot_tell, too_small, depends, curves, fit = findings
    assert {key: leads[key] for key in ("factor", "categorical", "low", "high", "factor_units", "up")} == {
        "factor": "T",
        "categorical": False,
        "low": 150,
        "high": 200,
        "factor_units": "degC",
        "up": True,
    }
    assert leads["change"] == pytest.approx(7.9)
    # Each effect against the 2 % the brief says is worth finding, by its interval (#1804).
    assert [(f["verdict"], f["names"], f["worth"]) for f in (matters, cannot_tell, too_small)] == [
        ("matters", ["T", "P", "F"], 2),
        ("cannot_tell", ["T·P", "T·F", "P·F", "F²"], 2),
        ("too_small", ["T²", "P²"], 2),
    ]
    assert also["factors"] == [{"name": "P", "up": False}, {"name": "F", "up": True}]
    assert (depends["factor"], depends["on"], curves["factor"]) == ("T", "P", "F")
    assert (round(fit["explained"], 2), round(fit["unseen"], 2)) == (0.99, 0.82)


def test_each_finding_names_its_terms_and_the_picture_it_takes(api, held, simulated):
    """A slope for a factor's own effect, a curve for a square, two lines for a pair, a flat line for no sign."""
    analysis = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    shown = {f.get("verdict", f["kind"]): (f["terms"], f["picture"]) for f in analysis["findings"]}
    unclear = ["T:F", "P:F", "I(T ** 2)", "I(P ** 2)"]
    assert shown == {
        "leads": (["T"], "slope"),
        "also": (["P", "F"], "slope"),
        "matters": (["T", "P", "F"], None),
        "cannot_tell": (["T:P", "T:F", "P:F", "I(F ** 2)"], None),
        "too_small": (["I(T ** 2)", "I(P ** 2)"], None),
        "no_sign": (shown["no_sign"][0], "flat"),
        "depends": (["T:P"], "pair"),
        "curves": (["I(F ** 2)"], "curve"),
        "fit": ([], None),
    }
    assert sorted(shown["no_sign"][0]) == sorted(unclear)
    (no_sign,) = [f for f in analysis["findings"] if f["kind"] == "no_sign"]
    assert sorted(no_sign["names"]) == sorted(["T·F", "P·F", "T²", "P²"]), "named as the table of coefficients does"
    # Each is a term of the fit whose effect is not told apart from the noise, and every other term is real.
    by_term = {c["term"]: c for c in analysis["coefficients"]}
    assert all(by_term[term]["p_value"] >= 0.05 for term in unclear)
    assert all(c["p_value"] < 0.05 for term, c in by_term.items() if term not in unclear)


def test_a_term_a_real_one_holds_is_not_said_to_show_no_sign(api, held):
    """F acts through its square alone: its own effect is nothing, and the page does not say F shows no sign."""
    at = {name: held["columns"].index(name) for name in ("T", "P", "F")}
    rng = np.random.default_rng(11)
    responses = []
    for row in held["rows"]:
        t, f = (row[at["T"]] - 175) / 25, (row[at["F"]] - 15) / 5
        responses.append(float(60 + 5 * t - 8 * f * f + rng.normal(0, 0.05)))
    analysis = api.ok("api_analyze_runs", {**held, "responses": responses})
    (no_sign,) = [f for f in analysis["findings"] if f["kind"] == "no_sign"]
    by_term = {c["term"]: c for c in analysis["coefficients"]}
    assert by_term["F"]["p_value"] >= 0.05, "the runs show no slope over F"
    assert "F" not in no_sign["terms"], "yet F acts, through its square"
    assert "P" in no_sign["terms"], "where P does nothing at all"


def test_the_same_results_give_the_same_findings(api, held, simulated):
    request = {**held, "responses": simulated["responses"]}
    assert api.ok("api_analyze_runs", request)["findings"] == api.ok("api_analyze_runs", request)["findings"]


def test_a_saturated_design_s_findings_rest_on_lenth_s_method(api):
    spec = {"design_type": "plackett_burman", "factors": factors_named(*"ABCDEFG"), "n_center_points": 0}
    held = held_of(api.ok("api_make_design", spec))
    responses = api.ok("api_simulate", {**held, "scenario": "main_effects", "seed": 1})["responses"]
    analysis = api.ok("api_analyze_runs", {**held, "responses": responses})
    beyond = [e["term"] for e in analysis["lenth"]["effects"] if e["active_ME"]]
    assert beyond, "the scenario has effects that stand out"
    largest = max(beyond, key=lambda t: abs(next(e["effect"] for e in analysis["lenth"]["effects"] if e["term"] == t)))
    assert (analysis["findings"][0]["kind"], analysis["findings"][0]["factor"]) == ("leads", largest)
    assert analysis["findings"][-1] == {"kind": "saturated", "lenth": True, "terms": [], "picture": None}
    assert analysis["diagnostics"] is None, "no run is left over to judge the others with"


def test_on_the_log_scale_an_effect_is_a_ratio(api, held, simulated):
    spec = {**held["spec"], "analysis_transforms": {held["spec"]["response"]: "log"}}
    request = {**held, "spec": spec, "responses": simulated["responses"], "model": "main_effects"}
    findings = api.ok("api_analyze_runs", request)["findings"]
    assert findings[0]["ratio"] == pytest.approx(1.14, abs=0.005)
    assert "change" not in findings[0], "that change is a ratio, not an amount in percent"
    assert "worth" not in kinds(findings), "so it is not set against the change worth finding"
    assert "verdict" not in kinds(findings), "and no effect is judged against it"


# ------------------------------------------------------------------------ each effect against the change worth finding
@pytest.mark.parametrize(
    ("term", "interval", "verdict"),
    [
        ("T", (1.5, 2.0), "matters"),  # a main effect is twice its coefficient: 3 to 4, past the 2 worth finding
        ("T", (-2.0, -1.0), "matters"),  # -4 to -2, past it the other way and ending at its edge
        ("T", (-0.5, 0.5), "too_small"),  # -1 to 1, all within it
        ("T", (0.5, 1.5), "cannot_tell"),  # 1 to 3, on both sides of its edge
        ("T", (-1.5, 1.5), "cannot_tell"),  # -3 to 3, past both edges
        ("T:P", (-0.9, -0.1), "too_small"),  # an interaction too: -1.8 to -0.2
        ("I(T ** 2)", (1.5, 1.9), "too_small"),  # a square moves it by its coefficient, from the center to an end
        ("I(T ** 2)", (2.5, 3.0), "matters"),
    ],
)
def test_an_effect_s_verdict_reads_its_interval_against_the_change_worth_finding(bootstrap, term, interval, verdict):
    low, high = interval
    assert bootstrap._verdict({"term": term, "ci_low": low, "ci_high": high}, 2.0) == verdict


def test_a_term_with_no_interval_has_no_verdict(bootstrap):
    assert bootstrap._verdict({"term": "T", "ci_low": None, "ci_high": None}, 2.0) is None
    assert bootstrap._verdict({"term": "T", "ci_low": float("nan"), "ci_high": float("nan")}, 2.0) is None


def test_with_no_change_worth_finding_no_effect_is_judged(api, held, simulated):
    info = {key: value for key, value in held["spec"]["response_info"].items() if key != "smallest_change"}
    request = {**held, "spec": {**held["spec"], "response_info": info}, "responses": simulated["responses"]}
    analysis = api.ok("api_analyze_runs", request)
    assert not any("verdict" in c for c in analysis["coefficients"]), "the page is as it was without one"
    assert not {"verdict", "worth"} & set(kinds(analysis["findings"]))


def test_the_intercept_and_a_block_have_no_verdict(api, held, simulated):
    analysis = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    by_term = {c["term"]: c for c in analysis["coefficients"]}
    assert by_term["Intercept"]["verdict"] is None
    assert all(c["verdict"] for term, c in by_term.items() if term != "Intercept"), "every effect has one"
    spec = {"design_type": "full_factorial", "factors": factors_named(*"AB"), "n_blocks": 2, "n_center_points": 0}
    spec["response_info"] = {"smallest_change": 1.0}
    blocked = held_of(api.ok("api_make_design", spec))
    responses = list(np.random.default_rng(3).normal(10, 1, len(blocked["rows"])))
    coefficients = api.ok("api_analyze_runs", {**blocked, "responses": responses, "model": "main_effects"})[
        "coefficients"
    ]
    assert any(c["block"] for c in coefficients), "the blocks are fitted"
    assert all(c["verdict"] is None for c in coefficients if c["block"])


def test_a_fit_of_every_run_sets_its_leading_effect_against_the_change_by_its_size_alone(api):
    """No run is left to give an interval, so no effect has a verdict, and the leading one's size is compared."""
    spec = {"design_type": "plackett_burman", "factors": factors_named(*"ABCDEFG"), "n_center_points": 0}
    spec["response_info"] = {"smallest_change": 2.0}
    held = held_of(api.ok("api_make_design", spec))
    responses = api.ok("api_simulate", {**held, "scenario": "main_effects", "seed": 1})["responses"]
    analysis = api.ok("api_analyze_runs", {**held, "responses": responses})
    assert all(c["verdict"] is None for c in analysis["coefficients"])
    assert kinds(analysis["findings"])[:2] == ["leads", "worth"]
    assert "verdict" not in kinds(analysis["findings"])


@pytest.mark.slow
def test_on_pure_noise_an_effect_is_said_to_matter_no_more_often_than_the_study_s_level(api, held):
    """Each effect's interval is at the study's level, so "matters" is a p-value under that level.

    With no change too small to count, on results of pure noise, a fraction of 5% of the effects says "matters",
    within Monte Carlo error.
    """
    rng = np.random.default_rng(1804)
    spec = {**held["spec"], "response_info": {**held["spec"]["response_info"], "smallest_change": 1e-9}}
    rates = []
    for _ in range(60):
        responses = [float(v) for v in rng.normal(62, 1, len(held["rows"]))]
        coefficients = api.ok("api_analyze_runs", {**held, "spec": spec, "responses": responses})["coefficients"]
        judged = [c for c in coefficients if c["verdict"]]
        assert len(judged) == len(coefficients) - 1, "every effect, and not the intercept"
        assert all((c["verdict"] == "matters") == (c["p_value"] < 0.05) for c in judged)
        rates.append(np.mean([c["verdict"] == "matters" for c in judged]))
    assert np.mean(rates) <= 0.05 + 3 * np.std(rates, ddof=1) / np.sqrt(len(rates))


def test_predictions_that_hardly_change_over_the_runs_are_a_finding(api, held, simulated):
    """Results of noise give an adequate precision below the library's 4, and the worked example's are far above it."""
    clear = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    assert clear["summary"]["adequate_precision"] > 4
    assert "imprecise" not in kinds(clear["findings"])
    rng = np.random.default_rng(797)
    noise = [float(v) for v in rng.normal(62, 1, len(held["rows"]))]
    analysis = api.ok("api_analyze_runs", {**held, "responses": noise})
    precision = analysis["summary"]["adequate_precision"]
    assert precision < 4
    after_fit = analysis["findings"][kinds(analysis["findings"]).index("fit") + 1]
    assert after_fit == {"kind": "imprecise", "precision": precision, "terms": [], "picture": None}
    # Results that are all the same leave a ratio of two round-off values, which is no finding.
    constant = api.ok("api_analyze_runs", {**held, "responses": [62.0] * len(held["rows"])})
    assert "imprecise" not in kinds(constant["findings"])


def test_a_result_far_from_the_others_is_a_run_to_look_at_again(api, held, simulated):
    """Run 5 is 25 % too high. The limit is the outlier test's, so no run of the results as simulated is marked."""
    request = {**held, "responses": simulated["responses"]}
    assert not any(d["unusual"] for d in api.ok("api_analyze_runs", request)["diagnostics"])
    request["model"] = "main_effects"  # which leaves runs enough to judge one against the others
    responses = list(simulated["responses"])
    responses[4] += 25
    analysis = api.ok("api_analyze_runs", {**request, "responses": responses})
    run = held["rows"][4][held["columns"].index("Run order")]
    assert [d["run"] for d in analysis["diagnostics"] if d["unusual"]] == [run]
    assert analysis["findings"][-1] == {"kind": "unusual", "runs": [run], "terms": [], "picture": None}


def test_each_run_has_its_leverage_and_they_sum_to_the_number_of_coefficients(api, held, simulated):
    analysis = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    assert len(analysis["diagnostics"]) == 15
    assert sum(d["leverage"] for d in analysis["diagnostics"]) == pytest.approx(len(analysis["coefficients"]))


def test_a_factor_that_acts_through_its_square_or_an_interaction_is_not_lost_in_the_noise(api, held):
    """P's own main effect is nothing, yet P decides the yield through its square and through T: P matters most."""
    at = {name: held["columns"].index(name) for name in ("T", "P", "F")}
    rng = np.random.default_rng(7)
    responses = []
    for row in held["rows"]:
        t, p, f = (row[at["T"]] - 175) / 25, row[at["P"]] - 2, (row[at["F"]] - 15) / 5
        responses.append(float(60 + 0.4 * f + 9 * t * p - 12 * p * p + rng.normal(0, 0.05)))
    findings = api.ok("api_analyze_runs", {**held, "responses": responses})["findings"]
    assert findings[0] == {"kind": "leads_unsteadily", "factor": "P", "terms": [], "picture": None}
    assert not [f for f in findings if f["kind"] == "no_sign" and "P" in f["terms"]]
    assert {"kind": "depends", "factor": "T", "on": "P", "terms": ["T:P"], "picture": "pair"} in findings
    assert {"kind": "curves", "factor": "P", "terms": ["I(P ** 2)"], "picture": "curve"} in findings
    (fit,) = [f for f in findings if f["kind"] == "fit"]
    assert 0.995 <= fit["explained"] < 1, "which the page says as more than 99%, not as 100%"


def test_nothing_real_is_found_plainly(api, held):
    """Results that are noise alone: no factor is named as mattering."""
    noise = np.random.default_rng(3).normal(60, 1, len(held["rows"])).round(2).tolist()
    findings = api.ok("api_analyze_runs", {**held, "responses": noise, "model": "main_effects"})["findings"]
    assert findings[0] == {"kind": "none", "terms": [], "picture": None}
    assert "no_sign" not in kinds(findings), "with nothing real, there is no model to leave terms out of"


# --------------------------------------------------------------------------- a simpler model, proposed
def test_the_simpler_model_keeps_the_terms_of_the_process_the_results_came_from(api, held, simulated):
    """The reactor process has five terms, and the quadratic model nine: the search keeps the five."""
    request = {**held, "responses": simulated["responses"]}
    proposed = api.ok("api_simpler_model", request)
    truth = {t["term"] for t in simulated["truth"] if t["term"] != "Intercept" and t["coefficient"]}
    assert proposed["kept"] == ["T", "P", "F", "T·P", "F²"]
    assert {":".join(t) if len(set(t)) > 1 or len(t) == 1 else f"I({t[0]} ** 2)" for t in proposed["terms"]} == truth
    assert proposed["dropped"] == ["T·F", "P·F", "T²", "P²"]
    assert (proposed["added"], proposed["changed"], proposed["within"]) == ([], True, "quadratic")
    fitted = api.ok("api_analyze_runs", {**request, "model": {"terms": proposed["terms"]}})
    assert fitted["summary"]["r_squared_adj"] == pytest.approx(proposed["adjusted_r_squared"])
    assert len(fitted["coefficients"]) == 6, "the page fits the terms as proposed, with the intercept"


def test_terms_the_reader_chose_are_searched_within_the_smallest_standard_model_that_holds_them(api, held, simulated):
    request = {**held, "responses": simulated["responses"]}
    mains = api.ok("api_simpler_model", {**request, "model": {"terms": [["T"], ["P"], ["F"]]}})
    assert mains["within"] == "main_effects"
    pairs = api.ok("api_simpler_model", {**request, "model": {"terms": [["T"], ["P"], ["F"], ["T", "P"], ["T", "F"]]}})
    assert (pairs["within"], pairs["dropped"]) == ("interactions", ["T·F"])


def _results(design: dict, of_a_run: Callable[[dict], float], seed: int = 3) -> list[float]:
    """Return a result for each run of a design: what ``of_a_run`` makes of its settings, with a little noise."""
    noise = np.random.default_rng(seed).normal(0, 0.1, design["n_runs"])
    rows = [dict(zip(design["columns"], row, strict=True)) for row in design["rows"]]
    return [float(of_a_run(row) + e) for row, e in zip(rows, noise, strict=True)]


def test_a_blocked_design_s_model_is_simplified_with_its_blocks_kept(api):
    """Ten units between blocks, left in the residual, would hide every effect: the search keeps the blocks in."""
    design = api.ok("api_make_design", {"design_type": "box_behnken", "factors": FACTORS, "n_blocks": 3})
    between = {1: 5.0, 2: -5.0, 3: 0.0}

    def process(run: dict) -> float:
        t = (run["T"] - 175) / 25
        return 60 + 4 * t - 3 * t**2 + between[int(run["Block"])]

    request = {**held_of(design), "responses": _results(design, process)}
    proposed = api.ok("api_simpler_model", request)
    assert proposed["kept"] == ["T", "T²"], "the process's own terms; the blocks are kept, not chosen"
    assert proposed["terms"] == [["T"], ["T", "T"]]
    assert set(proposed["dropped"]) == {"P", "F", "T·P", "T·F", "P·F", "P²", "F²"}, "no block among them"
    assert (proposed["added"], proposed["within"]) == ([], "quadratic")
    fitted = api.ok("api_analyze_runs", {**request, "model": {"terms": proposed["terms"]}})
    assert [c["label"] for c in fitted["coefficients"]] == ["Intercept", "Block 1", "Block 2", "T", "T²"]
    assert fitted["summary"]["r_squared_adj"] == pytest.approx(proposed["adjusted_r_squared"])
    assert proposed["adjusted_r_squared"] > 0.99


def test_a_factor_of_several_levels_is_kept_or_dropped_whole(api):
    """Its levels are two columns of the model, and one term of the search: both stay, or neither."""
    catalyst = {"name": "Catalyst", "type": "categorical", "levels": ["X", "Y", "Z"]}
    spec = {"design_type": "full_factorial", "factors": [*FACTORS[:2], catalyst], "n_center_points": 0}
    design = api.ok("api_make_design", spec)
    by_level = {"X": 0.0, "Y": 6.0, "Z": -6.0}
    with_it = _results(design, lambda run: 50 + 3 * (run["T"] - 175) / 25 + by_level[run["Catalyst"]])
    request = {**held_of(design), "responses": with_it}
    proposed = api.ok("api_simpler_model", request)
    assert proposed["kept"] == ["T", "Catalyst"]
    assert proposed["terms"] == [["T"], ["Catalyst"]], "as the page ticks them: the factor, not its levels"
    assert proposed["dropped"] == ["P", "T·P", "T·Catalyst", "P·Catalyst"], "each named once, by its factors"
    fitted = api.ok("api_analyze_runs", {**request, "model": {"terms": proposed["terms"]}})
    assert [c["label"] for c in fitted["coefficients"]] == ["Intercept", "T", "Catalyst[X]", "Catalyst[Y]"]
    assert fitted["summary"]["r_squared_adj"] == pytest.approx(proposed["adjusted_r_squared"])

    without_it = _results(design, lambda run: 50 + 3 * (run["T"] - 175) / 25)
    proposed = api.ok("api_simpler_model", {**held_of(design), "responses": without_it})
    assert proposed["kept"] == ["T"], "both its levels' columns leave together"


def test_an_interaction_the_blocks_took_is_not_proposed_back(api):
    """A 2^4 in four blocks gives one two-factor interaction, B·C, to the blocks. The fit leaves it out, and so does
    the search.

    Searched as a candidate, that interaction could not be told from the blocks, cost nothing to keep, and held its
    two factors in the model with it: the page proposed adding a term its own fit had just said the runs cannot
    estimate.
    """
    factors = [{"name": name, "low": 0, "high": 10} for name in "ABCD"]
    spec = {"design_type": "full_factorial", "factors": factors, "n_blocks": 4, "n_center_points": 0}
    design = api.ok("api_make_design", spec)
    responses = _results(design, lambda run: 10 + 0.8 * run["A"], seed=7)
    request = {**held_of(design), "responses": responses, "model": "interactions"}
    fitted = api.ok("api_analyze_runs", request)
    estimated = [c["label"] for c in fitted["coefficients"]]
    (taken,) = [pair for pair in ("A·B", "A·C", "A·D", "B·C", "B·D", "C·D") if pair not in estimated]
    proposed = api.ok("api_simpler_model", request)
    assert (proposed["kept"], proposed["added"]) == (["A"], [])
    assert taken not in proposed["dropped"], "it was not in the model to be dropped"
    assert len(proposed["dropped"]) == 8, "the three other main effects and the five interactions fitted"


def test_a_model_with_one_factor_nested_in_another_is_not_searched(api):
    """Batches within suppliers: batch 1 of one supplier has nothing to do with batch 1 of another.

    Searched within the interactions model, the nested term needed Batch's own main effect, and the page proposed
    adding it: the crossed model the reader had left on purpose. Searched over its own terms, the model could not
    be given to the library as the page fits it. So the page says it proposes none, and fits what the reader chose.
    """
    supplier = {"name": "Supplier", "type": "categorical", "levels": ["X", "Y", "Z"]}
    batch = {"name": "Batch", "type": "categorical", "levels": ["first", "second"]}
    spec = {"design_type": "full_factorial", "factors": [supplier, batch], "n_center_points": 0, "n_replicates": 3}
    design = api.ok("api_make_design", spec)
    of_supplier, within = {"X": 0.0, "Y": 5.0, "Z": -5.0}, {"X": 3.0, "Y": -2.0, "Z": 0.5}

    def process(run: dict) -> float:
        sign = 1 if run["Batch"] == "first" else -1
        return 40 + of_supplier[run["Supplier"]] + sign * within[run["Supplier"]]

    request = {**held_of(design), "responses": _results(design, process)}
    for terms in ([["Supplier"], ["Supplier", "Batch"]], [["Batch"], ["Supplier", "Batch"]]):
        nested = {**request, "model": {"terms": terms}}
        assert api.ok("api_analyze_runs", nested)["summary"]["r_squared_adj"] > 0.99, "the model itself is fitted"
        assert api.error("api_simpler_model", nested) == (
            "The page proposes no simpler model where one factor is nested in another: "
            "take terms out, or add them, in the list of terms."
        )
    crossed = {**request, "model": {"terms": [["Supplier"], ["Batch"], ["Supplier", "Batch"]]}}
    assert api.ok("api_simpler_model", crossed)["within"] == "interactions", "the crossed model is searched as ever"


def test_a_model_with_nothing_to_drop_is_said_to_be_as_simple_as_it_gets(api, held, simulated):
    request = {**held, "responses": simulated["responses"]}
    terms = api.ok("api_simpler_model", request)["terms"]
    again = api.ok("api_simpler_model", {**request, "model": {"terms": terms}})
    assert (again["changed"], again["dropped"], again["added"], again["terms"]) == (False, [], [], terms)


def test_true_values_are_what_each_coefficient_estimates(api, held, simulated):
    """In a Box-Behnken design every term is estimated on its own, so the true values are the process's."""
    request = {**held, "responses": simulated["responses"], "truth": simulated["truth"]}
    analysis = api.ok("api_analyze_runs", request)
    truth = {t["term"]: t["coefficient"] for t in simulated["truth"]}
    assert {c["term"]: c["true_value"] for c in analysis["coefficients"]} == {
        c["term"]: truth.get(c["term"], 0.0) for c in analysis["coefficients"]
    }, "exact, with no rounding error left on the zeros"


def test_without_the_true_process_no_coefficient_has_a_true_value(api, held, simulated):
    """Results typed in or uploaded have no known process: the page then leaves the "True value" column out."""
    analysis = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    assert all("true_value" not in c for c in analysis["coefficients"])


def test_an_aliased_estimate_is_set_beside_the_sum_it_estimates(api):
    """In a 2^(3-1) design F is aliased with T:P, so its estimate is centered on F + T:P."""
    spec = {
        "design_type": "fractional_factorial",
        "resolution": 3,
        "n_center_points": 0,
        "factors": factors_named(*"TPF"),
    }
    held = held_of(api.ok("api_make_design", spec))
    sim = api.ok("api_simulate", {**held, "scenario": "reactor", "sigma": 0.01})
    analysis = api.ok(
        "api_analyze_runs", {**held, "responses": sim["responses"], "model": "interactions", "truth": sim["truth"]}
    )
    true = {c["label"]: c["true_value"] for c in analysis["coefficients"]}
    assert true["F + T·P"] == pytest.approx(1.75 + 1.5)
    assert true["Intercept"] == pytest.approx(62 - 2.25), "F squared is 1 at every run of a two-level design"


def test_the_model_chosen_replaces_the_one_the_design_was_made_for(api, held, simulated):
    request = {**held, "responses": simulated["responses"]}
    assert api.ok("api_analyze_runs", request)["model"] == held["spec"]["model"] == "quadratic"
    main = api.ok("api_analyze_runs", {**request, "model": "main_effects"})
    assert main["model"] == "main_effects"
    assert [c["term"] for c in main["coefficients"]] == ["Intercept", "T", "P", "F"]


def test_runs_still_to_do_are_left_out_and_listed(api, held, simulated):
    responses = [*simulated["responses"][:-2], None, None]
    analysis = api.ok("api_analyze_runs", {**held, "responses": responses})
    assert analysis["n_completed"] == 13
    assert analysis["pending_runs"] == [14, 15]


def test_a_mismatched_response_list_is_refused(api, held):
    assert "2 responses were sent for 15 runs" in api.error("api_analyze_runs", {**held, "responses": [1.0, 2.0]})


@pytest.mark.parametrize(
    "spec_change",
    [
        {"response": "__import__('os')"},
        {"model": "y ~ T"},
        {"factors": [{"name": "T; import os", "low": 0, "high": 1}, {"name": "P", "low": 0, "high": 1}]},
    ],
)
def test_a_specification_is_data_never_code(api, held, spec_change):
    api.error("api_analyze_runs", {**held, "spec": {**held["spec"], **spec_change}, "responses": [1.0] * 15})


@pytest.mark.parametrize("model", ["__import__('os').system('true')", "y ~ T", ""])
def test_model_name_from_the_request_is_never_a_formula(api, model):
    reply = analyse(api, {"design_type": "box_behnken", "factors": FACTORS}, model=model)
    assert reply["ok"] is (model == ""), "an empty choice means 'as designed'; anything else not in MODELS is refused"


def test_a_box_behnken_design_with_a_factor_named_i_is_made_analysed_and_drawn(api):
    """Every square term calls I(), which a factor named I would hide, so the library fits I under a stand-in name.

    The page shows the factor under its own name: the study is the one it makes with the factor named X.
    """
    pytest.importorskip("plotly", reason="the page installs plotly for its first chart")

    def study(name: str) -> tuple[dict, dict]:
        factors = [FACTORS[0], {**FACTORS[1], "name": name}, FACTORS[2]]
        held = held_of(api.ok("api_make_design", {"design_type": "box_behnken", "factors": factors}))
        simulated = api.ok("api_simulate", {**held, "scenario": "optimum", "seed": 1})  # it has a true I²
        request = {**held, "responses": simulated["responses"], "truth": simulated["truth"]}
        return api.ok("api_analyze_runs", request), api.ok("api_plots", request)

    (analysis, charts), (as_x, charts_x) = study("I"), study("X")
    labels = ["Intercept", "T", "I", "F", "T·I", "T·F", "I·F", "T²", "I²", "F²"]
    assert [c["label"] for c in analysis["coefficients"]] == labels
    assert [a["source"] for a in analysis["anova"]] == [*labels[1:], "Residual"]
    assert by_label(analysis)["I²"]["term"] == "I(I ** 2)"
    assert by_label(analysis)["I²"]["true_value"] == -2.5
    for c, x in zip(analysis["coefficients"], as_x["coefficients"], strict=True):
        assert c["term"] == x["term"].replace("X", "I")
        assert (c["coefficient"], c["true_value"]) == pytest.approx((x["coefficient"], x["true_value"])), c["term"]
    assert analysis["equation"] == as_x["equation"].replace("X", "I")
    assert charts["contour_factors"] == ["T", "I"]
    contour, contour_x = (json.loads(c["figures"]["contour"]) for c in (charts, charts_x))
    assert contour["layout"]["yaxis"]["title"]["text"] == "I [bar]"
    np.testing.assert_allclose(contour["data"][0]["z"], contour_x["data"][0]["z"])
    # The prediction variance is of the fitted formula too, whose squares call I(): once there was no such chart.
    variance, variance_x = (json.loads(c["figures"]["prediction_variance"]) for c in (charts, charts_x))
    assert variance["layout"]["yaxis"]["title"]["text"] == "I [bar]"
    np.testing.assert_allclose(variance["data"][0]["z"], variance_x["data"][0]["z"])


# --------------------------------------------------------------------------- what the fit can and cannot estimate
def test_too_few_runs_says_how_many_are_needed(api):
    design = api.ok("api_make_design", {"design_type": "box_behnken", "factors": FACTORS})
    xlsx = fill_workbook(workbook_of(api, design), quadratic, blank_rows=tuple(range(8)))
    assert "10 coefficients" in api.error("api_analyze", {"xlsx_base64": xlsx, "model": "quadratic"})


def test_aliased_terms_are_estimated_once_as_their_chain(api):
    """In a 2^(3-1) each main effect shares its column with an interaction: the data give their sum, once.

    The fit used to list every term, each with half the sum, so T read 2 where it is 4.
    """
    reply = analyse(api, {"design_type": "fractional_factorial", "factors": FACTORS}, model="interactions")
    assert reply["ok"], reply.get("error")
    coef = by_label(reply["result"])
    assert set(coef) == {"Intercept", "T + P·F", "P + T·F", "F + T·P"}
    assert coef["T + P·F"]["coefficient"] == pytest.approx(4, abs=0.2)
    assert coef["F + T·P"]["coefficient"] == pytest.approx(2, abs=0.2)
    assert coef["T + P·F"]["aliases"] == ["T", "P:F"]
    assert any("cannot tell these terms apart" in note for note in reply["result"]["notes"])


def test_squares_of_a_two_level_design_are_one_chain(api):
    """With center points the squares of a two-level design are one column, so only their total is estimable."""
    spec = {"design_type": "full_factorial", "factors": FACTORS, "n_center_points": 3}
    result = analyse(api, spec, model="quadratic")["result"]
    coef = by_label(result)
    assert coef["T² + P² + F²"]["coefficient"] == pytest.approx(-5, abs=0.3)
    assert "T²" not in coef
    assert "(T² + P² + F²)" in result["equation"]


def test_squares_without_center_points_are_not_estimable(api):
    """Without center points every square is 1 at every run, the same as the intercept."""
    spec = {"design_type": "full_factorial", "factors": FACTORS, "n_center_points": 0}
    result = analyse(api, spec, model="quadratic")["result"]
    assert sorted(result["not_estimable"]) == ["F²", "P²", "T²"]
    assert {"T", "P", "F", "T·P", "T·F", "P·F"} <= set(by_label(result))


def test_lack_of_fit_is_tested_against_the_repeated_center_runs(api, held, simulated):
    """Three center runs give two degrees of freedom of pure error, which the page states beside the test."""
    analysis = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"]})
    assert analysis["lack_of_fit"]["df_pure_error"] == 2
    assert 0 <= analysis["lack_of_fit"]["p_value"] <= 1


def test_saturated_two_level_fit_is_judged_with_lenth(api):
    """Four runs for four coefficients leave no error to test against; Lenth's method judges the effects."""
    spec = {"design_type": "plackett_burman", "factors": FACTORS, "n_center_points": 0}
    reply = analyse(api, spec, model="main_effects")
    assert reply["ok"], reply.get("error")
    result = reply["result"]
    assert result["summary"]["df_residual"] == 0
    assert {"PSE", "ME", "SME"} <= set(result["lenth"])
    assert sorted(e["term"] for e in result["lenth"]["effects"]) == ["F", "P", "T"]
    assert any("Lenth" in note for note in result["notes"])
    assert not any("divide by zero" in w for w in reply["warnings"]), "numerical noise is not a warning for the reader"
    assert any("only 3 effects" in note for note in result["notes"]), "three effects give Lenth's margins one df"


def test_lenth_s_effects_are_twice_the_coefficients_and_the_page_says_so(api):
    """The coefficient table and Lenth's table differ by a factor of two, which the book's hand calculations show."""
    spec = {"design_type": "plackett_burman", "factors": FACTORS, "n_center_points": 0}
    result = analyse(api, spec, model="main_effects")["result"]
    coefficients = by_label(result)
    for effect in result["lenth"]["effects"]:
        assert effect["effect"] == pytest.approx(2 * coefficients[effect["label"]]["coefficient"])
    assert any("twice its coefficient" in note for note in result["notes"])


def test_a_saturated_fit_has_no_predicted_r_squared(api):
    """Every run is fitted exactly, so none can be predicted from the others; the page explains the gap."""
    spec = {"design_type": "plackett_burman", "factors": FACTORS, "n_center_points": 0}
    summary = analyse(api, spec, model="main_effects")["result"]["summary"]
    assert summary["r_squared_pred"] is None


def test_lenth_margins_are_not_called_wide_with_seven_effects(api):
    spec = {"design_type": "plackett_burman", "factors": factors_named(*"ABCDEFG"), "n_center_points": 0}
    design = api.ok("api_make_design", spec)
    noise = np.random.default_rng(1).normal(0, 0.1, 8)  # the small effects that the margins are worked out from
    workbook = fill_workbook(
        workbook_of(api, design), lambda runs: (10 + 3 * runs["A"] - 2 * runs["C"]).to_numpy() + noise
    )
    result = api.ok("api_analyze", {"xlsx_base64": workbook, "model": "main_effects"})
    assert len(result["lenth"]["effects"]) == 7
    assert not any("margins are wide" in note for note in result["notes"])


def test_saturated_fit_of_a_three_level_design_says_nothing_can_be_tested(api):
    """Lenth's method needs orthogonal two-level effects, which a saturated D-optimal design does not have."""
    spec = {"design_type": "d_optimal", "factors": FACTORS[:2], "model_type": "quadratic", "budget": 6}
    reply = analyse(api, spec, model="quadratic")
    assert reply["ok"], reply.get("error")
    result = reply["result"]
    assert result["summary"]["df_residual"] == 0
    assert result["lenth"] is None
    assert any("no degrees of freedom" in note for note in result["notes"])


#: The results of the book's breaded-chicken exercise, by coded setting of D, R and P: they make
#: the D·P and R·P interactions exactly zero.
CHICKEN = {
    (-1, -1, -1): 3,
    (1, -1, -1): 9,
    (-1, 1, -1): 3,
    (1, 1, -1): 7,
    (-1, -1, 1): 3,
    (1, -1, 1): 10,
    (-1, 1, 1): 4,
    (1, 1, 1): 7,
}


def test_a_coefficient_the_results_make_zero_reads_zero(api):
    """Least squares returns an exactly zero coefficient as round-off; the page shows 0, as the book prints it."""
    spec = {"design_type": "full_factorial", "factors": factors_named(*"DRP"), "n_center_points": 0}
    design = api.ok("api_make_design", spec)
    responses = [CHICKEN[tuple(int(v) for v in row)] for row in run_sheet(design)[["D", "R", "P"]].to_numpy()]
    result = api.ok("api_analyze_runs", {**held_of(design), "responses": responses, "model": "interactions"})
    coefficients = by_label(result)
    assert coefficients["D·P"]["coefficient"] == 0
    assert coefficients["R·P"]["coefficient"] == 0
    assert "e-1" not in result["equation"]


def test_a_zero_effect_reads_zero_in_lenth_s_table(api):
    """A saturated fit whose results make C exactly zero: its effect reads 0, as its coefficient does."""
    spec = {"design_type": "fractional_factorial", "factors": factors_named(*"ABC"), "resolution": 3}
    design = api.ok("api_make_design", {**spec, "n_center_points": 0})
    responses = [10 + 2 * a + b for a, b in run_sheet(design)[["A", "B"]].to_numpy()]
    result = api.ok("api_analyze_runs", {**held_of(design), "responses": responses, "model": "main_effects"})
    assert {e["label"]: e["effect"] for e in result["lenth"]["effects"]}["C"] == 0
    assert by_label(result)["C"]["coefficient"] == 0
    assert "e-1" not in result["equation"]


def test_a_model_the_design_cannot_fit_is_refused_plainly(api):
    """A 13-run DSD in 6 factors cannot fit the 28-term quadratic model, whatever the data."""
    design = {"design_type": "dsd", "factors": [*FACTORS, *factors_named(*"ABC")], "n_center_points": 1}
    reply = analyse(api, design, model="quadratic")
    assert not reply["ok"]
    assert "cannot fit the quadratic model" in reply["error"]


def test_too_few_results_for_the_model_are_reported_in_the_page_s_words(api, held, simulated):
    """The runs may be the page's, typed in, and the runs still to do are named as the analysis names them."""
    responses = [None] * 8 + simulated["responses"][8:]
    assert api.error("api_analyze_runs", {**held, "responses": responses, "model": "quadratic"}) == (
        "The quadratic model has 10 coefficients, so it needs at least 10 completed runs, and 7 are complete. "
        "Still to run: 1, 2, 3, 4, 5, 6, 7, 8."
    )


def test_too_few_results_name_the_runs_set_aside_apart_from_those_still_to_do(api, held, simulated):
    """A run set aside comes with no result, as a run still to do does: the page says which it set aside."""
    request = {**held, "responses": [None] * 8 + simulated["responses"][8:], "model": "quadratic"}
    needs = "The quadratic model has 10 coefficients, so it needs at least 10 completed runs, and 7 are complete."
    assert api.error("api_analyze_runs", {**request, "set_aside": [2, 5]}) == (
        f"{needs} Still to run: 1, 3, 4, 6, 7, 8. Set aside: 2, 5."
    )
    assert api.error("api_analyze_runs", {**request, "set_aside": list(range(1, 9))}) == (
        f"{needs} Set aside: 1, 2, 3, 4, 5, 6, 7, 8."
    )
    assert api.error("api_analyze_runs", {**request, "set_aside": "2"}) == (
        f"{needs} Still to run: 1, 2, 3, 4, 5, 6, 7, 8."
    ), "a list is read, and nothing else"


# --------------------------------------------------------------------------- blocks
def _blocked(api, factors: list[dict], **options: object) -> dict:
    return api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors, "n_blocks": 2, **options})


def test_the_blocks_absorb_a_shift_between_them(api):
    """A shift between blocks would otherwise sit in the error and hide the effects; fitted, it is a term of its own."""
    design = _blocked(api, FACTORS, n_center_points=2, n_replicates=2)
    sheet = run_sheet(design)
    x = coded(sheet, FACTORS)
    shift = np.where(sheet["Block"] == 2, 10.0, 0.0)
    y = 50 + 3 * x["T"] - 2 * x["P"] + shift + np.random.default_rng(0).normal(0, 0.2, len(sheet))
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist(), "model": "main_effects"})
    assert {a["source"]: a["df"] for a in analysis["anova"]}["Block"] == 1
    block = [c for c in analysis["coefficients"] if c["block"]]
    assert [c["label"] for c in block] == ["Block 1"]
    assert block[0]["coefficient"] == pytest.approx(-5.0, abs=0.2), "block 1 lies half the shift below the average"
    found = {c["term"]: c["coefficient"] for c in analysis["coefficients"]}
    assert (found["T"], found["P"]) == (pytest.approx(3.0, abs=0.2), pytest.approx(-2.0, abs=0.2))
    assert analysis["summary"]["r_squared"] > 0.99
    assert "Block" not in analysis["equation"], "the equation is for the average block"
    assert any(n.startswith("The blocks are fitted as a fixed effect") for n in analysis["notes"])


def test_an_interaction_confounded_with_the_blocks_is_left_out_with_a_note(api):
    """Two replicates of a 2^2 in four blocks: each replicate is halved by the interaction."""
    design = _blocked(api, FACTORS[:2], n_center_points=0, n_replicates=2, n_blocks=4)
    responses = [float(i) ** 1.5 for i in range(design["n_runs"])]
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": responses, "model": "interactions"})
    assert [c["term"] for c in analysis["coefficients"]] == ["Intercept", "Block1", "Block2", "Block3", "T", "P"]
    assert analysis["notes"][0] == (
        "T·P is confounded with the blocks: it takes one value in each block, so its effect cannot be told apart from "
        "the differences between blocks, and the model leaves it out."
    )
    assert analysis["left_to_centers"] is None
    assert analysis["formula"] == "Block + T + P"


def test_two_replicates_in_two_blocks_are_a_replicate_each_and_keep_the_interaction(api):
    """Each block holds every corner once, so the interaction is fitted beside the shift and no note is owed."""
    design = _blocked(api, FACTORS[:2], n_center_points=0, n_replicates=2)
    sheet = run_sheet(design)
    assert sheet.groupby("Block")[["T", "P"]].apply(lambda runs: len(runs.drop_duplicates())).tolist() == [4, 4]
    x = coded(sheet, FACTORS[:2])
    y = 50 + 3 * x["T"] - 4 * x["T"] * x["P"] + 10 * (sheet["Block"] == 2) + np.random.default_rng(0).normal(0, 0.2, 8)
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist(), "model": "interactions"})
    found = {c["term"]: c["coefficient"] for c in analysis["coefficients"]}
    assert found["T:P"] == pytest.approx(-4.0, abs=0.3)
    assert found["Block1"] == pytest.approx(-5.0, abs=0.3), "block 1 lies half the shift below the average"
    assert not any("confounded with the blocks" in note for note in analysis["notes"])


#: Blocked designs with center runs, and the interactions that only those runs tell from the blocks.
CENTERED = {
    "2^2 in 2": ("full_factorial", 2, {"n_blocks": 2, "n_center_points": 2}, ["A:B"]),
    "2^2 twice in 4": ("full_factorial", 2, {"n_blocks": 4, "n_center_points": 4, "n_replicates": 2}, ["A:B"]),
    "2^3 in 4": ("full_factorial", 3, {"n_blocks": 4, "n_center_points": 4}, ["A:B", "A:D", "B:D"]),
    "2^4 in 4": ("full_factorial", 4, {"n_blocks": 4, "n_center_points": 4}, ["B:D"]),
    "2^(5-1) in 2": ("fractional_factorial", 5, {"n_blocks": 2, "n_center_points": 2, "resolution": 5}, ["E:G"]),
}


@pytest.mark.parametrize("layout", CENTERED)
def test_an_interaction_only_the_center_runs_tell_from_the_blocks_is_said_to_be_that(api, layout):
    """It was said to take one value in each block, where a center run makes two, and to be told from none.

    statsmodels tells it, with an interval that leaves out zero. The model leaves it out all the same, so the best
    corner it finds is the wrong one here: the page says beside it that this can be so.
    """
    kind, factors, more, pairs = CENTERED[layout]
    names = "ABDEG"[:factors]  # a factor C would hide the C() of the formula
    made = api.ok("api_make_design", {"design_type": kind, "factors": factors_named(*names), "response": "y", **more})
    study = held_of(made)
    sheet = run_sheet(study)
    x, block = coded(sheet, study["spec"]["factors"]), sheet["Block"].astype(float)
    noise = np.random.default_rng(1).normal(0, 0.3, len(x))
    y = 50 + x.to_numpy() @ np.array([3, 2, 1.5, 1, 0.7])[:factors] + 15 * (block == 2) + noise
    y -= 4 * x[list(pairs[0].split(":"))].prod(axis=1)
    fit = smf.ols(f"y ~ {' + '.join([*names, *pairs])} + C(Run_block)", x.assign(y=y, Run_block=block)).fit()
    low, high = fit.conf_int().loc[pairs[0]]
    assert low < -4 < high < -2, "statsmodels tells it"
    analysis = api.ok("api_analyze_runs", {**study, "responses": y.tolist()})
    one = len(pairs) == 1
    listed = pairs[0].replace(":", "·") if one else "A·B, A·D and B·D"
    note = next(note for note in analysis["notes"] if "confounded with the blocks" in note)
    assert note == (
        f"{listed} {'is' if one else 'are'} confounded with the blocks but for the center runs: in the other runs "
        f"{'it' if one else 'each'} takes one value in each block. So only the center runs tell "
        f"{'its effect' if one else 'their effects'} from the differences between blocks, and the model leaves "
        f"{'it' if one else 'them'} out."
    )
    assert not set(pairs) & {c["term"] for c in analysis["coefficients"]}
    assert analysis["left_to_centers"] == (
        f"The model leaves out {listed}, which only the center runs tell from the differences between blocks. If "
        f"{'it is' if one else 'one of them is'} real, a prediction here is off by what it adds or takes away, and the "
        "best settings can be others."
    )


def test_center_runs_with_no_result_yet_tell_nothing_from_the_blocks(api):
    study = held_of(_blocked(api, FACTORS[:2], n_center_points=2))
    x = coded(run_sheet(study), FACTORS[:2])
    y = [None if at.abs().max() == 0 else 50 + 3 * at["T"] + i for i, at in x.iterrows()]
    analysis = api.ok("api_analyze_runs", {**study, "responses": y, "model": "interactions"})
    assert analysis["notes"][0].startswith("T·P is confounded with the blocks: it takes one value in each block")
    assert analysis["left_to_centers"] is None


def test_a_blocked_fraction_estimates_what_the_blocks_and_aliases_leave(api):
    spec = {"design_type": "fractional_factorial", "factors": factors_named(*"ABCD"), "n_blocks": 2}
    design = api.ok("api_make_design", {**spec, "n_center_points": 0})
    responses = [3.0, 7.5, 1.25, 9.0, 4.5, 6.0, 2.0, 8.5]
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": responses, "model": "interactions"})
    labels = [c["label"] for c in analysis["coefficients"]]
    assert labels == ["Intercept", "Block 1", "A", "B", "C", "D", "A·C + B·D", "A·D + B·C"]
    assert analysis["notes"][0].startswith("A·B and C·D are confounded with the blocks")
    assert analysis["lenth"] is not None, "saturated and orthogonal: Lenth's method judges the six factor effects"
    assert [e["label"] for e in analysis["lenth"]["effects"]] == labels[2:]


# --------------------------------------------------------------------------- terms the reader chooses
def test_a_model_of_chosen_terms_recovers_a_three_factor_interaction(api):
    names = factors_named("A", "B", "C")
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": names, "n_center_points": 2})
    x = coded(run_sheet(design), names)
    y = 10 + 2 * x["A"] - x["B"] + 1.5 * x["A"] * x["B"] * x["C"] + np.random.default_rng(0).normal(0, 0.1, len(x))
    chosen = {"terms": [["A"], ["B"], ["C"], ["C", "B", "A"]]}
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": y.tolist(), "model": chosen})
    assert analysis["model"] == "chosen"
    assert analysis["formula"] == "A + B + C + A:B:C", "the factors of an interaction in the design's order"
    found = {c["label"]: c["coefficient"] for c in analysis["coefficients"]}
    assert list(found) == ["Intercept", "A", "B", "C", "A·B·C"]
    assert found["A·B·C"] == pytest.approx(1.5, abs=0.1)
    assert analysis["summary"]["df_residual"] == 10 - 5


def test_a_chosen_square_is_fitted_and_a_repeated_term_once(api):
    design = api.ok("api_make_design", {"design_type": "box_behnken", "factors": FACTORS})
    responses = quadratic(run_sheet(design)).tolist()
    chosen = {"terms": [["T"], ["P"], ["T", "P"], ["P", "T"], ["T", "T"]]}
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": responses, "model": chosen})
    assert analysis["formula"] == "T + P + T:P + I(T ** 2)"
    found = {c["label"]: c["coefficient"] for c in analysis["coefficients"]}
    assert found["T²"] == pytest.approx(-5, abs=0.2)
    assert found["T·P"] == pytest.approx(2, abs=0.2)


def test_chosen_terms_count_toward_the_runs_a_partial_sheet_needs(api, worked_example):
    held = worked_example["held"]
    responses = [*worked_example["simulated"]["responses"][:3], *[None] * 12]
    chosen = {"terms": [["T"], ["P"], ["F"], ["T", "P"]]}
    message = api.error("api_analyze_runs", {**held, "responses": responses, "model": chosen})
    assert message.startswith("The chosen model has 5 coefficients, so it needs at least 5 completed runs")


def test_chosen_terms_and_blocks_are_fitted_together(api):
    design = api.ok(
        "api_make_design", {"design_type": "box_behnken", "factors": FACTORS, "n_blocks": 2, "n_center_points": 4}
    )
    responses = quadratic(run_sheet(design)).tolist()
    chosen = {"terms": [["T"], ["P"], ["T", "P"], ["T", "T"]]}
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": responses, "model": chosen})
    assert analysis["formula"] == "Block + T + P + T:P + I(T ** 2)"
    assert [c["label"] for c in analysis["coefficients"]][:2] == ["Intercept", "Block 1"]


def test_an_interaction_zero_in_every_run_is_left_out_with_a_note(api, worked_example):
    """No run of a Box-Behnken design sets all three factors away from their centers, so T·P·F is zero throughout."""
    held, simulated = worked_example["held"], worked_example["simulated"]
    chosen = {"terms": [["T"], ["P"], ["F"], ["T", "P", "F"]]}
    analysis = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"], "model": chosen})
    assert analysis["formula"] == "T + P + F"
    assert analysis["notes"][0].startswith("T·P·F cannot be estimated: it is zero in every run")


def test_an_interaction_constant_in_every_run_is_refused_as_the_intercept_again(api):
    """A * B = 1 in every run, so A·B cannot be told from the intercept: each was reported as half the mean (#997)."""
    runs = [[0.5, 2.0], [1.0, 1.0], [2.0, 0.5], [0.25, 4.0], [4.0, 0.25]]
    spec = {"design_type": "given", "factors": factors_named("A", "B"), "runs": runs}
    held = held_of(api.ok("api_make_design", spec))
    request = {**held, "responses": [10.0, 12.0, 11.0, 15.0, 10.5], "model": {"terms": [["A", "B"]]}}
    assert api.error("api_analyze_runs", request) == (
        "This design cannot fit the chosen model: only 1 of its 2 coefficients can be estimated from these 5 runs. "
        "Choose a smaller model."
    )


# --------------------------------------------------------------------------- categorical factors
def test_the_quadratic_model_has_no_square_of_a_categorical_factor(api):
    factors = [*FACTORS[:2], {"name": "Supplier", "low": "A", "high": "B", "units": ""}]
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors, "n_center_points": 3})
    responses = [float((7 * i) % 5) for i in range(design["n_runs"])]
    analysis = api.ok("api_analyze_runs", {**held_of(design), "responses": responses, "model": "quadratic"})
    assert "I(Supplier ** 2)" not in analysis["formula"]
    assert not any("Supplier²" in note for note in analysis["notes"]), "nothing to explain: it was never in the model"
