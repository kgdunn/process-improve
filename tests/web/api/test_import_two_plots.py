"""Runs with two kinds of plot, made into a study and analyzed in Learn: a strip-plot and a split-split-plot experiment.

Goos and Jones (2011), chapter 11: 48 battery cells, from 16 lots (the plot rows, set by x1 to x4) and six curing
cycles (the plot columns, set by x5 and x6), with the open-circuit voltage. Montgomery (2013), Problem 14.22: the
absorption time of a capsule in four replicates, each split by technician (the whole plots), by dosage (the
sub-plots) and by wall thickness (the runs).
"""

from __future__ import annotations

import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment
from process_improve.experiments.reference_catalogue import reference_experiments

#: The model the book fits to the battery cells (its Table 11.6).
BATTERY_MODEL = "x1 + x4 + x5 + x6 + x1:x5 + x1:x6 + x4:x6"


def _case(name: str) -> dict:
    return next(e for e in reference_experiments() if e["name"] == name)


def battery_table() -> str:
    """Return the battery cells as a table, the lot and the curing cycle under the run sheet's headings."""
    runs = _case("goos-jones-battery-cell")["runs"]
    lines = ["Plot row\tPlot column\t" + "\t".join(runs["columns"][2:])]
    lines += ["\t".join(str(v) for v in row) for row in runs["rows"]]
    return "\n".join(lines)


def capsule_table() -> str:
    """Return the capsules as a table: the replicate as the block, a technician's runs in it as the whole plot."""
    lines = ["Block\tWhole plot\tSub-plot\tTechnician\tDosage\tWall\tTime"]
    for block, wall, technician, dosage, time in _case("montgomery-problem-14-22")["runs"]["rows"]:
        lines.append(f"B{block}\tB{block}T{technician}\tD{dosage}\tT{technician}\tD{dosage}\tW{wall}\t{time}")
    return "\n".join(lines)


def opened(api, text: str) -> dict:
    """Make a study of a table, with the roles guessed from its headings."""
    table = api.ok("api_read_table", {"text": text})
    return api.ok("api_import_study", {"columns": table["columns"], "rows": table["rows"]})["campaign"]


def analysed(api, campaign: dict, terms: list[list[str]] | None = None) -> dict:
    """Analyze a study's response as Learn does, with the model it opens on or with these terms."""
    design = campaign["design"]
    model = {"terms": terms} if terms else campaign["model"]
    request = {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}
    return api.ok("api_analyze_runs", {**request, "model": model, "responses": campaign["responses"]})


def test_the_plot_columns_are_guessed_from_their_headings(api):
    roles = [c["role"] for c in api.ok("api_read_table", {"text": battery_table()})["columns"]]
    assert roles[:2] == ["plot_row", "plot_column"]
    roles = [c["role"] for c in api.ok("api_read_table", {"text": capsule_table()})["columns"]]
    assert roles[:3] == ["block", "whole_plot", "sub_plot"]


def test_a_strip_plot_design_finds_the_factors_set_once_for_each_plot_row_and_each_plot_column(api):
    design = opened(api, battery_table())["design"]
    assert design["spec"]["options"] == {
        "very_hard_to_change": ["x1", "x2", "x3", "x4"],
        "hard_to_change": ["x5", "x6"],
        "crossed": True,
    }
    assert design["columns"][:4] == ["Std order", "Run order", "Plot row", "Plot column"]
    said = "so the runs are made in 16 plot rows and 6 plot columns, which cross"
    assert any(said in note for note in design["facts"]["notes"])


def test_a_strip_plot_design_is_judged_against_its_rows_its_columns_and_its_runs_as_the_book_prints_it(api):
    """Goos and Jones, pages 266 and 267: the three variances, and Table 11.6's estimates and standard errors.

    The book's degrees of freedom are Kenward and Roger's, and the page's Satterthwaite's, so the p-values
    agree to two places, not to the book's four.
    """
    terms = [term.split(":") for term in BATTERY_MODEL.split(" + ")]
    reply = analysed(api, opened(api, battery_table()), terms)
    split = reply["split_plot"]
    assert [p["column"] for p in split["plots"]] == ["Plot row", "Plot column"]
    assert [p["n"] for p in split["plots"]] == [16, 6]
    variances = [p["sd"] ** 2 for p in split["plots"]] + [split["sd_run"] ** 2]
    assert variances == pytest.approx([12.88, 12.62, 16.72], abs=5e-3)
    assert split["plots"][0]["terms"] == ["x1", "x4"]
    assert split["plots"][1]["terms"] == ["x5", "x6"]
    # x5's standard error is 1.59 here: the book's Kenward-Roger adjustment widens it, as it rests on six columns.
    printed = {"x1": (-3.44, 1.09, 5e-3), "x4": (3.19, 1.09, 5e-3), "x5": (-0.19, 1.60, 0.015)}
    coefficients = {c["term"]: c for c in reply["coefficients"]}
    for term, (estimate, error, within) in printed.items():
        assert coefficients[term]["coefficient"] == pytest.approx(estimate, abs=5e-3)
        assert coefficients[term]["std_error"] == pytest.approx(error, abs=within)
    assert coefficients["x1:x5"]["coefficient"] == pytest.approx(-2.27, abs=5e-3)
    assert round(coefficients["x5"]["p_value"], 2) == 0.91
    tests = {t["source"]: t["against"] for t in split["tests"]}
    assert tests == {
        "x1": "plot rows",
        "x4": "plot rows",
        "x5": "plot columns",
        "x6": "plot columns",
        "x1·x5": "runs",
        "x1·x6": "runs",
        "x4·x6": "runs",
    }
    note = next(n for n in reply["notes"] if "plot row to plot row" in n)
    assert "x1 and x4 are judged against the first, x5 and x6 against the second" in note


def test_a_split_split_plot_design_numbers_its_sub_plots_apart_in_each_whole_plot(api):
    design = opened(api, capsule_table())["design"]
    assert design["spec"]["options"] == {
        "n_blocks": 4,
        "very_hard_to_change": ["Technician"],
        "hard_to_change": ["Dosage"],
        "crossed": False,
    }
    at = design["columns"].index("Sub-plot")
    assert len({row[at] for row in design["rows"]}) == 36
    said = "Technician is very hard to change and Dosage is hard to change, so the runs are made in 12 whole plots"
    assert any(said in note for note in design["facts"]["notes"])


def test_a_split_split_plot_design_is_judged_as_the_library_judges_it(api):
    """The book prints no answer to Problem 14.22, so the page is held to the library's own fit of the runs."""
    reply = analysed(api, opened(api, capsule_table()))
    split = reply["split_plot"]
    case = _case("montgomery-problem-14-22")["runs"]
    frame = pd.DataFrame(case["rows"], columns=case["columns"]).astype({"time": float})
    frame = frame.assign(
        WholePlot=frame["block"] + frame["technician"], SubPlot=frame["block"] + frame["technician"] + frame["dosage"]
    )
    found = analyze_experiment(  # the model the study opens on: the main effects and two-factor interactions
        frame,
        model="block + technician + dosage + wall + technician:dosage + technician:wall + dosage:wall",
        analysis_type="split_plot",
        whole_plot=["WholePlot", "SubPlot"],
        response_column="time",
    )["split_plot"]
    components = found["variance_" + "components"]
    assert [p["sd"] ** 2 for p in split["plots"]] == pytest.approx([components["WholePlot"], components["SubPlot"]])
    assert split["sd_run"] ** 2 == pytest.approx(components["residual"])
    tests = {t["source"]: t["against"] for t in split["tests"]}
    assert (tests["Technician"], tests["Dosage"], tests["Wall"]) == ("whole plots", "sub-plots", "runs")


def test_too_few_results_for_two_kinds_of_plot_are_judged_against_one_spread_and_the_notes_say_so(api):
    campaign = opened(api, battery_table())
    design = campaign["design"]
    first = [y if run < 6 else None for run, y in enumerate(campaign["responses"])]
    request = {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}
    reply = api.ok("api_analyze_runs", {**request, "model": {"terms": [["x1"]]}, "responses": first})
    assert "split_plot" not in reply
    said = (
        "x1, x2, x3, x4, x5 and x6 were set once for each plot row or plot column, and the results so far are too "
        "few to judge them against the spreads between the plot rows and between the plot columns."
    )
    assert any(said in note for note in reply["notes"])


def test_a_model_of_the_runs_factor_alone_judges_every_term_against_the_spread_from_run_to_run(api):
    note = next(n for n in analysed(api, opened(api, capsule_table()), [["Wall"]])["notes"] if "sub-plot to" in n)
    assert note.endswith("Every term is judged against the third.")


def test_renaming_the_factors_of_a_strip_plot_design_renames_them_in_its_note(api):
    design = opened(api, battery_table())["design"]
    factors = [{**f, "name": f"{f['name']}_new"} for f in design["spec"]["factors"]]
    held = {key: design[key] for key in ("spec", "columns", "rows", "facts", "outside_range")}
    renamed = api.ok("api_relabel", {"design": held, "factors": factors})
    said = (
        "so the runs are made in 16 plot rows and 6 plot columns, which cross: set x1_new, x2_new, x3_new and "
        "x4_new once for each plot row and x5_new and x6_new once for each plot column"
    )
    assert any(said in note for note in renamed["facts"]["notes"])


def _capsules(headings: str, sub_plot) -> str:
    """Return the capsule table under other headings for its two plot columns, its sub-plots written by ``sub_plot``."""
    lines = capsule_table().split("\n")
    rows = [line.split("\t") for line in lines[1:]]
    return "\n".join(
        [lines[0].replace("Whole plot\tSub-plot", headings)]
        + ["\t".join([row[0], row[1], sub_plot(row), *row[3:]]) for row in rows]
    )


def _mixed(row: list[str]) -> str:
    """Return a sub-plot in which both the dosage and the wall thickness change."""
    return str((int(row[4][1:]) + int(row[5][1:])) % 3)


@pytest.mark.parametrize(
    ("table", "refusal"),
    [
        (lambda: _capsules("Whole plot\tPlot row", lambda row: row[2]), "Give the runs' whole plots alone"),
        (lambda: _capsules("Whole plot\tSub-plot", lambda row: row[1]), "Each whole plot holds one sub-plot"),
        (lambda: _capsules("Plot row\tPlot column", lambda row: row[1] + row[2]), "each lies inside one of the other"),
        (
            lambda: _capsules("Whole plot\tSub-plot", _mixed),
            "No factor keeps one setting inside every sub-plot",
        ),
    ],
    ids=["a-whole-plot-and-a-row", "one-sub-plot-each", "rows-and-columns-that-nest", "no-factor-set-once"],
)
def test_plots_that_are_not_two_kinds_of_plot_are_refused_in_a_sentence(api, table, refusal):
    read = api.ok("api_read_table", {"text": table()})
    assert refusal in api.error("api_import_study", {"columns": read["columns"], "rows": read["rows"]})
