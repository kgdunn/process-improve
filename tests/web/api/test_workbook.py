"""The workbook: ``api_workbook`` writes the runs the page holds, ``api_read_workbook`` reads one back in.

Everything needed to analyze a campaign travels in the ``.xlsx`` file the reader keeps: the run
sheet, and a hidden sheet with the design's specification. A workbook can arrive by e-mail, so
what it stores is read as data and checked before anything uses it.
"""

from __future__ import annotations

import base64
import io
import json
import zipfile

import numpy as np
import pytest

from tests.web._support import (
    FACTORS,
    edit_workbook,
    factors_named,
    fill_workbook,
    held_of,
    quadratic,
    run_sheet,
    sheets_of,
    workbook_of,
)


# --------------------------------------------------------------------------- writing
def test_the_workbook_marks_simulated_results(api, held, simulated):
    sources = ["simulated"] * 14 + ["entered"]
    book = api.ok(
        "api_workbook", {**held, "responses": simulated["responses"], "sources": sources, "simulated": simulated}
    )
    sheets = sheets_of(book["xlsx_base64"])
    assert sheets["Runs"]["Result source"].fillna("").tolist() == ["simulated"] * 14 + [""]
    stored = json.loads(sheets["_pi_design"]["spec"].iloc[0])
    assert stored["simulated"] == {"scenario": "reactor", "sigma": 1.0, "seed": 1}
    np.testing.assert_allclose(sheets["Runs"]["Yield"], simulated["responses"])


def test_a_workbook_sent_without_sources_is_the_run_sheet_alone(api, held, simulated):
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"]})
    assert list(sheets_of(book["xlsx_base64"])["Runs"].columns) == held["columns"]


def test_the_workbook_opens_on_its_run_sheet_with_the_design_hidden(api, design):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.load_workbook(io.BytesIO(base64.b64decode(workbook_of(api, design))))
    assert book.sheetnames == ["Runs", "_pi_design"]
    assert book["_pi_design"].sheet_state == "hidden"
    assert book["Runs"].freeze_panes == "A2", "the header row stays in view"


def test_the_workbook_holds_no_time_of_day(api, held, simulated):
    """Two downloads of one study are the same file: every date in it is fixed, as in write_run_sheet's workbook."""
    openpyxl = pytest.importorskip("openpyxl")
    request = {**held, "responses": simulated["responses"], "sources": ["simulated"] * 15, "simulated": simulated}
    book = api.ok("api_workbook", request)["xlsx_base64"]
    assert api.ok("api_workbook", request)["xlsx_base64"] == book
    # Two downloads in the same second agree whether or not the clock is in the file; these checks do not.
    data = base64.b64decode(book)
    fixed = (1980, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert {info.date_time for info in archive.infolist()} == {fixed}
    properties = openpyxl.load_workbook(io.BytesIO(data)).properties
    assert properties.created.timetuple()[:6] == properties.modified.timetuple()[:6] == fixed


# --------------------------------------------------------------------------- reading back
def test_a_workbook_the_page_wrote_reads_back_as_the_page_held_it(api, held, simulated):
    responses = [*simulated["responses"][:13], 61.5, None]
    sources = ["simulated"] * 13 + ["entered", None]
    book = api.ok("api_workbook", {**held, "responses": responses, "sources": sources, "simulated": simulated})
    back = api.ok("api_read_workbook", book)
    assert back["columns"] == held["columns"]
    assert back["rows"] == held["rows"], "the runs, with the results column left blank"
    assert back["responses"] == responses
    assert back["sources"] == sources
    assert back["spec"] == {**held["spec"], "simulated": {"scenario": "reactor", "sigma": 1.0, "seed": 1}}


def test_a_fresh_workbook_reads_back_with_every_run_still_to_do(api, design):
    back = api.ok("api_read_workbook", {"xlsx_base64": workbook_of(api, design)})
    assert back["spec"] == design["spec"]
    assert back["rows"] == design["rows"]
    assert back["responses"] == back["sources"] == [None] * design["n_runs"]


def test_results_typed_into_the_workbook_read_back_as_entered(api):
    design = api.ok("api_make_design", {"design_type": "box_behnken", "factors": FACTORS})
    back = api.ok(
        "api_read_workbook", {"xlsx_base64": fill_workbook(workbook_of(api, design), quadratic, blank_rows=(0, 4))}
    )
    assert back["sources"] == [None if i in {0, 4} else "entered" for i in range(design["n_runs"])]
    typed = [v for v in back["responses"] if v is not None]
    np.testing.assert_allclose(typed, np.delete(quadratic(run_sheet(design)), [0, 4]))


def test_a_source_mark_without_a_result_is_not_a_result(api, held, simulated):
    """A reader who clears a simulated value in Excel leaves its mark behind: the run is still to do."""
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"], "sources": ["simulated"] * 15})

    def clear_first(sheets):
        sheets["Runs"].loc[0, "Yield"] = np.nan

    back = api.ok("api_read_workbook", {"xlsx_base64": edit_workbook(book["xlsx_base64"], clear_first)})
    assert back["responses"][0] is None
    assert back["sources"] == [None] + ["simulated"] * 14


@pytest.mark.parametrize("named", ["factor", "response"])
def test_a_factor_or_response_named_source_keeps_its_values(api, named):
    """The column marking simulated results has a name no factor or response can take."""
    factors = factors_named("Source", "P", "F") if named == "factor" else FACTORS
    response = "Source" if named == "response" else "y"
    design = api.ok("api_make_design", {"design_type": "box_behnken", "factors": factors, "response": response})
    responses = [float(i) for i in range(design["n_runs"])]
    sources = ["simulated"] * design["n_runs"]
    book = api.ok("api_workbook", {**held_of(design), "responses": responses, "sources": sources})
    back = api.ok("api_read_workbook", book)
    assert (back["columns"], back["rows"]) == (design["columns"], design["rows"])
    assert back["responses"] == responses
    assert back["sources"] == sources


def test_a_workbook_marked_in_a_source_column_still_reads_its_marks(api, held, simulated):
    """Workbooks written before the marks column was renamed keep their simulated results marked."""
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"]})

    def mark_as_before(sheets):
        sheets["Runs"]["Source"] = ["simulated"] * 14 + [None]

    back = api.ok("api_read_workbook", {"xlsx_base64": edit_workbook(book["xlsx_base64"], mark_as_before)})
    assert back["columns"] == held["columns"]
    assert back["sources"] == ["simulated"] * 14 + ["entered"]


@pytest.mark.parametrize("fn", ["api_read_workbook", "api_analyze"])
@pytest.mark.parametrize(
    ("factor", "model"),
    [("T", "__import__('os').system('true')"), ("print('run') or T", "quadratic")],
    ids=["model", "factor name"],
)
def test_code_in_a_workbook_is_refused_never_run(api, design, fn, factor, model):
    """A stored model is a name, never a formula; a stored factor name must be a variable name."""

    def tamper(sheets):
        stored = json.loads(sheets["_pi_design"]["spec"].iloc[0])
        stored["model"] = model
        stored["factors"][0]["name"] = factor
        sheets["_pi_design"]["spec"] = [json.dumps(stored)]
        sheets["Runs"] = sheets["Runs"].rename(columns={"T": factor}).assign(y=1.0)

    api.error(fn, {"xlsx_base64": edit_workbook(workbook_of(api, design), tamper)})


@pytest.mark.parametrize("change", [{"design_type": "rocket"}, {"response": "T"}], ids=["design type", "response"])
def test_an_uploaded_workbook_must_hold_a_design_this_page_makes(api, design, change):
    def tamper(sheets):
        stored = json.loads(sheets["_pi_design"]["spec"].iloc[0])
        sheets["_pi_design"]["spec"] = [json.dumps({**stored, **change})]

    api.error("api_read_workbook", {"xlsx_base64": edit_workbook(workbook_of(api, design), tamper)})


# --------------------------------------------------------------------------- analyzing a workbook
def test_workbook_round_trip_recovers_the_model(api):
    design = api.ok("api_make_design", {"design_type": "box_behnken", "factors": FACTORS})
    result = api.ok("api_analyze", {"xlsx_base64": fill_workbook(workbook_of(api, design), quadratic)})
    coef = {c["term"]: c["coefficient"] for c in result["coefficients"]}
    assert coef["T"] == pytest.approx(4, abs=0.2)
    assert coef["T:P"] == pytest.approx(2, abs=0.2)
    assert coef["I(T ** 2)"] == pytest.approx(-5, abs=0.3)
    assert result["equation"].startswith("y = ")


def test_partly_filled_workbook_reports_pending_runs(api):
    design = api.ok("api_make_design", {"design_type": "box_behnken", "factors": FACTORS})
    xlsx = fill_workbook(workbook_of(api, design), quadratic, blank_rows=(0, 4))
    result = api.ok("api_analyze", {"xlsx_base64": xlsx, "model": "interactions"})
    assert result["pending_runs"] == [1, 5]
    assert result["n_completed"] == design["n_runs"] - 2


def test_analysing_the_page_s_runs_matches_analysing_its_workbook(api, held, simulated):
    responses = simulated["responses"]
    in_page = api.ok("api_analyze_runs", {**held, "responses": responses})
    book = api.ok("api_workbook", {**held, "responses": responses})
    from_book = api.ok("api_analyze", {"xlsx_base64": book["xlsx_base64"]})
    assert in_page["equation"] == from_book["equation"]
    assert in_page["summary"] == from_book["summary"]


def test_foreign_file_is_reported(api):
    assert "xlsx" in api.error("api_analyze", {"xlsx_base64": base64.b64encode(b"not a workbook").decode()})


def test_a_blocked_design_s_workbook_keeps_its_blocks(api):
    spec = {"design_type": "full_factorial", "factors": FACTORS, "n_center_points": 2, "n_blocks": 2}
    design = api.ok("api_make_design", spec)
    filled = fill_workbook(workbook_of(api, design), quadratic)
    read = api.ok("api_read_workbook", {"xlsx_base64": filled})
    assert read["columns"] == design["columns"]
    assert [row[2] for row in read["rows"]] == [row[2] for row in design["rows"]], "each run keeps its block"
    analysis = api.ok("api_analyze", {"xlsx_base64": filled})
    assert "Block" in [a["source"] for a in analysis["anova"]]


@pytest.mark.parametrize("model", ["quadratic", {"terms": [["T"], ["P"], ["T", "P", "F"]]}])
def test_a_workbook_keeps_the_model_it_was_analysed_with(api, worked_example, model):
    held, simulated = worked_example["held"], worked_example["simulated"]
    written = api.ok("api_workbook", {**held, "responses": simulated["responses"], "model": model})
    read = api.ok("api_read_workbook", {"xlsx_base64": written["xlsx_base64"]})
    assert read["spec"]["analysis_model"] == model
    expected = api.ok("api_analyze_runs", {**held, "responses": simulated["responses"], "model": model})
    analysed = api.ok("api_analyze", {"xlsx_base64": written["xlsx_base64"]})
    assert analysed["formula"] == expected["formula"]


def test_a_workbook_analysed_as_designed_keeps_no_model(api, worked_example):
    held, simulated = worked_example["held"], worked_example["simulated"]
    written = api.ok("api_workbook", {**held, "responses": simulated["responses"], "model": ""})
    assert "analysis_model" not in api.ok("api_read_workbook", {"xlsx_base64": written["xlsx_base64"]})["spec"]


def test_a_categorical_factor_s_labels_go_through_the_workbook(api):
    factors = [*FACTORS[:2], {"name": "Supplier", "low": "old", "high": "new", "units": ""}]
    design = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors, "n_center_points": 2})
    filled = fill_workbook(workbook_of(api, design), quadratic)
    read = api.ok("api_read_workbook", {"xlsx_base64": filled})
    assert read["spec"]["factors"][2] == factors[2]
    assert [row[4] for row in read["rows"]] == [row[4] for row in design["rows"]], "each run keeps its label"
    analysis = api.ok("api_analyze", {"xlsx_base64": filled})
    assert "Supplier" in [c["term"] for c in analysis["coefficients"]]


def test_a_design_s_limits_go_through_the_workbook(api):
    limits = [{"expression": "T + 25*P <= 250", "note": "the product chars"}]
    design = api.ok("api_make_design", {"design_type": "d_optimal", "factors": FACTORS, "constraints": limits})
    read = api.ok("api_read_workbook", {"xlsx_base64": workbook_of(api, design)})
    assert read["spec"]["constraints"] == [
        {"expression": "T + 25 * P <= 250", "type": "linear", "note": "the product chars"}
    ]
    assert read["spec"] == design["spec"]


#: Two sets of settings the reader kept from the what-if panel, as the page sends them.
KEPT = [
    {"name": "Cooler, more pressure", "settings": {"T": 165, "P": 2.5, "F": 12}},
    {"name": "Hot", "settings": {"T": 200, "P": 1.5, "F": 10.5}},
]


def test_the_targets_and_the_windows_typed_in_learn_go_through_the_workbook(api, held, simulated):
    """The study, its link and its file kept them; the workbook did not, so they were typed again (#1301)."""
    name = held["spec"]["response"]
    asked = {"targets": {name: 62.5}, "windows": {name: [60, None]}}
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"], **asked})
    back = api.ok("api_read_workbook", book)
    assert back["targets"] == {name: 62.5}
    assert back["windows"] == {name: [60.0, None]}, "an end left open stays open"
    assert "targets" not in back["spec"], "the page keeps them with the study, not with its design"
    assert "windows" not in back["spec"]
    plain = api.ok("api_read_workbook", api.ok("api_workbook", {**held, "responses": simulated["responses"]}))
    assert "targets" not in plain, "a workbook of a study with none holds none"
    assert "windows" not in plain


@pytest.mark.parametrize(
    ("asked", "why"),
    [
        ({"targets": {"Cost": 5}}, "a target for a response the study does not measure"),
        ({"targets": {"NAME": "high"}}, "a target that is not a number"),
        ({"windows": {"NAME": [None, None]}}, "a window that does not have two ends"),
        ({"windows": {"NAME": [1, "x"]}}, "an end that is not a number"),
        ({"windows": {"Cost": [1, 2]}}, "a window for a response the study does not measure"),
    ],
)
def test_a_target_or_a_window_the_page_did_not_write_is_refused(api, held, simulated, asked, why):
    name = held["spec"]["response"]
    sent = {
        kind: {(name if key == "NAME" else key): value for key, value in byname.items()}
        for kind, byname in asked.items()
    }
    reply = api.reply("api_workbook", {**held, "responses": simulated["responses"], **sent})
    assert not reply["ok"]
    assert why in reply["error"]


def test_the_settings_kept_from_the_what_if_panel_go_through_the_workbook(api, held, simulated):
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"], "what_if": KEPT})
    stored = json.loads(sheets_of(book["xlsx_base64"])["_pi_design"]["spec"].iloc[0])
    assert stored["what_if"] == KEPT, "beside the design, with no prediction: those come from the results"
    back = api.ok("api_read_workbook", book)
    assert back["what_if"] == KEPT
    assert "what_if" not in back["spec"], "the page keeps them with the study, not with its design"
    assert back["responses"] == simulated["responses"]


#: The round before, as a study started from another keeps it: its id, the digest of its runs then, and its title.
BUILT_ON = [{"id": "8f1c0d2e-round-1", "sha256": "ab" * 32, "title": "Yield, maximize: Box-Behnken in T, P and F"}]


def test_the_study_a_study_builds_on_goes_through_the_workbook(api, held, simulated):
    """A workbook of a later round is still that round when it comes back."""
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"], "builds_on": BUILT_ON})
    stored = json.loads(sheets_of(book["xlsx_base64"])["_pi_design"]["spec"].iloc[0])
    assert stored["builds_on"] == BUILT_ON
    back = api.ok("api_read_workbook", book)
    assert back["builds_on"] == BUILT_ON
    assert "builds_on" not in back["spec"], "the page keeps it with the study, not with its design"
    plain = api.ok("api_workbook", {**held, "responses": simulated["responses"]})
    assert "builds_on" not in api.ok("api_read_workbook", plain), "a study that stands alone names none"
    unknown = api.ok("api_workbook", {**held, "responses": simulated["responses"], "builds_on": [{"id": "round-1"}]})
    assert api.ok("api_read_workbook", unknown)["builds_on"] == [{"id": "round-1", "sha256": None}]


@pytest.mark.parametrize(
    "built_on",
    [
        "round-1",
        ["round-1"],
        [{"id": ""}],
        [{"id": "round-1", "sha256": "abc"}],
        [{"id": "round-1", "title": "two\nlines"}],
        [{"id": f"round-{i}"} for i in range(5)],
    ],
    ids=["not a list", "a name where a study goes", "no id", "no digest", "a title of two lines", "too many"],
)
def test_a_study_built_on_that_the_page_did_not_write_is_refused(api, held, simulated, built_on):
    said = api.error("api_workbook", {**held, "responses": simulated["responses"], "builds_on": built_on})
    assert said == "The page sent a study this one builds on that this page did not write."


#: How each run is made, as a reader writes it: lines, and a first character a spreadsheet would read as a formula.
PROCEDURE = "=Weigh the resin to 0.1 g.\nMix for 5 min at 300 rpm, then cure 2 h at the run's temperature."


def test_the_procedure_goes_through_the_workbook(api, held, simulated):
    """Written for whoever reads the workbook at the bench, and read back from the design it keeps (#1544)."""
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"], "procedure": PROCEDURE})
    sheets = sheets_of(book["xlsx_base64"])
    assert list(sheets)[:2] == ["Runs", "Procedure"], "the run sheet first, the procedure beside it"
    # A formula has no value until a spreadsheet works it out, so pandas would read it as blank.
    assert sheets["Procedure"].iloc[0, 0] == PROCEDURE, "as text: a cell that starts with = is not a formula"
    stored = json.loads(sheets["_pi_design"]["spec"].iloc[0])
    assert stored["procedure"] == PROCEDURE
    back = api.ok("api_read_workbook", book)
    assert back["procedure"] == PROCEDURE
    assert "procedure" not in back["spec"], "the page keeps it with the study, not with its design"
    plain = api.ok("api_workbook", {**held, "responses": simulated["responses"]})
    assert "Procedure" not in sheets_of(plain["xlsx_base64"])
    assert "procedure" not in api.ok("api_read_workbook", plain)


def test_a_procedure_pasted_with_control_characters_still_downloads(api, held, simulated):
    """A sheet cannot hold U+000B, a slide's soft line break: the sheet has a line break, the page the text as typed."""
    pasted = "Heat\x0bthen hold\x01."
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"], "procedure": pasted})
    assert sheets_of(book["xlsx_base64"])["Procedure"].iloc[0, 0] == "Heat\nthen hold ."
    assert api.ok("api_read_workbook", book)["procedure"] == pasted


def test_a_procedure_of_spaces_is_no_procedure(api, held, simulated):
    book = api.ok("api_workbook", {**held, "responses": simulated["responses"], "procedure": "   "})
    assert "Procedure" not in sheets_of(book["xlsx_base64"])


def test_the_procedure_is_counted_as_the_page_counts_it(api, held, simulated):
    """A letter beyond the first 65,536 characters is two in JavaScript's count, and so in the page's limit."""
    request = {**held, "responses": simulated["responses"]}
    assert api.ok("api_workbook", {**request, "procedure": "\U0001d465" * 1000})
    said = api.error("api_workbook", {**request, "procedure": "\U0001d465" * 1001})
    assert said == "The procedure is not text of at most 2,000 characters."


@pytest.mark.parametrize("procedure", [["Mix"], 7, "x" * 2001], ids=["a list", "a number", "too long"])
def test_a_procedure_that_is_not_the_page_s_is_refused(api, held, simulated, procedure):
    said = api.error("api_workbook", {**held, "responses": simulated["responses"], "procedure": procedure})
    assert said == "The procedure is not text of at most 2,000 characters."


def test_a_workbook_without_kept_settings_reads_back_without_them(api, held, simulated):
    for none in ({}, {"what_if": []}, {"what_if": None}):
        book = api.ok("api_workbook", {**held, "responses": simulated["responses"], **none})
        assert "what_if" not in json.loads(sheets_of(book["xlsx_base64"])["_pi_design"]["spec"].iloc[0])
        assert "what_if" not in api.ok("api_read_workbook", book)


def test_kept_settings_edited_in_a_workbook_are_checked_for_their_shape_only(api, design):
    """A setting the factors do not have reads back, for the page to judge where it lists the settings."""
    odd = [{"name": "Edited", "settings": {"T": 900, "Catalyst": "Z"}}]

    def keep(sheets: dict) -> None:
        sheets["_pi_design"]["spec"] = [json.dumps({**design["spec"], "what_if": odd})]

    assert api.ok("api_read_workbook", {"xlsx_base64": edit_workbook(workbook_of(api, design), keep)})["what_if"] == odd


@pytest.mark.parametrize(
    "kept",
    [
        {"name": "Hot", "settings": {"T": 200}},
        [{"name": "Two\nlines", "settings": {"T": 200}}],
        [{"name": " ", "settings": {"T": 200}}],
        [{"name": "x" * 81, "settings": {"T": 200}}],
        [{"name": "Hot", "settings": {"T": True}}],
        [{"name": "Hot", "settings": {"T": float("nan")}}],
        [{"name": "Hot", "settings": [200]}],
        [{"name": f"Settings {i}", "settings": {"T": 200}} for i in range(21)],
    ],
)
def test_kept_settings_the_page_did_not_write_are_refused(api, held, kept):
    assert (
        api.error("api_workbook", {**held, "what_if": kept}) == "The page sent kept settings this page did not write."
    )
