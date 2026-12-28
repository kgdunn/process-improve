"""A table of the reader's own: ``api_read_table`` reads it, and ``api_import_study`` makes the study of it.

The table is pasted text or a .csv or .xlsx file, of a design run elsewhere or of a plant's records. Its
runs become a design of runs as given, so Learn does with them what it does with any design's; the
design's notes say what such runs can and cannot show.
"""

from __future__ import annotations

import base64
import io
import json
import re

import numpy as np
import pytest


def _yield(i: int, t: float, p: float, c: str) -> str:
    """Return a run's yield as a spreadsheet in a country of decimal commas writes it: 60,5."""
    return str(round(60 + 0.1 * (t - 175) - 3 * (p - 2) + (2 if c == "B" else 0) + np.sin(i), 2)).replace(".", ",")


#: A 2^3 factorial run twice, its lines split by semicolons.
DESIGNED = "Run;Temp (degC);Pressure [bar];Catalyst;Yield (%)\n" + "\n".join(
    f"{i + 1};{t};{p};{c};{_yield(i, t, p, c)}"
    for i, (t, p, c) in enumerate([(t, p, c) for t in (150, 200) for p in (1, 3) for c in "AB"] * 2)
)


def records(n: int = 40) -> str:
    """Return a plant's records: nothing set, T and P moving together, and the yield following T and F."""
    rng = np.random.default_rng(1)
    t = rng.normal(180, 5, n)
    p = 2 + 0.05 * (t - 180) + rng.normal(0, 0.02, n)
    f = rng.normal(15, 2, n)
    y = 50 + 0.5 * (t - 180) + 1.5 * (f - 15) + rng.normal(0, 0.5, n)
    lines = [f"2026-01-{i + 1:02d},{t[i]:.2f},{p[i]:.3f},{f[i]:.2f},{y[i]:.2f}" for i in range(n)]
    return "date,T,P,F,yield\n" + "\n".join(lines)


def roles(table: dict) -> dict[str, str]:
    """Index a read table's guessed roles by heading."""
    return {c["heading"]: c["role"] for c in table["columns"]}


def study(api, table: dict, **more: object) -> dict:
    """Make the study of a read table, with the roles as they stand."""
    return api.ok("api_import_study", {"columns": table["columns"], "rows": table["rows"], **more})


def analysed(api, campaign: dict) -> dict:
    """Analyze an imported study's first response, as Learn does when the study opens."""
    design = campaign["design"]
    request = {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"], "model": campaign["model"]}
    return api.ok("api_analyze_runs", {**request, "responses": campaign["responses"]})


# --------------------------------------------------------------------------- reading
def test_a_designed_table_is_read_with_its_units_decimal_commas_and_roles(api):
    table = api.ok("api_read_table", {"text": DESIGNED})
    assert table["n_rows"] == 16
    assert roles(table) == {
        "Run": "ignore",
        "Temp (degC)": "factor",
        "Pressure [bar]": "factor",
        "Catalyst": "factor",
        "Yield (%)": "response",
    }
    temp, _, catalyst, y = table["columns"][1:]
    assert (temp["name"], temp["units"], temp["low"], temp["high"]) == ("Temp", "degC", 150, 200)
    assert (catalyst["kind"], catalyst["levels"]) == ("text", ["A", "B"])
    assert (y["name"], y["units"], y["kind"]) == ("Yield", "%", "number"), "60,5 is read as 60.5"


def test_in_records_where_nothing_was_set_the_last_measured_column_is_the_response(api):
    table = api.ok("api_read_table", {"text": records()})
    assert roles(table) == {"date": "ignore", "T": "factor", "P": "factor", "F": "factor", "yield": "response"}


def exported(head: str, rows: list[str]) -> str:
    """Return a 2^2 factorial with two center points as a DOE program exports it: its own columns, then T, P, Y."""
    runs = [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0), (0, 0)]
    return (
        head
        + "\n"
        + "\n".join(
            f"{rows[i]},{150 + 25 * (t + 1)},{2 + p},{60 + 3 * t - 2 * p + 0.3 * i}" for i, (t, p) in enumerate(runs)
        )
    )


@pytest.mark.parametrize(
    ("program", "head", "rows", "aside"),
    [
        (
            "Minitab",
            "StdOrder,RunOrder,CenterPt,Blocks",
            [f"{i},{7 - i},{int(i > 4)},1" for i in range(1, 7)],
            ["StdOrder", "RunOrder", "CenterPt"],
        ),
        ("JMP", "Pattern", ["--", "+-", "-+", "++", "00", "00"], ["Pattern"]),
        (
            "Minitab",
            "StdOrder,RunOrder,PtType,Blocks,OptPoint",
            [f"{i},{7 - i},{-1 if i > 4 else 1},1,{i % 2}" for i in range(1, 7)],
            ["StdOrder", "RunOrder", "PtType", "OptPoint"],
        ),
        (
            "Design-Expert",
            "Std Order,Run Order,Space Point Type",
            [f"{i},{7 - i},{'Center' if i > 4 else 'Factorial'}" for i in range(1, 7)],
            ["Std Order", "Run Order", "Space Point Type"],
        ),
        (
            "Design-Expert",
            "Std,Run,Space Type",
            [f"{i},{7 - i},{'Center' if i > 4 else 'Factorial'}" for i in range(1, 7)],
            ["Std", "Run", "Space Type"],
        ),
        (
            "MODDE",
            "Exp No,Exp Name,Run Order,Incl/Excl",
            [f"{i},N{i},{7 - i},Incl" for i in range(1, 7)],
            ["Exp No", "Exp Name", "Run Order", "Incl/Excl"],
        ),
    ],
)
def test_a_design_exported_from_a_doe_program_is_known_and_its_bookkeeping_left_out(api, program, head, rows, aside):
    """All the columns that number and code its runs are left out, but the one of the order the runs were made in."""
    order = next((h for h in aside if h.replace(" ", "") in ("RunOrder", "Run")), None)
    table = api.ok("api_read_table", {"text": exported(f"{head},T,P,Y", rows)})
    left = [h for h in aside if h != order]
    assert (table["exported_from"], table["set_aside"]) == (program, left)
    assert {h: r for h, r in roles(table).items() if h in left} == dict.fromkeys(left, "ignore")
    assert [h for h, r in roles(table).items() if r == "order"] == [order] * (order is not None)
    assert [roles(table)[h] for h in "TPY"] == ["factor", "factor", "response"]


#: A split-plot I-optimal design as Design-Expert 12 (April 2020) exports it: Temp is hard to change (its letter is
#: lower case), and each group of runs shares one setting of it.
DESIGN_EXPERT_RUNS = [
    (1, 9, -5, 2, 8), (1, 8, -5, -2, 6.52), (1, 7, -5, 0.52, 4), (2, 1, 0, -0.334001, 8), (2, 3, 0, -2, 4),
    (2, 2, 0, 2, 5.66), (3, 6, 0, 0.28, 5.84), (3, 4, 0, 0.24, 5.84), (3, 5, 0, -2, 8), (4, 13, 5, 0.5, 4),
    (4, 14, 5, 2, 8), (4, 15, 5, -2, 6.54), (5, 11, 0, 2, 4), (5, 12, 0, -0.16, 6.26), (5, 10, 0, -0.144052, 6.26),
]  # fmt: skip


def test_design_expert_s_text_export_is_known_by_its_lettered_factors(api):
    text = "Std\tRun\tBlock\ta:Temp\tB:Pres\tC:Flow\n" + "".join(
        f"{std}\t{run}\tBlock 1\t{t}\t{p}\t{f}\n" for run, (_, std, t, p, f) in enumerate(DESIGN_EXPERT_RUNS, 1)
    )
    table = api.ok("api_read_table", {"text": text})
    assert (table["exported_from"], table["set_aside"]) == ("Design-Expert", ["Std"])
    assert roles(table) == {
        "Std": "ignore",
        "Run": "order",
        "Block": "ignore",
        **dict.fromkeys(["a:Temp", "B:Pres", "C:Flow"], "factor"),
    }, "a factor set at many levels is still a factor"
    assert [c["name"] for c in table["columns"][3:]] == ["Temp", "Pres", "Flow"]


def test_design_expert_s_workbook_opens_as_a_split_plot_design_still_to_run(api):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append([None, None, "Factor 1", "Factor 2", "Factor 3", "Response 1"])
    sheet.append(["Group", "Run", "a:Temp", "B:Pres", "C:Flow", "yield"])
    sheet.append([None, None, None, None, None, "%D"])
    for run, (group, _, t, p, f) in enumerate(DESIGN_EXPERT_RUNS, 1):
        sheet.append([group, run, t, p, f, None])
    data = io.BytesIO()
    book.save(data)
    table = api.ok("api_read_table", {"xlsx_base64": base64.b64encode(data.getvalue()).decode()})
    assert table["n_rows"] == 15
    assert roles(table) == {"Group": "whole_plot", "Run": "order", "a:Temp": "factor", "B:Pres": "factor",
                            "C:Flow": "factor", "yield [%D]": "response"}  # fmt: skip
    assert (table["columns"][-1]["units"], table["columns"][-1]["kind"]) == ("%D", "empty")
    design = study(api, table)["campaign"]["design"]
    assert design["n_runs"] == 15
    assert design["spec"]["options"]["hard_to_change"] == ["Temp"]


def test_design_expert_s_workbook_with_no_line_of_units_reads_its_first_run_as_a_run(api):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append([None, "Factor 1", "Factor 2", "Response 1"])
    sheet.append(["Run", "A:Temp", "B:Pres", "yield"])
    for run, (_, _, t, p, _) in enumerate(DESIGN_EXPERT_RUNS, 1):
        sheet.append([run, t, p, 60 + t + p])
    data = io.BytesIO()
    book.save(data)
    table = api.ok("api_read_table", {"xlsx_base64": base64.b64encode(data.getvalue()).decode()})
    assert (table["n_rows"], table["rows"][0][0]) == (15, 1)
    assert roles(table) == {"Run": "order", "A:Temp": "factor", "B:Pres": "factor", "yield": "response"}


def test_a_table_no_doe_program_wrote_names_none(api):
    table = api.ok("api_read_table", {"text": DESIGNED})
    assert (table["exported_from"], table["set_aside"]) == (None, [])


def test_a_workbook_is_read_by_its_values_and_its_formulas_are_never_evaluated(api):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Trials"
    for row in (["A", "B", "y"], [1, 10, 5.5], [2, 10, 6.5], [1, 20, 7.5], [2, 20, "=SUM(A2:A4)"]):
        sheet.append(row)
    book.create_sheet("Notes").append(["nothing here"])
    held = io.BytesIO()
    book.save(held)
    table = api.ok("api_read_table", {"xlsx_base64": base64.b64encode(held.getvalue()).decode()})
    assert (table["sheets"], table["sheet"]) == (["Trials", "Notes"], "Trials")
    assert table["rows"][-1] == [2, 20, None], "a formula has no value until a spreadsheet works it out"


def test_blank_lines_and_columns_are_left_out_and_blanks_are_read_as_missing(api):
    text = "\n\nA,,B,y\n1,,10,5\n\n2,,10,NA\n1,,20,7\n2,,20,8\n"
    table = api.ok("api_read_table", {"text": text})
    assert [c["heading"] for c in table["columns"]] == ["A", "B", "y"]
    assert table["rows"][1] == [2, 10, None]


# --------------------------------------------------------------------------- the study
def test_a_designed_table_becomes_a_study_learn_analyses(api):
    made = study(api, api.ok("api_read_table", {"text": DESIGNED}), title="Trials in March")
    campaign = made["campaign"]
    spec = campaign["design"]["spec"]
    assert spec["design_type"] == "given"
    assert [f["name"] for f in spec["factors"]] == ["Temp", "Pressure", "Catalyst"]
    assert (spec["response"], spec["response_info"]["units"]) == ("Yield", "%")
    assert (campaign["title"], campaign["model"], made["left_out"]) == ("Trials in March", "", [])
    assert campaign["sources"] == ["entered"] * 16
    leads = analysed(api, campaign)["findings"][0]
    assert (leads["kind"], leads["factor"], leads["up"], leads["low"], leads["high"]) == (
        "leads",
        "Pressure",
        False,
        1,
        3,
    )


def test_records_say_what_they_cannot_show(api):
    made = study(api, api.ok("api_read_table", {"text": records()}))
    assert made["notes"][0] == (
        "T and P moved together in these runs (correlation above 0.99): their effects can hardly be told apart, "
        "each known much less precisely than alone."
    )
    assert made["notes"][1].startswith("These runs were not set out as an experiment: ")
    assert made["campaign"]["design"]["facts"]["notes"][-2:] == made["notes"], (
        "kept with the design, for Design to show"
    )
    assert made["campaign"]["model"] == "main_effects", "records seldom hold a surface's worth of settings"
    analysis = analysed(api, made["campaign"])
    vif = {c["term"]: c["vif"] for c in analysis["coefficients"] if c["term"] != "Intercept"}
    assert min(vif["T"], vif["P"]) > 10, "the table of coefficients shows how far each is inflated"
    assert vif["F"] < 2


def test_a_run_with_no_setting_for_a_factor_is_left_out_and_said(api):
    table = api.ok("api_read_table", {"text": "A,B,y\n1,10,5\n2,,6\n1,20,7\n2,20,8\n2,10,6.5\n"})
    made = study(api, table)
    assert made["left_out"] == [3], "by its line in the table"
    assert made["campaign"]["design"]["n_runs"] == 4
    assert made["notes"][-1] == "1 of the table's 5 runs had no setting for some factor, and were left out."


def test_a_run_with_no_result_is_kept_as_a_run_still_to_do(api):
    made = study(api, api.ok("api_read_table", {"text": "A,B,y\n1,10,5\n2,10,\n1,20,7\n2,20,8\n"}))
    assert made["campaign"]["responses"] == [5, None, 7, 8]
    assert made["campaign"]["sources"] == ["entered", None, "entered", "entered"]


def test_several_responses_are_each_a_response_of_the_study(api):
    text = "A,B,strength,cost\n" + "\n".join(
        f"{a},{b},{10 + a + 0.31 * i},{3 + b / 7 + 0.17 * i}"
        for i, (a, b) in enumerate([(1, 10), (2, 10), (1, 20), (2, 20)] * 2)
    )
    made = study(api, api.ok("api_read_table", {"text": text}))
    assert [r["name"] for r in made["campaign"]["design"]["spec"]["responses"]] == ["strength", "cost"]
    assert list(made["campaign"]["more_responses"]) == ["cost"]


def test_the_reader_s_choices_are_the_study_s(api):
    """A column guessed a factor is made the response, and a factor is given a wider range and a name."""
    table = api.ok("api_read_table", {"text": DESIGNED})
    by = {c["heading"]: c for c in table["columns"]}
    by["Temp (degC)"].update(name="T", low=100, high=250)
    by["Catalyst"]["role"] = "ignore"
    spec = study(api, table)["campaign"]["design"]["spec"]
    assert spec["factors"][0] == {"name": "T", "low": 100.0, "high": 250.0, "units": "degC"}
    assert [f["name"] for f in spec["factors"]] == ["T", "Pressure"]


# --------------------------------------------------------------------------- the edges of a table
def workbook(rows: list[list]) -> str:
    """Return a workbook of one sheet holding ``rows``, in base64 as the page sends a file."""
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    for row in rows:
        book.active.append(row)
    held = io.BytesIO()
    book.save(held)
    return base64.b64encode(held.getvalue()).decode()


def test_a_workbook_longer_than_a_study_is_read_no_further_than_it_needs_to_be_refused(api):
    rows = [["A", "y"], *[[i % 2, i] for i in range(2100)]]
    said = api.error("api_read_table", {"xlsx_base64": workbook(rows)})
    assert said == "The table has 2050 runs; a study holds 2000 at most.", "read just past what a study holds"


def test_a_file_that_is_not_base64_is_refused_as_no_workbook(api):
    assert api.error("api_read_table", {"xlsx_base64": "not base64!"}) == (
        "The file could not be read as an Excel workbook (.xlsx)."
    )


def test_more_measured_columns_than_a_study_s_responses_are_left_out(api):
    """Seven measured columns beside two that were set: the first five are responses, as a study has at most."""
    head = "A,B," + ",".join(f"y{j}" for j in range(7))
    lines = [
        f"{a},{b}," + ",".join(str(10 * j + a + b / 7 + 0.3 * i) for j in range(7))
        for i, (a, b) in enumerate([(1, 10), (2, 10), (1, 20), (2, 20)] * 2)
    ]
    guessed = roles(api.ok("api_read_table", {"text": head + "\n" + "\n".join(lines)}))
    assert [guessed[f"y{j}"] for j in range(7)] == ["response"] * 5 + ["ignore"] * 2


def test_more_columns_that_were_set_than_a_study_s_factors_are_left_out(api):
    head = ",".join(f"x{j}" for j in range(42)) + ",y"
    lines = [",".join(str((i >> (j % 5)) & 1) for j in range(42)) + f",{50 + 1.7 * i}" for i in range(32)]
    guessed = roles(api.ok("api_read_table", {"text": head + "\n" + "\n".join(lines)}))
    assert list(guessed.values()).count("factor") == 40, "a study has 40 factors at most"
    assert (guessed["x40"], guessed["x41"], guessed["y"]) == ("ignore", "ignore", "response")


def test_one_factor_has_no_other_to_move_with(api):
    made = study(api, api.ok("api_read_table", {"text": "A,y\n1,5\n2,6.1\n1,5.2\n2,6.3\n"}))
    assert made["notes"] == []


def test_many_pairs_that_moved_together_are_counted_past_the_strongest_five(api):
    """Four factors that all follow one another make six pairs: five are named, and the sixth counted."""
    rng = np.random.default_rng(2)
    base = rng.normal(0, 1, 30)
    columns = [base + rng.normal(0, 0.05, 30) for _ in range(4)]
    y = base + rng.normal(0, 0.1, 30)
    text = "a,b,c,d,y\n" + "\n".join(",".join(f"{c[i]:.4f}" for c in [*columns, y]) for i in range(30))
    notes = study(api, api.ok("api_read_table", {"text": text}))["notes"]
    assert sum("moved together in these runs" in note for note in notes) == 5
    assert "1 more pairs of factors moved together." in notes


# --------------------------------------------------------------------------- what a careful reviewer tried
def test_time_is_a_factor_and_one_shift_column_does_not_make_records_a_design(api):
    """Time is among the commonest factors; and a plant's shift, at three settings, is not a design's doing."""
    timed = "Time (min),Temp,y\n" + "".join(
        f"{t},{c},{50 + t / 10 + c / 20 + 0.37 * i}\n"
        for i, (t, c) in enumerate([(10, 150), (30, 150), (10, 200), (30, 200)] * 2)
    )
    assert roles(api.ok("api_read_table", {"text": timed}))["Time (min)"] == "factor"
    lines = records().split("\n")
    shifted = "\n".join([f"{lines[0]},shift", *[f"{line},{1 + i % 3}" for i, line in enumerate(lines[1:])]])
    shifted = "\n".join(
        ",".join([*row.split(",")[:4], row.split(",")[5], row.split(",")[4]]) for row in shifted.split("\n")
    )
    guessed = roles(api.ok("api_read_table", {"text": shifted}))
    assert guessed == {
        "date": "ignore",
        "T": "factor",
        "P": "factor",
        "F": "factor",
        "shift": "factor",
        "yield": "response",
    }


def test_a_name_typed_with_a_space_after_it_is_the_name_without(api):
    table = api.ok("api_read_table", {"text": DESIGNED})
    table["columns"][-1]["name"] = "Yield "
    made = study(api, table)
    assert made["campaign"]["design"]["spec"]["response"] == "Yield"
    assert len(made["campaign"]["responses"]) == 16


def test_a_number_too_large_to_hold_is_a_blank(api):
    table = api.ok("api_read_table", {"text": "A,B,y\n1,10,5\n2,10,6\n1,20,7\n2,20,8\n"})
    table["rows"][1][2] = 10**400
    assert study(api, table)["campaign"]["responses"] == [5, None, 7, 8]


def test_a_quote_never_closed_is_refused_in_a_sentence(api):
    text = 'A,B,y\n1,"2,3\n' + "4,5,6\n" * 30_000
    assert api.error("api_read_table", {"text": text}) == (
        "The table could not be split into columns: look for a quote that is opened and never closed."
    )


def zipped(name: str, size: int) -> str:
    """Return a zip file of one part of ``size`` zero bytes, in base64: small as sent, whatever it unpacks to."""
    import zipfile

    held = io.BytesIO()
    with zipfile.ZipFile(held, "w", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr(name, b"\0" * size)
    return base64.b64encode(held.getvalue()).decode()


def test_a_workbook_that_unpacks_to_far_more_than_it_weighs_is_refused_before_it_is_opened(api):
    said = api.error("api_read_table", {"xlsx_base64": zipped("xl/sharedStrings.xml", 60_000_000)})
    assert said == "The workbook unpacks to more than this page reads: 50 MB."


def test_a_zip_file_that_is_no_workbook_is_refused(api):
    assert api.error("api_read_table", {"xlsx_base64": zipped("notes.txt", 10)}) == (
        "The file could not be read as an Excel workbook (.xlsx)."
    )


# --------------------------------------------------------------------------- numbers that are labels
def two_days(first: str, second: str) -> str:
    """Return a 2^2 factorial made on each of two days, the second reading 20 units higher, headed by the day."""
    noise = (0.05, -0.08, 0.02, 0.06, -0.04, 0.07, -0.09, 0.01)
    runs = [(day, a, b) for day in (0, 1) for a, b in ((1, 10), (2, 10), (1, 20), (2, 20))]
    return "Block,A,B,y\n" + "\n".join(
        f"{(first, second)[day]},{a},{b},{10 + a + b / 10 + 20 * day + e}"
        for (day, a, b), e in zip(runs, noise, strict=True)
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("20261201", "20261202"),
        ("1234567", "1234568"),
        ("1.000001", "1.0000012"),
        ("9007199254740992", "9007199254740993"),
        ("12345678901234567", "12345678901234568"),
    ],
)
def test_blocks_whose_numbers_share_six_digits_are_two_blocks(api, first, second):
    """The analysis is the one of blocks 1 and 2: the 20 units between the days do not go into the noise."""
    made, plain = (
        study(api, api.ok("api_read_table", {"text": two_days(*names)}))["campaign"]
        for names in ((first, second), ("1", "2"))
    )
    assert made["design"]["rows"] == plain["design"]["rows"]
    assert [row[2] for row in made["design"]["rows"]] == [1, 1, 1, 1, 2, 2, 2, 2]
    numbers = {c["term"]: c["coefficient"] for c in analysed(api, made)["coefficients"]}
    assert numbers == {c["term"]: c["coefficient"] for c in analysed(api, plain)["coefficients"]}


def test_levels_and_plots_whose_numbers_share_six_digits_stay_apart(api):
    """A factor's column that mixes labels and lot numbers, beside whole plots that are lot numbers too."""
    lots = {1: "20261201", 2: "20261202", 3: "20261203", 4: "20261204"}
    text = "Whole plot,Lot,B,y\n" + "\n".join(
        f"{lots[plot]},{lot},{b},{plot + b / 7 + 0.1 * i}"
        for i, (plot, lot, b) in enumerate(
            (plot, lot, b)
            for plot, lot in ((1, "7654321"), (2, "7654322"), (3, "new"), (4, "7654321"))
            for b in (10, 20)
        )
    )
    table = api.ok("api_read_table", {"text": text})
    assert table["columns"][1]["levels"] == ["7654321", "7654322", "new"], "as typed, not 7654321.0"
    design = study(api, table)["campaign"]["design"]
    assert design["spec"]["factors"][0]["levels"] == ["7654321", "7654322", "new"]
    assert [row[2] for row in design["rows"]] == [1, 1, 2, 2, 3, 3, 4, 4]


def test_whole_numbers_that_no_float_holds_name_each_plot_by_all_their_digits(api):
    """Pasted, and as text in a workbook, whose own numbers hold 15 digits."""
    lots = [12345678901234567 + i for i in range(4)]
    head = ["Plot row", "Plot column", "A", "B", "y"]
    rows = [
        [lots[row], lots[3 - column], row, column, 10 * row + column + again / 7]
        for row in (0, 1)
        for column in (0, 1)
        for again in (1, 2)
    ]
    text = "\n".join("\t".join(map(str, line)) for line in [head, *rows])
    in_book = workbook([head, *([str(row[0]), str(row[1]), *row[2:]] for row in rows)])
    for asked in ({"text": text}, {"xlsx_base64": in_book}):
        table = api.ok("api_read_table", asked)
        assert (table["columns"][0]["kind"], table["columns"][0]["settings"]) == ("number", 2)
        design = study(api, table)["campaign"]["design"]
        assert [row[2:4] for row in design["rows"]] == [[1, 1], [1, 1], [1, 2], [1, 2], [2, 1], [2, 1], [2, 2], [2, 2]]


#: Whole numbers that a float does not hold.
LONG = ("12345678901234567", "9007199254740993", "12345678901234567890")


@pytest.mark.parametrize("long", LONG)
def test_a_long_whole_number_is_a_number_where_a_number_is_asked_for(api, long):
    """A count or a setting of 17 digits is measured or set like any other: it is no label."""
    text = f"A,B,y\n1,1,{long}\n2,1,1.5\n1,2,2.5\n2,2,3.5\n1,1,4.5\n2,2,5.5\n"
    table = api.ok("api_read_table", {"text": text})
    assert roles(table) == {"A": "factor", "B": "factor", "y": "response"}
    assert study(api, table)["campaign"]["responses"] == [float(long), 1.5, 2.5, 3.5, 4.5, 5.5]
    text = f"A,B,y\n{long},1,1.5\n5,1,2.5\n{long},2,3.5\n5,2,4.5\n{long},1,1.7\n5,2,5.5\n"
    made = study(api, api.ok("api_read_table", {"text": text}))["campaign"]["design"]
    assert made["spec"]["factors"][0] == {"name": "A", "low": 5.0, "high": float(long), "units": ""}


def test_two_long_levels_beside_a_label_are_refused_with_what_to_do(api):
    text = "Lot,B,y\n" + "\n".join(
        f"{lot},{b},{i}.5"
        for i, (lot, b) in enumerate(
            (lot, b) for lot in ("12345678901234567", "12345678901234568", "new") for b in (1, 2)
        )
    )
    table = api.ok("api_read_table", {"text": text})
    assert api.error("api_import_study", {"columns": table["columns"], "rows": table["rows"]}) == (
        "Factor Lot: 12345678901234568 and 12345678901234567 read as the same number; its levels must differ. To keep "
        "both, put a letter before each, such as L12345678901234568."
    )
    lettered = api.ok("api_read_table", {"text": text.replace("1234567890", "L1234567890")})
    levels = study(api, lettered)["campaign"]["design"]["spec"]["factors"][0]["levels"]
    assert levels == ["L12345678901234567", "L12345678901234568", "new"]


def test_the_digits_of_a_long_number_count_only_beside_that_number(api):
    """The page sends the digits back beside the rows; what is not the number's own digits is passed over."""
    table = api.ok("api_read_table", {"text": two_days("12345678901234567", "12345678901234568")})
    block = table["columns"][0]
    assert block["digits"] == {str(i): "12345678901234567" for i in range(4)}, "the other is a float as it stands"
    for wrong in ({"0": "1", "1": "x", "2": 7, "3": "9" * 400, "99": "5"}, ["12345678901234567"], "text", None):
        block["digits"] = wrong
        made = study(api, table)
        assert made["notes"] == ["The block column, Block, has one value in every run, so the study has no blocks."]


def test_an_order_that_starts_again_in_two_blocks_of_long_numbers_is_read(api):
    text = "Block,RunOrder,A,B,y\n" + "\n".join(
        f"{12345678901234567 + i // 4},{4 - i % 4},{a},{b},{i}"
        for i, (a, b) in enumerate([(1, 10), (2, 10), (1, 20), (2, 20)] * 2)
    )
    table = api.ok("api_read_table", {"text": text})
    table["columns"][1]["role"] = "order"
    assert study(api, table)["campaign"]["responses"] == [3, 2, 1, 0, 7, 6, 5, 4]


@pytest.mark.parametrize("count", ["100000000000000000", "9007199254740992", "1e300"])
def test_a_large_number_a_float_holds_is_still_a_number(api, count):
    table = api.ok("api_read_table", {"text": f"A,y\n1,{count}\n2,5\n"})
    assert table["rows"][0][1] == float(count)


def test_a_block_column_with_one_value_is_said_to_make_no_blocks(api):
    table = api.ok("api_read_table", {"text": two_days("7", "7")})
    assert roles(table)["Block"] == "ignore"
    table["columns"][0]["role"] = "block"
    made = study(api, table)
    assert "Block" not in made["campaign"]["design"]["columns"]
    assert made["notes"] == ["The block column, Block, has one value in every run, so the study has no blocks."]


# --------------------------------------------------------------------------- the order the runs were made in
#: What the list says of a column left out that may be the run order.
CHOOSE = (
    'If this is the order the runs were made in, choose "The run order": the rows of the table are not in this order.'
)

#: The place of each run of a 2^3 factorial made twice, listed in standard order, as an export lists them.
PLACES = (14, 2, 5, 8, 11, 16, 1, 9, 3, 12, 7, 15, 6, 10, 4, 13)
SETTINGS = [(a, b, c) for a in (0, 10) for b in (0, 10) for c in (0, 10)] * 2


def drifting(heading: str = "RunOrder", places: tuple = PLACES) -> str:
    """Return the factorial with a result that rises by 0.8 with each run made, and nothing else but the effects."""
    lines = [
        f"{i},{place},{a},{b},{c},{50 + 0.3 * a - 0.2 * b + 0.8 * made:.4f}"
        for i, (place, made, (a, b, c)) in enumerate(zip(places, PLACES, SETTINGS, strict=True), 1)
    ]
    return f"StdOrder,{heading},A,B,C,y\n" + "\n".join(lines)


def test_an_exported_design_s_runs_are_listed_in_the_order_they_were_made(api):
    """The run sheet, and the results with it, follow the export's RunOrder, not the lines of the table."""
    table = api.ok("api_read_table", {"text": drifting()})
    assert (roles(table)["RunOrder"], table["set_aside"]) == ("order", ["StdOrder"])
    campaign = study(api, table)["campaign"]
    made = sorted(range(16), key=lambda i: PLACES[i])
    assert [row[1] for row in campaign["design"]["rows"]] == list(range(1, 17))
    assert [tuple(row[2:5]) for row in campaign["design"]["rows"]] == [SETTINGS[i] for i in made]
    assert campaign["responses"] == [table["rows"][i][5] for i in made]
    assert campaign["design"]["facts"]["notes"][0] == (
        "These runs are taken as they were given, in the order they were made, which the column RunOrder gives: "
        "the page made none of them."
    )


def test_a_drift_over_the_runs_shows_in_the_chart_of_the_residuals_in_the_order_made(api):
    """The residuals of the main effects, worked out here by least squares, against the places the export gives."""
    pytest.importorskip("plotly")
    campaign = study(api, api.ok("api_read_table", {"text": drifting()}))["campaign"]
    design = campaign["design"]
    held = {key: design[key] for key in ("spec", "columns", "rows")}
    figures = api.ok("api_plots", {**held, "responses": campaign["responses"], "model": "main_effects"})["figures"]
    points = next(t for t in json.loads(figures["residuals_order"])["data"] if "markers" in t.get("mode", ""))
    x = np.column_stack([np.ones(16), np.array(SETTINGS, dtype=float)])
    y = np.array([float(line.split(",")[-1]) for line in drifting().split("\n")[1:]])
    residuals = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    drawn = dict(zip(points["x"], points["y"], strict=True))
    assert [drawn[place] for place in PLACES] == pytest.approx(residuals, abs=1e-4)
    in_order = [drawn[place] for place in range(1, 17)]
    assert np.corrcoef(in_order, np.arange(16))[0, 1] > 0.85, "what the effects leave of the drift"
    assert abs(np.corrcoef(residuals, np.arange(16))[0, 1]) < 0.35, "which the lines of the table do not show"


@pytest.mark.parametrize("gaps", [lambda p: 10 * p + 3, lambda p: p - 0.5, lambda p: 20261200 + p])
def test_places_with_gaps_give_the_same_order(api, gaps):
    plain, gapped = (
        study(api, api.ok("api_read_table", {"text": drifting(places=places)}))["campaign"]
        for places in (PLACES, tuple(map(gaps, PLACES)))
    )
    assert gapped["design"]["rows"] == plain["design"]["rows"]
    assert gapped["responses"] == plain["responses"]


def test_an_order_numbered_inside_each_block_takes_the_blocks_one_after_the_other(api):
    """The reader names it, as on the review page; the blocks keep the numbers the table's order gives them."""
    places = (3, 1, 4, 2, 2, 4, 1, 3)
    text = "Block,Run order,A,B,y\n" + "\n".join(
        f"{day},{place},{a},{b},{i}"
        for i, (day, place, (a, b)) in enumerate(
            zip(["Mon"] * 4 + ["Tue"] * 4, places, [(1, 10), (2, 10), (1, 20), (2, 20)] * 2, strict=True)
        )
    )
    table = api.ok("api_read_table", {"text": text})
    order = table["columns"][1]
    assert (order["role"], order["order_left_out"]) == ("ignore", CHOOSE)
    left = study(api, table)
    assert left["notes"] == [
        (
            "The column Run order was left out. If it holds the order the runs were made in, this study is not in that "
            "order: import the table again with it as the run order."
        )
    ]
    order["role"] = "order"
    made = study(api, table)
    assert made["campaign"]["responses"] == [1, 3, 0, 2, 6, 4, 7, 5]
    assert [row[2] for row in made["campaign"]["design"]["rows"]] == [1] * 4 + [2] * 4
    assert (
        "gives, a block at a time, as its numbers start again in each block: the page"
        in (made["campaign"]["design"]["facts"]["notes"][0])
    )
    assert made["notes"] == []


def test_blocks_made_in_another_order_than_the_table_s_keep_their_numbers(api):
    """Block 2 was made first: its runs are listed first, and it is still block 2."""
    text = "Block,RunOrder,A,B,y\n" + "\n".join(
        f"{1 + i // 4},{(i + 4) % 8 + 1},{a},{b},{i}"
        for i, (a, b) in enumerate([(1, 10), (2, 10), (1, 20), (2, 20)] * 2)
    )
    made = study(api, api.ok("api_read_table", {"text": text}))["campaign"]
    assert [row[2] for row in made["design"]["rows"]] == [2] * 4 + [1] * 4
    assert made["responses"] == [4, 5, 6, 7, 0, 1, 2, 3]


@pytest.mark.parametrize(
    ("places", "said"),
    [
        (
            (1, 3, 5, 7, 2, 4, 6, 8),
            "in 2 blocks of 4 runs each, whose runs are mixed in the order listed, as the Block",
        ),
        ((5, 6, 7, 8, 1, 2, 3, 4), "in 2 blocks of 4 runs each, one block after another, as the Block"),
    ],
    ids=["mixed", "in turn"],
)
def test_the_notes_say_whether_the_blocks_were_made_one_after_another(api, places, said):
    text = "Block,RunOrder,A,B,y\n" + "\n".join(
        f"{1 + i // 4},{place},{a},{b},{i}"
        for i, (place, (a, b)) in enumerate(zip(places, [(1, 10), (2, 10), (1, 20), (2, 20)] * 2, strict=True))
    )
    notes = study(api, api.ok("api_read_table", {"text": text}))["campaign"]["design"]["facts"]["notes"]
    assert any(said in note for note in notes), notes


def test_two_runs_in_one_place_are_refused_and_a_run_left_out_needs_no_place(api):
    text = "RunOrder,A,B,y\n3,1,10,5\n,2,,6\n1,1,20,7\n{},2,20,8\n4,2,10,6.5\n"
    table = api.ok("api_read_table", {"text": text.format(3)})
    table["columns"][0]["role"] = "order"
    sent = {"columns": table["columns"], "rows": table["rows"]}
    assert api.error("api_import_study", sent) == (
        "Rows 1 and 4 of the table have the same place in the run order, 3: each run has a place of its own."
    )
    table = api.ok("api_read_table", {"text": text.format(2)})
    assert table["columns"][0]["role"] == "ignore", "a run has no place, so the reader says what it is"
    table["columns"][0]["role"] = "order"
    made = study(api, table)
    assert (made["campaign"]["responses"], made["left_out"]) == ([7, 8, 5, 6.5], [3])


@pytest.mark.parametrize(
    ("heading", "places", "may_be"),
    [
        ("Run", PLACES, True),
        ("Run", tuple(range(1, 17)), False),
        ("Run", tuple("abcdefghijklmnop"), False),
        ("Order", PLACES, True),
        ("Trial_no", PLACES, False),
    ],
    ids=["not in the table's order", "in the table's order", "labels", "order", "another heading"],
)
def test_a_column_that_may_be_the_order_made_is_left_out_with_a_word(api, heading, places, may_be):
    """A table numbers its runs in many orders, so "Run" is no run order until the reader says so."""
    table = api.ok("api_read_table", {"text": drifting(heading, places).replace("StdOrder", "Id")})
    column = table["columns"][1]
    column["role"] = "ignore"  # the last one is headed as no numbering is
    assert column["order_left_out"] == (CHOOSE if may_be else None)
    made = study(api, table)
    assert any(f"The column {heading} was left out. If it holds the order" in n for n in made["notes"]) is may_be
    takes = (
        "and the order they were made in is not known"
        if may_be
        else "which the page takes as the order they were made in"
    )
    assert made["campaign"]["design"]["facts"]["notes"][0] == (
        f"These runs are taken as they were given, in that order, {takes}: the page made none of them."
    )


@pytest.mark.parametrize(
    ("heading", "places", "why"),
    [
        ("RunOrder", ("3rd", "1st", "2nd", "4th"), "it holds text, such as 3rd, and a run's place is a number"),
        (
            "Run order",
            ("2026-12-03", "2026-12-01", "2026-12-02", "2026-12-04"),
            "it holds text, such as 2026-12-03, and a",
        ),
        ("run_order", ("09:30", "08:10", "11:00", "12:15"), "it holds text, such as 09:30, and a run's place"),
        ("RunOrder", ("3", "", "2", "4"), "it has no number for some of the runs"),
        ("RunOrder", ("", "", "", ""), "it has no number for some of the runs"),
        ("RunOrder", ("1", "2", "3", ""), "it has no number for some of the runs"),
    ],
    ids=["words", "dates", "times", "a blank", "all blank", "a blank at the end"],
)
def test_a_run_order_that_cannot_be_used_is_left_out_with_the_reason(api, heading, places, why):
    text = f"{heading},A,B,y\n" + "\n".join(
        f"{place},{a},{b},{y}"
        for place, (a, b, y) in zip(places, ((1, 10, 5), (2, 10, 6), (1, 20, 7), (2, 20, 9)), strict=True)
    )
    table = api.ok("api_read_table", {"text": text})
    column = table["columns"][0]
    assert column["role"] == "ignore"
    assert f"headed as the order the runs were made in, but {why}" in column["order_left_out"]
    made = study(api, table)
    said = next(note for note in made["notes"] if note.startswith(f"The column {heading} was left out: {why}"))
    assert said.endswith("nothing says whether they were made in that order.")
    first = made["campaign"]["design"]["facts"]["notes"][0]
    assert "the order they were made in is not known" in first
    assert "takes as the order" not in first


# --------------------------------------------------------------------------- the mark that splits the columns
#: A 2^2 factorial in which every number has a decimal, so a line holds more decimal commas than delimiters.
DECIMALS = [["A", "B", "y"], ["1.5", "2.5", "3.5"], ["1.5", "3.5", "4.5"], ["2.5", "2.5", "5.1"], ["2.5", "3.5", "6.2"]]


def written(mark: str, *, decimal: str = ".", lines: list[list[str]] = DECIMALS) -> str:
    """Write a table's lines with their cells split by ``mark`` and their numbers with the ``decimal`` mark."""
    return "\n".join(mark.join(cell.replace(".", decimal) for cell in line) for line in lines) + "\n"


@pytest.mark.parametrize(
    ("mark", "decimal"), [("\t", ","), (";", ","), ("|", ","), ("\t", "."), (";", "."), (",", ".")]
)
def test_the_columns_are_split_by_the_mark_that_splits_every_line_alike(api, mark, decimal):
    table = api.ok("api_read_table", {"text": written(mark, decimal=decimal)})
    assert roles(table) == {"A": "factor", "B": "factor", "y": "response"}
    assert table["rows"] == [[float(cell) for cell in line] for line in DECIMALS[1:]]


@pytest.mark.parametrize("mark", ["\t", ";"])
def test_a_short_line_does_not_make_the_decimal_comma_the_delimiter(api, mark):
    """The last results are not in yet, and nothing marks their place: the headings still show the delimiter."""
    lines = [*DECIMALS[:-1], DECIMALS[-1][:2]]
    table = api.ok("api_read_table", {"text": written(mark, decimal=",", lines=lines)})
    assert [c["heading"] for c in table["columns"]] == ["A", "B", "y"]
    assert table["rows"][-1] == [2.5, 3.5, None]


def test_commas_inside_the_cells_of_a_tab_table_split_nothing_even_in_every_line(api):
    text = "T, degC\tP, bar\n" + "1,5\t2,5\n2,5\t3,5\n1,5\t4,5\n"
    table = api.ok("api_read_table", {"text": text})
    assert table["rows"] == [[1.5, 2.5], [2.5, 3.5], [1.5, 4.5]]


def test_a_mark_that_ends_every_line_is_no_delimiter(api):
    for mark in ("\t", ";"):
        text = "\n".join(line + mark for line in written(",").splitlines())
        table = api.ok("api_read_table", {"text": text})
        assert [c["heading"] for c in table["columns"]][:2] == ["A", "B"]
        assert [row[:2] for row in table["rows"]] == [[1.5, 2.5], [1.5, 3.5], [2.5, 2.5], [2.5, 3.5]]


@pytest.mark.parametrize(
    ("text", "headings", "first"),
    [
        (
            "Run,Recipe; oven,Time,Yield\n1,a; 180,10,5.5\n2,b; 200,20,6.5\n3,a; 180,20,7.5\n",
            ["Run", "Recipe; oven", "Time", "Yield"],
            [1, "a; 180", 10, 5.5],
        ),
        ("A,\tB,\ty\n1,\t10,\t5.5\n2,\t20,\t6.5\n1,\t20,\t7.5\n", ["A", "B", "y"], [1, 10, 5.5]),
        ("A,B|C,y\n1,2|3,4\n2,3|4,5\n", ["A", "B|C", "y"], [1, "2|3", 4]),
        ("T, C;P, bar\n1,5;2,5\n2,5;1,050\n", ["T, C", "P, bar"], [1.5, 2.5]),
    ],
    ids=["a semicolon in a label", "tabs that align", "a bar in a label", "commas in the units"],
)
def test_of_two_marks_that_split_every_line_the_one_that_leaves_numbers_is_taken(api, text, headings, first):
    table = api.ok("api_read_table", {"text": text})
    assert [c["heading"] for c in table["columns"]] == headings
    assert table["rows"][0] == first


@pytest.mark.parametrize(
    ("text", "headings", "first"),
    [
        (
            "Catalyst;Solvent;Yield, %\nA;MeOH;51,5\nB;MeOH;60,2\nA;EtOH;55,1\n",
            ["Catalyst", "Solvent", "Yield, %"],
            ["A", "MeOH", 51.5],
        ),
        (
            "Catalyst\tSolvent\tYield, %\nA\tMeOH\t51,5\nB\tMeOH\t60,2\nA\tEtOH\t55,1\n",
            ["Catalyst", "Solvent", "Yield, %"],
            ["A", "MeOH", 51.5],
        ),
        (
            "Recipe;Yield;Note, min\nstd;51;held, 10\nnew;55;held, 20\nstd;52;held, 10\n",
            ["Recipe", "Yield", "Note, min"],
            ["std", 51, "held, 10"],
        ),
        (
            "Cat\tOp\tWhen, time\tYield, %\nA\tJo\t3 May, 10:00\t5,5\nB\tAl\t3 May, 11:00\t6,5\n",
            ["Cat", "Op", "When, time", "Yield, %"],
            ["A", "Jo", "3 May, 10:00", 5.5],
        ),
        ("T;C, y\n5;x, 7\n6;z, 8\n", ["T", "C, y"], [5, "x, 7"]),
        ("T, C|P, bar|y\n1,5|2,5|3\n2,5|3,5|4\n", ["T", "C|P", "bar|y"], [1, "5|2", "5|3"]),
    ],
    ids=[
        "two labels and a yield",
        "the same with tabs",
        "a note",
        "times and a yield",
        "a tie",
        "as many bars as commas, which reads two ways",
    ],
)
def test_long_labels_do_not_hide_the_mark_between_them(api, text, headings, first):
    """The comma in "Yield, %" splits every line too, into fewer cells of which a larger fraction are numbers."""
    table = api.ok("api_read_table", {"text": text})
    assert [c["heading"] for c in table["columns"]] == headings
    assert table["rows"][0] == first


@pytest.mark.parametrize(
    ("text", "headings", "first"),
    [
        ("T|P,y\n10|1,5\n20|2,6\n10|2,7\n", ["T|P", "y"], ["10|1", 5]),
        ("T|P,y\n10|1,525\n20|2,610\n10|2,700\n", ["T|P", "y"], ["10|1", 525]),
        ("p|q|r,Cat,Op,y\n2|3|4,a,Jo,5.5\n3|3|3,b,Al,6.5\n", ["p|q|r", "Cat", "Op", "y"], ["2|3|4", "a", "Jo", 5.5]),
        ("a|b|c;Cat;y\n1|2|5;x;3\n2|3|6;z;4\n", ["a|b|c", "Cat", "y"], ["1|2|5", "x", 3]),
        (
            "Catalyst|Solvent|Yield, %\nA|MeOH|51,5\nB|MeOH|60,2\n",
            ["Catalyst", "Solvent", "Yield, %"],
            ["A", "MeOH", 51.5],
        ),
        ("\n\nT|P|y\n1,5|2,5|3,1\n2,5|3,5|4,1\n", ["T", "P", "y"], [1.5, 2.5, 3.1]),
    ],
    ids=["a pair", "a pair and hundreds", "a triple", "a triple and semicolons", "a bar table", "decimal commas"],
)
def test_a_bar_splits_the_columns_only_where_it_makes_the_most(api, text, headings, first):
    """Settings typed as 10|1 in one cell are no two columns, though they leave more numbers."""
    table = api.ok("api_read_table", {"text": text})
    assert [c["heading"] for c in table["columns"]] == headings
    assert table["rows"][0] == first


def test_a_quoted_cell_keeps_the_marks_in_it(api):
    text = 'A,"y; first\tpart"\n"a;b\tc",1\n"d;e\tf",2\n"a;b\tc",3\n'
    table = api.ok("api_read_table", {"text": text})
    assert [c["heading"] for c in table["columns"]] == ["A", "y; first\tpart"]
    assert [row[0] for row in table["rows"]] == ["a;b\tc", "d;e\tf", "a;b\tc"]


# --------------------------------------------------------------------------- the decimal mark
def results(*cells: str, mark: str = "\t") -> str:
    """Return runs at two settings of A with these results as typed, the cells of a line split by ``mark``."""
    return f"A{mark}y\n" + "\n".join(f"{1 + i % 2}{mark}{cell}" for i, cell in enumerate(cells)) + "\n"


@pytest.mark.parametrize("mark", ["\t", ";", "|"])
@pytest.mark.parametrize(
    ("cells", "read"),
    [
        (("980.5", "1,240", "2,015", "860"), (980.5, 1240, 2015, 860)),
        (("1,050.5", "1,240", "-2,015", "860"), (1050.5, 1240, -2015, 860)),
        (("1,234,567", "1,240", "12,015", "860"), (1234567, 1240, 12015, 860)),
        (("950,25", "1,240", "2,015", "860"), (950.25, 1.24, 2.015, 860)),
        (("0,980", "1,240", "2,015", "3"), (0.98, 1.24, 2.015, 3)),
        (("1050,125", "1,240", "2,015", "3"), (1050.125, 1.24, 2.015, 3)),
        (("1.050,5", "980,5", "2,015", "860"), (1050.5, 980.5, 2.015, 860)),
        (("1.050", "1.120", "0.99", "3"), (1.05, 1.12, 0.99, 3)),
        (("60,5", "61,2", "59,9", "62,0"), (60.5, 61.2, 59.9, 62)),
    ],
    ids=[
        "a point",
        "both marks",
        "two thousands",
        "a comma",
        "a leading 0",
        "four digits",
        "points",
        "no comma",
        "old",
    ],
)
def test_the_unambiguous_numbers_of_a_column_show_its_decimal_mark(api, mark, cells, read):
    """Each cell is what a reader in that country typed, and a cell that lost the mark of its thousands is told."""
    table = api.ok("api_read_table", {"text": results(*cells, mark=mark)})
    assert [row[1] for row in table["rows"]] == list(read)
    apart = [c for c, v in zip(cells, read, strict=True) if abs(v) >= 1000 and re.match(r"-?\d{1,3}[.,]\d{3}", c)]
    told = table["columns"][1]["read_as"]
    assert all(f"{cell} as " in told for cell in apart) if apart else told is None
    assert study(api, table)["notes"] == ([f"y: {told}"] if apart else [])


@pytest.mark.parametrize(
    ("heading", "cells"),
    [
        ("Uhrzeit", ("14.30", "15.10", "16.40", "17.20")),
        ("Plot", ("1.1", "1.2", "2.1", "2.2")),
        ("pH", ("7", "8", "7", "8.5")),
    ],
)
def test_another_column_s_point_is_told_and_decides_nothing(api, heading, cells):
    """A time, a label or one stray setting has a point in any country: a density of 1,050 there is still 1.05."""
    densities = ("1,050", "1,310", "1,120", "1,405")
    text = f"{heading};Temp;Dichte\n" + "\n".join(
        f"{cell};{temp};{y}" for cell, temp, y in zip(cells, (20, 40, 20, 40), densities, strict=True)
    )
    table = api.ok("api_read_table", {"text": text})
    assert [row[2] for row in table["rows"]] == [1.05, 1.31, 1.12, 1.405]
    told = table["columns"][2]["read_as"]
    assert f"settles this; the column {heading} writes a decimal point. If the comma separates thousands," in told
    assert f"Dichte: {told}" in study(api, table)["notes"]


def test_a_point_and_three_digits_is_in_doubt_only_beside_a_decimal_comma(api):
    """1.050 is a density in every English table, so nothing is said of it until a column shows a decimal comma."""
    text = "P;y\n{};1.050\n{};1.310\n"
    english, german = (
        api.ok("api_read_table", {"text": text.format(*settings)}) for settings in (("1.5", "2.5"), ("1,5", "2,5"))
    )
    assert [row[1] for row in english["rows"]] == [row[1] for row in german["rows"]] == [1.05, 1.31]
    assert english["columns"][1]["read_as"] is None
    assert german["columns"][1]["read_as"] == (
        "Read with a decimal point: 1.050 as 1.05; 1.310 as 1.31. Nothing in this column settles this; the column P "
        "writes a decimal comma. If the point separates thousands, take it out of these numbers and read the table "
        "again."
    )


def test_a_column_s_own_numbers_decide_against_another_s(api):
    text = "P;y\n1.5;950,25\n2.5;1.050\n1.5;1.120\n2.5;860\n"
    assert [row[1] for row in api.ok("api_read_table", {"text": text})["rows"]] == [950.25, 1050, 1120, 860]


@pytest.mark.parametrize(
    "extra", [(), ("12.5", "9,75")], ids=["no number shows the mark", "its numbers show both marks"]
)
def test_a_number_that_can_be_read_two_ways_is_read_as_before_and_said(api, extra):
    cells = ("950", "1,050", "1,120", "1,310", "990", "1,000", *extra)
    table = api.ok("api_read_table", {"text": results(*cells)})
    column = table["columns"][1]
    assert [row[1] for row in table["rows"]][:6] == [950, 1.05, 1.12, 1.31, 990, 1]
    assert column["read_as"] == (
        "Read with a decimal comma: 1,050 as 1.05; 1,120 as 1.12; 1,310 as 1.31; and 1 more. Nothing in this column "
        "settles this. If the comma separates thousands, take it out of these numbers and read the table again."
    )
    made = study(api, table)
    assert f"y: {column['read_as']}" in made["notes"]
    assert f"y: {column['read_as']}" in made["campaign"]["design"]["facts"]["notes"]


def test_a_point_between_thousands_beside_a_decimal_comma_is_said(api):
    table = api.ok("api_read_table", {"text": results("950,25", "1.050", "1.120", "860")})
    assert [row[1] for row in table["rows"]] == [950.25, 1050, 1120, 860]
    assert table["columns"][1]["read_as"] == (
        "Read with a point between the thousands, as the numbers of this column show a decimal comma: 1.050 as 1050; "
        "1.120 as 1120. If the point is a decimal mark, write a comma in its place and read the table again."
    )


def test_a_column_left_out_says_nothing_of_its_cells_in_the_study(api):
    text = "A\tCost\ty\n1\t1,050\t5\n2\t1,120\t6\n1\t1,310\t7\n2\t1,400\t9\n"
    table = api.ok("api_read_table", {"text": text})
    table["columns"][1]["role"] = "ignore"
    assert study(api, table)["notes"] == []


def test_a_quoted_comma_in_a_table_split_by_commas_is_text_as_before(api):
    table = api.ok("api_read_table", {"text": 'A,y,z\n1,"1,050",5\n2,"1,120",6\n1,990,7\n2,"1,310",8\n'})
    assert (table["columns"][1]["kind"], table["columns"][1]["read_as"]) == ("text", None)


def test_a_table_of_delimiters_alone_has_no_headings(api):
    assert api.error("api_read_table", {"text": ";;\n;;\n;;\n"}) == (
        "The table needs a line of headings and at least two runs below it."
    )


@pytest.mark.parametrize(
    ("places", "words"),
    [
        (("3rd", "1st", "2nd", "4th", "5th", "6th"), "in the order of the table"),
        ((3, 1, 2, 4, 5, 6), "in the order made"),
    ],
    ids=["not known", "known"],
)
def test_the_residuals_by_run_say_which_order_they_are_in_however_the_study_is_kept(api, places, words):
    """The import's own study, that study saved in a workbook, made again as its runs are given, and with runs added."""
    pytest.importorskip("plotly")
    runs = [(1, 1, 5.1), (2, 1, 6.3), (1, 2, 7.2), (2, 2, 9.9), (1, 1, 5.4), (2, 2, 9.1)]
    text = "RunOrder,A,B,y\n" + "\n".join(f"{p},{a},{b},{y}" for p, (a, b, y) in zip(places, runs, strict=True))
    campaign = study(api, api.ok("api_read_table", {"text": text}))["campaign"]
    design, unknown = campaign["design"], words == "in the order of the table"
    held = {key: design[key] for key in ("spec", "columns", "rows")}
    y = campaign["responses"]
    spec = design["spec"]
    in_book = api.ok("api_read_workbook", api.ok("api_workbook", {**held, "responses": y}))
    given = {"design_type": "given", "factors": spec["factors"], "runs": [row[2:4] for row in design["rows"]]}
    again = api.ok("api_make_design", {**given, "response": "y", "order_unknown": unknown})
    more = api.ok("api_add_runs", {**held, "kind": "replicate", "responses": y})
    for kept in (held, in_book, again, more):
        assert (kept["spec"]["options"].get("order_unknown") is True) is unknown
        asked = {key: kept[key] for key in ("spec", "columns", "rows")}
        asked["responses"] = [*y, *[None] * (len(kept["rows"]) - len(y))]
        figures = api.ok("api_plots", {**asked, "model": "main_effects"})["figures"]
        title = json.loads(figures["residuals_order"])["layout"]["xaxis"]["title"]["text"]
        assert title == f"Run, {words}"
    note = "and the order they were made in is not known"
    assert (note in design["facts"]["notes"][0]) is unknown
    assert (note in again["facts"]["notes"][0]) is unknown
    kept = "The order the runs of the table were made in is not known; the runs added since have theirs."
    assert (kept in more["facts"]["notes"]) is unknown


def test_a_design_the_page_made_has_its_order_whatever_a_link_says(api):
    """A link or a file can carry any option; only runs as given can have been made in an order nobody knows."""
    pytest.importorskip("plotly")
    factors = [{"name": name, "low": 1, "high": 2, "units": ""} for name in "AB"]
    made = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors, "n_center_points": 2})
    spec = {**made["spec"], "options": {**made["spec"]["options"], "order_unknown": True}}
    asked = {"spec": spec, "columns": made["columns"], "rows": made["rows"]}
    asked["responses"] = [float(i * i) for i in range(len(made["rows"]))]
    figures = api.ok("api_plots", {**asked, "model": "main_effects"})["figures"]
    assert json.loads(figures["residuals_order"])["layout"]["xaxis"]["title"]["text"] == "Run, in the order made"
