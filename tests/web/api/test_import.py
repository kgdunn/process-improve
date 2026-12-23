"""A table of the reader's own: ``api_read_table`` reads it, and ``api_import_study`` makes the study of it.

The table is pasted text or a .csv or .xlsx file, of a design run elsewhere or of a plant's records. Its
runs become a design of runs as given, so Learn does with them what it does with any design's; the
design's notes say what such runs can and cannot show.
"""

from __future__ import annotations

import base64
import io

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
    table = api.ok("api_read_table", {"text": exported(f"{head},T,P,Y", rows)})
    assert (table["exported_from"], table["set_aside"]) == (program, aside)
    assert {h: r for h, r in roles(table).items() if h in aside} == dict.fromkeys(aside, "ignore")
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
    assert (table["exported_from"], table["set_aside"]) == ("Design-Expert", ["Std", "Run"])
    assert roles(table) == {
        "Std": "ignore",
        "Run": "ignore",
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
    assert roles(table) == {"Group": "whole_plot", "Run": "ignore", "a:Temp": "factor", "B:Pres": "factor",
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
    assert roles(table) == {"Run": "ignore", "A:Temp": "factor", "B:Pres": "factor", "yield": "response"}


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
        "T and P moved together in these runs (correlation above 0.99): their effects cannot be told apart."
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
    ("first", "second"), [("20261201", "20261202"), ("1234567", "1234568"), ("1.000001", "1.0000012")]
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


def test_a_block_column_with_one_value_is_said_to_make_no_blocks(api):
    table = api.ok("api_read_table", {"text": two_days("7", "7")})
    assert roles(table)["Block"] == "ignore"
    table["columns"][0]["role"] = "block"
    made = study(api, table)
    assert "Block" not in made["campaign"]["design"]["columns"]
    assert made["notes"] == ["The block column, Block, has one value in every run, so the study has no blocks."]
