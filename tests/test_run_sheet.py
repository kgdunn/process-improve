"""Tests for run sheets: a design written out for the lab, and the results read back in."""

from __future__ import annotations

import base64
import io
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from process_improve import experiments
from process_improve.experiments import Factor, analyze_experiment, generate_design, read_run_sheet

# From its module: the package's name for the function is the name of that module too, and a static reader of this
# file takes it for the module. test_the_package_gives_the_function_under_its_name holds the two to be one.
from process_improve.experiments.run_sheet import run_sheet
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call, get_tool_specs
from tests._invariance import assert_unchanged, shuffle_rows

FACTORS = [
    Factor(name="NCO_OH", low=0.9, high=1.3),
    Factor(name="Catalyst", low=0, high=400, units="ppm"),
    Factor(name="Supplier", type="categorical", levels=["north", "south"]),
]
NAMES = [f.name for f in FACTORS]


@pytest.fixture(scope="module")
def design() -> object:
    return generate_design(FACTORS, "full_factorial", n_center_points=2, random_state=1)


def test_the_package_gives_the_function_under_its_name() -> None:
    """``experiments.run_sheet`` is the function, in whichever order the package and the module were imported."""
    assert experiments.run_sheet is run_sheet
    assert experiments.read_run_sheet is read_run_sheet


class TestWriting:
    def test_the_sheet_keeps_the_run_order_and_leaves_the_responses_empty(self, design: object) -> None:
        sheet = run_sheet(design, FACTORS, responses=["Hardness", "Gloss"])  # type: ignore[arg-type]
        assert list(sheet.columns) == ["Run", *NAMES, "Hardness", "Gloss"]
        assert sheet["Run"].tolist() == list(range(1, len(sheet) + 1))
        actual = design.design_actual  # type: ignore[attr-defined]
        assert sheet[NAMES].to_numpy().tolist() == actual[NAMES].to_numpy().tolist()
        assert sheet[["Hardness", "Gloss"]].isna().all().all()
        assert sheet.attrs["columns"] == {n: n for n in NAMES}

    def test_coded_units_run_from_minus_one_to_plus_one_and_levels_stay_levels(self, design: object) -> None:
        sheet = run_sheet(design, FACTORS, units="coded", labels="X")  # type: ignore[arg-type]
        assert list(sheet.columns) == ["Run", "X01", "X02", "X03", "y"]
        assert set(sheet["X01"].round(9)) == {-1.0, 0.0, 1.0}
        assert set(sheet["X03"]) == {"north", "south"}

    def test_labels_can_be_given_one_by_one(self, design: object) -> None:
        sheet = run_sheet(design, FACTORS, labels={"Catalyst": "DBTDL [ppm]"}, responses=())  # type: ignore[arg-type]
        assert list(sheet.columns) == ["Run", "NCO_OH", "DBTDL [ppm]", "Supplier"]

    def test_a_hundred_factors_get_three_digit_labels(self) -> None:
        factors = [Factor(name=f"F{i}", low=0, high=1) for i in range(100)]
        runs = pd.DataFrame([dict.fromkeys((f.name for f in factors), 0.5)])
        sheet = run_sheet(runs, factors, labels="X", responses=())
        assert sheet.columns[1] == "X001"
        assert sheet.columns[-1] == "X100"

    def test_runs_from_the_next_step_keep_their_block(self) -> None:
        runs = [{"NCO_OH": 1.1, "Catalyst": 200.0, "Supplier": "north", "Block": 2}]
        assert run_sheet(runs, FACTORS)["Block"].tolist() == [2]

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"units": "metric"}, "units must be"),
            ({"labels": "Y"}, "labels must be"),
            ({"labels": {"Pressure": "X09"}}, "not factors"),
            ({"labels": {"NCO_OH": "X01", "Catalyst": "X01"}}, "column of its own"),
            ({"labels": {"NCO_OH": "Run"}}, "column of its own"),
            ({"responses": ["y", "y"]}, "response needs a column"),
            ({"responses": ["NCO_OH"]}, "response needs a column"),
        ],
    )
    def test_bad_choices_are_refused(self, design: object, change: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            run_sheet(design, FACTORS, **change)  # type: ignore[arg-type]

    def test_a_label_does_not_take_the_column_of_the_plots(self) -> None:
        runs = [{"NCO_OH": 1.1, "Catalyst": 200.0, "Supplier": "north", "WholePlot": 2}]
        with pytest.raises(ValueError, match=r"\['WholePlot'\] hold the block or the plot"):
            run_sheet(runs, FACTORS, labels={"NCO_OH": "WholePlot"})

    def test_a_factor_named_row_is_that_factor(self) -> None:
        """``Row`` names a plot only in a strip-plot design; a field trial can have a factor of that name."""
        factors = [Factor(name="Row", low=0, high=1)]
        assert list(run_sheet([{"Row": 0.0}, {"Row": 1.0}], factors).columns) == ["Run", "Row", "y"]

    def test_a_missing_factor_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"no column for the factor\(s\) \['Supplier'\]"):
            run_sheet(pd.DataFrame({"NCO_OH": [1.0], "Catalyst": [0.0]}), FACTORS)


class TestReading:
    @pytest.mark.parametrize("units", ["actual", "coded"])
    @pytest.mark.parametrize("labels", [None, "X"])
    @pytest.mark.parametrize("through", ["csv", "xlsx", "frame"])
    def test_a_sheet_comes_back_in_actual_units(
        self, design: object, units: str, labels: str | None, through: str
    ) -> None:
        sheet = run_sheet(design, FACTORS, units=units, labels=labels, responses=["Hardness"])  # type: ignore[arg-type]
        sheet["Hardness"] = np.arange(len(sheet), dtype=float)
        if through == "csv":
            source: object = io.StringIO(sheet.to_csv(index=False))
        elif through == "xlsx":
            buf = io.BytesIO()
            sheet.to_excel(buf, index=False)
            source = buf.getvalue()
        else:
            source = sheet
        back = read_run_sheet(source, FACTORS, labels=labels)  # type: ignore[arg-type]
        actual = design.design_actual.reset_index(drop=True)  # type: ignore[attr-defined]
        assert back.attrs["units"] == units
        np.testing.assert_allclose(back[["NCO_OH", "Catalyst"]], actual[["NCO_OH", "Catalyst"]])
        assert back["Supplier"].tolist() == actual["Supplier"].tolist()
        assert back["Hardness"].tolist() == list(range(len(sheet)))
        assert list(back.columns) == [*NAMES, "RunOrder", "Hardness"]

    def test_files_are_read_by_their_suffix(self, design: object, tmp_path: Path) -> None:
        sheet = run_sheet(design, FACTORS, labels="X")  # type: ignore[arg-type]
        sheet.to_csv(tmp_path / "runs.csv", index=False)
        sheet.to_excel(tmp_path / "runs.xlsx", index=False)
        for name in ("runs.csv", "runs.xlsx"):
            assert len(read_run_sheet(tmp_path / name, FACTORS, labels="X")) == len(sheet)
        (tmp_path / "runs.txt").write_text("x", encoding="utf-8")
        with pytest.raises(ValueError, match="none of them"):
            read_run_sheet(tmp_path / "runs.txt", FACTORS)

    def test_the_sheet_with_every_factor_is_read_from_a_workbook(self, design: object) -> None:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf) as book:
            pd.DataFrame({"note": ["read me first"]}).to_excel(book, sheet_name="About", index=False)
            run_sheet(design, FACTORS, labels="X").to_excel(book, sheet_name="Runs", index=False)  # type: ignore[arg-type]
        assert len(read_run_sheet(buf.getvalue(), FACTORS, labels="X")) == len(design.design_actual)  # type: ignore[attr-defined]

    def test_columns_match_without_case_spaces_or_leading_zeros(self) -> None:
        table = pd.DataFrame({" x1 ": [1.1], "X2": [0.0], "x003": ["south"]})
        back = read_run_sheet(table, FACTORS, labels="X")
        assert back.attrs["columns"] == {"NCO_OH": " x1 ", "Catalyst": "X2", "Supplier": "x003"}

    def test_a_factor_is_also_found_under_its_own_name(self) -> None:
        table = pd.DataFrame({"nco_oh": [1.1], "Catalyst": [0.0], "Supplier": ["south"]})
        assert read_run_sheet(table, FACTORS, labels="X").attrs["columns"]["NCO_OH"] == "nco_oh"

    def test_a_name_in_another_case_is_a_match_only_when_it_is_the_only_one(self) -> None:
        upper, lower = Factor(name="T", low=2, high=9), Factor(name="t", low=2, high=9)
        assert read_run_sheet(pd.DataFrame({"T": [2.0]}), [lower]).attrs["columns"] == {"t": "T"}
        with pytest.raises(ValueError, match=r"no column for \['t'\]"):
            read_run_sheet(pd.DataFrame({"T": [2.0]}), [upper, lower])
        temperature = Factor(name="Temp", low=2, high=9)
        with pytest.raises(ValueError, match=r"'Temp' could be any of the columns \['temp', 'TEMP'\]"):
            read_run_sheet(pd.DataFrame({"temp": [2.0], "TEMP": [9.0]}), [temperature])

    @pytest.mark.parametrize("end", [",", ",,", ", ,"])
    @pytest.mark.parametrize("header", ["", ",", ",,"])
    def test_commas_at_the_end_of_each_row_move_no_setting(self, header: str, end: str) -> None:
        factors = [Factor(name="T", low=0, high=100), Factor(name="Coat", type="categorical", levels=["a", "b"])]
        text = f"Run,T,Coat,y{header}\n1,10,a,5{end}\n\n2,30,b,6{end}\n"
        back = read_run_sheet(io.StringIO(text), factors)
        assert back.to_dict("list") == {"T": [10.0, 30.0], "Coat": ["a", "b"], "RunOrder": [1, 2], "y": [5, 6]}

    def test_a_value_beyond_the_last_column_is_refused(self, tmp_path: Path) -> None:
        """Its row is named: the value could be a note, or a sign that the row lost its place."""
        path = tmp_path / "runs.csv"
        path.write_text("Run,T,y\n1,10,5,\n2,30,6,late\n", encoding="utf-8")
        with pytest.raises(
            ValueError, match=r"Row 2 under the header .* has 4 cells and the header \['Run', 'T', 'y'\] has 3"
        ):
            read_run_sheet(path, [Factor(name="T", low=0, high=100)])

    def test_a_message_writes_a_numpy_value_as_a_plain_one(self) -> None:
        levels = [np.int64(1), np.int64(2)]
        factor = Factor(name="Mill", type="categorical", levels=levels)
        cells = pd.Series([np.int64(3), np.int64(1)], dtype=object)
        with pytest.raises(ValueError, match=r"takes the levels \[1, 2\]; the run sheet has 3\."):
            read_run_sheet(pd.DataFrame({"Mill": cells}), [factor])

    @pytest.mark.parametrize("name", ["Run", "run", "RUN", "Run Order", "RunOrder", "runorder"])
    def test_the_run_number_is_found_as_a_factor_is(self, name: str) -> None:
        table = pd.DataFrame({name: [2, 1], "T": [60.0, 100.0], "block": [1, 2], "Whole plot": [1, 2]})
        back = read_run_sheet(table, [Factor(name="T", low=60, high=100)])
        assert list(back.columns) == ["T", "RunOrder", "Block", "WholePlot"]
        assert back["RunOrder"].tolist() == [2, 1]

    @pytest.mark.parametrize("names", [("Run", "RunOrder"), ("run", "RUN"), ("Block", "block")], ids=str)
    def test_two_columns_that_could_be_one_of_the_designs_are_refused(self, names: tuple) -> None:
        """The analysis would take the second for a factor."""
        table = pd.DataFrame({names[0]: [7, 8], names[1]: [2, 1], "T": [60.0, 100.0]})
        with pytest.raises(ValueError, match=rf"\['{names[0]}', '{names[1]}'\] .* keep one of them"):
            read_run_sheet(table, [Factor(name="T", low=60, high=100)])

    def test_a_factor_named_run_is_that_factor(self) -> None:
        table = pd.DataFrame({"Run": [1, 2], "run": [60.0, 100.0]})
        back = read_run_sheet(table, [Factor(name="run", low=60, high=100)])
        assert back.to_dict("list") == {"run": [60.0, 100.0], "RunOrder": [1, 2]}

    @pytest.mark.parametrize(
        ("text", "line", "separator"),
        [
            ("Run;T;y\n1;60,5;1\n2;70;2\n", 1, "semicolons"),
            ("T;y\n60,5;1\n", 1, "semicolons"),
            ("Run\tT\ty\n1\t60\t1\n", 1, "tabs"),
            ("Trial 7\nRun,T,y\n1,60,1\n2,70,2\n", 2, "commas"),
            ("Trial 7,,\nby KD,,\nRun,T,y\n1,60,1\n", 3, "commas"),
            ("Trial 7\n\nRun;T;y\n1;60,5;1\n", 3, "semicolons"),
        ],
    )
    def test_a_file_laid_out_in_another_way_is_told_how_to_save_it(self, text: str, line: int, separator: str) -> None:
        with pytest.raises(ValueError, match=rf"Line {line} names the factors' columns, separated by {separator}: "):
            read_run_sheet(io.StringIO(text), [Factor(name="T", low=60, high=100)])

    def test_a_workbook_with_a_title_above_its_header_is_told_where_the_names_go(self) -> None:
        buf = io.BytesIO()
        pd.DataFrame([["Trial 7", None], ["T", "y"], [60, 1]]).to_excel(buf, index=False, header=False)
        with pytest.raises(ValueError, match=r"No sheet of the workbook \(Sheet1\) .* in its first row, which names"):
            read_run_sheet(buf.getvalue(), [Factor(name="T", low=60, high=100)])

    def test_a_file_in_another_encoding_is_refused(self) -> None:
        with pytest.raises(ValueError, match="could not be read as CSV: 'utf-8' codec can't decode"):
            read_run_sheet(io.BytesIO("T,Größe\n60,1\n".encode("latin-1")), [Factor(name="T", low=60, high=100)])

    @pytest.mark.parametrize(("header", "message"), [("T,Note", "field larger than"), ("Trial,Note", "no column for")])
    def test_a_cell_longer_than_the_reader_takes_is_refused(self, header: str, message: str) -> None:
        """Python's csv module stops at 131,072 characters, which pandas does not."""
        text = f"{header}\n60,{'x' * 140_000}\n"
        with pytest.raises(ValueError, match=message):
            read_run_sheet(io.StringIO(text), [Factor(name="T", low=60, high=100)])

    def test_a_sheet_without_the_column_says_what_it_has(self) -> None:
        with pytest.raises(ValueError, match=r"no column for \['T'\]; its columns are \['a;b'\]\.$"):
            read_run_sheet(io.StringIO("a;b\n60,5;1\n"), [Factor(name="T", low=60, high=100)])

    def test_blank_rows_are_left_out(self) -> None:
        table = pd.DataFrame({"NCO_OH": [1.1, None], "Catalyst": [0.0, None], "Supplier": ["south", None]})
        assert len(read_run_sheet(table, FACTORS)) == 1

    @pytest.mark.parametrize(
        ("levels", "cells"),
        [
            ([1, 2], [1.0, 2.0]),
            (["01", "02"], [1, 2]),
            (["1e3", "2e3"], [1000, 2000]),
            (["True", "no"], ["TRUE", "no"]),
        ],
        ids=str,
    )
    def test_a_label_that_a_spreadsheet_rewrote_is_matched_by_its_value(self, levels: list, cells: list) -> None:
        """A spreadsheet that opens a CSV drops the zero of "01" and writes "True" in capitals."""
        factor = Factor(name="Mill", type="categorical", levels=levels)
        assert read_run_sheet(pd.DataFrame({"Mill": cells}), [factor])["Mill"].tolist() == levels

    def test_a_value_that_two_labels_write_is_neither(self) -> None:
        factor = Factor(name="Mill", type="categorical", levels=["01", "1.0"])
        with pytest.raises(ValueError, match=r"takes the levels \['01', '1.0'\]; the run sheet has 1"):
            read_run_sheet(pd.DataFrame({"Mill": [1]}), [factor])

    def test_a_missing_label_is_not_the_label_nan(self) -> None:
        factors = [Factor(name="Coat", type="categorical", levels=["nan", "Wax"]), Factor(name="T", low=60, high=100)]
        with pytest.raises(ValueError, match="an empty cell"):
            read_run_sheet(pd.DataFrame({"Coat": [None, "Wax"], "T": [60.0, 100.0]}), factors)

    def test_a_row_with_a_result_and_no_setting_is_not_dropped_without_a_word(self) -> None:
        """A numbered row still to fill in is dropped silently; one that holds a result, such as an average, is said."""
        factor = Factor(name="T", low=60, high=100)
        table = pd.DataFrame({"Run": [1, 2, 3], "T": [60.0, 100.0, None], "y": [4.0, 6.0, None]})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert len(read_run_sheet(table, [factor])) == 2
        with pytest.warns(UserWarning, match=r"1 row\(s\) with a value but no setting .* the first is row 3 under"):
            assert len(read_run_sheet(table.assign(y=[4.0, 6.0, 5.0]), [factor])) == 2

    def test_settings_inside_both_scales_are_read_as_actual(self) -> None:
        """0 and 1 ppm of catalyst are actual settings; no coded value is out of a range here."""
        table = pd.DataFrame({"NCO_OH": [1.0, 1.0], "Catalyst": [0.0, 1.0], "Supplier": ["north", "south"]})
        assert read_run_sheet(table, FACTORS).attrs["units"] == "actual"
        assert read_run_sheet(table, FACTORS, units="coded")["Catalyst"].tolist() == [200.0, 400.0]

    @pytest.mark.parametrize("kind", ["central composite", "Box-Behnken"])
    @pytest.mark.parametrize("ends", [(60, 100), (-10, 10), (-0.5, 0.2)], ids=str)
    def test_the_units_a_reader_states_win_over_the_guess(self, ends: tuple, kind: str) -> None:
        """A coded sheet comes back as the design, with axial runs and ranges around zero, once its units are said."""
        factors = [Factor(name=name, low=ends[0], high=ends[1]) for name in ("T", "P", "time")]
        design_type, options = DESIGNS[kind]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the axial runs lie outside the ranges
            design = generate_design(factors, design_type, random_state=3, **options)
            back = read_run_sheet(run_sheet(design, factors, units="coded"), factors, units="coded")
        names = [f.name for f in factors]
        np.testing.assert_allclose(back[names], design.design_actual[names], rtol=1e-12, atol=1e-12)
        assert back.attrs["units_guessed"] is False

    def test_a_guess_at_the_units_is_said_to_be_one(self) -> None:
        """Without the units a coded sheet can be read as actual; the result and the warning say it was a guess."""
        factors = [Factor(name="T", low=-10, high=10)]
        assert read_run_sheet(pd.DataFrame({"T": [-1.0, 0.0, 1.0]}), factors).attrs["units_guessed"] is True
        axial = pd.DataFrame({"T": [-1.682, 0.0, 1.682]})
        factors = [Factor(name="T", low=60, high=100)]
        with pytest.warns(UserWarning, match=r"outside their ranges.*were taken as actual: pass units='coded'"):
            read_run_sheet(axial, factors)
        with pytest.warns(UserWarning, match=r"T from 46.36 to 113.6 \(range 60 to 100\)\.$"):
            assert read_run_sheet(axial, factors, units="coded")["T"].tolist() == pytest.approx([46.36, 80.0, 113.64])

    def test_labels_have_no_units_to_guess(self) -> None:
        factor = Factor(name="Mill", type="categorical", levels=["a", "b"])
        assert read_run_sheet(pd.DataFrame({"Mill": ["a", "b"]}), [factor]).attrs["units_guessed"] is False

    def test_settings_outside_the_ranges_are_warned_about(self) -> None:
        table = pd.DataFrame({"NCO_OH": [0.8, 1.0], "Catalyst": [0.0, 500.0], "Supplier": ["north", "south"]})
        with pytest.warns(UserWarning, match=r"NCO_OH from 0.8 to 1 \(range 0.9 to 1.3\); Catalyst from 0 to 500"):
            read_run_sheet(table, FACTORS)

    def test_settings_inside_the_ranges_are_read_silently(self, design: object) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            read_run_sheet(run_sheet(design, FACTORS), FACTORS)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("table", "message"),
        [
            ({"NCO_OH": [1.0], "Catalyst": [0.0]}, r"no column for \['Supplier'\]"),
            ({"NCO_OH": ["high"], "Catalyst": [0.0], "Supplier": ["north"]}, "needs a number in every run"),
            ({"NCO_OH": [1.0, None], "Catalyst": [0.0, 1.0], "Supplier": ["north", "north"]}, "an empty cell"),
            ({"NCO_OH": [1.0], "Catalyst": [0.0], "Supplier": ["east"]}, "takes the levels"),
        ],
    )
    def test_bad_sheets_are_refused(self, table: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            read_run_sheet(pd.DataFrame(table), FACTORS)

    def test_a_file_that_is_not_a_workbook_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Excel workbook"):
            read_run_sheet(b"not a workbook", FACTORS)
        with pytest.raises(ValueError, match="units must be"):
            read_run_sheet(pd.DataFrame(), FACTORS, units="metric")  # type: ignore[arg-type]


#: Kinds of design, with the arguments that make one: with runs outside the cube, in blocks, and with whole plots.
DESIGNS = {
    "full factorial": ("full_factorial", {"n_center_points": 2}),
    "blocked": ("full_factorial", {"n_blocks": 2}),
    "fractional factorial": ("fractional_factorial", {"n_replicates": 2}),
    "central composite": ("ccd", {"alpha": "rotatable"}),
    "Box-Behnken": ("box_behnken", {"n_center_points": 3}),
    "split-plot": ("d_optimal", {"budget": 12, "hard_to_change": ["T"]}),
    "split-split-plot": ("d_optimal", {"budget": 16, "very_hard_to_change": ["T"], "hard_to_change": ["P"]}),
    "strip-plot": (
        "d_optimal",
        {"budget": 16, "very_hard_to_change": ["T"], "hard_to_change": ["P"], "crossed": True},
    ),
}
NUMERIC = [Factor(name="T", low=60, high=100), Factor(name="P", low=1, high=5), Factor(name="time", low=2, high=9)]
#: Levels that a reader of files can take for something else: a missing value, a number or a truth value.
LEVELS = [
    ["None", "Wax"],
    ["NA", "NB"],
    ["null", "nan"],
    ["N/A", "n/a"],
    ["", "Wax"],
    ["1", "2"],
    [1, 2],
    [1.5, 2.0],
    ["01", "02"],
    ["1", "1.0"],
    ["1e3", "2e3"],
    ["True", "False"],
    ["TRUE", "no"],
    [True, False],
]


def _filled(sheet: pd.DataFrame) -> pd.DataFrame:
    return sheet.assign(y=np.arange(len(sheet)) + 0.5)


def _through(sheet: pd.DataFrame, form: str, *, blank_rows: int = 0) -> object:
    """Send a sheet through a file, with rows of empty cells at its end."""
    if form == "csv":
        blank = "," * (len(sheet.columns) - 1) + "\n"
        return io.StringIO(sheet.to_csv(index=False) + blank * blank_rows)
    if form == "frame":
        return sheet.reindex(range(len(sheet) + blank_rows))
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as book:
        sheet.to_excel(book, index=False)
        for row in range(blank_rows):  # a cell that holds only a format, as a cleared row leaves
            book.sheets["Sheet1"].cell(len(sheet) + 2 + row, 1).number_format = "0.00"
    return buf.getvalue()


def _assert_same_runs(back: pd.DataFrame, sheet: pd.DataFrame) -> None:
    """Compare what came back with the sheet that went out, cell for cell; a workbook keeps 16 digits of a number.

    The number of a run comes back under the name it has in a design.
    """
    sheet = sheet.rename(columns={"Run": "RunOrder"})
    assert sorted(back.columns) == sorted(sheet.columns)
    assert len(back) == len(sheet)
    for column in sheet.columns:
        read, wrote = back[column].tolist(), sheet[column].tolist()
        if pd.api.types.is_float_dtype(sheet[column]):
            wrote = pytest.approx(wrote, rel=1e-14)
        assert read == wrote, column


class TestTheRunsThatGoOutComeBack:
    @pytest.mark.parametrize("form", ["csv", "xlsx", "frame"])
    @pytest.mark.parametrize("blank_rows", [0, 2])
    @pytest.mark.parametrize("kind", DESIGNS)
    def test_a_design_of_numeric_factors(self, kind: str, blank_rows: int, form: str) -> None:
        """Every run and factor, and the block and the plots each run belongs to."""
        design_type, options = DESIGNS[kind]
        design = generate_design(NUMERIC, design_type, random_state=3, **options)
        actual = design.design_actual.reset_index(drop=True)
        sheet = _filled(run_sheet(design, NUMERIC))
        grouping = [c for c in actual.columns if c not in {"RunOrder", *(f.name for f in NUMERIC)}]
        assert list(sheet.columns) == ["Run", *grouping, "T", "P", "time", "y"]
        for column in [*grouping, "T", "P", "time"]:
            assert sheet[column].tolist() == actual[column].tolist()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the axial runs lie outside the ranges, and it says so
            back = read_run_sheet(_through(sheet, form, blank_rows=blank_rows), NUMERIC)  # type: ignore[arg-type]
        _assert_same_runs(back, sheet)

    @pytest.mark.parametrize("through", ["function", "tool"])
    @pytest.mark.parametrize("kind", DESIGNS)
    def test_the_runs_read_back_are_analyzed_as_the_design_is(self, kind: str, through: str) -> None:
        """What comes back is passed on as it is: no column is dropped, and none becomes a factor."""
        design_type, options = DESIGNS[kind]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # axial runs outside the ranges; plots an analysis leaves out
            design = generate_design(NUMERIC, design_type, random_state=3, **options)
            sheet = run_sheet(design, NUMERIC)
            sheet["y"] = np.random.default_rng(0).normal(size=len(sheet)) + 0.1 * sheet["T"]
            if through == "tool":
                factors = [f.model_dump(exclude_none=True) for f in NUMERIC]
                given = {"csv_text": sheet.to_csv(index=False), "factors": factors, "units": "actual"}
                back = pd.DataFrame(execute_tool_call("read_run_sheet", given)["runs"])
            else:
                back = read_run_sheet(_through(sheet, "csv"), NUMERIC, units="actual")  # type: ignore[arg-type]
            actual = design.design_actual.reset_index(drop=True).assign(y=sheet["y"])
            kinds = ["coefficients", "split_plot"] if kind.startswith(("split", "strip")) else ["coefficients"]
            fits = [analyze_experiment(runs, response_column="y", analysis_type=kinds) for runs in (actual, back)]
        for table in [lambda fit: fit["coefficients"], lambda fit: fit["split_plot"]["coefficients"]][: len(kinds)]:
            expected, got = map(table, fits)
            assert [row["term"] for row in got] == [row["term"] for row in expected]
            for value in ("coefficient", "p_value"):
                assert [row[value] for row in got] == pytest.approx(
                    [row[value] for row in expected], rel=1e-9, abs=1e-9
                )

    @pytest.mark.parametrize("form", ["csv", "xlsx", "frame"])
    @pytest.mark.parametrize("labels", [None, "X"])
    def test_factors_whose_names_differ_in_case_only(self, labels: str | None, form: str) -> None:
        factors = [Factor(name=name, low=2, high=9) for name in ("T", "P", "t")]
        sheet = _filled(run_sheet(generate_design(factors, "full_factorial", random_state=1), factors, labels=labels))
        back = read_run_sheet(_through(sheet, form), factors, labels=labels)  # type: ignore[arg-type]
        columns = dict(zip(["T", "P", "t"], sheet.columns[1:4], strict=True))
        assert back.attrs["columns"] == columns
        assert {name: back[name].tolist() for name in columns} == {n: sheet[c].tolist() for n, c in columns.items()}

    @pytest.mark.parametrize("form", ["csv", "xlsx", "frame"])
    @pytest.mark.parametrize("blank_rows", [0, 2])
    @pytest.mark.parametrize("others", [0, 1], ids=["alone", "beside a numeric factor"])
    @pytest.mark.parametrize("levels", LEVELS, ids=str)
    def test_a_label_is_read_as_it_was_written(self, levels: list, others: int, blank_rows: int, form: str) -> None:
        """A label such as "None" or "01" is a label, whichever value a file reader takes it for."""
        factors = [Factor(name="Coat", type="categorical", levels=levels), *NUMERIC[:others]]
        runs = pd.DataFrame({"Coat": pd.Series(levels * 2, dtype=object), "T": [60.0, 60.0, 100.0, 100.0]})
        sheet = _filled(run_sheet(runs, factors))
        written = _through(sheet, form, blank_rows=blank_rows)  # before the filter: writing a workbook can warn
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            back = read_run_sheet(written, factors)  # type: ignore[arg-type]
        _assert_same_runs(back, sheet)
        assert [type(v) for v in back["Coat"]] == [type(v) for v in levels * 2]

    @pytest.mark.parametrize("form", ["csv", "xlsx"])
    def test_a_mixture(self, form: str) -> None:
        factors = [Factor(name=n, type="mixture") for n in ("water", "oil", "wax")]
        sheet = _filled(run_sheet(generate_design(factors, "mixture", random_state=1), factors))
        _assert_same_runs(read_run_sheet(_through(sheet, form), factors), sheet)  # type: ignore[arg-type]

    def test_the_order_of_the_rows_changes_no_run(self) -> None:
        design = generate_design(NUMERIC, "full_factorial", random_state=3)
        sheet = _filled(run_sheet(design, NUMERIC))
        assert_unchanged(
            lambda table: read_run_sheet(_through(table, "csv"), NUMERIC).sort_values("RunOrder"),  # type: ignore[arg-type]
            sheet,
            shuffle_rows(sheet),
        )


class TestThroughTheTools:
    def _factors(self) -> list[dict]:
        return [f.model_dump(exclude_none=True) for f in FACTORS]

    def test_a_sheet_goes_out_and_comes_back(self, design: object) -> None:
        runs = design.design_actual.drop(columns="RunOrder").to_dict(orient="records")  # type: ignore[attr-defined]
        out = execute_tool_call(
            "write_run_sheet",
            {"runs": runs, "factors": self._factors(), "labels": "X", "units": "coded", "responses": ["Hardness"]},
        )
        assert out["columns"] == ["Run", "X01", "X02", "X03", "Hardness"]
        assert out["factor_columns"] == {"NCO_OH": "X01", "Catalyst": "X02", "Supplier": "X03"}
        filled = pd.read_csv(io.StringIO(out["csv"])).assign(Hardness=95.0)
        back = execute_tool_call(
            "read_run_sheet", {"csv_text": filled.to_csv(index=False), "factors": self._factors(), "labels": "X"}
        )
        json.dumps(back)
        assert back["units_read"] == "coded"
        assert back["units_guessed"] is True
        assert [r["Catalyst"] for r in back["runs"]] == [r["Catalyst"] for r in runs]
        assert {r["Catalyst"] for r in back["runs_coded"]} == {-1.0, 0.0, 1.0}
        assert back["runs"][0]["Hardness"] == 95.0

    def test_a_workbook_goes_out_and_comes_back(self, design: object) -> None:
        runs = design.design_actual.drop(columns="RunOrder").to_dict(orient="records")  # type: ignore[attr-defined]
        out = execute_tool_call("write_run_sheet", {"runs": runs, "factors": self._factors(), "file_format": "xlsx"})
        back = execute_tool_call("read_run_sheet", {"xlsx_base64": out["xlsx_base64"], "factors": self._factors()})
        assert back["n_runs"] == len(runs)
        assert pd.read_excel(io.BytesIO(base64.b64decode(out["xlsx_base64"]))).shape == (len(runs), 5)

    def test_openpyxl_reads_the_workbook_cell_for_cell(self, design: object) -> None:
        """The workbook, its dates fixed so the bytes repeat, holds the cells the CSV sheet holds."""
        openpyxl = pytest.importorskip("openpyxl")
        runs = design.design_actual.drop(columns="RunOrder").to_dict(orient="records")  # type: ignore[attr-defined]
        request = {"runs": runs, "factors": self._factors(), "responses": ["Hardness", "Colour"]}
        as_csv = pd.read_csv(io.StringIO(execute_tool_call("write_run_sheet", request)["csv"]))
        xlsx = execute_tool_call("write_run_sheet", {**request, "file_format": "xlsx"})["xlsx_base64"]
        header, *rows = openpyxl.load_workbook(io.BytesIO(base64.b64decode(xlsx)))["Runs"].values
        read = pd.DataFrame(rows, columns=list(header)).astype(as_csv.dtypes.to_dict())
        pd.testing.assert_frame_equal(read, as_csv)

    def test_the_sheet_is_given_once(self) -> None:
        with pytest.raises(ToolInputInvalidError, match="Give the run sheet once"):
            execute_tool_call("read_run_sheet", {"csv_text": "a\n1", "xlsx_base64": "", "factors": self._factors()})

    @pytest.mark.parametrize("hardness_measured", [True, False])
    def test_two_responses_and_an_operator_as_the_descriptions_say(self, hardness_measured: bool) -> None:
        """The tools are called as their descriptions say: each response gets the fit of the design with it alone."""
        said = next(t for t in get_tool_specs() if t["name"] == "read_run_sheet")["description"]
        kept = re.search(r"keep in each run only the keys of 'factor_columns', (.*) and that one response", said)
        assert kept is not None
        columns = re.findall(r"'(\w+)'", kept.group(1))
        factors = [f.model_dump(exclude_none=True) for f in NUMERIC]
        options = {"budget": 12, "hard_to_change": ["T"], "random_state": 3}
        runs = execute_tool_call("generate_design", {"factors": factors, "design_type": "d_optimal", **options})
        runs = runs["design_actual"]
        asked = {"runs": runs, "factors": factors, "responses": ["Yield", "Hardness"]}
        sheet = pd.read_csv(io.StringIO(execute_tool_call("write_run_sheet", asked)["csv"]))
        rng = np.random.default_rng(0)
        results = {"Yield": rng.normal(size=len(runs)), "Hardness": rng.normal(size=len(runs))}
        measured = results if hardness_measured else {"Yield": results["Yield"]}
        sheet = sheet.assign(**measured, Operator=["Ann", "Bo"] * (len(runs) // 2))
        back = execute_tool_call(
            "read_run_sheet", {"csv_text": sheet.to_csv(index=False), "factors": factors, "units": "actual"}
        )
        for response, values in measured.items():
            keep = {*back["factor_columns"], *columns, response}
            tables = [
                [{k: v for k, v in run.items() if k in keep} for run in back["runs"]],
                [run | {response: value} for run, value in zip(runs, values.tolist(), strict=True)],
            ]
            fits = [
                execute_tool_call(
                    "analyze_experiment",
                    {"design_matrix": table, "response_column": response, "analysis_type": "split_plot"},
                )["split_plot"]["coefficients"]
                for table in tables
            ]
            assert [row["term"] for row in fits[0]] == [row["term"] for row in fits[1]]
            assert [r["p_value"] for r in fits[0]] == pytest.approx([r["p_value"] for r in fits[1]], rel=1e-9, abs=1e-9)

    def test_errors_are_reported(self) -> None:
        result = execute_tool_call("read_run_sheet", {"csv_text": "a,b\n1,2", "factors": self._factors()})
        assert "no column" in result["error"]
        result = execute_tool_call("write_run_sheet", {"runs": [{"NCO_OH": 1.0}], "factors": self._factors()})
        assert "no column for the factor" in result["error"]
