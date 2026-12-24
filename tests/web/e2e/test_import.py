"""A table of the reader's own in the page: pasted or chosen as a file, its columns checked, and opened as a study.

The study is one of runs as given, so Run lists the table's runs with their results and Learn analyzes them.
"""

from __future__ import annotations

import pytest

from tests.web.api.test_import_whole_plots import paper_table
from tests.web.e2e._page import calls, generate, headers, reveal, set_levels, settled, status, study_menu

DESIGNED = "Temp (degC),Pressure (bar),Catalyst,Yield (%)\n" + "".join(
    f"{t},{p},{c},{60 + 0.1 * (t - 175) - 3 * (p - 2) + (2 if c == 'B' else 0) + 0.3 * (i % 5)}\n"
    for i, (t, p, c) in enumerate([(t, p, c) for t in (150, 200) for p in (1, 3) for c in "AB"] * 2)
)


def paste(page, text: str) -> None:
    """Open the dialog, paste a table and have it read."""
    study_menu(page, "#import-data")
    page.fill("#import-text", text)
    page.click("#import-read")
    page.wait_for_function(
        "!document.querySelector('#import-columns').hidden"
        " || document.querySelector('#import-status').classList.contains('error')"
    )


def column(page, heading: str):
    """Return the line of the list for one column of the table."""
    return page.locator(f'#import-rows tr[data-column="{heading}"]')


def test_a_pasted_table_is_read_and_its_columns_guessed(fresh_page):
    page = fresh_page
    paste(page, DESIGNED)
    assert page.text_content("#import-status") == (
        "Read 16 runs in 4 columns. Check what each column is, then open the study."
    )
    roles = page.locator("#import-rows select").evaluate_all("(boxes) => boxes.map((b) => b.value)")
    assert roles == ["factor", "factor", "factor", "response"]
    temp = column(page, "Temp (degC)")
    assert temp.locator(".import-holds").text_content() == "numbers, 150 to 200, at 2 settings"
    assert temp.locator('input[type="text"]').first.input_value() == "Temp"
    assert column(page, "Catalyst").locator(".import-range").is_hidden(), "a categorical factor's levels are its labels"
    assert page.is_enabled("#import-open")


def test_a_design_exported_from_minitab_is_named_and_its_own_columns_left_out(fresh_page):
    page = fresh_page
    runs = [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0), (0, 0)]
    paste(
        page,
        "StdOrder,RunOrder,CenterPt,Blocks,T,P,Y\n"
        + "".join(
            f"{i + 1},{6 - i},{int(t == 0)},1,{175 + 25 * t},{2 + p},{60 + 3 * t + 0.2 * i}\n"
            for i, (t, p) in enumerate(runs)
        ),
    )
    assert page.text_content("#import-status") == (
        "Read 6 runs in 7 columns exported from Minitab; its own StdOrder and CenterPt columns are left"
        " out. Check what each column is, then open the study."
    )
    assert column(page, "CenterPt").locator("select").input_value() == "ignore"
    assert column(page, "RunOrder").locator("select").input_value() == "order"
    assert column(page, "RunOrder").locator(".import-check").is_hidden()
    column(page, "RunOrder").locator("select").select_option("ignore")
    check = column(page, "RunOrder").locator(".import-check")
    assert check.text_content().startswith('If this is the order the runs were made in, choose "The run order"')
    assert "todo" in check.get_attribute("class").split(), "a step to take, in ochre"
    column(page, "RunOrder").locator("select").select_option("order")
    assert check.is_hidden()
    assert page.is_enabled("#import-open")


def test_the_table_opens_as_a_study_with_its_results_and_learn_analyses_it(fresh_page):
    page = fresh_page
    paste(page, DESIGNED)
    page.fill("#import-title", "Trials in March")
    page.click("#import-open")
    page.wait_for_function("document.querySelector('#workspace').dataset.phase === 'learn'")
    settled(page)
    assert not page.locator("#import-dialog").evaluate("(d) => d.open")
    assert page.text_content("#campaign-banner").startswith(
        "Opened your table as a study of 16 runs, taken as they are."
    )
    made = calls(page, "api_import_study")[-1]["payload"]
    assert made["title"] == "Trials in March"
    assert page.input_value("#design-type") == "given"
    assert page.locator("#findings li").first.text_content().startswith("Pressure matters most: ")
    assert "Trials in March" in page.text_content("#library"), "kept under Your studies"


def test_a_column_s_name_is_mended_before_the_study_opens(fresh_page):
    page = fresh_page
    paste(page, DESIGNED)
    name = column(page, "Temp (degC)").locator('input[type="text"]').first
    name.fill("Temp C")
    assert page.text_content("#import-problems").startswith("Temp C: a name is letters, digits and _")
    assert page.is_disabled("#import-open")
    name.fill("T")
    assert page.is_hidden("#import-problems")
    column(page, "Yield (%)").locator("select").select_option("ignore")
    assert page.text_content("#import-problems") == "Choose at least one column as a response."


def test_a_table_python_cannot_read_is_refused_in_a_sentence(fresh_page):
    page = fresh_page
    paste(page, "A,B,y\n1,2,3\n")
    assert page.text_content("#import-status") == "The table needs a line of headings and at least two runs below it."
    assert page.is_hidden("#import-columns")


def test_a_csv_file_is_read_as_a_pasted_table_is(fresh_page):
    page = fresh_page
    study_menu(page, "#import-data")
    page.set_input_files(
        "#import-file", {"name": "march trials.csv", "mimeType": "text/csv", "buffer": DESIGNED.encode()}
    )
    page.wait_for_function("!document.querySelector('#import-columns').hidden")
    assert page.input_value("#import-title") == "march trials", "the file's name names the study"
    assert page.locator("#import-rows tr").count() == 4


def test_a_split_plot_experiment_run_elsewhere_has_each_term_tested_against_its_own_spread(fresh_page):
    """Montgomery's paper (Section 14.4), its replicates the blocks and its batches of pulp the whole plots."""
    page = fresh_page
    paste(page, paper_table())
    assert column(page, "Block").locator("select").input_value() == "block"
    assert column(page, "Whole plot").locator("select").input_value() == "whole_plot"
    assert column(page, "Whole plot").locator("input").first.is_hidden(), "a whole plot needs no name"
    page.click("#import-open")
    page.wait_for_function("document.querySelector('#workspace').dataset.phase === 'learn'")
    settled(page)
    heading = page.get_by_role("heading", name="Each term, tested against the spread it meets")
    rows = heading.locator("xpath=following-sibling::*[1]").locator("tbody tr")
    method = rows.filter(has_text="Method").first.locator("td").all_text_contents()
    assert method == ["Method", "2", "4", "7.078", "0.0485", "Whole plots"]  # Table 14.19: 7.0781, 0.0485


def test_runs_made_in_whole_plots_keep_them_when_the_design_is_made_again(fresh_page):
    """A level added to a factor makes the runs as given again, with their blocks and their whole plots."""
    page = fresh_page
    paste(page, paper_table())
    page.click("#import-open")
    page.wait_for_function("document.querySelector('#workspace').dataset.phase === 'learn'")
    settled(page)
    reveal(page, "#factors")
    set_levels(page.locator("#factors tbody tr").nth(1), ["T200", "T225", "T250", "T275", "T300"])
    page.evaluate("document.activeElement.blur()")
    generate(page)
    assert status(page)[1] != "error", status(page)
    sent = calls(page, "api_make_design")[-1]["payload"]
    assert len(set(sent["whole_plots"])) == 9
    assert headers(page)[2:4] == ["Block", "Whole plot"]


def test_a_cell_that_can_be_read_two_ways_is_pointed_out_before_the_study_opens(fresh_page):
    """1,050 is 1050 in some spreadsheets and 1.05 in others: the list says which it was taken for."""
    page = fresh_page
    paste(page, "T\tP\ty\n150\t1\t950\n150\t3\t1,050\n200\t1\t1,120\n200\t3\t1,310\n")
    check = column(page, "y").locator(".import-check")
    assert check.text_content().startswith("Read with a decimal comma: 1,050 as 1.05; 1,120 as 1.12; 1,310 as 1.31.")
    assert "todo" in check.get_attribute("class").split(), "a step to take, in ochre"
    assert column(page, "T").locator(".import-check").is_hidden()
    assert page.is_enabled("#import-open"), "it may be right as it is"
    paste_again = "T\tP\ty\n150\t1\t950.5\n150\t3\t1,050\n200\t1\t1,120\n200\t3\t1,310\n"
    page.fill("#import-text", paste_again)
    page.click("#import-read")
    page.get_by_text("numbers, 950.5 to 1310, at 4 settings").wait_for()
    said = column(page, "y").locator(".import-check").text_content()
    assert said.startswith(
        "Read with a comma between the thousands, as the numbers of this column show a decimal point"
    )


def test_two_long_block_numbers_stay_two_blocks_through_the_page(fresh_page):
    """The page holds a number of 17 digits as the nearest one it can: the digits travel beside it."""
    page = fresh_page
    runs = [(day, a, b) for day in (12345678901234567, 12345678901234568) for a in (1, 2) for b in (10, 20)]
    paste(
        page, "Block,A,B,y\n" + "".join(f"{day},{a},{b},{a + b / 10 + 0.3 * i}\n" for i, (day, a, b) in enumerate(runs))
    )
    assert column(page, "Block").locator("select").input_value() == "block"
    page.click("#import-open")
    page.wait_for_function("document.querySelector('#workspace').dataset.phase === 'learn'")
    settled(page)
    reveal(page, "#runs")
    assert headers(page)[2] == "Block"


@pytest.mark.parametrize(
    ("first", "title", "caption"),
    [
        ("1st", "Residuals in the order of the table", "The order the runs of the table were made in is not known"),
        ("1", "Residuals in the order the runs were made", "A drift or a step says something changed while"),
    ],
    ids=["not known", "known"],
)
def test_the_chart_by_run_claims_the_order_made_only_where_it_is_known(fresh_page, first, title, caption):
    page = fresh_page
    lines = DESIGNED.splitlines()
    paste(
        page,
        "\n".join([f"RunOrder,{lines[0]}", *(f"{first if i == 1 else i},{x}" for i, x in enumerate(lines[1:], 1))]),
    )
    page.click("#import-open")
    page.wait_for_function("document.querySelector('#workspace').dataset.phase === 'learn'")
    settled(page)
    page.locator("#more-charts summary").click()
    card = page.locator("figure[data-chart=residuals_order]")
    card.locator(".js-plotly-plot").wait_for()
    assert card.locator("h3").text_content() == title
    assert card.locator("figcaption").text_content().startswith(caption)
    words = "in the order of the table" if first == "1st" else "in the order made"
    assert card.locator(".plot").evaluate("(p) => p.layout.xaxis.title.text") == f"Run, {words}"
    reveal(page, "#factors")
    set_levels(page.locator("#factors tbody tr").nth(2), ["A", "B", "C"])
    page.evaluate("document.activeElement.blur()")
    generate(page)
    assert calls(page, "api_make_design")[-1]["payload"].get("order_unknown", False) is (first == "1st")
