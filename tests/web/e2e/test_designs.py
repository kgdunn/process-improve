"""Making the run sheet from the plan: what the page sends, and how it shows what comes back.

Each design type the page offers is made from the plan; the run sheet must list exactly the
runs Python made, in their randomized order, and the summary must say what the design is. The
design the Design tab already made for the brief is taken as it is, not made again. A refusal reaches the
status line; the library's warnings are listed under the design.
"""

from __future__ import annotations

import pytest

from tests.web._support import ALL_DESIGNS, CORRELATED_RUNS, FACTORS, factors_named
from tests.web.e2e._page import (
    calls,
    candidates_done,
    choose,
    generate,
    headers,
    last_reply,
    practise,
    reveal,
    run_sheet,
    set_factors,
    settled,
    status,
    study_menu,
    type_limit,
)


@pytest.mark.parametrize("design_type", ALL_DESIGNS)
def test_each_design_reaches_the_run_sheet_as_python_made_it(blank_page, api, design_type):
    page = blank_page
    before = len(calls(page, "api_make_design"))
    generate(page, design_type=design_type)
    if len(calls(page, "api_make_design")) > before:
        request = calls(page, "api_make_design")[-1]["payload"]
        assert request["design_type"] == design_type
        assert request["factors"] == [{key: f[key] for key in ("name", "low", "high", "units")} for f in FACTORS]
        made = api.ok("api_make_design", request)  # the same request again: the design is seeded
    else:  # the design the Design tab picked for the brief, already made: taken as it is
        listed = last_reply(page, "api_candidates")["result"]["made"]
        made = next(m["design"] for m in listed if m["design_type"] == design_type)

    assert status(page) == (f"{made['n_runs']} runs generated.", "ok")
    assert headers(page) == made["columns"]
    sheet = run_sheet(page)
    assert len(sheet) == made["n_runs"]
    for shown, row in zip(sheet, made["rows"], strict=True):
        assert [float(v) for v in shown[:-1]] == pytest.approx(row[:-1], rel=1e-5), "numbers to six figures"
        assert shown[-1] == "", "no result yet"
    assert page.is_visible("#run-out")
    assert page.is_hidden("#run-empty")
    assert f'design_type="{design_type}"' in page.text_content("#py-design code")


def test_the_summary_says_what_the_design_is(blank_page, api):
    page = blank_page
    generate(page, design_type="fractional_factorial")
    made = api.ok("api_make_design", calls(page, "api_make_design")[-1]["payload"])
    summary = page.text_content("#design-summary p")
    centre = made["facts"]["center_runs"]
    assert summary == f"{made['n_runs']} runs, {centre} of them at the center of the ranges, in random run order."
    assert page.locator("#design-summary ul.facts li").all_text_contents() == made["facts"]["notes"]


def test_a_refused_design_says_why_in_the_status_line(page, api):
    """Three blocks of a two-level factorial is Python's to refuse: it splits into 2, 4, 8, ... blocks."""
    generate(page, design_type="full_factorial", n_blocks=3)
    request = calls(page, "api_make_design")[-1]["payload"]
    assert status(page) == (api.error("api_make_design", request), "error")
    assert page.is_visible("#demo-banner"), "the worked example stays"
    assert page.get_attribute("#workspace", "data-phase") == "plan", "the plan stays on show, to be changed"


def test_the_library_s_warnings_are_listed_under_the_design(page):
    """An even number of factors and no extra center run leave a DSD's staged analysis no error df."""
    set_factors(page, factors_named("A", "B", "C", "D", "E", "F"))
    generate(page, design_type="dsd", n_center_points=1)
    warnings = page.locator("#design-summary ul.warnings li").all_text_contents()
    assert any("degrees of freedom" in w for w in warnings)


def test_runs_outside_the_ranges_are_pointed_out(page):
    generate(page, design_type="ccd", alpha="rotatable")
    assert "Some runs of Temperature, Pressure, Flow lie outside the ranges you entered" in page.text_content(
        "#design-summary"
    )


def test_replicates_and_a_typed_axial_distance_reach_python(blank_page, api):
    page = blank_page
    set_factors(page, FACTORS[:2])
    generate(page, design_type="ccd", alpha="distance", alpha_value="1.4", n_replicates=2, n_center_points=3)
    request = calls(page, "api_make_design")[-1]["payload"]
    assert (request["alpha"], request["n_replicates"]) == (1.4, 2)
    made = api.ok("api_make_design", request)
    assert made["n_runs"] == 2 * (4 + 4) + 3, "the corners and axial runs twice, the center runs once"
    assert status(page) == (f"{made['n_runs']} runs generated.", "ok")
    code = page.text_content("#py-design code")
    assert "alpha=1.4" in code
    assert "n_replicates=2" in code


def test_a_categorical_factor_s_labels_reach_the_run_sheet_and_the_analysis(blank_page):
    page = blank_page
    set_factors(page, [*FACTORS[:2], {"name": "Supplier", "low": "old", "high": "new", "units": ""}])
    generate(page, design_type="full_factorial", n_center_points=2)
    request = calls(page, "api_make_design")[-1]["payload"]
    assert request["factors"][2] == {
        "name": "Supplier",
        "type": "categorical",
        "levels": ["old", "new"],
        "low": "old",
        "high": "new",
        "units": "",
    }
    supplier = headers(page).index("Supplier")
    assert {row[supplier] for row in run_sheet(page)} == {"old", "new"}
    assert page.is_hidden("#design-stale"), "the labels the form holds are the design's"
    assert 'Factor(name="Supplier", type="categorical", levels=["old", "new"])' in page.text_content("#py-design code")
    practise(page)
    terms = page.locator("#analysis table").first.locator("tbody tr td:first-child").all_text_contents()
    assert "Supplier" in terms
    assert '"Supplier": runs["Supplier"].map({"old": -1.0, "new": 1.0}),' in page.text_content("#py-analyse code")


def test_the_design_plan_picked_is_taken_as_made_and_its_settings_make_another(blank_page):
    """The run sheet of a design the Design tab made and scored is that design; a changed setting makes it again."""
    page = blank_page
    picked = page.get_attribute('#candidates tbody tr[aria-selected="true"]', "data-design")
    generate(page)
    assert calls(page, "api_make_design") == [], "Design made it already"
    listed = last_reply(page, "api_candidates")["result"]["made"]
    rows = next(m["design"]["rows"] for m in listed if m["design_type"] == picked)
    assert [r[:-1] for r in run_sheet(page)] == [[f"{v:g}" for v in r[:-1]] for r in rows]
    choose(page, n_replicates=2)
    reveal(page, "#generate")
    page.click("#generate")
    page.wait_for_function("window.__pi.count('api_make_design') === 1 && window.__pi.idle()")
    assert calls(page, "api_make_design")[0]["payload"]["n_replicates"] == 2


# --------------------------------------------------------------------------- the designs chosen by name
def test_an_omars_design_opens_four_runs_above_a_screening_design_and_says_what_it_takes(blank_page):
    page = blank_page
    choose(page, design_type="omars")
    assert page.input_value("#budget") == "13", "the smallest definitive screening design in three factors has nine"
    assert page.text_content("#budget-hint") == (
        "The smallest definitive screening design has 9 runs here. An OMARS design has an odd number: the largest "
        "within the number you give is made, from 11."
    )
    generate(page, design_type="omars", budget=16)
    assert calls(page, "api_make_design")[-1]["payload"]["budget"] == 16
    assert "15 runs" in page.text_content("#design-summary"), "the largest odd number of runs within 16"


def test_a_sobol_design_is_made_practised_on_and_analysed(blank_page):
    page = blank_page
    generate(page, design_type="sobol", budget=16)
    assert "The 16 runs follow a Sobol sequence" in page.text_content("#design-summary")
    practise(page)
    reveal(page, "#analysis")
    assert page.locator("#findings li").count() > 0


def test_an_a_optimal_design_keeps_its_runs_inside_the_limits(blank_page):
    page = blank_page
    type_limit(page, "T + 25 * P <= 250")
    candidates_done(page)
    option = page.locator('#design-type option[value="a_optimal"]')
    assert not option.evaluate("(o) => o.disabled"), "an optimal design takes limits on the settings"
    generate(page, design_type="a_optimal")
    assert "Every run is inside your limits on the settings." in page.text_content("#design-summary")


# --------------------------------------------------------------------------- the correlation map of the study's runs
def open_the_map(page) -> None:
    """Open "Which terms these runs tell apart" under the design, and wait for its words."""
    reveal(page, "#correlation")
    page.click("#correlation > summary")
    page.wait_for_function(
        "document.querySelector('#correlation-words p') "
        "&& !document.querySelector('#correlation-words p').textContent.startsWith('Reading')"
    )


def test_the_map_of_a_fraction_says_which_main_effects_are_aliased_and_draws_them(blank_page):
    page = blank_page
    generate(page, design_type="fractional_factorial", resolution=3, n_center_points=0)
    assert page.evaluate("window.__pi.count('api_correlations')") == 0, "Python is asked when the reader opens it"
    open_the_map(page)
    said = page.locator("#correlation-words p").all_text_contents()
    assert said[0] == "T is aliased with P·F, which the model leaves out (|r| = 1): an effect of P·F shows as T's."
    assert len(said) == 3
    rows = page.locator("#correlation-pairs tbody tr")
    assert rows.count() == 3
    assert rows.first.locator("td").all_text_contents() == ["T", "P·F", "1.00", "left out of the model"]
    page.wait_for_selector("#correlation-plot.js-plotly-plot")
    labels = page.locator("#correlation-plot").evaluate("(plot) => plot.data[0].x")
    assert labels[:3] == ["T", "P", "F"]
    assert "T·P" in labels


def test_the_map_gives_each_correlation_its_sign_from_minus_one_to_one_with_a_key(blank_page):
    """Blue for two terms that move opposite ways, red for two that move together, near white for neither."""
    page = blank_page
    generate(page, design_type="dsd", n_center_points=1)
    open_the_map(page)
    page.wait_for_selector("#correlation-plot.js-plotly-plot")
    trace = page.locator("#correlation-plot").evaluate(
        """(plot) => { const [t] = plot.data;
          const values = t.z.flat().filter((v) => v !== null);
          const ends = [0, 4, 8].map((at) => t.colorscale[at][1]);
          return { range: [t.zmin, t.zmax], values, ends, key: [t.showscale, t.colorbar.ticktext] }; }"""
    )
    assert trace["range"] == [-1, 1]
    assert min(trace["values"]) < -0.3, (
        "a definitive screening design has squares and interactions that move opposite ways"
    )
    assert max(trace["values"]) == 1
    assert trace["ends"] == ["#001261", "#ece5e0", "#590008"], "vik: blue, near white, red"
    assert trace["key"] == [True, ["-1", "0", "+1"]]
    # The pairs the words list are judged by the size of the correlation, whatever its sign.
    sizes = [float(row) for row in page.locator("#correlation-pairs tbody tr td:nth-child(3)").all_text_contents()]
    assert sizes == sorted(sizes, reverse=True)
    assert all(size > 0 for size in sizes)


def test_a_run_marked_as_failed_leaves_the_open_map(blank_page):
    """Of the half-fraction's four runs three are left, over which T, P and F move together, 0.5 each pair."""
    page = blank_page
    generate(page, design_type="fractional_factorial", resolution=3, n_center_points=0)
    open_the_map(page)
    rows = page.locator("#correlation-pairs tbody tr")
    in_the_model = rows.filter(has_text="in the model too")
    assert in_the_model.count() == 0
    page.click("#go-run")
    page.click("#bench > summary")
    page.check("#bench-failed")
    page.wait_for_function("window.__pi.count('api_correlations') === 2 && window.__pi.idle()")
    assert [row.split("\t")[2] for row in in_the_model.all_inner_texts()] == ["0.50"] * 3


def test_the_map_follows_the_design_while_it_is_open_and_is_asked_for_once_a_design(blank_page):
    page = blank_page
    generate(page, design_type="fractional_factorial", resolution=3, n_center_points=0)
    open_the_map(page)
    generate(page, design_type="full_factorial")
    page.wait_for_function("window.__pi.count('api_correlations') === 2 && window.__pi.idle()")
    clear = "Over these runs no term of the model moves with another, or with a term the model leaves out"
    assert page.locator("#correlation-words p").all_text_contents() == [f"{clear}, as far as |r| = 0.3."]
    assert page.locator("#correlation-pairs tr").count() == 0
    page.click("#correlation > summary")
    page.click("#correlation > summary")
    assert page.evaluate("window.__pi.count('api_correlations')") == 2, "the same runs are not read again"


def test_a_table_of_the_reader_s_own_shows_which_factors_moved_together(fresh_page):
    """Where the map earns its place: runs nobody designed, whose factors moved as the process did."""
    page = fresh_page
    study_menu(page, "#import-data")
    table = "A,B,C,y\n" + "".join(f"{a},{b},{c},{10 + a + c}\n" for a, b, c in CORRELATED_RUNS)
    page.fill("#import-text", table)
    page.click("#import-read")
    page.wait_for_function("!document.querySelector('#import-columns').hidden")
    page.click("#import-open")
    page.wait_for_function("document.querySelector('#workspace').dataset.phase === 'learn'")
    settled(page)
    open_the_map(page)
    assert (
        page.locator("#correlation-words p")
        .first.text_content()
        .startswith("A and B move together over these runs (|r| = 0.94), so each is known less precisely")
    )


def test_a_mixture_has_no_map_of_its_terms(fresh_page):
    page = fresh_page
    set_factors(page, [{"name": name} for name in ("Water", "Oil", "Wax")])
    generate(page, design_type="simplex_lattice")
    assert page.locator("#correlation").is_hidden(), "its components sum to one, and move together by design"
