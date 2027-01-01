"""The multivariate page in Chromium, its Python answered natively by ``web/mva/bootstrap.py``.

The building blocks together, as a reader uses them: open the LDPE data, lasso the upset batches
on the score plot, exclude them and see them projected, hollow, through the refitted model; ask
why they differ; refine the table with a recipe step; and save and reopen the project.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from process_improve.multivariate import PCA
from process_improve.workbench import Project, Recipe, SourceFile, Variant
from process_improve.workbench.recipe import SetIndex, Step
from tests.web._browser import close
from tests.web._support import ROOT, WEB, load_module

if TYPE_CHECKING:
    from collections.abc import Iterator

UPSET = ["52", "53", "54"]
LDPE = ROOT / "src" / "process_improve" / "datasets" / "multivariate" / "LDPE" / "LDPE.csv"


@pytest.fixture
def page(chromium: Any, site: str, plotly_js: tuple[str, bytes]) -> Iterator[Any]:  # noqa: ANN401 - a Playwright Page
    """Open the page with its Python answered here, Plotly.js served locally, and nothing else reachable."""
    glue = load_module("mva_bootstrap_e2e", WEB / "mva" / "bootstrap.py")
    context = chromium.new_context(accept_downloads=True)
    context.route(
        re.compile(r".*"), lambda route: route.continue_() if route.request.url.startswith(site) else route.abort()
    )
    context.route(
        re.compile(r"/plotly\.min\.js$"), lambda route: route.fulfill(body=plotly_js[1], content_type="text/javascript")
    )
    opened = context.new_page()
    errors: list[str] = []
    opened.on("pageerror", lambda error: errors.append(str(error)))
    opened.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)

    def answer(fn: str, payload: str) -> str:
        entry = getattr(glue, fn, None) if re.fullmatch(r"api_[a-z_]+", fn) else None
        if not callable(entry):
            return json.dumps({"ok": False, "error": f"{fn} is not an entry point"})
        return entry(payload)

    opened.expose_function("__mvaNative", answer)
    opened.goto(f"{site}mva/index.html")
    yield opened
    close(context)
    # A request the page made for a missing file is the manifest's 404, which the page expects.
    assert [e for e in errors if "404" not in e] == [], errors


def ready(page: Any) -> None:  # noqa: ANN401
    page.wait_for_function("document.getElementById('status').dataset.state === 'ok'")


def open_ldpe(page: Any) -> None:  # noqa: ANN401
    page.click("#open-example")
    page.wait_for_function("document.getElementById('scores').data?.length > 0")
    ready(page)


def traces(page: Any, div: str) -> list[dict]:  # noqa: ANN401
    return page.evaluate(
        f"""Array.from(document.getElementById({div!r}).data, (t) => ({{
            name: t.name, ids: t.customdata ?? [], symbols: t.marker?.symbol ?? null, opacity: t.marker?.opacity ?? null
        }}))"""
    )


@pytest.mark.dataset
def test_opening_the_example_draws_the_table_and_every_linked_view(page) -> None:
    open_ldpe(page)
    assert "54 rows fitted, 0 excluded" in page.text_content("#model-summary")
    assert traces(page, "scores")[0]["ids"][:2] == ["1", "2"]
    assert page.evaluate("document.getElementById('scores').layout.xaxis.title.text").startswith("t1 [")
    painted = page.evaluate(
        """(() => { const c = document.querySelector('#table canvas');
                    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                    return d.some((v, i) => i % 4 === 3 && v > 0); })()"""
    )
    assert painted, "the table's canvas is drawn"


@pytest.mark.dataset
def test_a_lasso_on_the_score_plot_selects_the_rows_everywhere(page) -> None:
    open_ldpe(page)
    page.evaluate(
        "ids => document.getElementById('scores')"
        ".emit('plotly_selected', {points: ids.map((id) => ({customdata: id}))})",
        UPSET,
    )
    page.wait_for_function("window.__mva.store.selected('rows').size === 3")
    assert page.text_content("#selection-count") == "3 rows and 0 columns selected"
    page.wait_for_function("document.getElementById('spe').data[1].customdata.length === 3")
    faded = traces(page, "scores")[0]["opacity"]
    assert faded[0] < 1, "the rows not selected fade on the score plot"


@pytest.mark.dataset
def test_excluded_rows_are_refitted_out_and_drawn_hollow_where_the_model_projects_them(page) -> None:
    open_ldpe(page)
    page.evaluate("ids => window.__mva.store.select('rows', ids)", UPSET)
    page.click("#exclude")
    page.wait_for_function(
        "document.getElementById('model-summary').textContent.includes('51 rows fitted, 3 excluded')"
    )
    page.wait_for_function("document.getElementById('scores').data.some((t) => t.name === 'Excluded, projected')")
    projected = next(t for t in traces(page, "scores") if t["name"] == "Excluded, projected")
    assert projected["ids"] == UPSET
    assert all(symbol.endswith("-open") for symbol in projected["symbols"])
    # The charts redraw on the next animation frame: wait for the SPE chart to draw batch 54 hollow.
    page.wait_for_function("document.getElementById('spe').data[0].marker.symbol.at(-1) === 'circle-open'")
    spe = page.evaluate("document.getElementById('spe').data[0].y.at(-1)")
    assert spe == page.evaluate("window.__mva.state.fit.SPE.at(-1)")
    limit = page.evaluate("window.__mva.state.fit.limits['0.95'].SPE")
    assert spe > limit, "batch 54, projected, is beyond the SPE limit of the model that never saw it"
    page.click("#include")
    page.wait_for_function("document.getElementById('model-summary').textContent.includes('54 rows fitted')")


@pytest.mark.dataset
def test_cross_validation_runs_when_asked_and_a_bar_sets_the_number_of_components(page) -> None:
    open_ldpe(page)
    assert page.is_hidden("#cv-panel"), "cross-validation fits the model many times, so it waits to be asked"
    page.click("#cross-validate")
    page.wait_for_function("document.getElementById('cv').data?.length === 2")
    ready(page)
    assert page.text_content("#cv-sentence").startswith("Recommended: ")
    assert "PCA.select_n_components(X.loc[included], random_state=0)" in page.text_content("#code")

    # The R² bar of five components: a click on it refits with five, and the chart outlines it.
    # Plotly takes the click on its drag layer, above the bars, as a reader's click; hence force.
    page.locator("#cv .trace.bars").first.locator(".point").nth(4).click(force=True)
    page.wait_for_function("window.__mva.state.fit.scores.length === 5")
    assert page.input_value("#components") == "5"
    page.wait_for_function("document.getElementById('cv').data[0].marker.line.width[4] === 2")
    assert not page.text_content("#cv-sentence").startswith("The model has changed")

    # Excluding rows changes the model: the cross-validation is marked stale, not run again.
    page.evaluate("ids => window.__mva.store.select('rows', ids)", UPSET)
    page.click("#exclude")
    page.wait_for_function("document.getElementById('cv-sentence').textContent.startsWith('The model has changed')")
    assert page.evaluate("document.getElementById('cv').data[1].marker.opacity") < 1
    assert "select_n_components" not in page.text_content("#code")


@pytest.mark.dataset
def test_on_noise_the_page_says_that_no_component_is_supported(page) -> None:
    """The statement stands first and alone: no recommendation beside it, on the chart or off, and no fit "warned"."""
    noise = pd.DataFrame(np.random.default_rng(1).normal(size=(24, 5)), columns=list("abcde")).to_csv(index=False)
    page.set_input_files("#open-file", {"name": "noise.csv", "mimeType": "text/csv", "buffer": noise.encode()})
    ready(page)
    page.click("#cross-validate")
    page.wait_for_function("document.getElementById('cv').data?.length === 2")
    sentence = page.text_content("#cv-sentence")
    assert sentence.startswith("Cross-validation supports no component")
    assert "Recommended" not in sentence
    assert "supports no component" not in page.text_content("#cv-notes")
    assert page.evaluate("document.getElementById('cv').layout.annotations.length") == 0


def test_why_are_these_rows_different_ranks_the_variables_with_their_evidence(page) -> None:
    open_ldpe(page)
    page.evaluate("cols => window.__mva.store.select('cols', cols)", ["Conv", "Mn", "Mw", "LCB", "SCB"])
    page.click("#use-y")  # the quality variables are Y: PCA models the 14 process variables
    page.wait_for_function("window.__mva.state.fit.variables.length === 14")
    ready(page)
    page.evaluate("ids => window.__mva.store.select('rows', ids)", ["48", "49", "50", "51", *UPSET])
    page.click("#explain")
    page.wait_for_selector("#explanation:not([hidden])")
    page.wait_for_function("document.querySelectorAll('#evidence > div .main-svg').length > 0")
    assert page.text_content("#summary tr:nth-child(2) td:first-child") == "z2"
    assert "z2 contributes most" in page.text_content("#explanation-sentence")
    assert len(page.query_selector_all("#evidence > div")) == 3
    bars = traces(page, "contributions")[0]["ids"]
    assert bars[0] == "z2"


@pytest.mark.dataset
def test_the_table_answers_the_keyboard_and_reads_the_cell_out(page) -> None:
    open_ldpe(page)
    page.focus("#table")
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Space")
    assert page.evaluate("[...window.__mva.store.selected('rows')]") == ["2"]
    assert page.text_content("#table .visually-hidden").startswith("Row 2, Tin: ")


@pytest.mark.dataset
def test_a_recipe_step_refines_the_table_and_writes_its_python(page) -> None:
    open_ldpe(page)
    page.fill("#new-name", "dT1")
    page.fill("#new-expression", "Tout1 - Tin")
    page.click("#add-column")
    page.wait_for_function("document.querySelectorAll('#steps li').length === 1")
    ready(page)
    assert page.text_content("#steps li") == "Add the column dT1 = Tout1 - Tin"
    assert 'df["dT1"] = (df["Tout1"] - df["Tin"])' in page.text_content("#code")
    page.wait_for_function("document.getElementById('loadings').data[0].customdata.includes('dT1')")


@pytest.mark.dataset
def test_a_saved_project_opens_again_with_its_exclusions_and_sets(page, tmp_path) -> None:
    open_ldpe(page)
    page.evaluate("ids => { window.__mva.store.saveSet('Upset', ids); window.__mva.store.exclude(ids); }", UPSET)
    page.wait_for_function("document.getElementById('model-summary').textContent.includes('3 excluded')")
    ready(page)
    with page.expect_download() as download:
        page.click("#save-project")
    path = Path(tmp_path / "ldpe.mvproj")
    download.value.save_as(path)
    page.reload()
    page.set_input_files("#open-project", str(path))
    page.wait_for_function("document.getElementById('model-summary').textContent.includes('3 excluded')")
    ready(page)
    assert page.text_content("#sets button").endswith("Upset (3)")


# ---------------------------------------------------------------------------
# What belongs to a file, or to a model, goes with it (WEB3B-06, WEB3B-08)
# ---------------------------------------------------------------------------


def table_of(seed: int, rows: int = 25) -> pd.DataFrame:
    """Return a table of two latent variables and noise, its rows numbered 0, 1, 2, ... as most files have them."""
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(rows, 2)) * [3.0, 1.5]
    values = scores @ rng.normal(size=(2, 5)) + 0.5 * rng.normal(size=(rows, 5))
    return pd.DataFrame(values, columns=list("abcde"))


def open_table(page: Any, name: str, table: pd.DataFrame) -> None:  # noqa: ANN401
    """Open a table as a CSV file and wait for the fit of it."""
    content = table.to_csv(index=False).encode()
    page.set_input_files("#open-file", {"name": name, "mimeType": "text/csv", "buffer": content})
    page.wait_for_function(
        "name => window.__mva.state.recipe?.source.name === name && window.__mva.state.fit", arg=name
    )
    ready(page)


def project_of(
    table: pd.DataFrame | bytes,
    *variants: Variant,
    steps: tuple[Step, ...] = (),
    options: dict | None = None,
    **selections: list,
) -> dict:
    """Return a project file that Python wrote, not the page, as the file input takes it."""
    content = table if isinstance(table, bytes) else table.to_csv(index=False).encode()
    source = SourceFile.of("project.csv", content, **(options or {}))
    project = Project(Recipe(source, steps), content, variants, selections)
    return {"name": "project.mvproj", "mimeType": "application/zip", "buffer": project.to_bytes()}


def open_project(page: Any, project: dict) -> None:  # noqa: ANN401
    opened = page.evaluate("window.__mva.state.opened")
    page.set_input_files("#open-project", project)
    page.wait_for_function("n => window.__mva.state.opened > n && window.__mva.state.fit", arg=opened)
    ready(page)


def held(page: Any) -> dict:  # noqa: ANN401
    """Return what the page holds for the reader: the excluded rows and the saved sets."""
    kept = page.evaluate("window.__mva.store.toJSON()")
    return {"excluded": kept["excluded"], "sets": kept["selections"]}


def leave_marks(page: Any) -> None:  # noqa: ANN401
    """Exclude three rows, save two as a set, and ask why the three are different."""
    page.evaluate("() => { const { store } = window.__mva; store.select('rows', ['0', '1', '2']); }")
    page.click("#exclude")
    page.wait_for_function("document.getElementById('model-summary').textContent.includes('3 excluded')")
    ready(page)
    page.evaluate("window.__mva.store.saveSet('bad', ['0', '1'])")
    page.click("#explain")
    page.wait_for_selector("#explanation:not([hidden])")
    ready(page)


def test_another_file_with_the_same_row_ids_starts_with_nothing_of_the_first(page) -> None:
    open_table(page, "one.csv", table_of(1))
    leave_marks(page)
    page.evaluate("window.__mva.store.select('cols', ['e'])")
    page.click("#use-y")
    page.wait_for_function("window.__mva.state.fit.variables.length === 4")
    page.fill("#components", "2")
    page.dispatch_event("#components", "change")
    page.wait_for_function("window.__mva.state.fit.scores.length === 2")
    ready(page)

    open_table(page, "two.csv", table_of(2))
    assert held(page) == {"excluded": [], "sets": {}}
    assert page.text_content("#sets") == ""
    assert page.is_hidden("#explanation")
    assert "25 rows fitted, 0 excluded" in page.text_content("#model-summary")
    assert page.evaluate("window.__mva.state.fit.excluded") == []
    assert page.evaluate("window.__mva.state.fit.variables") == list("abcde"), "e is a Y of the first file only"
    assert (page.input_value("#kind"), page.input_value("#components")) == ("PCA", "3")


def test_a_project_shows_its_own_exclusions_and_sets_and_nobody_else_s(page) -> None:
    open_table(page, "one.csv", table_of(1))
    leave_marks(page)
    open_project(page, project_of(table_of(1), Variant("PCA", 2)))
    assert held(page) == {"excluded": [], "sets": {}}
    assert "25 rows fitted, 0 excluded" in page.text_content("#model-summary")
    assert page.is_hidden("#explanation")

    leave_marks(page)
    open_project(page, project_of(table_of(1), Variant("PCA", 2, excluded=(7, 8)), late=[20, 21]))
    assert held(page) == {"excluded": ["7", "8"], "sets": {"late": ["20", "21"]}}
    assert "23 rows fitted, 2 excluded" in page.text_content("#model-summary")


def test_opening_a_project_says_only_what_is_gone(page, tmp_path) -> None:
    open_table(page, "one.csv", table_of(1))
    leave_marks(page)
    before = held(page)
    save_project(page, tmp_path / "own.mvproj")
    page.set_input_files("#open-project", str(tmp_path / "own.mvproj"))
    page.wait_for_function("window.__mva.state.project !== null && window.__mva.state.fit")
    ready(page)
    assert held(page) == before == {"excluded": ["0", "1", "2"], "sets": {"bad": ["0", "1"]}}
    assert page.text_content("#rows-note") == ""
    assert page.is_hidden("#rows-note")

    # Two of the three exclusions, one of the set's two rows: one of each is gone.
    open_project(page, project_of(table_of(1), Variant("PCA", 2, excluded=(1, 2, 9)), bad=[1]))
    assert page.text_content("#rows-note") == (
        'Not kept from the table before: 1 excluded row, 1 row of the set "bad". '
        "Opening the project replaced what was there."
    )
    # None at all: the three on the page now, and the set.
    open_project(page, project_of(table_of(1), Variant("PCA", 1)))
    assert page.text_content("#rows-note").startswith(
        'Not kept from the table before: 3 excluded rows, the set "bad". Opening'
    )


def test_a_project_that_reads_the_file_otherwise_replaces_the_exclusions_and_claims_no_loss(page) -> None:
    """The same bytes with the separator written out: the same rows are excluded, which the page cannot tell."""
    table = table_of(1).assign(number=range(25))
    open_table(page, "one.csv", table)
    leave_marks(page)
    open_project(page, project_of(table, Variant("PCA", 2, excluded=(0, 1, 2)), options={"sep": ","}, bad=[0, 1]))
    assert excluded_values(page, "number") == [0, 1, 2]
    assert page.text_content("#rows-note") == (
        'The project\'s own exclusions and sets replaced those of the table before: 3 excluded rows, the set "bad".'
    )
    # One that brings none leaves none, and that is what it says.
    open_table(page, "one.csv", table)
    leave_marks(page)
    open_project(page, project_of(table, Variant("PCA", 2), options={"sep": ","}))
    assert held(page) == {"excluded": [], "sets": {}}
    assert page.text_content("#rows-note").startswith('Not kept from the table before: 3 excluded rows, the set "bad".')


def test_the_same_file_and_a_recipe_step_keep_what_the_reader_chose(page) -> None:
    open_table(page, "one.csv", table_of(1))
    leave_marks(page)
    open_table(page, "copy.csv", table_of(1))  # the same content under another name
    assert held(page) == {"excluded": ["0", "1", "2"], "sets": {"bad": ["0", "1"]}}
    page.fill("#filter", "a < 1000")
    page.click("#add-filter")
    page.wait_for_function("document.querySelectorAll('#steps li').length === 1")
    ready(page)
    assert held(page) == {"excluded": ["0", "1", "2"], "sets": {"bad": ["0", "1"]}}
    assert "22 rows fitted, 3 excluded" in page.text_content("#model-summary")


def excluded_values(page: Any, column: str) -> list:  # noqa: ANN401
    """Return a column's values in the excluded rows: which rows those are, whatever their ids."""
    return page.evaluate(
        """(name) => { const { state, store } = window.__mva;
                       const { values } = state.table.columns.find((c) => c.id === name);
                       return values.filter((_, i) => store.isExcluded(state.table.rowIds[i])); }""",
        column,
    )


@pytest.mark.dataset
@pytest.mark.parametrize("then", ["file", "example"])
def test_the_same_file_read_in_another_way_excludes_no_other_rows(page, then) -> None:
    """A project that numbers the LDPE rows from 0 calls batches 52 to 54 rows 51 to 53: other batches here."""
    content = LDPE.read_bytes()
    rows = (51, 52, 53)
    open_project(page, project_of(content, Variant("PCA", 2, excluded=rows), upset=list(rows)))
    assert "51 rows fitted, 3 excluded" in page.text_content("#model-summary")
    upset = pd.read_csv(LDPE, index_col=0).loc[[52, 53, 54], "Tin"].tolist()
    assert excluded_values(page, "Tin") == upset
    if then == "example":
        page.click("#open-example")
    else:
        page.set_input_files("#open-file", {"name": "LDPE.csv", "mimeType": "text/csv", "buffer": content})
    page.wait_for_function("window.__mva.state.recipe.source.options.index_col === 0 && window.__mva.state.fit")
    ready(page)
    assert held(page) == {"excluded": [], "sets": {}}
    assert "54 rows fitted, 0 excluded" in page.text_content("#model-summary")
    assert page.text_content("#rows-note") == (
        'Not kept from the table before: 3 excluded rows, the set "upset". '
        "The row ids of this table may name other rows."
    )

    # Read alike, the ids name the same batches: the example, then the file itself, keep them.
    page.evaluate("ids => window.__mva.store.exclude(ids)", UPSET)
    page.wait_for_function("window.__mva.state.fit.excluded.length === 3")
    page.set_input_files("#open-file", {"name": "same.csv", "mimeType": "text/csv", "buffer": content})
    page.wait_for_function("window.__mva.state.recipe.source.name === 'same.csv'")
    ready(page)
    assert excluded_values(page, "Tin") == upset
    assert page.is_hidden("#rows-note")


def test_undoing_the_step_that_set_the_row_ids_excludes_no_other_rows(page) -> None:
    table = table_of(1).assign(batch=range(1, 26))
    models = (
        Variant("PCA", 2, x_columns=tuple("abcde"), excluded=(1, 2), name="M"),
        Variant("PCA", 1, x_columns=("a", "b"), excluded=(3,), name="Q"),
    )
    open_project(page, project_of(table, *models, steps=(SetIndex("batch"),), late=[24, 25]))
    assert held(page) == {"excluded": ["1", "2"], "sets": {"late": ["24", "25"]}}
    page.click("#undo")
    page.wait_for_function("window.__mva.state.table.rowIds[0] === '0' && window.__mva.state.fit")
    ready(page)
    assert excluded_values(page, "batch") == [], "they were batches 1 and 2, which are rows 0 and 1 now"
    assert held(page) == {"excluded": [], "sets": {}}
    assert page.text_content("#rows-note") == (
        'Not kept from the table before: 2 excluded rows, the set "late", 1 excluded row of the model "Q". '
        "The row ids of this table may name other rows."
    )
    assert page.input_value("#components") == "2", "the model names columns, so it stays"
    assert page.evaluate("window.__mva.state.fit.variables") == [*"abcde", "batch"], "a column of numbers again"


@pytest.mark.parametrize("change", ["components", "kind", "excluded", "columns"])
def test_an_explanation_leaves_with_the_model_it_was_computed_from(page, change) -> None:
    open_table(page, "one.csv", table_of(1))
    page.evaluate("window.__mva.store.select('cols', ['e'])")
    page.click("#use-y")
    page.wait_for_function("window.__mva.state.fit.variables.length === 4")
    ready(page)
    leave_marks(page)
    if change == "components":
        page.fill("#components", "2")
        page.dispatch_event("#components", "change")
        page.wait_for_function("window.__mva.state.fit.scores.length === 2")
    elif change == "kind":
        page.select_option("#kind", "PLS")
        page.wait_for_function("document.getElementById('code').textContent.includes('PLS(')")
    elif change == "excluded":
        page.click("#include")
        page.wait_for_function("document.getElementById('model-summary').textContent.includes('0 excluded')")
    else:
        page.evaluate("window.__mva.store.select('cols', ['d'])")
        page.click("#drop-columns")
        page.wait_for_function("window.__mva.state.fit.variables.length === 3")
    ready(page)
    assert page.is_hidden("#explanation")


def test_charts_of_a_model_that_could_not_be_replaced_say_so_and_another_file_clears_them(page) -> None:
    open_table(page, "one.csv", table_of(1))
    page.select_option("#kind", "PLS")  # and no column is a Y yet
    page.wait_for_function("document.getElementById('status').dataset.state === 'error'")
    assert page.text_content("#model-summary").startswith("These charts show the model before the last change")
    text = b"name,grade\na,x\nb,y\nc,z\n"
    page.set_input_files("#open-file", {"name": "text.csv", "mimeType": "text/csv", "buffer": text})
    page.wait_for_function("window.__mva.state.recipe.source.name === 'text.csv'")
    page.wait_for_function("document.getElementById('status').dataset.state === 'error'")
    assert page.text_content("#model-summary") == ""
    assert not page.evaluate("document.getElementById('scores').data?.length > 0"), "the first file's scores are gone"


# ---------------------------------------------------------------------------
# A project's model is the one the page fits (WEB3B-07)
# ---------------------------------------------------------------------------


def r2x_of(x: pd.DataFrame, components: int) -> list[float]:
    """Return the fraction of X each component of a PCA explains, from a fit made here and not by the page."""
    scaled = (x - x.mean()) / x.std(ddof=1)
    model = PCA(n_components=components).fit(scaled)
    residual = [float((model.spe_.iloc[:, a] ** 2).sum()) for a in range(components)]
    cumulative = 1 - np.array(residual) / float((scaled**2).to_numpy().sum())
    return np.diff(cumulative, prepend=0.0).tolist()


@pytest.mark.dataset
@pytest.mark.parametrize(
    ("table", "columns"),
    [
        (pd.read_csv(LDPE, index_col=0), ["Tin", "Tmax1", "Tout1", "Press"]),
        (table_of(3), ["a", "b", "c"]),
    ],
    ids=["ldpe", "synthetic"],
)
def test_a_project_that_models_some_of_the_columns_is_fitted_on_those(page, table, columns) -> None:
    open_project(page, project_of(table, Variant("PCA", 2, x_columns=tuple(columns))))
    fitted = page.evaluate("window.__mva.state.fit")
    np.testing.assert_allclose(fitted["r2x"], r2x_of(table[columns], 2), atol=5e-4)
    percents = " + ".join(f"{100 * r:.1f}" for r in r2x_of(table[columns], 2))
    assert page.text_content("#model-summary").endswith(f"R²X {percents}%")
    title = f"The model uses {len(columns)} of {table.shape[1]} columns of numbers as X"
    assert page.text_content("#model-columns-title") == title
    listed = page.text_content("#model-columns-list")
    assert listed.startswith(f"X: {', '.join(columns)}. Left out of the model: ")
    # The reader can go back to every column, and a column made afterwards joins the model.
    page.click("#use-all-columns")
    page.wait_for_function("n => window.__mva.state.fit.variables.length === n", arg=table.shape[1])
    assert page.is_hidden("#use-all-columns")


def test_a_pls_project_keeps_its_own_x_and_y(page) -> None:
    table = table_of(3)
    stored = Variant("PLS", 1, x_columns=("a", "c"), y_columns=("e",))
    open_project(page, project_of(table, stored))
    np.testing.assert_allclose(page.evaluate("window.__mva.state.fit.r2x"), stored.fit(table).r2x(), atol=5e-4)
    assert page.text_content("#model-columns-title") == "The model uses 2 of 5 columns of numbers as X and 1 as Y"
    assert page.text_content("#model-columns-list") == "X: a, c. Y: e. Left out of the model: b, d."
    assert page.input_value("#kind") == "PLS"
    assert page.is_hidden("#project-note")


def save_project(page: Any, path: Path) -> Project:  # noqa: ANN401
    """Press "Save project" and read what it wrote with the package."""
    with page.expect_download() as download:
        page.click("#save-project")
    download.value.save_as(path)
    page.wait_for_function("document.getElementById('status').dataset.state !== 'busy'")
    return Project.load(path)


def test_a_project_of_two_models_says_which_is_shown_and_saves_both(page, tmp_path) -> None:
    models = (
        Variant("PCA", 2, x_columns=("a", "b", "c"), excluded=(4,), name="Three columns"),
        Variant("PLS", 1, x_columns=("a", "b"), y_columns=("d",), excluded=(5, 6), name="Quality"),
    )
    open_project(page, project_of(table_of(3), *models))
    note = page.text_content("#project-note")
    assert note.startswith('The project held 2 models and opened with the first, "Three columns" (PCA, 2 components).')
    assert '"Quality" (PLS, 1 component)' in note
    assert save_project(page, tmp_path / "both.mvproj").variants == models
    assert page.text_content("#status") == "Ready"

    # Without its Y column the second model cannot be fitted: the project is still saved, and the page says so.
    page.evaluate("window.__mva.store.select('cols', ['d'])")
    page.click("#drop-columns")
    page.wait_for_function("document.querySelectorAll('#steps li').length === 1")
    ready(page)
    assert [v.name for v in save_project(page, tmp_path / "one.mvproj").variants] == ["Three columns"]
    assert page.text_content("#status").startswith('Saved without the model "Quality", which this table cannot fit')


# ---------------------------------------------------------------------------
# A row is judged by the limit of its own kind (WEB3B-04)
# ---------------------------------------------------------------------------


def lines_of(page: Any, div: str) -> list[list]:  # noqa: ANN401
    """Return each limit line of a chart: where it is, its dash, and its label."""
    return page.evaluate(
        """(div) => { const { shapes, annotations } = document.getElementById(div).layout;
                      return shapes.map((s, k) => [s.y0, s.line.dash, annotations[k].text]); }""",
        div,
    )


def test_excluded_rows_have_limits_and_an_ellipse_of_their_own(page) -> None:
    open_table(page, "one.csv", table_of(1))
    limits = page.evaluate("window.__mva.state.fit.limits")
    pinned = [[limits[level]["T2"], "dash", label] for level, label in (("0.95", "95%"), ("0.99", "99%"))]
    assert lines_of(page, "t2") == pinned, "with every row fitted the chart is as it was"
    assert [t["name"] for t in traces(page, "scores")] == ["Fitted", "T² limit, 95%"]

    page.evaluate("window.__mva.store.select('rows', ['0', '1', '2'])")
    page.click("#exclude")
    page.wait_for_function("document.getElementById('t2').layout.shapes.length === 4")
    ready(page)
    limits = page.evaluate("window.__mva.state.fit.limits")
    for div, name in (("t2", "T2"), ("spe", "SPE")):
        assert lines_of(page, div) == [
            [limits["0.95"][name], "dash", "95%, fitted rows"],
            [limits["0.99"][name], "dash", "99%, fitted rows"],
            [limits["0.95"][f"{name} new rows"], "dot", "95%, excluded rows (hollow)"],
            [limits["0.99"][f"{name} new rows"], "dot", "99%, excluded rows (hollow)"],
        ]
        top = page.evaluate("(div) => document.getElementById(div)._fullLayout.yaxis.range[1]", div)
        assert top > limits["0.99"][f"{name} new rows"], "every line is inside the chart"
    names = [t["name"] for t in traces(page, "scores")]
    assert names[-2:] == ["T² limit, 95%, fitted rows", "T² limit, 95%, excluded rows (hollow)"]
    # The rows are still selected: the marks over them stay hollow, and the words under the chart are its description.
    assert set(traces(page, "t2")[1]["symbols"]) == {"circle-open"}
    for chart in ("scores", "spe", "t2"):
        note = page.get_attribute(f"#{chart}", "aria-describedby")
        assert "Hollow points are the rows left out of it" in page.text_content(f"#{note}")
        assert page.is_visible(f"#{note}")


# ---------------------------------------------------------------------------
# What an explanation says of the group (WEB3B-05, WEB3B-09)
# ---------------------------------------------------------------------------


def test_a_valve_that_opened_in_the_group_only_is_said_to_differ(page) -> None:
    open_table(page, "valve.csv", table_of(1).assign(valve=[0] * 20 + [1] * 5))
    page.evaluate("window.__mva.store.select('rows', ['20', '21', '22', '23', '24'])")
    page.click("#explain")
    page.wait_for_selector("#explanation:not([hidden])")
    ready(page)
    said = page.text_content("#explanation-sentence")
    assert "valve contributes most: its average is 1 above the rest's, in its own units." in said
    assert "not defined, because valve does not change in the other rows." in said
    row = page.evaluate("Array.from(document.querySelectorAll('#summary tr:nth-child(2) td'), (td) => td.textContent)")
    assert row == ["valve", "1.000", "0.000", "1.000", "not defined: no change in the rest"]


def test_one_row_to_compare_with_has_no_standard_deviation(page) -> None:
    table = table_of(1, rows=8)
    open_table(page, "few.csv", table)
    page.evaluate("window.__mva.store.select('rows', ['0', '1', '2', '3', '4', '5', '6'])")
    page.click("#explain")
    page.wait_for_selector("#explanation:not([hidden])")
    ready(page)
    assert "than the other 1 fitted row, on average" in page.text_content("#explanation-sentence")
    assert "because the other rows have one value of" in page.text_content("#explanation-sentence")
    cells = page.evaluate("Array.from(document.querySelectorAll('#summary td:last-child'), (td) => td.textContent)")
    assert set(cells) == {"not defined: too few values in the rest"}


@pytest.mark.slow
@pytest.mark.dataset
def test_the_variable_said_to_contribute_most_has_the_longest_bar(page) -> None:
    """On 200 groups of five LDPE batches; ranked over both components, the two differed for one in four."""
    open_ldpe(page)
    rng = np.random.default_rng(20261224)
    groups = [[str(i) for i in rng.choice(np.arange(1, 55), size=5, replace=False)] for _ in range(200)]
    answers = page.evaluate(
        """async (groups) => {
            const { barFigure, contributionItems, explanationSentence, explanationTable } = await import("./views.js");
            const state = window.__mva.store.snapshot("cols");
            const out = [];
            for (const group of groups) {
                const reply = await window.__mva.explainGroup(group);
                const [bars] = barFigure(contributionItems(reply), state, { sort: true }).data;
                const heights = bars.y.map(Math.abs);
                out.push({
                    longest: bars.customdata[heights.indexOf(Math.max(...heights))],
                    first: bars.customdata.slice(0, 3),
                    said: explanationSentence(reply, 5).match(/([^ ]+) contributes most/)[1],
                    listed: explanationTable(reply).slice(1).map((row) => row[0]),
                    drawn: reply.evidence.series.map((series) => series.name),
                    shift: reply.scoreDifference,
                    component: reply.component,
                });
            }
            return out;
        }""",
        groups,
    )
    assert len(answers) == 200
    for answer in answers:
        assert answer["said"] == answer["longest"], answer
        assert answer["listed"] == answer["drawn"] == answer["first"], answer
        assert abs(answer["shift"][answer["component"]]) == max(abs(d) for d in answer["shift"].values())


# ---------------------------------------------------------------------------
# A model of one component (WEB3B-10)
# ---------------------------------------------------------------------------


def test_one_component_is_drawn_as_one_and_explains_a_group(page) -> None:
    open_table(page, "one.csv", table_of(1))
    page.fill("#components", "1")
    page.dispatch_event("#components", "change")
    page.wait_for_function("document.getElementById('scores').layout.xaxis.title.text.startsWith('Order')")
    ready(page)
    drawn = page.evaluate("(({ x, y }) => ({ x, y }))(document.getElementById('scores').data[0])")
    assert drawn["x"] == list(range(1, 26))
    assert drawn["y"] == page.evaluate("window.__mva.state.fit.scores[0]")
    assert page.evaluate("document.getElementById('scores').layout.yaxis.title.text").startswith("t1 [")
    assert page.evaluate("document.getElementById('loadings').data[0].type") == "bar"
    assert page.text_content("#scores-note").startswith("The model has one component")

    page.evaluate(
        "document.getElementById('scores').emit('plotly_selected', {points: [{customdata: '3'}, {customdata: '4'}]})"
    )
    page.wait_for_function("window.__mva.store.selected('rows').size === 2")
    page.click("#explain")
    page.wait_for_selector("#explanation:not([hidden])")
    ready(page)
    said = page.text_content("#explanation-sentence")
    assert re.search(r"on t1 than the other 23 fitted rows, on average\. \w contributes most", said)
    assert "t2" not in said

    # Back to two components, the plane of t1 and t2 is drawn again.
    page.fill("#components", "2")
    page.dispatch_event("#components", "change")
    page.wait_for_function("document.getElementById('scores').layout.yaxis.title.text.startsWith('t2')")
    page.wait_for_function("document.getElementById('loadings').data[0].type === 'scatter'")


# ---------------------------------------------------------------------------
# A saved set whose rows left the table (WEB3B-15)
# ---------------------------------------------------------------------------


def test_a_project_saves_after_rows_of_a_set_were_filtered_out(page, tmp_path) -> None:
    open_table(page, "one.csv", table_of(1).assign(number=range(25)))
    page.evaluate("window.__mva.store.saveSet('A', ['0', '1', '2']); window.__mva.store.saveSet('B', ['0'])")
    page.fill("#filter", "number > 0")
    page.click("#add-filter")
    page.wait_for_function("document.querySelectorAll('#steps li').length === 1")
    ready(page)
    shown = "Array.from(document.querySelectorAll('#sets button'), (b) => b.textContent)"
    assert page.evaluate(shown) == ["A (2, and 1 no longer in the table)", "B (0, and 1 no longer in the table)"]
    page.click("#sets button")
    assert page.evaluate("[...window.__mva.store.selected('rows')]") == ["1", "2"]

    path = tmp_path / "filtered.mvproj"
    assert save_project(page, path).selections == {"A": [1, 2], "B": []}
    said = page.text_content("#status")
    assert 'Saved without 1 row of the set "A", no longer in the table.' in said
    assert 'Saved without 1 row of the set "B", no longer in the table.' in said

    # Undoing the step brings the rows back into the sets; the project opened again holds what it was saved with.
    page.click("#undo")
    page.wait_for_function("document.querySelectorAll('#steps li').length === 0")
    ready(page)
    assert page.evaluate(shown) == ["A (3)", "B (1)"]
    page.set_input_files("#open-project", str(path))
    page.wait_for_function("document.querySelectorAll('#steps li').length === 1")
    ready(page)
    assert page.evaluate(shown) == ["A (2)", "B (0)"]
    assert save_project(page, path).selections == {"A": [1, 2], "B": []}
    assert page.text_content("#status") == "Ready"


@pytest.mark.slow
@pytest.mark.parametrize("rows", [130_000, 1_000_000])
def test_the_data_table_opens_on_a_long_file(page, rows: int) -> None:
    """WEB3B-16: the table by itself, since charts of so many points take longer than a test should."""
    painted = page.evaluate(
        """async (rows) => {
            const { DataTable } = await import("./table.js");
            const { Selection } = await import("./selection.js");
            const root = document.getElementById("table");
            const values = Array.from({ length: rows }, (_, i) => Math.sin(i));
            const rowIds = values.map((_, i) => String(i));
            new DataTable(root, { rowIds, columns: [{ id: "x", values }], selection: new Selection() });
            await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
            const canvas = root.querySelector("canvas");
            const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
            return data.some((v, i) => i % 4 === 3 && v > 0);
        }""",
        rows,
    )
    assert painted
    assert page.get_attribute("#table", "aria-rowcount") == str(rows + 1)


def test_an_excluded_row_that_was_filtered_out_comes_back_excluded(page) -> None:
    open_table(page, "one.csv", table_of(1).assign(number=range(25)))
    page.evaluate("window.__mva.store.exclude(['0', '1', '2'])")
    page.wait_for_function("window.__mva.state.fit.excluded.length === 3")
    page.fill("#filter", "number > 0")
    page.click("#add-filter")
    page.wait_for_function("window.__mva.state.fit.rowIds.length === 24")
    ready(page)
    assert "22 rows fitted, 2 excluded" in page.text_content("#model-summary")
    page.click("#undo")
    page.wait_for_function("window.__mva.state.fit.rowIds.length === 25")
    ready(page)
    assert "22 rows fitted, 3 excluded" in page.text_content("#model-summary")
    assert excluded_values(page, "number") == [0, 1, 2]


@pytest.mark.parametrize(("again", "missing"), [([], 2), (["1"], 1), (["1", "3"], 0), (["3", "1", "5"], 0)])
def test_saving_says_every_exclusion_the_file_is_without(page, tmp_path, again: list, missing: int) -> None:
    """Of the model shown and of the project's others: rows a step dropped, then rows whose ids name others."""
    table = table_of(3).assign(batch=range(1, 26))
    models = (
        Variant("PCA", 2, x_columns=("a", "b", "c"), excluded=(2, 4), name="M"),
        Variant("PCA", 1, x_columns=("a", "b"), excluded=(1, 2, 6), name="Q"),
    )
    open_project(page, project_of(table, *models, steps=(SetIndex("batch"),)))
    page.fill("#filter", "a > -1000 and e != " + repr(float(table.loc[1, "e"])))
    page.click("#add-filter")
    page.wait_for_function("window.__mva.state.fit.rowIds.length === 24")
    ready(page)
    saved = save_project(page, tmp_path / "filtered.mvproj")
    assert [v.excluded for v in saved.variants] == [(4,), (1, 6)]
    assert page.text_content("#status") == (
        'Saved without 1 excluded row of the model "M", no longer in the table. '
        'Saved without 1 excluded row of the model "Q", no longer in the table.'
    )
    for steps in (1, 0):
        page.click("#undo")
        page.wait_for_function("n => document.querySelectorAll('#steps li').length === n", arg=steps)
        ready(page)
    # Batches 2 and 4 of M are rows 1 and 3 now, and the reader excludes some of them again.
    page.evaluate("ids => window.__mva.store.exclude(ids)", again)
    page.wait_for_function("n => window.__mva.state.fit.excluded.length === n", arg=len(again))
    ready(page)
    saved = save_project(page, tmp_path / "undone.mvproj")
    assert [v.excluded for v in saved.variants] == [tuple(sorted(map(int, again))), ()]
    of_m = (
        f'Saved without {missing} excluded {"row" if missing == 1 else "rows"} of the model "M", because the row ids '
    )
    assert page.text_content("#status") == (
        (of_m + "may now name other rows. " if missing else "")
        + 'Saved without 3 excluded rows of the model "Q", because the row ids may now name other rows.'
    )


# ---------------------------------------------------------------------------
# The project's note is true of the page as it is now
# ---------------------------------------------------------------------------

CHANGED = "The model on the page has been changed since."


def use_as_y(page: Any, column: str) -> None:  # noqa: ANN401
    page.evaluate("name => window.__mva.store.select('cols', [name])", column)
    page.click("#use-y")
    page.wait_for_function("name => window.__mva.state.fit.variant.y_columns.join() === name", arg=column)
    ready(page)


def test_the_project_s_note_follows_each_change_of_the_model(page) -> None:
    models = (
        Variant("PCA", 2, x_columns=("a", "b", "c"), name="M1"),
        Variant("PLS", 1, x_columns=("a", "b"), y_columns=("d",), name="Q"),
    )
    open_project(page, project_of(table_of(1), *models))
    opened = page.text_content("#project-note")
    assert 'opened with the first, "M1" (PCA, 2 components).' in opened
    assert CHANGED not in opened
    page.fill("#components", "3")
    page.dispatch_event("#components", "change")
    page.wait_for_function("window.__mva.state.fit.scores.length === 3")
    ready(page)
    assert CHANGED in page.text_content("#project-note")
    page.fill("#components", "2")
    page.dispatch_event("#components", "change")
    page.wait_for_function("window.__mva.state.fit.scores.length === 2")
    ready(page)
    assert page.text_content("#project-note") == opened, "the model is the stored one again"
    use_as_y(page, "e")
    page.select_option("#kind", "PLS")
    page.wait_for_function("window.__mva.state.fit.variant.kind === 'PLS'")
    ready(page)
    page.click("#use-all-columns")
    page.wait_for_function("window.__mva.state.fit.variables.length === 4")
    ready(page)
    assert CHANGED in page.text_content("#project-note")

    # The project's own CSV as a plain file: the model stays, the project does not.
    content = table_of(1).to_csv(index=False).encode()
    page.set_input_files("#open-file", {"name": "plain.csv", "mimeType": "text/csv", "buffer": content})
    page.wait_for_function("window.__mva.state.recipe.source.name === 'plain.csv'")
    ready(page)
    assert page.text_content("#project-note") == ""
    assert page.is_hidden("#project-note")
    said = 'The project was closed: "Save project" does not write its other model, "Q", any more.'
    assert page.text_content("#rows-note") == said


def test_a_column_stored_both_as_x_and_as_y_is_said_of_what_opened(page) -> None:
    open_project(
        page, project_of(table_of(1), Variant("PLS", 2, x_columns=("a", "b", "c"), y_columns=("c",), name="M1"))
    )
    opened = 'The model "M1" (PLS, 2 components) was stored with c both as X and as Y.'
    assert page.text_content("#project-note").startswith(opened)
    assert page.evaluate("window.__mva.state.fit.variables") == ["a", "b"]
    use_as_y(page, "e")
    assert page.evaluate("window.__mva.state.fit.variables") == ["a", "b", "c"]
    assert page.text_content("#project-note").startswith(opened)
    assert page.text_content("#project-note").endswith(CHANGED)


def test_a_file_that_does_not_open_leaves_the_table_and_its_model_as_they_were(page, tmp_path) -> None:
    open_table(page, "good.csv", table_of(1))
    bad = {"name": "bad.csv", "mimeType": "text/csv", "buffer": b'a,b\n1,2\n3,4,5,6\n"x'}
    page.set_input_files("#open-file", bad)
    page.wait_for_function("document.getElementById('status').dataset.state === 'error'")
    page.evaluate("window.__mva.store.select('rows', ['0', '1'])")
    page.click("#exclude")
    page.wait_for_function("window.__mva.state.fit.excluded.length === 2")
    ready(page)
    assert "23 rows fitted, 2 excluded" in page.text_content("#model-summary")
    saved = save_project(page, tmp_path / "good.mvproj")
    assert saved.recipe.source.name == "good.csv"
    assert saved.variants[0].excluded == (0, 1)


@pytest.mark.filterwarnings("ignore:The requested number of components")
def test_a_model_of_fewer_components_than_asked_for_says_how_many_it_has(page) -> None:
    open_table(page, "one.csv", table_of(1))
    page.fill("#components", "9")
    page.dispatch_event("#components", "change")
    page.wait_for_function("window.__mva.state.fit.scores.length === 5")
    ready(page)
    note = page.text_content("#components-note")
    assert note.startswith("The model has 5 components, not the 9 asked for:")
    page.fill("#components", "5")
    page.dispatch_event("#components", "change")
    page.wait_for_function("document.getElementById('components-note').hidden")

    # A file of two columns with one as Y, at the three components the page starts with.
    open_table(page, "two.csv", table_of(1)[["a", "b"]])
    page.select_option("#kind", "PLS")
    use_as_y(page, "b")
    assert page.text_content("#components-note").startswith("The model has 1 component, not the 3 asked for:")
    assert page.text_content("#scores-note").startswith("The model has one component")
    page.evaluate("window.__mva.store.select('rows', ['0', '1'])")
    page.click("#explain")
    page.wait_for_selector("#explanation:not([hidden])")
    ready(page)


def test_a_setting_that_changes_no_model_is_not_called_a_change(page) -> None:
    """A filter that removes no row, an excluded row dropped, and fewer components asked for than X can give."""
    models = (
        Variant("PCA", 9, x_columns=("a", "b"), excluded=(3,), name="M1"),
        Variant("PCA", 1, x_columns=("a", "b"), name="Q"),
    )
    open_project(page, project_of(table_of(1).assign(number=range(25)), *models))
    assert CHANGED not in page.text_content("#project-note")
    page.fill("#components", "2")
    page.dispatch_event("#components", "change")
    page.wait_for_function("window.__mva.state.fit.variant.n_components === 2")
    ready(page)
    assert CHANGED not in page.text_content("#project-note")
    for step, (expression, rows, changed) in enumerate(
        [("number > -1", 25, False), ("number != 3", 24, False), ("number != 4", 23, True)], start=1
    ):
        page.fill("#filter", expression)
        page.click("#add-filter")
        page.wait_for_function("n => document.querySelectorAll('#steps li').length === n", arg=step)
        ready(page)
        assert page.evaluate("window.__mva.state.fit.rowIds.length") == rows
        assert (CHANGED in page.text_content("#project-note")) is changed, expression
    page.click("#undo")
    page.wait_for_function("window.__mva.state.fit.rowIds.length === 24")
    ready(page)
    assert CHANGED not in page.text_content("#project-note")


@pytest.mark.parametrize(("expression", "changed"), [("number > -1", False), ("number != 4", True)])
def test_a_project_s_first_fit_that_is_overtaken_calls_no_model_changed(page, expression, changed) -> None:
    """The reader adds a step before the first fit is answered, so the page never shows that fit."""
    page.evaluate(
        """() => { const native = window.__mvaNative;
                   window.__fits = 0;
                   window.__mvaNative = async (fn, payload) => {
                       const reply = await native(fn, payload);
                       if (fn === "api_fit" && window.__fits++ === 0) await new Promise((go) => (window.__go = go));
                       return reply; }; }"""
    )
    models = (Variant("PCA", 2, x_columns=("a", "b", "c"), name="M1"), Variant("PCA", 1, x_columns=("a",), name="Q"))
    page.set_input_files("#open-project", project_of(table_of(1).assign(number=range(25)), *models))
    page.wait_for_function("window.__go !== undefined")
    page.fill("#filter", expression)
    page.click("#add-filter")
    page.wait_for_function("window.__mva.state.fit !== null")
    page.evaluate("window.__go()")
    ready(page)
    assert page.evaluate("window.__mva.state.recipe.steps.length") == 1
    assert 'opened with the first, "M1"' in page.text_content("#project-note")
    assert (CHANGED in page.text_content("#project-note")) is changed
