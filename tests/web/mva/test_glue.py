"""``web/mva/bootstrap.py``, asked what the multivariate page asks it, answered natively."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import warnings
import zipfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.workbench import Project, Recipe, SourceFile, Variant

GLUE = Path(__file__).parents[3] / "web" / "mva" / "bootstrap.py"
X = ["Tin", "Tmax1", "Tout1", "Tmax2", "Tout2", "Tcin1", "Tcin2", "z1", "z2", "Fi1", "Fi2", "Fs1", "Fs2", "Press"]


@pytest.fixture
def glue() -> ModuleType:
    """Load the glue afresh, as the worker does, with nothing open."""
    spec = importlib.util.spec_from_file_location("mva_bootstrap", GLUE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ask(glue: ModuleType, fn: str, payload: dict) -> dict:
    """Call an entry point with a request, as the page does, and return its answer read back."""
    reply = json.loads(getattr(glue, fn)(json.dumps(payload)))
    assert reply["ok"], reply.get("error")
    return reply


def opened(glue: ModuleType) -> dict:
    return ask(glue, "api_open", {"example": "ldpe"})


def variant(**overrides: object) -> dict:
    return {"kind": "PCA", "n_components": 3, "x_columns": X, "excluded": ["52", "53", "54"]} | overrides


@pytest.mark.dataset
def test_opening_an_example_returns_its_table_recipe_and_python(glue) -> None:
    table = opened(glue)
    assert table["rowIds"][:3] == ["1", "2", "3"]
    assert [c["id"] for c in table["columns"]][:3] == ["Tin", "Tmax1", "Tout1"]
    assert table["recipe"]["source"]["name"] == "LDPE.csv"
    assert "pd.read_csv(SOURCE, index_col=0)" in table["code"]


@pytest.mark.dataset
def test_a_recipe_step_from_the_page_is_applied_and_written(glue) -> None:
    recipe = opened(glue)["recipe"]
    recipe["steps"] = [{"kind": "add_column", "name": "dT", "expression": "Tout1 - Tin"}]
    table = ask(glue, "api_apply", {"recipe": recipe})
    assert table["columns"][-1]["id"] == "dT"
    assert table["steps"] == ["Add the column dT = Tout1 - Tin"]
    assert 'df["dT"] = (df["Tout1"] - df["Tin"])' in table["code"]


@pytest.mark.dataset
def test_a_fit_reports_every_row_the_excluded_ones_projected(glue) -> None:
    recipe = opened(glue)["recipe"]
    result = ask(glue, "api_fit", {"recipe": recipe, "variant": variant()})
    assert len(result["rowIds"]) == 54
    assert result["excluded"] == ["52", "53", "54"]
    assert len(result["scores"]) == 3
    assert len(result["ellipse"]["x"]) == 100
    assert result["SPE"][53] > result["limits"]["0.95"]["SPE"]
    assert "projected = model.project(" in result["code"]


@pytest.mark.dataset
def test_a_lasso_is_explained_with_its_evidence(glue) -> None:
    recipe = opened(glue)["recipe"]
    group = ["48", "49", "50", "51", "52", "53", "54"]
    result = ask(glue, "api_explain", {"recipe": recipe, "variant": variant(), "group": group, "components": [1, 2]})
    assert result["top"][0] == "z2"
    assert set(result["contributions"]) == {"PC1", "PC2"}
    assert result["evidence"]["group"] == group
    assert result["evidence"]["series"][0]["name"] == "z2"
    assert len(result["evidence"]["series"][0]["values"]) == 54


@pytest.mark.dataset
def test_a_project_saved_by_the_page_opens_again_and_reproduces(glue) -> None:
    recipe = opened(glue)["recipe"]
    saved = ask(glue, "api_save", {"recipe": recipe, "variants": [variant()], "selections": {"Upset": ["52", "53"]}})
    again = ask(glue, "api_load", {"content": saved["content"]})
    assert again["reproduces"]
    assert again["variants"][0]["excluded"] == ["52", "53", "54"]
    assert again["selections"] == {"Upset": ["52", "53"]}
    assert len(again["rowIds"]) == 54


def test_an_uploaded_file_opens_with_its_read_options(glue) -> None:
    content = base64.b64encode(b"id;a;b\nr1;1,5;2\nr2;3,5;4\n").decode()
    table = ask(
        glue,
        "api_open",
        {"name": "mine.csv", "content": content, "options": {"sep": ";", "decimal": ",", "index_col": 0}},
    )
    assert table["rowIds"] == ["r1", "r2"]
    assert table["columns"][0]["values"] == [1.5, 3.5]


@pytest.mark.dataset
def test_cross_validation_scores_every_number_of_components_on_the_fitted_rows(glue) -> None:
    recipe = opened(glue)["recipe"]
    result = ask(glue, "api_cross_validate", {"recipe": recipe, "variant": variant()})
    assert result["components"] == list(range(1, 15))
    assert len(result["r2"]) == len(result["q2"]) == len(result["q2se"]) == 14
    assert result["recommended"] in result["components"]
    assert (result["heldOut"], result["block"], result["rule"]) == ("cells", "X", "the lowest prediction error")
    assert "PCA.select_n_components(X.loc[included], random_state=0)" in result["code"]


@pytest.mark.dataset
def test_choosing_another_number_of_components_reuses_the_cross_validation(glue) -> None:
    recipe = opened(glue)["recipe"]
    first = ask(glue, "api_cross_validate", {"recipe": recipe, "variant": variant(n_components=2)})
    again = ask(glue, "api_cross_validate", {"recipe": recipe, "variant": variant(n_components=5)})
    assert again == first
    assert glue._cross_validation.cache_info().hits == 1
    ask(glue, "api_cross_validate", {"recipe": recipe, "variant": variant(excluded=[])})
    assert glue._cross_validation.cache_info().misses == 2


@pytest.mark.dataset
def test_a_warning_from_the_folds_is_said_once_under_the_chart(glue, monkeypatch) -> None:
    original = glue.Variant.cross_validate

    def warns(self, table, **kwargs):
        for _fold in range(3):
            warnings.warn("component 5 did not converge", UserWarning, stacklevel=1)
        return original(self, table, **kwargs)

    monkeypatch.setattr(glue.Variant, "cross_validate", warns)
    result = ask(glue, "api_cross_validate", {"recipe": opened(glue)["recipe"], "variant": variant()})
    assert result["notes"] == ["component 5 did not converge"]


@pytest.mark.parametrize(
    ("fn", "payload", "message"),
    [
        ("api_fit", {"recipe": {"source": {"name": "x.csv"}}, "variant": {}}, "Open a data file first"),
        ("api_open", {"example": "secret"}, "Unknown example"),
        ("api_open", {"name": "a.csv", "content": "not base64!"}, ""),
        ("api_open", {"name": "a.csv", "content": "", "options": {"engine": "python"}}, "Unsupported read options"),
    ],
)
def test_a_request_the_glue_cannot_answer_comes_back_as_an_error(glue, fn, payload, message) -> None:
    reply = json.loads(getattr(glue, fn)(json.dumps(payload)))
    assert reply["ok"] is False
    assert message in reply["error"]


@pytest.mark.dataset
def test_rows_named_by_the_page_must_be_in_the_table(glue) -> None:
    recipe = opened(glue)["recipe"]
    reply = json.loads(glue.api_explain(json.dumps({"recipe": recipe, "variant": variant(), "group": ["999"]})))
    assert reply["ok"] is False
    assert "not in the table" in reply["error"]


def test_a_request_that_is_not_an_object_is_refused(glue) -> None:
    assert json.loads(glue.api_version("[1, 2]"))["ok"] is False
    assert json.loads(glue.api_version("{}"))["version"]


def test_numbers_reach_the_page_as_json_holds_them(glue) -> None:
    assert glue._clean({"a": np.float64(np.inf), "b": [np.int64(3), (1.5,)]}) == {"a": None, "b": [3, [1.5]]}


def test_text_columns_and_missing_cells_reach_the_page(glue) -> None:
    content = base64.b64encode(b"id,grade,x\nr1,A,1\nr2,,2\n").decode()
    table = ask(glue, "api_open", {"name": "mine.csv", "content": content, "options": {"index_col": 0}})
    grade = next(c for c in table["columns"] if c["id"] == "grade")
    assert grade["values"] == ["A", None]
    assert grade["numeric"] is False


def test_rows_whose_ids_read_alike_as_text_are_refused(glue) -> None:
    with pytest.raises(ValueError, match="read the same as text"):
        glue._labels(pd.Index([1, "1"]))


@pytest.mark.parametrize(
    ("fn", "payload", "message"),
    [
        ("api_explain", {"variant": variant(), "group": "52"}, "must be a list of row ids"),
        ("api_save", {"variants": [], "selections": ["Upset"]}, "must be a mapping"),
        ("api_cross_validate", {"variant": ["PCA"]}, "'variant' must be a mapping"),
    ],
)
@pytest.mark.dataset
def test_malformed_requests_after_opening_are_refused(glue, fn, payload, message) -> None:
    payload = {"recipe": opened(glue)["recipe"], **payload}
    reply = json.loads(getattr(glue, fn)(json.dumps(payload)))
    assert reply["ok"] is False
    assert message in reply["error"]


def test_a_file_too_large_or_with_options_that_are_not_a_mapping_is_refused(glue, monkeypatch) -> None:
    monkeypatch.setattr(glue, "MAX_SOURCE_BYTES", 4)
    content = base64.b64encode(b"a,b\n1,2\n").decode()
    assert "larger than" in json.loads(glue.api_open(json.dumps({"name": "a.csv", "content": content})))["error"]
    reply = json.loads(glue.api_open(json.dumps({"name": "a.csv", "content": content, "options": [1]})))
    assert "must be a mapping" in reply["error"]


@pytest.mark.dataset
def test_a_one_component_model_has_no_ellipse(glue) -> None:
    result = ask(glue, "api_fit", {"recipe": opened(glue)["recipe"], "variant": variant(n_components=1)})
    assert result["ellipse"] == {}
    assert len(result["scores"]) == 1


@pytest.mark.parametrize("kind", ["PCA", "PLS"])
def test_cross_validation_that_supports_no_component_says_so_apart_from_the_folds_warnings(glue, kind: str) -> None:
    """#1978: on noise the note is a statement of its own, for both kinds of model, and no fit "warned" of it."""
    noise = pd.DataFrame(np.random.default_rng(1).normal(size=(24, 5)), columns=list("abcde")).to_csv(index=False)
    content = base64.b64encode(noise.encode()).decode()
    recipe = ask(glue, "api_open", {"name": "noise.csv", "content": content})["recipe"]
    model = {"kind": kind, "n_components": 1, "excluded": [], "y_columns": ["e"] if kind == "PLS" else []}
    result = ask(glue, "api_cross_validate", {"recipe": recipe, "variant": model})
    assert result["note"].startswith("Cross-validation supports no component")
    assert result["recommended"] == 1
    assert not any("supports no component" in note for note in result["notes"])


def test_a_model_with_every_component_sends_no_spe_limit(glue) -> None:
    """#1978: its SPE is rounding error, so the page gets null and draws no limit line."""
    content = base64.b64encode(b"a,b\n1,2\n2,1\n3,5\n4,3\n5,4\n").decode()
    recipe = ask(glue, "api_open", {"name": "two.csv", "content": content})["recipe"]
    settings = {"kind": "PCA", "excluded": [], "x_columns": []}
    both = ask(glue, "api_fit", {"recipe": recipe, "variant": settings | {"n_components": 2}})
    one = ask(glue, "api_fit", {"recipe": recipe, "variant": settings | {"n_components": 1}})
    assert [both["limits"][level]["SPE"] for level in ("0.95", "0.99")] == [None, None]
    assert one["limits"]["0.95"]["SPE"] > 0


def test_the_version_is_named_even_in_a_checkout_that_was_never_installed(glue, monkeypatch) -> None:
    def missing(_name: str) -> str:
        raise glue.PackageNotFoundError

    monkeypatch.setattr(glue, "version", missing)
    assert json.loads(glue.api_version("{}"))["version"] == "(unreleased)"


@pytest.mark.slow
@pytest.mark.parametrize("left_out", [5, 10])
def test_each_kind_of_row_lies_above_its_own_t2_limit_as_often_as_the_limit_says(glue, left_out: int) -> None:
    """WEB3B-04: rows of one population, 20 fitted and some left out. The page drew the fitted rows' limit over both.

    With three components of three columns, T2 is the distance from the fitted rows' mean in units of their
    covariance, whatever the population: its law is exact for both kinds of row, so 5% is what each must give.
    """
    rng = np.random.default_rng(20261224)
    simulations = 400
    above = {"fitted": [], "excluded": [], "excluded, by the fitted rows' limit": []}
    mixing = np.array([[1.0, 0.6, 0.2], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    for _ in range(simulations):
        table = pd.DataFrame(rng.normal(size=(20 + left_out, 3)) @ mixing, columns=list("abc"))
        content = base64.b64encode(table.to_csv(index=False).encode()).decode()
        recipe = ask(glue, "api_open", {"name": "one.csv", "content": content})["recipe"]
        model = {"kind": "PCA", "n_components": 3, "excluded": [str(i) for i in range(20, 20 + left_out)]}
        reply = ask(glue, "api_fit", {"recipe": recipe, "variant": model})
        t2, limits = np.array(reply["T2"]), reply["limits"]["0.95"]
        above["fitted"].append(np.mean(t2[:20] > limits["T2"]))
        above["excluded"].append(np.mean(t2[20:] > limits["T2 new rows"]))
        above["excluded, by the fitted rows' limit"].append(np.mean(t2[20:] > limits["T2"]))
    rate = {kind: float(np.mean(values)) for kind, values in above.items()}
    # The rows of one simulation share its model, so the simulation is the unit of the standard error.
    error = {kind: float(np.std(values, ddof=1)) / np.sqrt(simulations) for kind, values in above.items()}
    for kind in ("fitted", "excluded"):
        assert abs(rate[kind] - 0.05) < 4 * error[kind], (kind, rate, error)
    assert rate["excluded, by the fitted rows' limit"] > 0.10


@pytest.mark.dataset
def test_the_rows_left_out_have_an_ellipse_of_their_own(glue) -> None:
    """Each ellipse is where a T2 of two components reaches the limit of its kind of row, from the two laws."""
    recipe = opened(glue)["recipe"]
    reply = ask(glue, "api_fit", {"recipe": recipe, "variant": variant()})
    n = 51
    limit = {
        "ellipse": (n - 1) ** 2 / n * stats.beta.ppf(0.95, 1, (n - 3) / 2),
        "ellipse new rows": 2 * (n**2 - 1) / (n * (n - 2)) * stats.f.ppf(0.95, 2, n - 2),
    }
    spread = [np.std(scores[:n], ddof=1) for scores in reply["scores"][:2]]  # batches 52 to 54 come last
    for name, value in limit.items():
        t2 = (np.array(reply[name]["x"]) / spread[0]) ** 2 + (np.array(reply[name]["y"]) / spread[1]) ** 2
        np.testing.assert_allclose(t2, value, rtol=1e-6)
    everyone = ask(glue, "api_fit", {"recipe": recipe, "variant": variant(excluded=[])})
    assert everyone["ellipse new rows"] == {}, "with every row fitted there is one kind of row"


@pytest.mark.parametrize("bad", ["csv", "csv with ids that repeat", "project", "project with ids that repeat"])
def test_a_file_that_does_not_open_leaves_the_one_before_it_open(glue, bad: str) -> None:
    good = pd.DataFrame(np.random.default_rng(1).normal(size=(12, 3)), columns=list("abc")).to_csv(index=False)
    recipe = ask(glue, "api_open", {"name": "good.csv", "content": base64.b64encode(good.encode()).decode()})["recipe"]
    model = {"kind": "PCA", "n_components": 2, "excluded": []}
    before = ask(glue, "api_fit", {"recipe": recipe, "variant": model})

    repeated = b"id,a,b\n1,2,3\n1,3,4\n2,5,7\n"
    content = {"csv": b'a,b\n1,2\n3,4,5,6\n"x', "project": b"not a zip file"}.get(bad, repeated)
    if bad == "project with ids that repeat":
        content = glue.Project(Recipe(SourceFile.of("bad.csv", repeated, index_col=0)), repeated).to_bytes()
    request = {"name": "bad.csv", "content": base64.b64encode(content).decode(), "options": {"index_col": 0}}
    reply = json.loads(getattr(glue, "api_load" if "project" in bad else "api_open")(json.dumps(request)))
    assert reply["ok"] is False

    assert ask(glue, "api_fit", {"recipe": recipe, "variant": model}) == before
    saved = ask(glue, "api_save", {"recipe": recipe, "variants": [model], "selections": {}})
    assert ask(glue, "api_load", {"content": saved["content"]})["reproduces"]


def test_a_first_file_that_does_not_open_leaves_nothing_open(glue) -> None:
    content = base64.b64encode(b'a,b\n1,2\n3,4,5,6\n"x').decode()
    assert json.loads(glue.api_open(json.dumps({"name": "bad.csv", "content": content})))["ok"] is False
    assert glue.SOURCE == {}


@pytest.mark.filterwarnings("ignore:The requested number of components")
@pytest.mark.parametrize("kind", ["PCA", "PLS"])
@pytest.mark.parametrize("x", [["a"], ["a", "b"]])
def test_more_components_than_x_has_columns_fits_what_there_is(glue, kind: str, x: list) -> None:
    """One X column stopped with "score_vert must lie in [1, 1]"; for two, the third score was the T2 column."""
    table = pd.DataFrame(np.random.default_rng(1).normal(size=(12, 3)), columns=list("abc"))
    content = base64.b64encode(table.to_csv(index=False).encode()).decode()
    recipe = ask(glue, "api_open", {"name": "narrow.csv", "content": content})["recipe"]
    model = {"kind": kind, "n_components": 3, "x_columns": x, "y_columns": ["c"], "excluded": ["11"]}
    reply = ask(glue, "api_fit", {"recipe": recipe, "variant": model})
    assert len(reply["scores"]) == len(reply["loadings"]) == len(reply["r2x"]) == len(x)
    assert ("x" in reply["ellipse"]) == ("x" in reply["ellipse new rows"]) == (len(x) == 2)
    # With as many components as columns, the T2 of the fitted rows is their distance from the mean, whatever the kind.
    fitted = table[x].iloc[:11]
    away = (fitted - fitted.mean()).to_numpy()
    by_hand = np.einsum("ij,jk,ik->i", away, np.linalg.inv(np.atleast_2d(np.cov(away.T))), away)
    np.testing.assert_allclose(reply["T2"][:11], by_hand, rtol=1e-6)
    explained = ask(glue, "api_explain", {"recipe": recipe, "variant": model, "group": ["0", "1"]})
    assert set(explained["contributions"]) == {f"PC{a + 1}" for a in range(len(x))}


@pytest.mark.filterwarnings("ignore:The requested number of components")
def test_a_project_saved_with_t2_beside_its_scores_still_reproduces() -> None:
    """The page saved three "scores" of two columns, the third being T2: such a file opens as reproduced."""
    source = (
        pd.DataFrame(np.random.default_rng(1).normal(size=(12, 2)), columns=["a", "b"]).to_csv(index=False).encode()
    )
    project = Project(Recipe(SourceFile.of("two.csv", source)), source, (Variant("PCA", 3),))
    rows = Variant("PCA", 3).fit(project.table()).rows()
    old = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(project.to_bytes())) as new, zipfile.ZipFile(old, "w") as archive:
        for name in new.namelist():
            member = io.BytesIO(new.read(name))
            if name.endswith("scores.npy"):
                assert np.load(member).shape == (12, 2)
                member = io.BytesIO()
                np.save(member, rows.iloc[:, :3].to_numpy(dtype=float))
            archive.writestr(name, member.getvalue())
    assert Project.open(old.getvalue()).reproduces
