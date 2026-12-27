"""What a tool's description and result fields say, held against a value the tool did not compute (#1973).

Every case calls the tool through the registry, as an assistant does, and compares its answer with the estimator
called directly, with the formula written out, or with the signature of the function the description is about.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.multivariate.methods import PCA, PLS, MCUVScaler
from process_improve.tool_spec import execute_tool_call, get_tool_specs


def _description(tool: str) -> str:
    """Return the description of ``tool``, as an assistant reads it."""
    return get_tool_specs(names=[tool])[0]["description"]


# ---------------------------------------------------------------------------
# control_chart: the limits each point of an EWMA chart is judged against (UNI-20)
# ---------------------------------------------------------------------------


def test_control_chart_gives_the_limits_each_ewma_point_was_judged_against() -> None:
    """An early alarm inside the steady-state limits is outside the limits of its own sample."""
    values = 10 + 0.1 * np.random.default_rng(12).standard_normal(30)
    values[0] = 10.45
    result = execute_tool_call("control_chart", {"values": values.tolist(), "chart_type": "ewma", "style": "regular"})

    # The exact limits at sample t: target +/- 3 s sqrt(w / (2 - w) (1 - (1 - w)^(2 t))), with w = 0.2.
    t = np.arange(1, 31)
    half_width = 3 * values.std(ddof=1) * np.sqrt(0.2 / 1.8 * (1 - 0.8 ** (2 * t)))
    upper, lower = np.array(result["ewma_upper_limits"]), np.array(result["ewma_lower_limits"])
    np.testing.assert_allclose(upper, values.mean() + half_width, rtol=1e-12)
    np.testing.assert_allclose(lower, values.mean() - half_width, rtol=1e-12)

    statistic = np.empty(30)
    previous = values.mean()
    for i, value in enumerate(values):
        previous = statistic[i] = 0.2 * value + 0.8 * previous
    assert result["out_of_control_indices"] == np.flatnonzero((statistic > upper) | (statistic < lower)).tolist()
    assert 0 in result["out_of_control_indices"]
    assert result["lower_control_limit"] < statistic[0] < result["upper_control_limit"]
    assert result["upper_control_limit"] == pytest.approx(values.mean() + 3 * values.std(ddof=1) / 3)
    assert "ewma_upper_limits" in _description("control_chart")


def test_only_the_ewma_chart_has_limits_for_each_sample() -> None:
    """The other charts judge every point against one pair of limits, or against none."""
    values = (10 + 0.1 * np.random.default_rng(12).standard_normal(30)).tolist()
    for chart_type in ("shewhart", "holt_winters", "cusum"):
        assert "ewma_upper_limits" not in execute_tool_call(
            "control_chart", {"values": values, "chart_type": chart_type}
        )


# ---------------------------------------------------------------------------
# pca_predict and pls_predict: a row that was not scored is not called in control (MV2-15)
# ---------------------------------------------------------------------------

_RNG = np.random.default_rng(3)
#: Twenty rows of four columns in unlike units, and a response in units of its own.
_X = 50 + _RNG.standard_normal((20, 4)) @ np.diag([1.0, 5.0, 0.2, 3.0])
_Y = 100 + _X @ [2.0, 0.5, 10.0, -1.0] + _RNG.standard_normal(20)


def _new_rows() -> np.ndarray:
    """Return a row with a missing cell, one far outside the model, and one near its center."""
    return np.array([[50.0, np.nan, 50.0, 50.0], [60.0, 90.0, 40.0, 10.0], _X.mean(axis=0)])


def test_pca_predict_does_not_call_an_unscored_row_in_control() -> None:
    """Null T2 and SPE come with a null flag and a reason; the other rows are flagged as PCA.diagnose has them."""
    model_params = execute_tool_call("fit_pca", {"data": _X.tolist(), "n_components": 2})["model_params"]
    result = execute_tool_call("pca_predict", {"model_params": model_params, "new_data": _new_rows().tolist()})

    assert result["is_outlier"] == [None, True, False]
    assert [entry["row"] for entry in result["not_judged"]] == [0]
    assert "a value is missing" in result["not_judged"][0]["reason"]
    assert result["hotellings_t2"][0] is None
    assert result["spe"][0] is None

    scaler = MCUVScaler().fit(pd.DataFrame(_X))
    model = PCA(n_components=2).fit(scaler.transform(pd.DataFrame(_X)))
    direct = model.diagnose(scaler.transform(pd.DataFrame(_new_rows()[1:])))
    np.testing.assert_allclose(result["hotellings_t2"][1:], direct.cumulative_hotellings_t2.iloc[:, -1], atol=1e-12)
    np.testing.assert_allclose(result["spe"][1:], direct.spe, atol=1e-12)
    assert "not_judged" in _description("pca_predict")


def test_pls_predict_says_which_row_it_could_not_predict() -> None:
    """The row with a missing cell is named; the others are predicted as PLS predicts them."""
    fitted = execute_tool_call("fit_pls", {"x_data": _X.tolist(), "y_data": _Y.tolist(), "n_components": 2})
    result = execute_tool_call(
        "pls_predict", {"model_params": fitted["model_params"], "new_data": _new_rows().tolist()}
    )
    assert result["y_hat"][0] == [None]
    assert [entry["row"] for entry in result["not_judged"]] == [0]

    model = PLS(n_components=2, scale=True).fit(pd.DataFrame(_X), pd.DataFrame(_Y))
    np.testing.assert_allclose(result["y_hat"][1:], model.predict(pd.DataFrame(_new_rows()[1:])), rtol=1e-9)
    assert "not_judged" in _description("pls_predict")


def test_a_row_judged_in_full_is_not_listed() -> None:
    """With every value given, nothing is listed, and an infinite value is outside the model or not judged."""
    model_params = execute_tool_call("fit_pca", {"data": _X.tolist(), "n_components": 2})["model_params"]
    assert execute_tool_call("pca_predict", {"model_params": model_params, "new_data": _X.tolist()})["not_judged"] == []
    infinite = [[float("inf"), float("inf"), 50.0, 50.0]]
    result = execute_tool_call("pca_predict", {"model_params": model_params, "new_data": infinite})
    assert result["is_outlier"] == [None]
    assert "not a number" in result["not_judged"][0]["reason"]


@pytest.mark.parametrize("tool", ["pca", "pls"])
def test_the_t2_limit_counts_the_components_fitted(tool: str) -> None:
    """Asked for six components of four columns, the fit has four, and new rows are judged against the limit of four."""
    data = {"data": _X.tolist()} if tool == "pca" else {"x_data": _X.tolist(), "y_data": _Y.tolist()}
    fitted = execute_tool_call(f"fit_{tool}", {**data, "n_components": 6})
    result = execute_tool_call(f"{tool}_predict", {"model_params": fitted["model_params"], "new_data": _X[:2].tolist()})
    # A (N^2 - 1) / (N (N - A)) F(0.95; A, N - A), for a row the model was not fitted to.
    limit = 4 * (20**2 - 1) / (20 * 16) * stats.f.ppf(0.95, 4, 16)
    assert result["t2_limit"] == pytest.approx(limit, rel=1e-12)


# ---------------------------------------------------------------------------
# mva_predict: the limits at the level mva_fit was given (INF-18)
# ---------------------------------------------------------------------------


@pytest.fixture
def session() -> dict:
    """Return a session on 20 rows, whose column ``c`` counts from 0 and whose column ``a`` has values below 0."""
    frame = pd.DataFrame(np.random.default_rng(5).normal(size=(20, 2)).round(3), columns=["a", "b"])
    text = frame.assign(c=range(20)).rename_axis("id").to_csv()
    return execute_tool_call("mva_open", {"source": {"csv": text}})["session"]


def test_mva_predict_gives_the_limits_at_the_level_of_the_fit(session: dict) -> None:
    """A model judged at 99% is not answered with the limits at 95%, and the level is in the result."""
    fitted = execute_tool_call(
        "mva_fit", {"session": session, "name": "M1", "kind": "PCA", "conf_level": 0.99, "cross_validate": False}
    )
    result = execute_tool_call("mva_predict", {"session": fitted["session"], "model": "M1", "rows": [1]})
    assert result["conf_level"] == 0.99
    assert result["limits"] == fitted["model"]["limits"]
    # The law of a new row's T2, for the two components fitted to 20 rows.
    limit = 2 * (20**2 - 1) / (20 * 18) * stats.f.ppf(0.99, 2, 18)
    assert result["limits"]["T2 new rows"] == pytest.approx(limit, rel=1e-12)
    assert "conf_level" in _description("mva_predict")


def test_a_session_saved_without_a_level_is_read_at_the_default(session: dict) -> None:
    """A session written before the level was kept in it still opens, and says the level it is answered at."""
    fitted = execute_tool_call("mva_fit", {"session": session, "name": "M1", "kind": "PCA", "cross_validate": False})
    del fitted["session"]["models"][0]["conf_level"]
    result = execute_tool_call("mva_predict", {"session": fitted["session"], "model": "M1"})
    assert result["conf_level"] == 0.95
    assert result["limits"] == fitted["model"]["limits"]


# ---------------------------------------------------------------------------
# analyze_experiment: which fit model_summary describes (INF-02)
# ---------------------------------------------------------------------------

#: Two whole plots of each setting of A, each with one run at either setting of B; ``y`` is a count.
_PLOTS = [
    {"WholePlot": plot, "A": a, "B": b, "y": y}
    for plot, a, b, y in [
        (1, -1, -1, 6), (1, -1, 1, 9), (2, 1, -1, 14), (2, 1, 1, 22),
        (3, -1, -1, 8), (3, -1, 1, 10), (4, 1, -1, 13), (4, 1, 1, 25),
    ]
]  # fmt: skip


@pytest.mark.parametrize(
    ("analysis", "options"),
    [("glm", {"family": "poisson"}), ("split_plot", {}), ("split_plot", {"transform": "log"})],
)
def test_model_summary_names_the_least_squares_fit_it_describes(analysis: str, options: dict) -> None:
    """Beside a model with a fit of its own, the summary is that of least squares, and says so."""
    result = execute_tool_call(
        "analyze_experiment",
        {
            "design_matrix": _PLOTS,
            "response_column": "y",
            "model": "main_effects",
            "analysis_type": ["anova", analysis],
            **options,
        },
    )
    summary = result["model_summary"]
    y = np.array([run["y"] for run in _PLOTS], dtype=float)
    y = np.log(y) if options.get("transform") else y
    x = np.column_stack([np.ones(8), [run["A"] for run in _PLOTS], [run["B"] for run in _PLOTS]])
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert summary["r_squared"] == pytest.approx(1 - residual @ residual / ((y - y.mean()) @ (y - y.mean())))
    assert summary["fit"].startswith(
        "Ordinary least squares on the transformed response"
        if options.get("transform")
        else "Ordinary least squares on"
    )
    assert f"'{analysis}'" in summary["fit"]


def test_a_summary_with_nothing_beside_it_needs_no_name() -> None:
    """Without a model of its own among the analyses, the summary is as it was."""
    arguments = {"design_matrix": _PLOTS, "response_column": "y", "model": "main_effects", "analysis_type": "anova"}
    assert "fit" not in execute_tool_call("analyze_experiment", arguments)["model_summary"]
