"""What a tool's description and result fields say, held against a value the tool did not compute (#1973).

Every case calls the tool through the registry, as an assistant does, and compares its answer with the estimator
called directly, with the formula written out, or with the signature of the function the description is about.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import Factor, analyze_experiment, generate_design
from process_improve.interactions import pair_coverage, stability_selection
from process_improve.multivariate.methods import PCA, PLS, MCUVScaler
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call, get_tool_specs
from tests._rates import assert_rate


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
# fit_pca and detect_multivariate_outliers: one T2 limit for the training rows (MV2-13)
# ---------------------------------------------------------------------------


def _t2_limit_of_a_fitted_row(level: float, n_components: int, n_rows: int) -> float:
    """Return ((N - 1)^2 / N) Beta(level; A/2, (N - A - 1)/2), the T2 limit of a row the model was fitted to."""
    return (n_rows - 1) ** 2 / n_rows * stats.beta.ppf(level, n_components / 2, (n_rows - n_components - 1) / 2)


def test_the_two_tools_that_judge_the_training_rows_use_one_t2_limit() -> None:
    """A row between the limits for fitted and for new rows was an outlier in one tool and not in the other.

    fit_pca judged its training rows by the limit for new rows, 7.43 with 25 rows and 2 components, where the
    other tool used 5.49. The row moved here is an outlier in both.
    """
    rows = np.random.default_rng(4).standard_normal((25, 4))
    rows[7] = [4.0, 4.0, -2.6, 1.0]
    data = {"data": rows.tolist(), "n_components": 2}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = execute_tool_call("fit_pca", data)
        detected = execute_tool_call("detect_multivariate_outliers", data)

    limit = _t2_limit_of_a_fitted_row(0.95, 2, 25)
    for key in ("outlier_indices", "outlier_details", "t2_limit", "t2_limit_note", "spe_limit"):
        assert fitted[key] == detected[key]
    assert fitted["t2_limit"] == pytest.approx(limit, rel=1e-12)
    (record,) = [entry for entry in fitted["outlier_details"] if entry["observation"] == 7]
    assert "hotellings_t2" in record["outlier_types"]
    assert record["hotellings_t2_limit"] == fitted["t2_limit"]


def test_the_result_says_which_t2_limit_it_holds() -> None:
    """Every record and the result name the level and the rows judged, with and without an outlier."""
    data = {"data": _X.tolist(), "n_components": 2}
    says = "limit for the rows the model was fitted to, from the beta distribution"
    fitted = execute_tool_call("fit_pca", data)
    at_99_7 = execute_tool_call("detect_multivariate_outliers", {**data, "conf_level": 0.997})
    assert fitted["t2_limit_note"].startswith(f"95% {says}")
    assert at_99_7["t2_limit_note"].startswith(f"99.7% {says}")
    assert at_99_7["t2_limit"] == pytest.approx(_t2_limit_of_a_fitted_row(0.997, 2, 20), rel=1e-12)
    for result in (fitted, at_99_7):
        notes = [entry["hotellings_t2_limit_note"] for entry in result["outlier_details"]]
        assert notes == [result["t2_limit_note"]] * len(result["outlier_indices"])
    assert "for the rows the model was fitted to" in _description("fit_pca")


def test_the_tools_that_list_outliers_say_that_a_row_beyond_a_limit_need_not_be_one() -> None:
    """Of 200 clean rows some lie beyond each limit for one row, and none is listed (#1971)."""
    rows = np.random.default_rng(1).standard_normal((200, 5)).tolist()
    result = execute_tool_call("fit_pca", {"data": rows, "n_components": 2})
    assert max(result["model_params"]["t2_values"]) > result["t2_limit"]
    assert max(result["model_params"]["spe_values"]) > result["spe_limit"]
    assert result["outlier_indices"] == []
    for tool in ("fit_pca", "detect_multivariate_outliers"):
        assert "a row beyond a limit is not by itself an outlier" in _description(tool)


@pytest.mark.parametrize("kind", ["pca", "pls"])
def test_the_predict_tools_judge_new_rows_by_the_spe_limit_for_new_rows(kind: str) -> None:
    """They used the limit for the rows the model was fitted to, beyond which 7% to 36% of good new rows lay (#1971).

    Parameters saved before the T2 of the training rows was kept in them still give that limit.
    """
    frame = pd.DataFrame(_X)
    rows = frame.to_numpy().tolist()
    if kind == "pca":
        fitted = execute_tool_call("fit_pca", {"data": rows, "n_components": 2})
        model = PCA(n_components=2).fit(MCUVScaler().fit_transform(frame))
    else:
        y = frame.sum(axis=1).to_numpy() + np.random.default_rng(0).normal(size=len(frame))
        fitted = execute_tool_call("fit_pls", {"x_data": rows, "y_data": y.tolist(), "n_components": 2})
        model = PLS(n_components=2).fit(frame, pd.DataFrame({"y": y}))
    params = fitted["model_params"]

    def limit() -> float:
        return execute_tool_call(f"{kind}_predict", {"model_params": params, "new_data": rows[:2]})["spe_limit"]

    assert limit() == pytest.approx(model.spe_limit(0.95, judged_rows="new"), rel=1e-9)
    del params["t2_values"]
    assert limit() == pytest.approx(model.spe_limit(0.95), rel=1e-9)
    assert "95% limit" in _description(f"{kind}_predict")
    assert "for new rows" in _description(f"{kind}_predict")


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


# ---------------------------------------------------------------------------
# fit_pls: the units of the RMSE and the coefficients (MV2-14)
# ---------------------------------------------------------------------------


def test_fit_pls_gives_its_rmse_and_coefficients_in_the_units_of_the_data() -> None:
    """The original units are those of PLS fitted to the data itself, and they give what pls_predict gives."""
    y = np.column_stack([_Y, _X @ [0.0, 0.1, 0.0, 0.02]])
    result = execute_tool_call("fit_pls", {"x_data": _X.tolist(), "y_data": y.tolist(), "n_components": 2})

    direct = PLS(n_components=2, scale=True).fit(pd.DataFrame(_X), pd.DataFrame(y))
    np.testing.assert_allclose(result["rmse_original_units"], direct.rmse_, rtol=1e-9)
    np.testing.assert_allclose(result["coefficients_original_units"], direct.beta_coefficients_, rtol=1e-9)

    by_hand = np.array(result["intercept_original_units"]) + _X @ np.array(result["coefficients_original_units"])
    predicted = execute_tool_call("pls_predict", {"model_params": result["model_params"], "new_data": _X.tolist()})
    np.testing.assert_allclose(by_hand, predicted["y_hat"], rtol=1e-9)
    # The last column of the RMSE is the root mean square of what that equation leaves.
    left = np.sqrt(np.mean((y - by_hand) ** 2, axis=0))
    np.testing.assert_allclose(np.array(result["rmse_original_units"])[:, -1], left, rtol=1e-9)


def test_fit_pls_says_its_older_fields_are_of_the_scaled_data() -> None:
    """``rmse`` and ``coefficients`` keep their values, those of the scaled data, and a field says so."""
    result = execute_tool_call("fit_pls", {"x_data": _X.tolist(), "y_data": _Y.tolist(), "n_components": 2})
    x, y = ((data - data.mean(axis=0)) / data.std(axis=0, ddof=1) for data in (_X, _Y[:, np.newaxis]))
    left = y - x @ np.array(result["coefficients"])
    assert result["rmse"][0][-1] == pytest.approx(np.sqrt(np.mean(left**2)), rel=1e-9)
    assert result["units_of_rmse_and_coefficients"].startswith("scaled data")
    assert "rmse_original_units" in _description("fit_pls")


# ---------------------------------------------------------------------------
# fit_linear_model: a fit of every run has no likelihood (INF-03)
# ---------------------------------------------------------------------------

#: The four runs of a 2^2 factorial, and the same four made again.
_FACTORIAL = [{"A": a, "B": b, "y": y} for a, b, y in [(-1, -1, 28), (1, -1, 36), (-1, 1, 18), (1, 1, 31)]]
_REPLICATED = _FACTORIAL + [
    run | {"y": run["y"] + change} for run, change in zip(_FACTORIAL, (1, -2, 0.5, 1), strict=True)
]


def _criteria(summary_text: str) -> dict[str, str]:
    """Return what the summary prints after each criterion's label."""
    return {name: summary_text.split(f"{name}:")[1].split(maxsplit=1)[0] for name in ("Log-Likelihood", "AIC", "BIC")}


@pytest.mark.parametrize(
    ("formula", "runs"),
    [
        ("y ~ A*B", _FACTORIAL),  # as many terms as runs
        ("y ~ A + B", [run | {"y": 0.1 + 0.7 * run["A"] + 0.3 * run["B"]} for run in _REPLICATED]),  # worked out
    ],
)
def test_a_fit_of_every_run_has_no_likelihood_in_either_tool(formula: str, runs: list[dict]) -> None:
    """The likelihood has no bound, so fit_linear_model prints no criterion where analyze_experiment gives None."""
    printed = _criteria(execute_tool_call("fit_linear_model", {"formula": formula, "data": runs})["summary_text"])
    assert printed == {"Log-Likelihood": "---", "AIC": "---", "BIC": "---"}
    analysis = {"design_matrix": runs, "response_column": "y", "model": formula}
    summary = execute_tool_call("analyze_experiment", analysis)["model_summary"]
    assert [summary[key] for key in ("log_likelihood", "aic", "bic")] == [None, None, None]


def test_a_fit_with_error_keeps_its_likelihood() -> None:
    """The criteria of a fit that leaves a residual are those of the normal log-likelihood written out."""
    result = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B", "data": _REPLICATED})
    # Each setting's two runs lie half their difference either side of their mean.
    sum_of_squares = sum(change**2 / 2 for change in (1, -2, 0.5, 1))
    log_likelihood = -4 * (np.log(2 * np.pi * sum_of_squares / 8) + 1)
    assert float(_criteria(result["summary_text"])["Log-Likelihood"]) == pytest.approx(log_likelihood, abs=1e-3)


# ---------------------------------------------------------------------------
# fit_linear_model: its result is what visualize_doe and optimize_responses read (INF-04)
# ---------------------------------------------------------------------------


def _mean_at(runs: list[dict], **settings: object) -> float:
    """Return the average response of the runs at ``settings``."""
    return float(np.mean([run["y"] for run in runs if all(run[name] == at for name, at in settings.items())]))


def _in_degrees(runs: list[dict]) -> list[dict]:
    """Return the runs with factor A in units of its own, 150 to 200."""
    return [run | {"A": 175 + 25 * run["A"]} for run in runs]


def test_fit_linear_model_returns_the_intercept_and_both_names_of_each_field() -> None:
    """The cell means of a replicated 2^2 give the four coefficients; the older names hold the same values."""
    coefficients = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B", "data": _REPLICATED})["coefficients"]
    corner = {(a, b): _mean_at(_REPLICATED, A=a, B=b) for a in (-1, 1) for b in (-1, 1)}
    by_hand = {
        "Intercept": sum(corner.values()) / 4,
        "A": sum(a * mean for (a, _), mean in corner.items()) / 4,
        "B": sum(b * mean for (_, b), mean in corner.items()) / 4,
        "A:B": sum(a * b * mean for (a, b), mean in corner.items()) / 4,
    }
    assert {row["term"]: row["coefficient"] for row in coefficients} == pytest.approx(by_hand)
    assert all(row["name"] == row["term"] and row["estimate"] == row["coefficient"] for row in coefficients)
    assert "the intercept last" in _description("fit_linear_model")


def test_a_model_without_an_intercept_gets_none() -> None:
    """Only a term of the model is among the coefficients."""
    result = execute_tool_call("fit_linear_model", {"formula": "y ~ 0 + A + B", "data": _REPLICATED})
    assert [row["term"] for row in result["coefficients"]] == ["A", "B"]


@pytest.mark.parametrize("runs", [_REPLICATED, _in_degrees(_REPLICATED)], ids=["coded", "own units"])
def test_the_pareto_chart_of_a_fitted_model_shows_its_effects(runs: list[dict]) -> None:
    """The chart, once empty and titled "no effects data", has a bar for each term, of its high mean less its low."""
    fitted = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B", "data": runs})
    chart = execute_tool_call("visualize_doe", {"plot_type": "pareto", "analysis_results": fitted})
    effect_of_a = _mean_at(_REPLICATED, A=1) - _mean_at(_REPLICATED, A=-1)
    effect_of_b = _mean_at(_REPLICATED, B=1) - _mean_at(_REPLICATED, B=-1)
    drawn = {bar["term"]: bar["effect"] for bar in chart["data"]["metadata"]["terms"]}
    assert drawn["A"] == pytest.approx(effect_of_a)
    assert drawn["B"] == pytest.approx(effect_of_b)
    assert set(drawn) == {"A", "B", "A:B"}


@pytest.mark.parametrize("runs", [_REPLICATED, _in_degrees(_REPLICATED)], ids=["coded", "own units"])
def test_the_contour_of_a_fitted_model_passes_through_its_cell_means(runs: list[dict]) -> None:
    """At a corner the saturated model of the factors is the mean of the runs there, in whatever units A is given."""
    fitted = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B", "data": runs})
    chart = execute_tool_call("visualize_doe", {"plot_type": "contour", "analysis_results": fitted})
    surface = np.array(chart["plotly"]["data"][0]["z"])  # a row for each setting of B, a column for each of A
    assert surface[0, 0] == pytest.approx(_mean_at(_REPLICATED, A=-1, B=-1))
    assert surface[0, -1] == pytest.approx(_mean_at(_REPLICATED, A=1, B=-1))
    assert surface[-1, 0] == pytest.approx(_mean_at(_REPLICATED, A=-1, B=1))
    assert surface[-1, -1] == pytest.approx(_mean_at(_REPLICATED, A=1, B=1))


def test_the_optimizer_takes_a_model_of_coded_factors_and_refuses_one_in_their_own_units() -> None:
    """The coefficients are in the units of the data, and the result says which those are."""
    request = {"goals": [{"response": "y", "goal": "maximize", "low": 10, "high": 40}], "method": "desirability"}
    coded = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B", "data": _REPLICATED})
    best = execute_tool_call("optimize_responses", {"fitted_models": [coded], **request})
    assert best["desirability"]["optimal_coded"] == pytest.approx({"A": 1, "B": -1}, abs=1e-4)

    own_units = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B", "data": _in_degrees(_REPLICATED)})
    assert (coded["coding"], own_units["coding"]) == ("coded", "actual")
    refused = execute_tool_call("optimize_responses", {"fitted_models": [own_units], **request})
    assert "in actual units (A from 150.0 to 200.0)" in refused["error"]


def test_a_fit_with_no_single_effect_says_so() -> None:
    """A factor of three labels has no one effect, and a column called Block is a number here: the fit stands."""
    runs = [run | {"Lot": "abc"[i % 3], "Block": 1 + i // 4} for i, run in enumerate(_REPLICATED)]
    labels = execute_tool_call("fit_linear_model", {"formula": "y ~ A + Lot", "data": runs})
    assert "Lot" in labels["effects_note"]
    assert labels["factor_levels"] == {"Lot": ["a", "b", "c"]}

    blocks = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B + Block", "data": runs})
    assert "effects" not in blocks
    assert "another model" in blocks["effects_note"]
    chart = execute_tool_call(
        "visualize_doe", {"plot_type": "contour", "analysis_results": blocks, "factors_to_plot": ["A", "B"]}
    )
    # Halfway between the two blocks, which hold one run of each corner, a corner is the mean of its two runs.
    assert chart["plotly"]["data"][0]["z"][0][0] == pytest.approx(_mean_at(_REPLICATED, A=-1, B=-1))


@pytest.mark.parametrize("formula", ["y ~ 0 + A + B", "y ~ A + A:B"])
def test_a_model_that_coding_would_change_has_no_effects(formula: str) -> None:
    """Without its intercept, or a main effect of its interaction, the coded model is another one."""
    runs = [run | {"A": 15 + 5 * run["A"], "B": 3 + 2 * run["B"]} for run in _REPLICATED]
    result = execute_tool_call("fit_linear_model", {"formula": formula, "data": runs})
    assert "effects" not in result
    assert "not the one it is with them coded" in result["effects_note"]
    assert "effects" in execute_tool_call("fit_linear_model", {"formula": formula, "data": _REPLICATED})


def test_the_intercept_comes_after_the_terms() -> None:
    """The position of each term in the list is the one it had before the intercept was among them."""
    result = execute_tool_call("fit_linear_model", {"formula": "y ~ A*B", "data": _REPLICATED})
    assert [row["name"] for row in result["coefficients"]] == ["A", "B", "A:B", "Intercept"]


def test_a_large_fit_is_returned_without_the_second_analysis() -> None:
    """A fit of many runs keeps its coefficients and units, and says why it has no effects."""
    a = np.random.default_rng(8).uniform(150, 200, 9_000)
    columns = {"A": a, "y": 3 + 2 * a} | {f"x{j}": np.cos(j * a) for j in range(1, 6)}
    runs = pd.DataFrame(columns).to_dict("records")
    result = execute_tool_call("fit_linear_model", {"formula": "y ~ A + x1 + x2 + x3 + x4 + x5", "data": runs})
    assert "effects" not in result
    assert "too large" in result["effects_note"]
    assert result["factor_coding"]["A"] == pytest.approx({"low": a.min(), "high": a.max()})
    assert result["coefficients"][0]["coefficient"] == pytest.approx(2)


# ---------------------------------------------------------------------------
# fit_linear_model: a square, by the way its description and its refusals name (INF-29)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("formula", ["y ~ A + A^2", "y ~ A + A**2"])
def test_a_square_is_refused_with_a_way_that_works(formula: str) -> None:
    """The refusal says to put the square in a column, and a fit with that column is the quadratic."""
    a = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 0.0])
    y = np.array([4.1, 2.4, 2.2, 3.0, 5.2, 1.8])
    runs = pd.DataFrame({"A": a, "A_squared": a**2, "y": y}).to_dict("records")
    refusal = execute_tool_call("fit_linear_model", {"formula": formula, "data": runs})["error"]
    assert "put the power in a column of the data" in refusal

    fitted = execute_tool_call("fit_linear_model", {"formula": "y ~ A + A_squared", "data": runs})
    np.testing.assert_allclose([row["coefficient"] for row in fitted["coefficients"]], np.polyfit(a, y, 2)[[1, 0, 2]])
    assert "a column of its own" in _description("fit_linear_model")


# ---------------------------------------------------------------------------
# evaluate_design: a response left in the design matrix (INF-05)
# ---------------------------------------------------------------------------


def _evaluated(runs: list[dict], **options: object) -> dict:
    """Return the D-efficiency and the degrees of freedom of the runs, with what the library warned of."""
    metrics = {"metric": ["d_efficiency", "degrees_of_freedom"]}
    return execute_tool_call("evaluate_design", {"design_matrix": runs, **metrics, **options})


def _responses_named(result: dict) -> list[str]:
    """Return the warnings that a column looks like a response."""
    messages = [warning["message"] for warning in result.get("library_warnings", [])]
    return [message for message in messages if "as a measured response has" in message]


@pytest.mark.parametrize("scale", [1, 0.01])
def test_evaluate_design_names_a_response_left_in_the_matrix(scale: float) -> None:
    """The result is that of three factors, and a warning says which column made it so, within -1 to +1 or not."""
    runs = [run | {"y": run["y"] * scale} for run in _REPLICATED]
    result = _evaluated(runs)
    assert result["degrees_of_freedom"]["model"] == 6  # three factors and their three interactions
    (message,) = _responses_named(result)
    assert "Column 'y' has 8 different values in 8 runs" in message

    alone = _evaluated([{"A": run["A"], "B": run["B"]} for run in runs])
    assert alone["d_efficiency"] == pytest.approx(100)
    assert "library_warnings" not in alone


def test_evaluate_design_takes_a_column_the_model_names_as_the_caller_does() -> None:
    """A formula with the column in it asks for it, so there is nothing to warn of."""
    runs = [run | {"y": run["y"] * 0.01} for run in _REPLICATED]
    assert _responses_named(_evaluated(runs, model="A + B + y")) == []
    assert len(_responses_named(_evaluated(runs, model="A + B"))) == 1


@pytest.mark.parametrize("design_type", ["full_factorial", "ccd", "box_behnken", "dsd", "latin_hypercube", "d_optimal"])
def test_no_factor_of_a_generated_design_is_taken_for_a_response(design_type: str) -> None:
    """Neither a factor of many levels nor the run order is named."""
    factors = [Factor(name=name, low=-1, high=1) for name in "ABC"]
    design = generate_design(factors, design_type=design_type, budget=20, random_state=1).design
    assert _responses_named(_evaluated(pd.DataFrame(design).to_dict("records"))) == []


def test_the_one_continuous_factor_of_a_mixed_design_is_not_taken_for_a_response() -> None:
    """A space-filling design of one continuous factor and one of labels has a value of the first in each run."""
    factors = [Factor(name="T", low=-1, high=1), Factor(name="G", type="categorical", levels=["a", "b"])]
    design = generate_design(factors, design_type="clustered_maxpro", budget=12, random_state=1).design
    assert _responses_named(_evaluated(pd.DataFrame(design).to_dict("records"))) == []


# ---------------------------------------------------------------------------
# mva_fit: a recipe step that gives no number for some rows (INF-16, INF-17)
# ---------------------------------------------------------------------------


def _fitted_with(session: dict, *steps: dict, **options: object) -> dict:
    """Return what ``mva_fit`` answers for a PCA of the session's table after ``steps``."""
    request = {"session": session, "name": "M", "kind": "PCA", "cross_validate": False, "add_steps": list(steps)}
    return execute_tool_call("mva_fit", request | options)


@pytest.mark.parametrize("expression", ["1 / 0", "a + 1 / 0", "0 ** -1 * a"])
def test_a_division_of_constants_by_zero_is_an_error_of_its_step(session: dict, expression: str) -> None:
    """The tool answers with the step, where Python's ZeroDivisionError came out of it."""
    error = _fitted_with(session, {"kind": "add_column", "name": "z", "expression": expression})["error"]
    assert error.startswith(f"Step 1 (Add the column z = {expression}) failed")


@pytest.mark.parametrize(
    ("expression", "n_rows"),
    [("a / c", 1), ("a / 0", 20), ("log(c)", 1)],  # c is 0 in the first row alone
)
def test_infinity_is_an_error_that_names_its_step(session: dict, expression: str, n_rows: int) -> None:
    """The refusal gives the column, the rows and the step, not scikit-learn's "Input X contains infinity"."""
    error = _fitted_with(session, {"kind": "add_column", "name": "z", "expression": expression})["error"]
    assert f"'z' holds infinity in {n_rows} of 20 rows" in error
    assert f"step 1 (Add the column z = {expression})" in error


def test_rows_of_infinity_that_a_later_step_leaves_out_do_no_harm(session: dict) -> None:
    """A division by a cell of 0 is reported and is not refused, so the row can be filtered out as before."""
    divide = {"kind": "add_column", "name": "z", "expression": "abs(a) / c"}
    leave_out = {"kind": "filter_rows", "expression": "z < 1e9", "reason": "c is 0"}
    model = _fitted_with(session, divide, leave_out)["model"]
    assert model["n_rows_fitted"] == 19
    assert [(at["step"], at["n_infinite"], at["n_missing"]) for at in model["values_lost"]] == [(1, 1, 0)]


@pytest.mark.parametrize("function", ["log10", "sqrt"])
def test_values_outside_a_functions_domain_are_counted_and_named(session: dict, function: str) -> None:
    """Each negative value of ``a`` becomes a missing cell, which the result counts and a warning names."""
    a = np.random.default_rng(5).normal(size=(20, 2)).round(3)[:, 0]
    result = _fitted_with(session, {"kind": "transform", "column": "a", "function": function})
    (lost,) = result["model"]["values_lost"]
    n_negative = int((a < 0).sum())
    assert (lost["step"], lost["column"], lost["n_missing"], lost["n_infinite"]) == (1, "a", n_negative, 0)
    (warning,) = result["library_warnings"]
    assert f"Step 1 (Transform a with {function}) gave a missing cell in {n_negative} of 20 rows" in warning["message"]
    assert "values_lost" in _description("mva_fit")


def test_a_result_too_large_to_hold_is_not_blamed_on_the_values_a_function_takes() -> None:
    """The square of 1e200 is infinity by its size: 1e200 is a value that ``power`` takes."""
    from process_improve.workbench.recipe import Recipe, SourceFile, Transform

    recipe = Recipe(SourceFile("t.csv"), (Transform("a", "power", constant=2.0),))
    with pytest.warns(UserWarning, match="a result too large to hold is infinity"):
        squared = recipe.apply(pd.DataFrame({"a": [1e200, 2.0]}))
    assert squared["a"].tolist() == [np.inf, 4.0]


def test_a_cell_that_was_missing_before_the_step_is_not_counted() -> None:
    """Only a value that was a number is lost: a missing cell and a text are passed over, and so is an integer."""
    text = "id,a,b,lot\n" + "\n".join(f"{i},{'' if i == 2 else i + 1},{(i * 7) % 5},x" for i in range(10))
    opened = execute_tool_call("mva_open", {"source": {"csv": text}})["session"]
    steps = [
        {"kind": "transform", "column": "a", "function": "log"},
        {"kind": "add_column", "name": "same", "expression": "(lot == 'x') * 2.0"},
        {"kind": "add_column", "name": "one", "expression": "1 / 1"},
    ]
    result = _fitted_with(opened, *steps, x_columns=["a", "b"])
    assert result["model"]["values_lost"] == []
    assert "library_warnings" not in result


def test_infinity_in_new_rows_is_refused_by_name(session: dict) -> None:
    """New rows go through the steps of the model, and through the same check."""
    transform = {"kind": "transform", "column": "c", "function": "log10", "constant": 1}
    fitted = _fitted_with(session, transform)
    request = {"session": fitted["session"], "model": "M", "csv": "id,a,b,c\nnew,0.1,0.2,-1\n"}
    error = execute_tool_call("mva_predict", request)["error"]
    assert "'c' holds infinity in 1 of 1 rows" in error


def test_infinity_in_the_source_is_refused_without_blaming_a_step() -> None:
    """A cell of the file that reads as infinity comes from no step."""
    text = "id,a,b\n" + "\n".join(f"{i},{'inf' if i == 3 else i},{(i * 7) % 5}" for i in range(10))
    opened = execute_tool_call("mva_open", {"source": {"csv": text}})["session"]
    error = _fitted_with(opened)["error"]
    assert "'a' holds infinity in 1 of 10 rows" in error
    assert "It comes from" not in error


# ---------------------------------------------------------------------------
# Descriptions held against the code: a field, a default, a meaning (INF-06, INF-07, UNI-13)
# ---------------------------------------------------------------------------


def _field(tool: str, name: str) -> dict:
    """Return one field of a tool's input schema, as an assistant reads it."""
    return get_tool_specs(names=[tool])[0]["input_schema"]["properties"][name]


def test_no_tool_sends_a_known_sigma_to_an_analysis_that_takes_none() -> None:
    """The Python function takes ``sigma`` and the tool does not; both power options say so."""
    assert "sigma" in inspect.signature(analyze_experiment).parameters
    assert "sigma" not in get_tool_specs(names=["analyze_experiment"])[0]["input_schema"]["properties"]
    assert "The analyze_experiment tool takes no sigma" in _field("evaluate_design", "sigma_known")["description"]
    assert "the analyze_experiment tool cannot" in _field("visualize_doe", "sigma_known")["description"]
    with pytest.raises(ToolInputInvalidError):
        execute_tool_call("analyze_experiment", {"design_matrix": _FACTORIAL, "response_column": "y", "sigma": 1.0})


def test_the_response_is_a_column_of_the_design_matrix() -> None:
    """The description offered a response beside the matrix, which no field takes."""
    factors = [{"A": run["A"], "B": run["B"]} for run in _FACTORIAL]
    result = execute_tool_call("analyze_experiment", {"design_matrix": factors, "response_column": "y"})
    assert "'y' not found" in result["error"]
    assert "separate column" not in _description("analyze_experiment")
    assert "and the response column" in _field("analyze_experiment", "design_matrix")["description"]


def test_the_trade_off_table_takes_the_budgets_it_says() -> None:
    """Two runs are a budget, and three are not."""
    assert "from 2 to 128" in _field("trade_off_table", "runs")["description"]
    assert "error" not in execute_tool_call("trade_off_table", {"runs": [2, 128], "factors": [2]})
    assert (
        "power of 2 between 2 and 128" in execute_tool_call("trade_off_table", {"runs": [3], "factors": [2]})["error"]
    )


def test_the_default_outlier_test_is_the_classical_one() -> None:
    """The description names the default the schema has, and the answer is that of the test on the mean and std."""
    assert _field("detect_outliers", "robust_variant")["default"] is False
    assert "The default is the classical test" in _description("detect_outliers")
    values = [9.6, 10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 10.0, 9.9, 10.9]
    result = execute_tool_call("detect_outliers", {"values": values, "max_outliers_to_detect": 1})
    # Grubbs' two-sided test at alpha over the ten values, whole: its critical value reads alpha / (2 n).
    n, t = 10, stats.t.ppf(1 - 0.05 / 20, 8)
    critical = (n - 1) / np.sqrt(n) * np.sqrt(t**2 / (n - 2 + t**2))
    farthest = np.max(np.abs(np.array(values) - np.mean(values))) / np.std(values, ddof=1)
    assert result["outlier_indices"] == ([9] if farthest > critical else [])
    assert "as a whole" in _field("detect_outliers", "alpha")["description"]


@pytest.mark.slow
def test_alpha_is_the_level_of_the_outlier_test_as_a_whole() -> None:
    """Searching for five outliers in normal data with none finds any in alpha of the samples, not five times that."""

    def finds_one(rng: np.random.Generator) -> bool:
        return execute_tool_call("detect_outliers", {"values": rng.normal(size=30).tolist()})["n_outliers_found"] > 0

    assert_rate(finds_one, 0.05)


def test_a_constant_sample_is_no_evidence_against_normality() -> None:
    """No statistic was worked out, and the text no longer says that the data are not normal."""
    result = execute_tool_call("normality_test", {"values": [5.0] * 8})
    assert "all equal" in result["interpretation"]
    assert "evidence that" not in result["interpretation"]
    assert "all equal" in _description("normality_test")


@pytest.mark.parametrize(("shape", "is_normal"), [(1, True), (4, False)])
def test_a_sample_that_varies_is_judged_as_before(shape: int, is_normal: bool) -> None:
    """The text follows the Shapiro-Wilk test: normal scores pass it, and their fourth powers do not."""
    values = stats.norm.ppf((np.arange(1, 31) - 0.5) / 30) ** shape
    result = execute_tool_call("normality_test", {"values": values.tolist()})
    assert result["is_normal"] is is_normal is bool(stats.shapiro(values).pvalue >= 0.05)
    assert ("appear consistent" in result["interpretation"]) is is_normal


@pytest.mark.parametrize(("chart_type", "reads_style"), [("holt_winters", False), ("shewhart", True), ("ewma", True)])
def test_style_is_said_to_matter_only_where_it_does(chart_type: str, reads_style: bool) -> None:
    """The default chart type gives one target and spread whichever style is asked for."""
    assert _field("control_chart", "chart_type")["default"] == "holt_winters"
    assert "The holt_winters chart does not read it" in _field("control_chart", "style")["description"]
    for n in (9, 40):
        request = {"values": np.random.default_rng(4).normal(size=n).tolist(), "chart_type": chart_type}
        robust, regular = (
            execute_tool_call("control_chart", request | {"style": style}) for style in ("robust", "regular")
        )
        same = (robust["target"], robust["spread"]) == (regular["target"], regular["spread"])
        assert same is not reads_style


def test_a_low_cpk_is_not_called_out_of_spec_output() -> None:
    """Every measurement here is within its limits, and Cpk is below 1."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = execute_tool_call("process_capability", {"values": values, "lower_spec": 0.5, "upper_spec": 5.5})
    assert 0 < result["cpk"] < 1
    assert "within 3 standard deviations" in result["interpretation"]
    assert "out-of-spec" not in result["interpretation"] + _description("process_capability")


def test_a_center_beyond_a_limit_is_not_called_near_it() -> None:
    """Every measurement here is out of specification, 16 above a limit of 12."""
    result = execute_tool_call("process_capability", {"values": [27.0, 28.0, 29.0, 28.5, 27.5], "upper_spec": 12.0})
    assert result["cpk"] < 0
    assert "out of spec" in result["interpretation"]
    assert "within" not in result["interpretation"]


# ---------------------------------------------------------------------------
# interactions: two docstrings held against what the functions do (INF-31)
# ---------------------------------------------------------------------------


def test_many_equal_values_split_unevenly_at_their_median() -> None:
    """With 70% zeros the median is 0 and 30% of the rows are high, as the notes of ``pair_coverage`` say."""
    a = np.r_[np.zeros(28), np.arange(1.0, 13.0)]
    _, detail = pair_coverage(a, np.random.default_rng(2).normal(size=40))
    assert detail["threshold_a"] == 0
    assert (detail["low_low"] + detail["low_high"], detail["high_low"] + detail["high_high"]) == (28, 12)
    assert "70% zeros" in pair_coverage.__doc__


@pytest.mark.parametrize(("n_rows", "left_out"), [(8, 0), (9, 1)])
def test_an_odd_row_is_left_out_of_each_split(n_rows: int, left_out: int) -> None:
    """The halves of a split share no row, and hold every row only when their number is even."""
    halves: list[list[int]] = []

    def select(x: pd.DataFrame, _: pd.DataFrame) -> list[str]:
        halves.append(x.index.tolist())
        return ["a"]

    stability_selection(select, pd.DataFrame({"a": range(n_rows)}), pd.DataFrame({"y": range(n_rows)}), n_iter=5)
    for first, second in zip(halves[::2], halves[1::2], strict=True):
        assert not set(first) & set(second)
        assert n_rows - len(first) - len(second) == left_out
    assert "odd" in stability_selection.__doc__
