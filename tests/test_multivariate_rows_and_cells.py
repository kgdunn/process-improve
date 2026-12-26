"""What is computed after a multivariate fit reads the rows and the cells the fit used, in the order given (#1986).

Every expected value is computed here, from numpy, scipy, scikit-learn, or the same estimator fitted to
the subset written out in the test.
"""

from __future__ import annotations

import json
import os
import pathlib
import pickle
import re
import subprocess
import sys
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from plotly.subplots import make_subplots
from scipy.stats import norm
from scipy.stats import t as t_dist
from sklearn.base import clone
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from process_improve.multivariate._common import score_observed
from process_improve.multivariate._plsda import _bayes_threshold, _one_column
from process_improve.multivariate.methods import (
    FPCA,
    MBPCA,
    MBPLS,
    PCA,
    PLS,
    PLSDA,
    PRM,
    TPLS,
    DataFrameDict,
    MCUVScaler,
    NotEnoughVarianceError,
    SpecificationWarning,
    make_tpls_scorer,
)
from tests._rates import assert_rate

LDPE = pathlib.Path(__file__).parents[1] / "src/process_improve/datasets/multivariate/LDPE/LDPE.csv"
RED = '{"color": "red"}'
BLUE = '{"color": "blue"}'


@pytest.fixture
def ldpe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return LDPE's 14 process variables and 5 quality variables."""
    values = pd.read_csv(LDPE, index_col=0)
    return values.iloc[:, :14], values.iloc[:, 14:]


# --- MV2-08: a plot keeps the order of the rows ------------------------------------------------


def _named_rows_model() -> PCA:
    """Return a PCA of 40 rows whose labels are text."""
    X = pd.DataFrame(np.random.default_rng(3).normal(size=(40, 4)), index=[f"b{i:02d}" for i in range(40)])
    return PCA(n_components=3).fit(MCUVScaler().fit_transform(X))


@pytest.mark.parametrize(("plot", "attribute"), [("spe_plot", "spe_"), ("t2_plot", "hotellings_t2_")])
def test_a_highlighted_row_leaves_the_others_in_order(plot: str, attribute: str) -> None:
    """The points, and the axis they stand on, are in the order of the rows, highlighted rows included."""
    model = _named_rows_model()
    expected = getattr(model, attribute).iloc[:, -1]
    named = ["b30", "b07", "b21"]  # out of order, and b07 is claimed by the first key
    settings = {"show_limit": False}
    fig = getattr(model, plot)(items_to_highlight={RED: named, BLUE: ["b07", "b01", "absent"]}, settings=settings)

    plain, red, blue = fig.data
    assert list(plain.x) == [label for label in expected.index if label not in {*named, "b01"}]
    assert list(red.x) == ["b07", "b21", "b30"]
    assert list(blue.x) == ["b01"]
    for trace in fig.data:
        np.testing.assert_array_equal(trace.y, expected.loc[list(trace.x)].to_numpy())
        assert list(trace.text) == list(trace.x)
    # Plotly lays text labels out as they first appear, the highlighted ones last, unless it is given the order.
    assert fig.layout.xaxis.categoryorder == "array"
    assert list(fig.layout.xaxis.categoryarray) == list(expected.index)


@pytest.mark.parametrize("depth", [-1, 3])
def test_a_score_plot_draws_its_points_in_the_order_of_the_rows(depth: int) -> None:
    """The score plot, in two and three dimensions, lists the scores as the model holds them."""
    model = _named_rows_model()
    fig = model.score_plot(pc_depth=depth, items_to_highlight={RED: ["b30", "b07"]}, settings={"show_ellipse": False})
    assert list(fig.data[0].text) == [label for label in model.scores_.index if label not in {"b30", "b07"}]
    assert list(fig.data[1].text) == ["b07", "b30"]
    for trace in fig.data:
        scores = model.scores_.loc[list(trace.text)]
        np.testing.assert_array_equal(trace.x, scores[1].to_numpy())
        np.testing.assert_array_equal(trace.y, scores[2].to_numpy())
        if depth == 3:
            np.testing.assert_array_equal(trace.z, scores[3].to_numpy())


@pytest.mark.parametrize("highlight", [None, {RED: ["b"]}])
def test_rows_with_one_label_are_each_drawn_once(highlight: dict | None) -> None:
    """Two rows of one label are two points, each at its own value."""
    X = pd.DataFrame(np.random.default_rng(3).normal(size=(6, 3)), index=["a", "a", "b", "b", "c", "d"])
    model = PCA(n_components=2).fit(MCUVScaler().fit_transform(X))
    fig = model.spe_plot(items_to_highlight=highlight, settings={"show_limit": False})
    drawn = [(x, y) for trace in fig.data for x, y in zip(trace.x, trace.y, strict=True)]
    assert sorted(drawn) == sorted(zip(X.index, model.spe_[2], strict=True))


@pytest.mark.slow
def test_the_order_does_not_change_with_the_python_process() -> None:
    """Two processes with other hash seeds draw one figure: a set of text labels has another order in each."""
    script = (
        "import json, numpy as np, pandas as pd\n"
        "from process_improve.multivariate.methods import PCA\n"
        "X = pd.DataFrame(np.random.default_rng(3).normal(size=(40, 4)), index=[f'b{i:02d}' for i in range(40)])\n"
        "model = PCA(n_components=2).fit(X - X.mean())\n"
        "red = {'{\"color\": \"red\"}': ['b30', 'b07']}\n"
        "figs = [model.spe_plot(items_to_highlight=red, settings={'show_limit': False}),\n"
        "        model.t2_plot(items_to_highlight=red, settings={'show_limit': False}),\n"
        "        model.score_plot(items_to_highlight=red, settings={'show_ellipse': False})]\n"
        "print(json.dumps([[list(t.text) for t in fig.data] for fig in figs]))\n"
    )
    drawn = [
        json.loads(
            subprocess.run(  # noqa: S603 - this interpreter, on the script above
                [sys.executable, "-c", script],
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            ).stdout
        )
        for seed in ("1", "2")
    ]
    rows = [f"b{i:02d}" for i in range(40)]
    expected = [[row for row in rows if row not in {"b07", "b30"}], ["b07", "b30"]]
    assert drawn[0] == [expected] * 3
    assert drawn[1] == drawn[0]


# --- MV1-04: a weighted fit scores a row with a gap from the rows it used -----------------------


def _with_gaps(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with one missing cell in the first, two in the second and none in the third."""
    rows = rows.copy()
    rows.iloc[0, 1] = np.nan
    rows.iloc[1, [0, 3]] = np.nan
    return rows


def test_a_row_with_gaps_is_scored_as_by_the_fit_to_the_rows_of_weight_one(ldpe: tuple) -> None:
    """Weights of 0 and 1 give an incomplete new row what the fit without the rows of weight 0 gives it."""
    X, Y = ldpe
    X = X.astype(float)
    aside = np.arange(5, 50, 9)
    X.iloc[aside] += 8 * X.std().to_numpy() * np.random.default_rng(1).choice([-1, 1], size=(len(aside), X.shape[1]))
    weights = np.ones(len(X))
    weights[aside] = 0.0
    new = _with_gaps(ldpe[0].iloc[[2, 20, 30]])

    weighted = PLS(n_components=3).fit(X, Y, sample_weight=weights)
    subset = PLS(n_components=3).fit(X[weights > 0], Y[weights > 0])
    for name in ("scores", "spe", "y_hat", "cumulative_hotellings_t2"):
        np.testing.assert_allclose(weighted.diagnose(new)[name], subset.diagnose(new)[name], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(weighted.predict(new), subset.predict(new), rtol=1e-9)
    np.testing.assert_allclose(weighted.project(new).scores, subset.project(new).scores, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("scale", [1.0, 1e-6, 300.0])
def test_a_row_with_a_gap_is_scored_by_the_weighted_regression(scale: float) -> None:
    """Weights that are not 0 or 1 count each residual row as they count its scores, in any units of the weights.

    Trimmed score regression (Arteaga and Ferrer, 2002) is written out: with S the weighted covariance of the
    observed columns, about the center of the fit, ``t = Theta P'R (R'S R)^-1 R'z``.
    """
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(30, 2)) @ rng.normal(size=(2, 5)) + 0.4 * rng.normal(size=(30, 5)))
    Y = pd.DataFrame(X.to_numpy() @ rng.normal(size=(5, 1)) + 0.3 * rng.normal(size=(30, 1)))
    weights = rng.uniform(0.0, 2.0, size=30)
    weights[:4] = 0.0
    model = PLS(n_components=2).fit(X, Y, sample_weight=weights * scale)

    # The scaling, the variances and the residuals of the fit, each over the rows in their weights.
    kept, w = X.to_numpy()[4:], weights[4:]
    center, spread = kept.mean(axis=0), kept.std(axis=0, ddof=1)  # the scaler reads the rows of weight above 0
    P, R = model.x_loadings_.to_numpy(), model.direct_weights_.to_numpy()
    Z = (kept - center) / spread
    n_effective = w.sum() ** 2 / (w**2).sum()
    per_row = w / w.sum() * n_effective / (n_effective - 1)
    scores = Z @ R
    residuals = Z - scores @ P.T
    theta = np.diag(per_row @ scores**2)
    seen = np.array([True, False, True, True, True])
    covariance = P[seen] @ theta @ P[seen].T + (residuals[:, seen] * per_row[:, None]).T @ residuals[:, seen]
    row = kept[0] * 1.1
    z = ((row - center) / spread)[seen]
    expected = theta @ P[seen].T @ R[seen] @ np.linalg.solve(R[seen].T @ covariance @ R[seen], R[seen].T @ z)

    gappy = pd.DataFrame([np.where(seen, row, np.nan)])
    np.testing.assert_allclose(model.transform(gappy).to_numpy()[0], expected, rtol=1e-8)


def test_a_robust_fit_scores_a_gap_as_by_the_fit_to_the_rows_of_weight_one() -> None:
    """PRM is a weighted PLS: the rows its caller sets aside do not come back through a missing cell either."""
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(60, 2)) @ rng.normal(size=(2, 5)) + 0.3 * rng.normal(size=(60, 5)))
    y = pd.DataFrame(X.to_numpy() @ rng.normal(size=(5, 1)) + 0.3 * rng.normal(size=(60, 1)))
    weights = np.r_[np.zeros(6), np.ones(54)]
    X.iloc[:6] += 10 * rng.choice([-1, 1], size=(6, 5))
    new = _with_gaps(X.iloc[[10, 20, 30]])
    weighted = PRM(n_components=2).fit(X, y, sample_weight=weights)
    subset = PRM(n_components=2).fit(X.iloc[6:], y.iloc[6:])
    np.testing.assert_allclose(weighted.transform(new), subset.transform(new), rtol=1e-6)


def test_a_weighted_fit_of_square_blocks_scores_its_rows() -> None:
    """As many rows as columns of X and of Y: the scores rebuilt from equal weights are the unweighted fit's."""
    rng = np.random.default_rng(5)
    X, Y = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
    weighted = PLS(n_components=2).fit(X, Y, sample_weight=np.full(5, 3.0))
    unweighted = PLS(n_components=2).fit(X, Y)
    np.testing.assert_allclose(weighted.scores_, unweighted.scores_, rtol=1e-7)
    np.testing.assert_allclose(weighted.y_scores_, unweighted.y_scores_, rtol=1e-7)


# --- MV1-05: the prediction interval counts the rows the fit used --------------------------------


def _half_width(model: PLS, new: pd.DataFrame, **settings) -> np.ndarray:
    interval = model.prediction_interval(new, **settings)
    return ((interval.upper - interval.lower) / 2).to_numpy()


def test_the_prediction_interval_is_that_of_the_fit_to_the_rows_of_weight_one(ldpe: tuple) -> None:
    """With weights of 0 and 1 the interval is the unweighted fit's on the rows of weight 1."""
    X, Y = ldpe
    weights = np.ones(len(X))
    weights[::2] = 0.0
    new = X.iloc[[1, 4, 9]]
    weighted = PLS(n_components=3).fit(X, Y, sample_weight=weights)
    subset = PLS(n_components=3).fit(X[weights > 0], Y[weights > 0])
    np.testing.assert_allclose(_half_width(weighted, new), _half_width(subset, new), rtol=1e-8)
    cv = subset.cross_validate(X[weights > 0], Y[weights > 0], cv=5, random_state=0, show_progress=False)
    np.testing.assert_allclose(
        _half_width(weighted, new, cv_result=cv), _half_width(subset, new, cv_result=cv), rtol=1e-8
    )


def test_the_prediction_interval_of_any_weights_is_the_documented_formula(ldpe: tuple) -> None:
    """The half-width is ``t s sqrt(1 + 1/N + T2/(N - 1))``, N the effective number of rows."""
    X, Y = ldpe
    weights = np.random.default_rng(0).uniform(0, 3, size=len(X))
    model = PLS(n_components=2).fit(X, Y, sample_weight=weights)
    new = X.iloc[[1, 4, 9]]
    n = weights.sum() ** 2 / (weights**2).sum()
    left = (Y - model.predict(X)).to_numpy()
    s = np.sqrt((weights / weights.sum()) @ left**2 * n / (n - 3))
    t2 = model.diagnose(new).cumulative_hotellings_t2.iloc[:, -1].to_numpy()
    expected = t_dist.ppf(0.975, n - 3) * np.sqrt(1 + 1 / n + t2 / (n - 1))[:, None] * s
    np.testing.assert_allclose(_half_width(model, new), expected, rtol=1e-9)


@pytest.mark.slow
def test_the_prediction_interval_of_a_weighted_fit_covers_at_its_level() -> None:
    """12 of 30 rows kept, with all the components of X, so the interval is least squares' exact one: 5% miss."""
    weights = np.r_[np.ones(12), np.zeros(18)]

    def misses(rng: np.random.Generator) -> bool:
        X = rng.normal(size=(31, 2))
        y = X @ [1.0, -0.5] + rng.normal(size=31)
        y[12:30] += 20  # rows set aside
        model = PLS(n_components=2).fit(X[:30], y[:30], sample_weight=weights)
        interval = model.prediction_interval(X[30:])
        return not interval.lower.iloc[0, 0] <= y[30] <= interval.upper.iloc[0, 0]

    assert_rate(misses, 0.05, draws=1000)


# --- MV2-05: a supplementary variable is correlated over the rows that have it ------------------


def test_a_supplementary_variable_with_gaps_is_correlated_over_its_own_rows(ldpe: tuple) -> None:
    """Each correlation is numpy.corrcoef's over the rows where the variable has a value."""
    X, Y = ldpe
    model = PCA(n_components=3).fit(MCUVScaler().fit_transform(X))
    passive = Y.astype(float)
    passive.iloc[3, 1] = np.nan
    passive.iloc[[3, 10, 11], 2] = np.nan
    passive.iloc[3, 4] = np.nan  # the pattern of the second column, in another place
    expected = pd.DataFrame(
        [
            [np.corrcoef(passive.loc[seen, name], model.scores_.loc[seen, a])[0, 1] for a in (1, 2, 3)]
            for name, seen in passive.notna().items()
        ],
        index=passive.columns,
        columns=[1, 2, 3],
    )
    pd.testing.assert_frame_equal(model.project_variables(passive), expected, rtol=1e-12)


def test_a_supplementary_variable_that_says_nothing_of_a_correlation() -> None:
    """One that does not vary keeps its 0; one with a single value, or none, has no correlation: NaN."""
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(12, 3)))
    model = PCA(n_components=2).fit(X - X.mean())
    # The mean of twelve 0.1 rounds, so without a rule of its own the constant correlates its rounding error.
    passive = pd.DataFrame({"constant": [0.1] * 12, "present": [0.0, 1.0] * 6, "one": [1.0] + [np.nan] * 11})
    passive["none"], passive["two"] = np.nan, [1.0, 3.0] + [np.nan] * 10
    assert (passive["constant"] - passive["constant"].mean()).any()
    projected = model.project_variables(passive)
    assert (projected.loc["constant"] == 0).all()
    assert projected.loc[["one", "none"]].isna().to_numpy().all()
    expected = [np.corrcoef(passive["present"], model.scores_[a])[0, 1] for a in (1, 2)]
    np.testing.assert_allclose(projected.loc["present"], expected, rtol=1e-12)
    # Two values lie on a line, up or down it as the score goes between the two rows.
    np.testing.assert_allclose(projected.loc["two"], np.sign(model.scores_.iloc[1] - model.scores_.iloc[0]), rtol=1e-12)


def test_a_supplementary_variable_is_correlated_in_the_weights_of_the_fit(ldpe: tuple) -> None:
    """Weights of 0 and 1 give the correlations of the fit to the rows of weight 1; others, numpy.cov's."""
    X, Y = ldpe
    X = X.astype(float)
    X.iloc[::3] += 1000 * np.random.default_rng(1).normal(size=X.iloc[::3].shape)
    passive = X[["Tin", "z1"]].copy()
    passive.iloc[4, 1] = np.nan
    weights = np.ones(len(X))
    weights[::3] = 0.0
    kept = weights > 0
    weighted = PLS(n_components=2).fit(X, Y, sample_weight=weights).project_variables(passive)
    subset = PLS(n_components=2).fit(X[kept], Y[kept]).project_variables(passive[kept])
    pd.testing.assert_frame_equal(weighted, subset, rtol=1e-8)
    aside = pd.DataFrame({"only there": np.where(kept, np.nan, np.arange(len(X)))})
    assert PLS(n_components=2).fit(X, Y, sample_weight=weights).project_variables(aside).isna().all(axis=None)

    weights = np.random.default_rng(2).uniform(0, 2, size=len(X))
    model = PLS(n_components=2).fit(X, Y, sample_weight=weights)
    for name, seen in passive.notna().items():
        together = np.column_stack([passive[name], model.scores_])[seen]
        cov = np.cov(together, rowvar=False, aweights=weights[seen])
        expected = cov[0, 1:] / np.sqrt(cov[0, 0] * np.diag(cov)[1:])
        np.testing.assert_allclose(model.project_variables(passive).loc[name], expected, rtol=1e-9)


# --- MV3-01: PLS-DA's Bayes rule counts the evidence once ---------------------------------------


def _unbalanced(ldpe: tuple) -> tuple[pd.DataFrame, np.ndarray]:
    """Return LDPE's process variables and two classes of its conversion, 40 rows and 14, that overlap."""
    X, Y = ldpe
    noise = np.random.default_rng(5).normal(size=len(X))
    signal = Y["Conv"].rank().to_numpy() / len(X) + 0.35 * noise
    return X, np.where(signal >= np.sort(signal)[-14], "high", "low")


@pytest.mark.parametrize("priors", ["empirical", "uniform", [0.05, 0.95]])
def test_two_class_probabilities_are_the_posterior_of_the_stated_gaussians(ldpe: tuple, priors: str | list) -> None:
    """Bayes' rule is written out with scipy's normal density, on the indicator of either class."""
    X, labels = _unbalanced(ldpe)
    model = PLSDA(n_components=2, decision_rule="bayes", priors=priors).fit(X, labels)
    values = model.predictions_["high"].to_numpy()
    inside = labels == "high"
    prior = {"empirical": 14 / 54, "uniform": 0.5}[priors] if isinstance(priors, str) else priors[0]
    joint_high = prior * norm.pdf(values, values[inside].mean(), values[inside].std(ddof=1))
    joint_low = (1 - prior) * norm.pdf(values, values[~inside].mean(), values[~inside].std(ddof=1))
    posterior = joint_high / (joint_high + joint_low)

    proba = model.predict_proba(X)
    assert model.classes_.tolist() == ["high", "low"]
    np.testing.assert_allclose(proba[:, 0], posterior, rtol=1e-8)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-14)
    np.testing.assert_array_equal(model.predict(X), np.where(posterior > 0.5, "high", "low"))


@pytest.mark.parametrize("priors", ["empirical", [0.4, 0.6], [0.7, 0.3]])
def test_the_two_class_rule_changes_class_at_the_reported_thresholds(ldpe: tuple, priors: str | list) -> None:
    """Rows placed just either side of ``thresholds_``, on the line between two rows, get the two classes."""
    X, labels = _unbalanced(ldpe)
    model = PLSDA(n_components=2, decision_rule="bayes", priors=priors).fit(X, labels)
    threshold = model.thresholds_
    assert threshold["high"] + threshold["low"] == pytest.approx(1.0, abs=1e-9)
    values = model.decision_function(X)["high"]
    low, high = X.loc[values.idxmin()], X.loc[values.idxmax()]
    wanted = threshold["high"] + np.array([-1e-6, 1e-6])
    along = (wanted - values.min()) / (values.max() - values.min())  # the indicator is linear in the row
    rows = pd.DataFrame([low + f * (high - low) for f in along])
    np.testing.assert_allclose(model.decision_function(rows)["high"], wanted, atol=1e-9)
    assert model.predict(rows).tolist() == ["low", "high"]
    np.testing.assert_allclose(model.predict_proba(rows), 0.5, atol=1e-3)


@pytest.mark.parametrize(
    ("mean_in", "sd_in", "mean_out", "sd_out", "prior"),
    [
        (0.46, 0.17, 0.19, 0.21, 0.26),  # the crossing is past the mean of the class
        (0.19, 0.21, 0.46, 0.17, 0.74),  # the same two groups, read from the other class
        (1.0, 0.5, 0.0, 0.4, 0.95),  # past the mean of the others
        (46.0, 17.0, 19.0, 21.0, 0.26),  # the first, in units a hundred times smaller
    ],
)
def test_a_threshold_past_a_mean_is_still_where_the_densities_cross(
    mean_in: float, sd_in: float, mean_out: float, sd_out: float, prior: float
) -> None:
    """A prior far from even puts the crossing outside the two means; the midpoint was reported there."""
    threshold = _bayes_threshold(mean_in, sd_in, mean_out, sd_out, prior)
    assert not min(mean_in, mean_out) < threshold < max(mean_in, mean_out)
    step = np.sign(mean_in - mean_out) * 1e-6
    t = threshold + np.array([-step, 0.0, step])
    ratio = prior * norm.pdf(t, mean_in, sd_in) / ((1 - prior) * norm.pdf(t, mean_out, sd_out))
    assert ratio[0] < 1 < ratio[2]
    assert ratio[1] == pytest.approx(1.0, rel=1e-9)


# --- MV1-09: every component the data have, and no more -----------------------------------------


def _assert_one_model(actual: PCA | PLS, expected: PCA | PLS) -> None:
    """Every fitted array of the two models is equal to the bit."""
    for name in (
        "scores_",
        "spe_",
        "hotellings_t2_",
        "r2_cumulative_",
        "r2_per_variable_",
        "scaling_factor_for_scores_",
    ):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)
    np.testing.assert_array_equal(actual.fitting_info_["iterations"], expected.fitting_info_["iterations"])
    assert actual.n_components_ == expected.n_components_
    assert actual.fitting_info_["timing"].shape == (actual.n_components_,)


@pytest.mark.parametrize("rows", [6, 14])
def test_none_fits_the_rank_of_centered_data_with_no_more_rows_than_columns(ldpe: tuple, rows: int) -> None:
    """N centered rows of 14 columns have a rank of N - 1 (numpy's), so that is the count, without a warning."""
    X, Y = ldpe
    X, Y = X.iloc[:rows], Y.iloc[:rows]
    scaled = MCUVScaler().fit_transform(X)
    rank = np.linalg.matrix_rank(scaled.to_numpy(), tol=1e-8)
    assert rank == rows - 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pca = PCA(n_components=None, algorithm="nipals", max_iter=20_000).fit(scaled)
        pls = PLS(n_components=None, max_iter=20_000).fit(X, Y)
    _assert_one_model(pca, PCA(n_components=rank, algorithm="nipals", max_iter=20_000).fit(scaled))
    _assert_one_model(pls, PLS(n_components=rank, max_iter=20_000).fit(X, Y))
    np.testing.assert_allclose(pca.scores_ @ pca.loadings_.T, scaled, atol=1e-6)
    least_squares, *_ = np.linalg.lstsq(scaled, Y - Y.mean(), rcond=None)
    np.testing.assert_allclose(pls.predict(X), Y.mean().to_numpy() + scaled @ least_squares, rtol=1e-6)


def test_none_fits_the_rank_when_columns_repeat_or_rows_have_no_weight() -> None:
    """The variance decides, whatever used it up: a copied column, a row of weight 0, or a Y fitted exactly."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(20, 5)))
    Y = pd.DataFrame(rng.normal(size=(20, 1)))
    X[4] = X[3]
    assert PCA(n_components=None, algorithm="nipals").fit(X - X.mean()).n_components_ == 4
    assert PLS(n_components=None).fit(X, Y).n_components_ == 4

    weights = np.r_[np.zeros(15), np.ones(5)]
    weighted = PLS(n_components=None).fit(X, Y, sample_weight=weights)
    subset = PLS(n_components=None).fit(X[15:], Y[15:])
    assert weighted.n_components_ == subset.n_components_ == 4
    np.testing.assert_allclose(weighted.predict(X), subset.predict(X), rtol=1e-8)
    assert weighted.scores_.shape == weighted.y_scores_.shape == (20, 4)
    np.testing.assert_allclose(weighted.scores_[15:], subset.scores_, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(weighted.scores_[:15], weighted.transform(X[:15]), rtol=1e-6, atol=1e-9)

    # Columns that are uncorrelated and of one length: the first component fits a combination of them exactly.
    even = np.linalg.qr(X - X.mean())[0][:, :4]
    model = PLS(n_components=None).fit(even, 3 + even @ [1.0, 2.0, -1.0, 0.5])
    assert model.n_components_ == 1
    np.testing.assert_allclose(model.predict(even)[0], 3 + even @ [1.0, 2.0, -1.0, 0.5], rtol=1e-12)


def test_a_count_cut_to_the_sizes_is_cut_to_the_variance() -> None:
    """A count above min(N, K) warns twice, the second time with the count fitted; one within them is refused."""
    X = pd.DataFrame(np.random.default_rng(1).normal(size=(6, 9)))
    centered = X - X.mean()
    for fit in (
        lambda count: PCA(n_components=count, algorithm="nipals").fit(centered),
        lambda count: PLS(n_components=count).fit(X, X[[0, 1]].cumsum()),
    ):
        with pytest.warns(SpecificationWarning) as record:
            assert fit(9).n_components_ == 5
        assert [str(w.message) for w in record][1:] == [
            "The data have variance for 5 components only, so that many were fitted, not 6."
        ]
        with pytest.raises(NotEnoughVarianceError, match="beyond component 5"):
            fit(6)
    with pytest.raises(NotEnoughVarianceError):  # no component at all is no model
        PCA(n_components=None, algorithm="nipals").fit(centered * 0)


def test_none_keeps_every_component_where_it_did(ldpe: tuple) -> None:
    """Data with more rows, uncentered data and data with gaps have the variance for min(N, K) components."""
    X, _ = ldpe
    assert PCA(n_components=None, algorithm="nipals").fit(X.iloc[:9]).n_components_ == 9
    gappy = pd.DataFrame(np.random.default_rng(1).normal(size=(6, 9)))
    gappy.iloc[1, 2] = gappy.iloc[3, 1] = np.nan
    assert PCA(n_components=None).fit(gappy - gappy.mean()).n_components_ == 6


# --- MV2-22: a model of one component has its plots ----------------------------------------------


def _shape_levels(fig: go.Figure, axis: str) -> list[float]:
    """Return where the lines across the figure stand, on the axis they cross."""
    return sorted(shape[f"{axis}0"] for shape in fig.layout.shapes if shape[f"{axis}0"] == shape[f"{axis}1"])


@pytest.mark.parametrize("estimator", [PCA, PLS])
def test_one_component_is_drawn_against_the_order_of_the_rows(ldpe: tuple, estimator: type) -> None:
    """The default score plot has the row's place on one axis and its score on the other, and no ellipse."""
    X, Y = ldpe
    scaled = MCUVScaler().fit_transform(X)
    model = PCA(n_components=1).fit(scaled) if estimator is PCA else PLS(n_components=1).fit(X, Y)
    red = [X.index[9], X.index[4]]
    fig = model.score_plot(items_to_highlight={RED: red}, sizes=model.spe_[1])
    plain, highlighted = fig.data
    assert list(highlighted.x) == [5, 10]
    assert list(plain.x) == [i for i in range(1, len(X) + 1) if i not in {5, 10}]
    for trace in fig.data:
        np.testing.assert_array_equal(trace.y, model.scores_[1].iloc[np.asarray(trace.x) - 1])
        assert list(trace.text) == [str(label) for label in X.index[np.asarray(trace.x) - 1]]
    assert (fig.layout.xaxis.title.text, fig.layout.yaxis.title.text) == ("Order of the rows", "PC 1")
    assert _shape_levels(fig, "y") == [0]
    assert _shape_levels(fig, "x") == []


def test_the_loadings_of_one_component_are_bars(ldpe: tuple) -> None:
    """A bar per variable, at its loading; the Y-space loadings of "w*c" are bars of their own."""
    X, Y = ldpe
    model = PLS(n_components=1).fit(X, Y)
    fig = model.loading_plot()
    assert fig.layout.title.text == "Loadings plot [P] of component 1"
    (bars,) = fig.data
    assert bars.type == "bar"
    assert list(bars.x) == list(X.columns)
    np.testing.assert_array_equal(bars.y, model.x_loadings_[1])
    x_bars, y_bars = model.loading_plot("w*c").data
    np.testing.assert_array_equal(x_bars.y, model.direct_weights_[1])
    assert list(y_bars.x) == list(Y.columns)
    np.testing.assert_array_equal(y_bars.y, model.y_loadings_[1])


def test_the_correlation_loadings_of_one_component_are_correlations(ldpe: tuple) -> None:
    """Each bar is numpy.corrcoef of the variable with the score; a line stands at the root of each threshold."""
    X, Y = ldpe
    model = PLS(n_components=1).fit(X, Y)
    fig = model.correlation_loadings_plot(variance_ellipses=(0.25, 1.0))
    for trace, block in zip(fig.data, (X, Y), strict=True):
        assert trace.type == "bar"
        assert list(trace.x) == list(block.columns)
        expected = [np.corrcoef(block[name], model.scores_[1])[0, 1] for name in block]
        np.testing.assert_allclose(trace.y, expected, atol=1e-7)
    assert _shape_levels(fig, "y") == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert fig.layout.showlegend is True
    pca = PCA(n_components=1).fit(MCUVScaler().fit_transform(X))
    fig = pca.correlation_loadings_plot()
    assert [trace.name for trace in fig.data] == ["X-variables"]
    np.testing.assert_allclose(
        fig.data[0].y, [np.corrcoef(X[name], pca.scores_[1])[0, 1] for name in X], rtol=1e-8, atol=1e-8
    )


@pytest.mark.parametrize("estimator", [MBPCA, MBPLS])
def test_the_super_scores_of_one_component_are_drawn_by_row(ldpe: tuple, estimator: type) -> None:
    """The multi-block models draw their one super-score as PCA and PLS draw their score."""
    X, Y = ldpe
    blocks = {"feed": X.iloc[:, :6], "reactor": X.iloc[:, 6:]}
    model = MBPCA(n_components=1).fit(blocks) if estimator is MBPCA else MBPLS(n_components=1).fit(blocks, Y)
    fig = model.super_score_plot()
    assert list(fig.data[0].x) == list(range(1, len(X) + 1))
    np.testing.assert_array_equal(fig.data[0].y, model.super_scores_[1])
    assert fig.layout.xaxis.title.text == "Order of the rows"
    with pytest.raises(ValueError, match=r"^pc_horiz and pc_vert must be in 1\.\.1\.$"):
        model.super_score_plot(2, 1)


@pytest.mark.parametrize("arguments", [{"pc_vert": 3}, {"pc_horiz": 2}, {"pc_vert": 1}, {"pc_depth": 1}])
def test_one_component_is_all_there_is_to_ask_for(arguments: dict) -> None:
    """A component the model does not have is still refused, in a plot of one component too."""
    model = PCA(n_components=1).fit(_named_rows_model().scores_)
    with pytest.raises(ValueError, match=r"^The model has 1 components\.|^Specify distinct"):
        model.score_plot(**arguments)
    if "pc_depth" not in arguments:
        with pytest.raises(ValueError, match=r"^The model has 1 components\.|^Specify distinct"):
            model.loading_plot(**arguments)
        with pytest.raises(ValueError, match=r"is not a fitted component|must be different"):
            model.correlation_loadings_plot(**arguments)


# --- MV3-19: the degree and the penalty order of FPCA --------------------------------------------


def test_fpca_of_degree_zero_is_the_pca_of_the_averages_between_knots() -> None:
    """B-splines of degree 0 are 1 between two knots and 0 elsewhere, so an unpenalized fit averages the points there.

    The L2 inner product is then the width of an interval times the product of the averages.
    """
    grid = np.arange(12) / 4 + 0.125  # four equal intervals of width 0.6875, with three points in each
    curves = np.random.default_rng(6).normal(size=(9, 12)).cumsum(axis=1)
    model = FPCA(n_components=2, n_basis=4, degree=0, smoothing=1e-12).fit(curves, grid=grid)
    averages = curves.reshape(9, 4, 3).mean(axis=2)
    _, sizes, directions = np.linalg.svd(averages - averages.mean(axis=0), full_matrices=False)
    width = (grid[-1] - grid[0]) / 4
    np.testing.assert_allclose(model.explained_variance_, sizes[:2] ** 2 * width / 8, rtol=1e-8)
    np.testing.assert_allclose(model.mean_function_, np.repeat(averages.mean(axis=0), 3), rtol=1e-8)
    eigenfunctions = np.repeat(directions[:2], 3, axis=1).T / np.sqrt(width)
    signs = np.sign((model.eigenfunctions_.to_numpy() * eigenfunctions).sum(axis=0))
    np.testing.assert_allclose(model.eigenfunctions_, eigenfunctions * signs, rtol=1e-6)
    np.testing.assert_allclose(model.transform(curves), model.scores_, atol=1e-10)


@pytest.mark.parametrize("name", ["degree", "penalty_order"])
def test_fpca_names_the_range_of_its_orders(name: str) -> None:
    """An order below 0 is refused by its name and its range; 0 is one of them."""
    curves = np.random.default_rng(6).normal(size=(5, 9))
    with pytest.raises(
        ValueError, match=rf"'{name}' parameter of FPCA must be an int in the range \[0, inf\)\. Got -1"
    ):
        FPCA(**{name: -1}).fit(curves)
    assert np.isfinite(FPCA(n_components=1, **{name: 0}).fit(curves).explained_variance_).all()


# --- MV3-23: a score over the Y cells that are present -------------------------------------------


def _r2_of_observed(Y: pd.DataFrame, y_hat: pd.DataFrame, weights: np.ndarray | None = None) -> float:
    """Return scikit-learn's r2_score of each column over its observed cells, averaged as r2_score averages columns."""
    values = []
    for place, seen in enumerate(Y.notna().to_numpy().T):
        cell_weights = None if weights is None else weights[seen]
        values.append(r2_score(Y.iloc[seen, place], y_hat.iloc[seen, place], sample_weight=cell_weights))
    return float(np.mean(values))


@pytest.mark.parametrize("weighted", [False, True])
def test_a_score_reads_the_y_cells_that_are_present(ldpe: tuple, weighted: bool) -> None:
    """PLS, MBPLS and a scikit-learn search score a Y with gaps, which their fit takes."""
    X, Y = ldpe
    Y = Y.astype(float)
    Y.iloc[[2, 7], 0] = np.nan
    Y.iloc[7, 3] = np.nan
    weights = np.linspace(0.5, 2, len(X)) if weighted else None
    blocks = {"feed": X.iloc[:, :6], "reactor": X.iloc[:, 6:]}
    for model, data in ((PLS(n_components=2).fit(X, Y), X), (MBPLS(n_components=2).fit(blocks, Y), blocks)):
        expected = _r2_of_observed(Y, model.predict(data), weights)
        assert model.score(data, Y, sample_weight=weights) == pytest.approx(expected, rel=1e-12)
        first = Y[["Conv"]].dropna()  # one column: r2_score of the rows that have it
        alone = clone(model).fit(data, Y[["Conv"]])
        rows = alone.predict(data).loc[first.index]
        assert alone.score(data, Y[["Conv"]]) == pytest.approx(r2_score(first, rows), rel=1e-12)
    folds = cross_val_score(PLS(n_components=2), X, Y, cv=KFold(3), error_score="raise")
    assert np.isfinite(folds).all()


def test_a_score_of_a_complete_y_is_that_of_sklearn(ldpe: tuple) -> None:
    """With every cell present it is r2_score itself, to the bit, whatever holds the Y."""
    X, Y = ldpe
    model = PLS(n_components=2).fit(X, Y)
    expected = r2_score(Y, model.predict(X))
    assert model.score(X, Y) == expected
    assert model.score(X, Y.to_numpy()) == expected


@pytest.mark.parametrize("cells", [0, 1])
def test_a_column_with_too_few_cells_for_r2_is_left_out(ldpe: tuple, cells: int) -> None:
    """A response with one value has no R2, as one with none has: the score is that of the others, silently."""
    X, Y = ldpe
    blocks = {"feed": X.iloc[:, :6], "reactor": X.iloc[:, 6:]}
    sparse = Y.astype(float)
    sparse.iloc[cells:, 1] = np.nan
    for model, data in ((PLS(n_components=2).fit(X, Y), X), (MBPLS(n_components=2).fit(blocks, Y), blocks)):
        others = [r2_score(Y[name], model.predict(data)[name]) for name in Y if name != "Mn"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert model.score(data, sparse) == pytest.approx(np.mean(others), rel=1e-12)


def test_a_score_no_column_can_give_is_nan(ldpe: tuple) -> None:
    """With one value in every column, or none, or the only rows measured at weight 0, there is no R2."""
    X, Y = ldpe
    model = PLS(n_components=2).fit(X, Y)
    for cells in (0, 1):
        sparse = Y.astype(float)
        sparse.iloc[cells:] = np.nan
        with pytest.warns(UndefinedMetricWarning, match=r"^The score is NaN: no column of Y has enough observed"):
            assert np.isnan(model.score(X, sparse))
    half = Y.astype(float)
    half.iloc[:30] = np.nan
    with pytest.warns(UndefinedMetricWarning, match=r"^The score is NaN"):
        assert np.isnan(model.score(X, half, sample_weight=np.r_[np.ones(30), np.zeros(24)]))


@pytest.mark.parametrize("gap", [False, True])
def test_a_y_of_the_wrong_shape_is_refused_as_a_complete_one_is(ldpe: tuple, gap: bool) -> None:
    """The message names the counts, with a gap and without; so do an infinite cell and a weight too few."""
    X, Y = ldpe
    model = PLS(n_components=2).fit(X, Y)
    Y = Y.astype(float)
    if gap:
        Y.iloc[3, 0] = np.nan
    with pytest.raises(ValueError, match=r"y_true and y_pred have different number of output \(4!=5\)"):
        model.score(X, Y.iloc[:, :4])
    with pytest.raises(ValueError, match=r"inconsistent numbers of samples: \[53, 54\]"):
        model.score(X, Y.iloc[:53])
    with pytest.raises(ValueError, match=r"inconsistent numbers of samples"):
        model.score(X, Y, sample_weight=np.ones(53))
    Y.iloc[5, 1] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        model.score(X, Y)


def _tpls(gap: bool) -> tuple[TPLS, DataFrameDict, pd.DataFrame, pd.DataFrame]:
    """Return a fitted TPLS of two responses, its data, and the responses with their predictions."""
    rng = np.random.default_rng(8)
    properties = {"g": pd.DataFrame(rng.normal(size=(6, 4)))}
    formulas = pd.DataFrame(rng.dirichlet(np.ones(6), size=25))
    conditions = pd.DataFrame(rng.normal(size=(25, 2)))
    Y = pd.DataFrame(rng.normal(size=(25, 2)) + formulas.to_numpy() @ properties["g"].to_numpy()[:, :2] * 3)
    if gap:
        Y.iloc[[1, 5], 0] = np.nan
    data = DataFrameDict({"Z": {"z": conditions}, "F": {"g": formulas}, "Y": {"y": Y}})
    model = TPLS(n_components=2, d_matrix=properties).fit(data)
    return model, data, Y, model.diagnose(data).hat["y"]


@pytest.mark.parametrize(
    ("name", "metric", "sign"),
    [("r2", r2_score, 1), ("neg_mean_squared_error", mean_squared_error, -1)],
)
def test_tpls_scores_the_y_cells_that_are_present(name: str, metric: Callable, sign: int) -> None:
    """TPLS.score, and the named metrics of make_tpls_scorer, read the observed cells of X["Y"]."""
    model, data, Y, y_hat = _tpls(gap=True)
    seen, weights = Y[0].notna(), np.linspace(1, 3, 25)
    for sample_weight in (None, weights):
        first = None if sample_weight is None else sample_weight[seen]
        expected = sign * np.mean(
            [
                metric(Y.loc[seen, 0], y_hat.loc[seen, 0], sample_weight=first),
                metric(Y[1], y_hat[1], sample_weight=sample_weight),
            ]
        )
        score = make_tpls_scorer(name)(model, data, sample_weight=sample_weight)
        assert score == pytest.approx(expected, rel=1e-12)
        if name == "r2":
            assert model.score(data, sample_weight=sample_weight) == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError, match="NaN"):  # a caller's own metric reads the block as it is
        make_tpls_scorer(metric)(model, data)


def test_tpls_leaves_out_a_response_with_one_value() -> None:
    """The R2 of the response that has its values is the score; the squared error of one value is a number."""
    model, data, Y, y_hat = _tpls(gap=False)
    data["Y"]["y"].iloc[1:, 0] = np.nan
    assert data["Y"]["y"][0].notna().sum() == 1
    assert model.score(data) == pytest.approx(r2_score(Y[1], y_hat[1]), rel=1e-12)
    first = (data["Y"]["y"].iloc[0, 0] - y_hat.iloc[0, 0]) ** 2
    expected = -(first + mean_squared_error(Y[1], y_hat[1])) / 2
    assert make_tpls_scorer("neg_mean_squared_error")(model, data) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("multioutput", ["raw_values", "uniform_average", "variance_weighted", [0.3, 0.7]])
def test_a_tpls_scorer_combines_the_columns_as_multioutput_says(multioutput: str | list) -> None:
    """On a complete Y the score is the mean of what r2_score returns, to the bit; with gaps, of the cells present."""
    model, data, Y, y_hat = _tpls(gap=False)
    scorer = make_tpls_scorer("r2", multioutput=multioutput)
    assert scorer(model, data) == float(np.mean([r2_score(Y, y_hat, multioutput=multioutput)]))

    model, data, Y, y_hat = _tpls(gap=True)
    seen = Y[0].notna()
    per_column = [r2_score(Y.loc[seen, 0], y_hat.loc[seen, 0]), r2_score(Y[1], y_hat[1])]
    spread = [((Y[m] - Y[m].mean()) ** 2).sum() for m in Y]
    combine = {"raw_values": None, "uniform_average": None, "variance_weighted": spread}
    weights = combine[multioutput] if isinstance(multioutput, str) else multioutput
    assert scorer(model, data) == pytest.approx(np.average(per_column, weights=weights), rel=1e-12)


def test_a_tpls_scorer_takes_a_metric_that_returns_an_array() -> None:
    """The caller's own metric is averaged over what it returns, as it was."""
    model, data, Y, y_hat = _tpls(gap=False)

    def errors(y_true: pd.DataFrame, y_pred: pd.DataFrame, sample_weight: np.ndarray | None = None) -> np.ndarray:
        return np.abs(y_true - y_pred).to_numpy()

    assert make_tpls_scorer(errors)(model, data) == float(np.mean([np.abs(Y - y_hat).to_numpy()]))


def test_a_gap_combines_columns_as_the_metric_does_at_its_edges() -> None:
    """score_observed against r2_score on the columns that are left, once some are left out or do not vary."""
    y = pd.DataFrame({"a": [1.0, 2.0, 4.0, np.nan], "b": [1.0, 3.0, 2.0, 5.0], "one": [2.0, np.nan, np.nan, np.nan]})
    y_hat = pd.DataFrame({"a": [1.5, 2.0, 3.0, 0.0], "b": [1.0, 2.0, 2.0, 6.0], "one": [1.0, 1.0, 1.0, 1.0]})
    a, b = r2_score(y["a"][:3], y_hat["a"][:3]), r2_score(y["b"], y_hat["b"])
    assert score_observed(r2_score, y, y_hat, multioutput=[0.2, 0.6, 5.0]) == pytest.approx((0.2 * a + 0.6 * b) / 0.8)
    np.testing.assert_allclose(score_observed(r2_score, y, y_hat, multioutput="raw_values"), [a, b], rtol=1e-12)
    with pytest.warns(UndefinedMetricWarning):  # the only column with a weight cannot be judged
        assert np.isnan(score_observed(r2_score, y, y_hat, multioutput=[0.0, 0.0, 1.0]))
    with pytest.warns(UndefinedMetricWarning):
        assert np.isnan(score_observed(r2_score, y[["one"]], y_hat[["one"]], multioutput="raw_values"))
    # Columns that do not vary: r2_score gives 1 for an exact fit and 0 for another, and averages them equally.
    flat = pd.DataFrame({"a": [2.0, 2.0, np.nan], "b": [3.0, 3.0, 3.0]})
    fitted = pd.DataFrame({"a": [2.0, 2.0, 0.0], "b": [3.0, 4.0, 3.0]})
    complete = r2_score(flat[:2], fitted[:2], multioutput="variance_weighted")
    assert score_observed(r2_score, flat, fitted, multioutput="variance_weighted") == complete == 0.5
    # The keywords of the metric reach each column.
    assert (
        score_observed(r2_score, flat[["b", "a"]], fitted[["b", "a"]], force_finite=False, multioutput="raw_values")[0]
        == -np.inf
    )


# --- MV1-09, MV1-05: an interval needs a residual -----------------------------------------------


NO_INTERVAL = (
    "There is no prediction interval: 5 components fit the 6 rows exactly, so there is no residual to estimate the "
    "prediction error from. Fit fewer components, or more rows, or pass the cv_result of cross_validate. predict() "
    "gives the predictions without an interval."
)


@pytest.mark.parametrize("count", [None, 5])
@pytest.mark.parametrize(("units", "offset"), [(1.0, 0.0), (1e-6, 0.0), (1e6, 0.0), (1.0, 1e9)])
def test_a_fit_that_leaves_no_residual_has_no_prediction_interval(
    count: int | None, units: float, offset: float
) -> None:
    """5 components of 6 rows of 20 columns fit them exactly: the interval had no width, and missed every new row."""
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(6, 20)), rng.normal(size=6)
    Y = np.column_stack([y, y[::-1]]) * units + offset
    model = PLS(n_components=count).fit(X, Y)
    with pytest.raises(ValueError, match="^" + re.escape(NO_INTERVAL) + "$"):
        model.prediction_interval(X)
    assert np.isfinite(model.predict(X)).all(axis=None)
    # A cross-validated error stands in for the residual, on one degree of freedom, as before.
    cv = PLS(n_components=2).fit(X, Y).cross_validate(X, Y, cv=3, random_state=0, show_progress=False)
    t2 = model.diagnose(X).cumulative_hotellings_t2.iloc[:, -1].to_numpy()
    expected = t_dist.ppf(0.975, 1) * np.sqrt(1 + 1 / 6 + t2 / 5)[:, None] * cv.rmse_cv.to_numpy()
    np.testing.assert_allclose(_half_width(model, X, cv_result=cv), expected, rtol=1e-6)


def _least_squares_half_width(X: np.ndarray, y: np.ndarray, weights: np.ndarray, center: bool) -> Callable:
    """Return the half-width of the documented formula, on one degree, for as many components as X has columns.

    The fit is then weighted least squares, and T2 the distance of a row in the covariance of the rows.
    """
    n = weights.sum() ** 2 / (weights**2).sum()
    middle, level = (X.mean(axis=0), y.mean()) if center else (np.zeros(X.shape[1]), 0.0)
    root = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq((X - middle) * root[:, None], (y - level) * root, rcond=None)
    left = y - level - (X - middle) @ beta
    s = np.sqrt(weights @ left**2 / weights.sum() * n)
    covariance = ((X - middle).T * weights) @ (X - middle) / weights.sum() * n / (n - 1)

    def half_width(new: np.ndarray) -> float:
        t2 = (new - middle) @ np.linalg.solve(covariance, new - middle)
        return t_dist.ppf(0.975, 1) * s * np.sqrt(1 + 1 / n + t2 / (n - 1))

    return half_width


@pytest.mark.parametrize("units", [1.0, 1e-6, 1e6])
def test_a_fit_with_a_residual_keeps_its_interval_below_one_degree_of_freedom(units: float) -> None:
    """An uncentered fit spends nothing on a mean, and uneven weights count as fewer rows: both have a residual."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 3))
    y = (X @ [1.0, 2.0, -1.0] + 0.5 * rng.normal(size=4)) * units
    new = rng.normal(size=(1, 3))

    uncentered = PLS(n_components=3, scale=False, warn_on_uncentered=False).fit(X, y)  # 4 - 3 - 1 = 0
    expected = _least_squares_half_width(X, y, np.ones(4), center=False)(new[0])
    assert _half_width(uncentered, new)[0, 0] == pytest.approx(expected, rel=1e-8)

    weights = np.array([1.0, 1.0, 1.0, 0.4])  # 3.4**2 / 3.16 = 3.658 rows, and 3.658 - 2 - 1 = 0.658
    weighted = PLS(n_components=2).fit(X[:, :2], y, sample_weight=weights)
    expected = _least_squares_half_width(X[:, :2], y, weights, center=True)(new[0, :2])
    assert _half_width(weighted, new[:, :2])[0, 0] == pytest.approx(expected, rel=1e-8)

    # Rows of weight 0, however far out, change nothing.
    far = np.vstack([X[:, :2], np.full((2, 2), 1e12)])
    aside = PLS(n_components=2).fit(far, np.r_[y, 0.0, 1e12 * units], sample_weight=np.r_[weights, 0.0, 0.0])
    assert _half_width(aside, new[:, :2])[0, 0] == pytest.approx(expected, rel=1e-8)


def test_a_residual_that_is_small_beside_the_level_of_y_is_a_residual() -> None:
    """A Y of 1e5 that varies by 1e-3 has an interval; one that follows X exactly beside another has it with width 0."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 3))
    weights = [1.0, 1.0, 1.0, 0.4]
    y = 1e-3 * rng.normal(size=4)
    level = PLS(n_components=2).fit(X[:, :2], y + 1e5, sample_weight=weights)
    none = PLS(n_components=2).fit(X[:, :2], y, sample_weight=weights)
    np.testing.assert_allclose(_half_width(level, X[:, :2]), _half_width(none, X[:, :2]), rtol=1e-6)
    assert (_half_width(none, X[:, :2]) > 1e-4).all()
    two_levels = PLS(n_components=2).fit(X[:, :2], np.column_stack([y + 1e6, y]), sample_weight=weights)
    np.testing.assert_allclose(_half_width(two_levels, X[:, :2]), _half_width(none, X[:, :2]) * [1, 1], rtol=1e-5)

    both = np.column_stack([X[:, 0] + X[:, 1], y])
    model = PLS(n_components=2).fit(X[:, :2], both, sample_weight=weights)
    half = _half_width(model, X[:, :2])
    np.testing.assert_allclose(half[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(half[:, 1], _half_width(none, X[:, :2])[:, 0], rtol=1e-6)


def test_rounding_that_a_near_collinear_x_makes_larger_is_no_residual() -> None:
    """Columns that differ by 1e-4 leave rounding errors of 1e-13 of Y, and a response of zeros leaves none."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(6, 1)) + 1e-4 * rng.normal(size=(6, 8))
        model = PLS(n_components=5).fit(X, np.column_stack([rng.normal(size=6), np.zeros(6)]))
        with pytest.raises(ValueError, match=r"^There is no prediction interval"):
            model.prediction_interval(X)


def test_one_degree_of_freedom_is_enough_for_a_y_that_follows_x_exactly() -> None:
    """4 - 2 - 1 = 1: the residual of 0 was free to be another, so the interval has no width and is not refused."""
    X = np.random.default_rng(0).normal(size=(4, 2))
    model = PLS(n_components=2).fit(X, X @ [1.0, 2.0])
    np.testing.assert_allclose(_half_width(model, X), 0, atol=1e-12)


def test_a_weighted_fit_that_leaves_no_residual_is_refused() -> None:
    """3 components of 4 rows with uneven weights, and of 4 rows with weight beside 16 with none."""
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    y[4:] *= 1e6  # the rows of weight 0 say nothing of the size of the others
    for weights, rows in ((np.r_[1.0, 1.0, 1.0, 0.4, np.zeros(16)], "3.658"), (np.r_[np.ones(4), np.zeros(16)], "4")):
        model = PLS(n_components=3).fit(X, y, sample_weight=weights)
        with pytest.raises(ValueError, match=rf"^There is no prediction interval: 3 components fit the {rows} rows"):
            model.prediction_interval(X)


@pytest.mark.slow
@pytest.mark.parametrize("fit", ["uncentered", "weighted", "cross-validated"])
def test_the_intervals_below_one_degree_of_freedom_cover(fit: str) -> None:
    """The mean over 200 fits of the fraction of 20 new rows inside a stated 95% is between 90% and 100%."""
    rng = np.random.default_rng(1)
    weights = np.array([1.0, 1.0, 1.0, 0.4])
    inside = []
    for _ in range(200):
        columns = 3 if fit == "uncentered" else 2
        X = rng.normal(size=(24, columns))
        y = X @ rng.normal(size=columns) + 0.5 * rng.normal(size=24)
        if fit == "uncentered":
            model = PLS(n_components=3, scale=False, warn_on_uncentered=False).fit(X[:4], y[:4])
        else:
            model = PLS(n_components=2).fit(X[:4], y[:4], sample_weight=weights)
        cv = None
        if fit == "cross-validated":
            cv = model.cross_validate(X[:4], y[:4], cv="loo", show_progress=False, sample_weight=weights)
        interval = model.prediction_interval(X[4:], cv_result=cv)
        inside.append(np.mean((interval.lower[0] <= y[4:]) & (y[4:] <= interval.upper[0])))
    assert 0.90 <= np.mean(inside) <= 1.0


@pytest.mark.slow
def test_the_interval_on_one_degree_of_freedom_covers_at_its_level() -> None:
    """4 rows and both components of 2 columns: least squares' exact interval, on the one degree that is left."""

    def misses(rng: np.random.Generator) -> bool:
        X = rng.normal(size=(5, 2))
        y = X @ [1.0, -0.5] + rng.normal(size=5)
        interval = PLS(n_components=2).fit(X[:4], y[:4]).prediction_interval(X[4:])
        return not interval.lower.iloc[0, 0] <= y[4] <= interval.upper.iloc[0, 0]

    assert_rate(misses, 0.05, draws=1000)


# --- MV3-01: a threshold needs a crossing --------------------------------------------------------


def _equally_probable(values: np.ndarray, inside: np.ndarray, prior: float) -> np.ndarray:
    """Return where ``prior * N(in) = (1 - prior) * N(out)``: the real roots of the quadratic in the logs."""
    m1, s1 = values[inside].mean(), values[inside].std(ddof=1)
    m0, s0 = values[~inside].mean(), values[~inside].std(ddof=1)
    logs = np.log(prior / s1) - np.log((1 - prior) / s0)
    roots = np.roots(
        [0.5 / s0**2 - 0.5 / s1**2, m1 / s1**2 - m0 / s0**2, 0.5 * m0**2 / s0**2 - 0.5 * m1**2 / s1**2 + logs]
    )
    return np.sort(roots[np.isreal(roots)].real)


def _predicted_at(model: PLSDA, X: pd.DataFrame, name: str, wanted: list[float]) -> list:
    """Return the class predicted for rows whose indicator of class ``name`` is each wanted value."""
    values = model.decision_function(X)[name]
    low, high = X.loc[values.idxmin()], X.loc[values.idxmax()]
    along = (np.array(wanted) - values.min()) / (values.max() - values.min())  # the indicator is linear in the row
    rows = pd.DataFrame([low + f * (high - low) for f in along])
    np.testing.assert_allclose(model.decision_function(rows)[name], wanted, atol=1e-9)
    return model.predict(rows).tolist()


def test_the_one_column_of_two_classes_is_the_mean_of_what_each_says() -> None:
    """The first indicator, and 1 less the second: 0.7 where they agree on it, 0.75 for 0.7 and 0.8."""
    np.testing.assert_allclose(_one_column(np.array([[0.7, 0.3], [0.7, 0.2], [-0.5, 1.0]])), [0.7, 0.75, -0.25])


def test_a_threshold_with_no_crossing_is_the_midpoint_and_changes_no_class(ldpe: tuple) -> None:
    """The 8 middling rows of LCB are the less probable class at every value of their indicator."""
    X, Y = ldpe
    labels = np.where(abs(Y["LCB"].rank(method="first") - 27.5) < 4, "middle", "other")
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, labels)
    values, inside = model.decision_function(X)["middle"].to_numpy(), labels == "middle"
    assert _equally_probable(values, inside, 8 / 54).size == 0
    threshold = model.thresholds_["middle"]
    assert threshold == pytest.approx((values[inside].mean() + values[~inside].mean()) / 2, rel=1e-9)
    assert (values > threshold).sum() == 23
    assert set(model.predict(X)) == {"other"}
    assert _predicted_at(model, X, "middle", [threshold - 1e-6, threshold + 1e-6]) == ["other", "other"]


def test_a_threshold_is_the_crossing_nearer_the_midpoint_and_the_class_changes_back_at_the_other() -> None:
    """A rare class of small spread is the more probable one between the two crossings only."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(200, 5)))
    X.iloc[192:] *= 0.6
    X.iloc[192:, :2] += 1.2
    labels = np.repeat(["common", "rare"], [192, 8])
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, labels)
    values = model.decision_function(X)["rare"].to_numpy()
    first, second = _equally_probable(values, labels == "rare", 8 / 200)
    assert model.thresholds_["rare"] == pytest.approx(first, rel=1e-9)
    assert model.thresholds_["common"] == pytest.approx(1 - first, rel=1e-9)
    near = [first - 1e-6, first + 1e-6, second - 1e-6, second + 1e-6]
    assert _predicted_at(model, X, "rare", near) == ["common", "rare", "rare", "common"]


@pytest.mark.parametrize("scale", [True, False])
def test_the_two_class_rule_does_not_depend_on_the_names_of_the_classes(ldpe: tuple, scale: bool) -> None:
    """Uncentered indicators do not mirror each other: read off the first column, the rule followed the alphabet."""
    X, Y = ldpe
    X = MCUVScaler().fit_transform(X) + 1
    high = (Y["Conv"].rank() > 30).to_numpy()
    settings = {"n_components": 2, "decision_rule": "bayes", "scale": scale, "warn_on_uncentered": False}
    first = PLSDA(**settings).fit(X, np.where(high, "high", "low"))
    last = PLSDA(**settings).fit(X, np.where(high, "z_high", "low"))
    np.testing.assert_array_equal(first.predict(X) == "high", last.predict(X) == "z_high")
    np.testing.assert_allclose(first.predict_proba(X)[:, 0], last.predict_proba(X)[:, 1], rtol=1e-9)
    # Bayes' rule on the mean of the first indicator and of 1 less the second, written out.
    indicators = first.decision_function(X)
    both = ((indicators["high"] + 1 - indicators["low"]) / 2).to_numpy()
    joint = [
        fraction * norm.pdf(both, both[rows].mean(), both[rows].std(ddof=1))
        for rows, fraction in ((high, high.mean()), (~high, 1 - high.mean()))
    ]
    np.testing.assert_allclose(first.predict_proba(X)[:, 0], joint[0] / (joint[0] + joint[1]), rtol=1e-8)


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("names", [("rare", "usual"), ("usual", "rare")])
def test_a_two_class_model_pickled_before_the_rule_kept_its_gaussians_predicts(
    ldpe: tuple, scale: bool, names: tuple[str, str]
) -> None:
    """Without them in its state it finds them again, once, from its Y scores, and gives what it gave."""
    X, Y = ldpe
    X = MCUVScaler().fit_transform(X) + 1
    labels = np.where(Y["Conv"].rank() > 40, *names)
    model = PLSDA(n_components=2, decision_rule="bayes", scale=scale, warn_on_uncentered=False).fit(X, labels)
    classes, proba = model.predict(X), model.predict_proba(X)
    older = pickle.loads(pickle.dumps(model))  # noqa: S301 - pickled on this line
    kept = older.__dict__.pop("_two_class_gaussians")
    np.testing.assert_array_equal(older.predict(X), classes)
    np.testing.assert_array_equal(older.predict_proba(X), proba)
    assert older._two_class_gaussians == kept
    del older.y_scores_  # they are found once
    np.testing.assert_array_equal(older.predict_proba(X), proba)


def test_an_older_two_class_model_finds_its_classes_when_they_overlap(ldpe: tuple) -> None:
    """The common class sorts first and its indicator averages 0.8, the rare one's 0.5: the sides are not mixed up."""
    X, labels = _unbalanced(ldpe)
    model = PLSDA(n_components=2, decision_rule="bayes").fit(X, np.where(labels == "low", "common", "rare"))
    proba = model.predict_proba(X)
    del model.__dict__["_two_class_gaussians"]
    np.testing.assert_array_equal(model.predict_proba(X), proba)


def test_a_refitted_two_class_model_reads_the_gaussians_of_its_last_fit(ldpe: tuple) -> None:
    """A second fit replaces what the first one found, whichever rule assigns the classes."""
    X, labels = _unbalanced(ldpe)
    fresh = PLSDA(n_components=2).fit(X, labels)
    again = PLSDA(n_components=2).fit(X, np.roll(labels, 20))
    again.predict_proba(X)
    again.fit(X, labels)
    np.testing.assert_array_equal(again.predict_proba(X), fresh.predict_proba(X))


# --- MV2-08: a highlight in one panel of a figure ------------------------------------------------


@pytest.mark.parametrize("plot", ["spe_plot", "t2_plot"])
def test_a_highlight_orders_only_the_axis_it_is_drawn_on(plot: str) -> None:
    """The second panel of the caller's figure keeps its axis as the caller made it."""
    fig = make_subplots(rows=2, cols=1)
    fig.add_trace(go.Bar(x=["q", "p"], y=[1, 2]), row=2, col=1)
    fig.update_xaxes(categoryorder="total ascending", row=2, col=1)
    model = _named_rows_model()
    getattr(model, plot)(items_to_highlight={RED: ["b07"]}, settings={"show_limit": False}, fig=fig)
    assert list(fig.layout.xaxis.categoryarray) == list(model.spe_.index)
    assert fig.layout.xaxis2.categoryorder == "total ascending"
    assert fig.layout.xaxis2.categoryarray is None
