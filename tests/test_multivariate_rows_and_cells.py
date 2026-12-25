"""What is computed after a multivariate fit reads the rows and the cells the fit used, in the order given (#1986).

Every expected value is computed here, from numpy, scipy, scikit-learn, or the same estimator fitted to
the subset written out in the test.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as t_dist

from process_improve.multivariate.methods import PCA, PLS, PRM, MCUVScaler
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
    passive = pd.DataFrame({"constant": [0.1] * 11 + [np.nan], "one": [1.0] + [np.nan] * 11, "none": np.nan})
    projected = model.project_variables(passive)
    assert (projected.loc["constant"] == 0).all()
    assert projected.loc[["one", "none"]].isna().to_numpy().all()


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

    weights = np.random.default_rng(2).uniform(0, 2, size=len(X))
    model = PLS(n_components=2).fit(X, Y, sample_weight=weights)
    for name, seen in passive.notna().items():
        together = np.column_stack([passive[name], model.scores_])[seen]
        cov = np.cov(together, rowvar=False, aweights=weights[seen])
        expected = cov[0, 1:] / np.sqrt(cov[0, 0] * np.diag(cov)[1:])
        np.testing.assert_allclose(model.project_variables(passive).loc[name], expected, rtol=1e-9)
