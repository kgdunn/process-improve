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

from process_improve.multivariate.methods import PCA, MCUVScaler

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
