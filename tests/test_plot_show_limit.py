"""``spe_plot`` and ``t2_plot`` honor ``settings["show_limit"]`` on every estimator that offers them (#1150)."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from process_improve.batch._batch_pca import BatchPCA
from process_improve.batch._batch_pls import BatchPLS
from process_improve.multivariate.methods import OPLS, PCA, PLS, PLSDA, PRM, AdaptivePCA, AdaptivePLS, MCUVScaler

go = pytest.importorskip("plotly.graph_objects")

RNG = np.random.default_rng(1150)
LATENT = RNG.standard_normal((30, 2))
X = pd.DataFrame(LATENT @ RNG.standard_normal((2, 5)) + 0.1 * RNG.standard_normal((30, 5)), columns=list("abcde"))
Y = pd.DataFrame({"y": LATENT @ [1.0, -0.5] + 0.1 * RNG.standard_normal(30)})
CLASSES = pd.Series(np.where(LATENT[:, 0] > 0, "high", "low"))


def _batches() -> dict[int, pd.DataFrame]:
    """Twelve batches of ten samples on two tags, each tag a ramp scaled by the batch's own factor."""
    time = np.linspace(0.0, 1.0, 10)
    gains = 1 + 0.1 * RNG.standard_normal((12, 2))
    return {b: pd.DataFrame({"T": gains[b - 1, 0] * time, "P": gains[b - 1, 1] * time**2}) for b in range(1, 13)}


BATCHES = _batches()
BATCH_QUALITY = pd.DataFrame({"q": [float(b["T"].iloc[-1]) for b in BATCHES.values()]}, index=list(BATCHES))

FITTED: dict[str, Callable[[], object]] = {
    "PCA": lambda: PCA(n_components=2).fit(MCUVScaler().fit_transform(X)),
    "PLS": lambda: PLS(n_components=2).fit(X, Y),
    "PLSDA": lambda: PLSDA(n_components=2).fit(X, CLASSES),
    "PRM": lambda: PRM(n_components=2).fit(X, Y),
    "OPLS": lambda: OPLS(n_orthogonal_components=1).fit(X, Y),
    # An adaptive model plots the rows streamed through it after fit, so stream some.
    "AdaptivePCA": lambda: AdaptivePCA(n_components=2).fit(X).partial_fit(X.iloc[:10]),
    "AdaptivePLS": lambda: AdaptivePLS(n_components=2).fit(X, Y).partial_fit(X.iloc[:10], Y.iloc[:10]),
    "BatchPCA": lambda: BatchPCA(n_components=2).fit(BATCHES),
    "BatchPLS": lambda: BatchPLS(n_components=2).fit(BATCHES, BATCH_QUALITY),
}


def _limit_lines(fig: go.Figure) -> int:
    """How many confidence-limit lines the figure carries: horizontal lines with a "% limit" annotation."""
    return sum("% limit" in (annotation.text or "") for annotation in fig.layout.annotations)


@pytest.mark.parametrize("plot", ["spe_plot", "t2_plot"])
@pytest.mark.parametrize("name", FITTED)
def test_the_limit_line_is_drawn_only_when_show_limit_is_true(name: str, plot: str) -> None:
    model = FITTED[name]()
    shown = getattr(model, plot)(settings={"show_limit": True})
    hidden = getattr(model, plot)(settings={"show_limit": False})
    assert _limit_lines(shown) == 1
    assert _limit_lines(hidden) == 0
    # The y = 0 reference line stays either way.
    assert any(shape.y0 == 0 and shape.y1 == 0 for shape in hidden.layout.shapes)


def test_an_opls_t2_plot_takes_a_count_of_components_whatever_its_columns_are_called() -> None:
    """OPLS calls its columns t_predictive and t_orthogonal_1: the count picks one by its place (#1149)."""
    model = FITTED["OPLS"]()
    for count, column in ((1, 0), (2, 1), (-1, 1), (-2, 0)):
        drawn = model.t2_plot(n_components=count, settings={"show_limit": False}).data[0].y
        assert np.array_equal(drawn, model.hotellings_t2_.iloc[:, column].to_numpy())


def test_an_opls_spe_plot_takes_the_full_count_only() -> None:
    """Every column of OPLS's ``spe_`` holds the full model's SPE, so a smaller count has none to plot."""
    model = FITTED["OPLS"]()
    for count in (2, -1):
        drawn = model.spe_plot(n_components=count, settings={"show_limit": False}).data[0].y
        assert np.array_equal(drawn, model.spe_.iloc[:, -1].to_numpy())
    for count in (1, 3, -3):  # out of range too, the refusal names the count kept
        with pytest.raises(ValueError, match=rf"one of the counts this model keeps, \[2\]; got {count}\."):
            model.spe_plot(n_components=count)


@pytest.mark.parametrize("count", [True, 1.0, -1.0])
@pytest.mark.parametrize("plot", ["spe_plot", "t2_plot"])
def test_a_count_of_components_is_an_integer(plot: str, count: object) -> None:
    with pytest.raises(TypeError, match=r"`n_components` must be an integer"):
        getattr(FITTED["PCA"](), plot)(n_components=count)


@pytest.mark.parametrize("plot", ["spe_plot", "t2_plot"])
def test_an_adaptive_model_plots_only_the_count_it_keeps(plot: str) -> None:
    model = FITTED["AdaptivePCA"]()
    assert getattr(model, plot)(n_components=2).data
    for count in (1, -2, 3, -3):  # out of range or not, the refusal names the count that can be asked (#1149)
        with pytest.raises(ValueError, match=rf"one of the counts this model keeps, \[2\]; got {count}\."):
            getattr(model, plot)(n_components=count)


@pytest.mark.parametrize("name", ["AdaptivePCA", "AdaptivePLS"])
def test_an_adaptive_t2_plot_draws_the_models_own_limit_from_the_rows_it_was_fitted_to(name: str) -> None:
    """Its T2 holds the rows streamed since the fit: none just after it, 10 here, not the 30 the limit counts."""
    fresh = AdaptivePCA(n_components=2).fit(X) if name == "AdaptivePCA" else AdaptivePLS(n_components=2).fit(X, Y)
    for model in (fresh, FITTED[name]()):
        drawn = model.t2_plot(judged_rows="new").layout.shapes[0].y0
        assert drawn == pytest.approx(model.hotellings_t2_limit(judged_rows="new"))


def test_a_t2_plot_without_its_limit_line_does_not_warn_about_that_limit() -> None:
    """With the line off, the limit is not computed, so #978's FutureWarning about it is not issued."""
    model = FITTED["PCA"]()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model.t2_plot(settings={"show_limit": False})
