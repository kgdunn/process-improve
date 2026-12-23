# (c) Kevin Dunn, 2010-2026. MIT License.
"""A factor of labels that is not held is averaged over its levels, term by term and exactly.

The oracle is the average it stands for: the prediction at every combination of the levels not held, one by
one. The plots do not enumerate them: a term's average needs only the levels of the factors in that term.
"""

from __future__ import annotations

import functools
import itertools
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots import _fitted_model, create_plot, surfaces

LEVELS = {"L": ["u", "v", "w"], "M": ["p", "q", "r"], "K": ["on", "off"]}
MODELS = {
    "main effects": "A + B + L + M + K",
    "labels by labels": "A + B + L * M + K",
    "labels by numbers": "A * L + B * M + I(A ** 2) + K",
    "three factors of labels": "A + B + L * M * K",
    "a number in an interaction of labels": "A * L * M + B + K",
    "treatment and sum contrasts": "A * C(L, Treatment('v')) + B + C(M, Sum) * L + K",
    "no intercept": "0 + L + A + B + I(A ** 2) + M * K",
}


def _runs(balanced: bool) -> pd.DataFrame:
    """Return a factorial of A, B, L, M and K run twice, or a third of its runs less."""
    rows = list(itertools.product((-1.0, 0.0, 1.0), (-1.0, 1.0), *LEVELS.values())) * 2
    runs = pd.DataFrame(rows, columns=["A", "B", *LEVELS])
    rng = np.random.default_rng(4)
    effect = runs["L"].map({"u": 0, "v": 5, "w": -8}) * (1 + 0.5 * runs["A"]) + runs["M"].map({"p": 3, "q": 0, "r": 9})
    runs["y"] = 60 + 2 * runs["A"] + effect + 4 * ((runs["K"] == "on") & (runs["L"] == "w"))
    runs["y"] += rng.normal(0, 0.5, len(runs))
    return runs if balanced else runs[rng.uniform(size=len(runs)) > 1 / 3]


def _combinations(held: dict[str, Any]) -> Iterator[dict[str, Any]]:
    free = [name for name in LEVELS if name not in held]
    for levels in itertools.product(*(LEVELS[name] for name in free)):
        yield {**held, **dict(zip(free, levels, strict=True))}


def _surface(analysis: dict[str, Any], held: dict[str, Any]) -> np.ndarray:
    spec = create_plot("contour", analysis_results=analysis, factors_to_plot=["A", "B"], hold_values=held).to_spec()
    return np.array(spec.panels[0].layers[0].style["z_matrix"])


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("coding", ["auto", "actual"])
@pytest.mark.parametrize("balanced", [True, False], ids=["balanced", "unbalanced"])
def test_the_average_is_that_of_every_combination(
    model: str, coding: str, balanced: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(surfaces, "N_GRID", 5)  # the values are the property, not how many there are
    runs = _runs(balanced)
    analysis = analyze_experiment(
        runs, response_column="y", model=MODELS[model], analysis_type="coefficients", coding=coding
    )
    fit = smf.ols(f"y ~ {MODELS[model]}", runs).fit()
    for held in ({}, {"L": "w"}, {"M": "q", "K": "off"}):
        drawn = _surface(analysis, held)
        one_by_one = [_surface(analysis, at) for at in _combinations(held)]
        np.testing.assert_allclose(drawn, np.mean(one_by_one, axis=0), rtol=1e-10)
        corner = pd.DataFrame([{"A": 1.0, "B": 1.0, **at} for at in _combinations(held)])
        assert drawn[-1, -1] == pytest.approx(fit.predict(corner).mean(), rel=1e-9)


#: The settings of a Taguchi L18: a column of two levels and seven of three.
L18 = (
    "11111111 11222222 11333333 12112233 12223311 12331122 13121323 13232131 13313212 "
    "21133221 21211332 21322113 22123132 22231213 22312321 23132312 23213123 23321231"
)
MODEL_PLOTS = (
    "contour",
    "surface_3d",
    "square_plot",
    "perturbation",
    "overlay",
    "desirability_contour",
    "ridge_trace",
    "steepest_ascent_path",
    "profiler",
)
#: Seconds for one plot. The slowest took under 2 s on a busy machine; one design matrix a combination took minutes.
BOUND = 30.0


@functools.lru_cache
def _l18() -> tuple[dict[str, Any], int]:
    """Return the main effects of an L18 with seven columns of labels, and the most design matrices for one point."""
    runs = pd.DataFrame([[int(level) for level in run] for run in L18.split()], columns=list("ABCDEFGH"))
    runs["y"] = 60 + runs.sum(axis=1) + np.random.default_rng(0).normal(0, 0.3, len(runs))
    runs["Time"] = np.tile([10.0, 20.0, 30.0], 6)
    runs = runs.assign(A=runs["A"] * 2.0 - 3, **{n: runs[n].map({1: "low", 2: "mid", 3: "high"}) for n in "BCDEFGH"})
    model = " + ".join(["A", "Time", *"BCDEFGH"])
    return analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients"), 1 + 7


@functools.lru_cache
def _pairs_of_five() -> tuple[dict[str, Any], int]:
    """Return every two-factor interaction of five factors of three labels, and the most design matrices."""
    rng = np.random.default_rng(1)
    runs = pd.DataFrame({name: rng.choice(["low", "mid", "high"], 160) for name in "BCDEF"})
    runs = runs.assign(A=rng.choice([-1.0, 1.0], 160), Time=rng.choice([10.0, 20.0, 30.0], 160))
    runs["y"] = 50 + 3 * runs["A"] + 5 * (runs["B"] == "mid") * (runs["C"] == "low") + rng.normal(0, 1, 160)
    model = "A + Time + (B + C + D + E + F) ** 2"
    return analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients"), 1 + 5 + 10


@pytest.mark.parametrize("plot_type", MODEL_PLOTS)
@pytest.mark.parametrize("study", [_l18, _pairs_of_five])
def test_the_work_does_not_grow_with_the_product_of_the_levels(
    study: Any,  # noqa: ANN401
    plot_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analysis, sets_of_factors = study()
    rows: list[int] = []
    build = _fitted_model.build_design_matrices

    def spy(designs: list[Any], frame: pd.DataFrame, **options: Any) -> Any:  # noqa: ANN401
        rows.append(len(frame))
        return build(designs, frame, **options)

    monkeypatch.setattr(_fitted_model, "build_design_matrices", spy)
    evaluated: list[int] = []
    matrix = _fitted_model.FittedModel.matrix

    def counted(self: Any, settings: dict[str, list[Any]], n_rows: int = 1) -> np.ndarray:  # noqa: ANN401
        evaluated.append(n_rows)
        return matrix(self, settings, n_rows)

    monkeypatch.setattr(_fitted_model.FittedModel, "matrix", counted)
    options = {} if plot_type == "profiler" else {"factors_to_plot": ["A", "Time"]}
    started = time.perf_counter()
    result = visualize_doe(plot_type=plot_type, analysis_results=analysis, backend="plotly", **options)
    assert time.perf_counter() - started < BOUND
    assert result["plotly"]["data"]
    # One design matrix for each set of factors that shares a term, over the levels of those: 3 a factor, 9 a pair.
    assert 0 < len(rows) <= sets_of_factors * len(evaluated)
    of_one_point = 1 + 7 * 3 if study is _l18 else 1 + 5 * 3 + 10 * 9
    assert sum(rows) <= of_one_point * sum(evaluated)


def test_a_category_without_runs_is_left_out_of_the_average() -> None:
    """Filtering a frame leaves the category behind, and nothing was measured at it."""
    runs = _runs(True).drop(columns=["M", "K"])
    every = pd.Categorical(runs["L"], categories=["u", "never run", "v", "w"])
    unused = analyze_experiment(
        runs.assign(L=every), response_column="y", model="A * L + B", analysis_type="coefficients"
    )
    assert unused["factor_levels"] == {"L": ["u", "v", "w"]}
    clean = analyze_experiment(runs, response_column="y", model="A * L + B", analysis_type="coefficients")
    for held in ({}, {"L": "u"}, {"L": "w"}):
        np.testing.assert_allclose(_surface(unused, held), _surface(clean, held), rtol=1e-9)
    with pytest.raises(ValueError, match=r"hold it at one of \['u', 'v', 'w'\]"):
        _surface(unused, {"L": "never run"})


def test_a_block_that_no_run_is_in_is_no_block_of_the_fit() -> None:
    runs = _runs(True).drop(columns=["L", "M", "K"])
    runs["Block"] = np.tile([1, 2, 3], len(runs) // 3)
    left_behind = runs.assign(Block=pd.Categorical(runs["Block"], categories=[1, 2, 3, 9]))
    fits = [
        analyze_experiment(frame, response_column="y", model="A + B + C(Block)", analysis_type="coefficients")
        for frame in (runs, left_behind)
    ]
    assert [fit["factor_levels"] for fit in fits] == [{"Block": [1, 2, 3]}] * 2
    assert not fits[1]["model_summary"]["rank_deficient"]
    np.testing.assert_allclose(_surface(fits[1], {}), _surface(fits[0], {}), rtol=1e-9)
