# (c) Kevin Dunn, 2010-2026. MIT License.
"""Whatever a factor's levels are, and however the formula writes it, a plot draws the fit's own prediction.

One property over a grid: the way the factor is written (bare, in ``C()`` with each contrast, in a named
model), what its levels are (text, text that reads as a number, booleans, whole numbers, pandas categories),
how many there are, the scale of the coefficients, and how the plot has the factor (moved along its coded
range, held at a level, held at a coded value, not held). The oracle is statsmodels' ``predict`` of the same
formula on the same runs, in their own units.
"""

from __future__ import annotations

import functools
import itertools
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from patsy import PatsyError

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization.plots import create_plot, surfaces
from process_improve.experiments.visualization.plots._fitted_model import FittedModel
from process_improve.tool_spec import clean

#: The levels of the factor L, in the order the runs first have them.
LEVELS: dict[str, list[Any]] = {
    "text": ["old", "new", "used"],
    "text that is one number written two ways": ["1", "01", "1.0"],
    "text that is one number in another form": ["1e1", "10", "0.10"],
    "booleans": [True, False],
    "whole numbers": [2, 1, 5],
    "whole numbers that are coded": [-1, 1, 0],
    "categories in an order of their own": ["zed", "new", "old"],
    "categories that are integers": [10, 9, 2],
}
#: The model, for the plots and for statsmodels, which has no named models. ``{ref}`` is the second level.
WRITTEN = {
    "bare": "T * L + t",
    "C()": "T * C(L) + t",
    "Treatment": "T * C(L, Treatment({ref!r})) + t",
    "Sum": "T * C(L, Sum) + t",
    "named": "interactions",
}
CODINGS = ("auto", "coded", "actual")

Oracle = Callable[[Any, Any, Any], np.ndarray]


def _runs(kind: str, n_levels: int) -> pd.DataFrame:
    """Return a 2 x 2 x n_levels factorial run twice, with a large effect of L that depends on T."""
    levels = LEVELS[kind][:n_levels]
    rows = list(itertools.product((150.0, 200.0), (10.0, 30.0), range(n_levels))) * 2
    runs = pd.DataFrame(rows, columns=["T", "t", "at"])
    x = (runs["T"] - 175) / 25
    noise = np.random.default_rng(1).normal(0, 0.3, len(runs))
    y = 60 + 3 * x + 2 * (runs["t"] - 20) / 10 + np.array([0.0, 20.0, -9.0])[runs["at"]] * (1 + 0.4 * x) + noise
    values = [levels[i] for i in runs["at"]]
    column = pd.Categorical(values, categories=levels) if "categories" in kind else values
    return runs.drop(columns="at").assign(L=column, y=y)


def _refused(kind: str, n_levels: int, written: str, coding: str) -> bool:
    """Report whether the analysis itself refuses the model: patsy finds no such reference level."""
    if written != "Treatment":
        return False
    two_coded = n_levels == 2 and coding != "actual"  # the two labels are -1 and +1 by then
    return kind == "booleans" or (two_coded and "numbers" not in kind)


def _oracle(runs: pd.DataFrame, model: str) -> Oracle:
    """Return statsmodels' prediction at coded T and t and at levels of L, each an array or one value."""
    formula = "(T + t + L) ** 2" if model == "interactions" else model
    fit = smf.ols(f"y ~ {formula}", runs).fit()

    def predict(temp: Any, time: Any, level: Any) -> np.ndarray:  # noqa: ANN401
        temp, time = np.broadcast_arrays(np.asarray(temp, dtype=float), np.asarray(time, dtype=float))
        at = pd.DataFrame({"T": 175 + 25 * temp.ravel(), "t": 20 + 10 * time.ravel()})
        values = [level] * len(at)
        is_category = isinstance(runs["L"].dtype, pd.CategoricalDtype)
        at["L"] = pd.Categorical(values, categories=runs["L"].cat.categories) if is_category else values
        return fit.predict(at).to_numpy(dtype=float)

    return predict


def _drawn(plot_type: str, analysis: dict[str, Any], held: dict[str, Any], axes: list[str]) -> list[tuple]:
    """Return the coded points a plot draws, a dict of the axes' settings each, with the values drawn there."""
    results = analysis
    if plot_type == "desirability_contour":  # a ramp from 0 to 200 is the prediction over 200
        goal = {"goal": "maximize", "low": 0.0, "high": 200.0}
        results = {"optimization": {"responses": [{**analysis, "name": "y", **goal}]}}
    spec = create_plot(plot_type, analysis_results=results, factors_to_plot=axes, hold_values=held).to_spec()
    layers = spec.panels[0].layers
    if plot_type in ("contour", "surface_3d", "overlay", "desirability_contour"):
        style = next(layer.style for layer in layers if "z_matrix" in layer.style)
        x, y = np.meshgrid(style["x_grid"], style["y_grid"])
        z = np.ravel(style["z_matrix"]) * (200 if plot_type == "desirability_contour" else 1)
        return [({axes[0]: x.ravel(), axes[1]: y.ravel()}, z)]
    if plot_type in ("square_plot", "cube_plot"):
        levels = np.array([corner["levels"] for corner in spec.metadata["vertices"]], dtype=float)
        values = np.array([corner["value"] for corner in spec.metadata["vertices"]])
        return [({name: levels[:, j] for j, name in enumerate(axes)}, values)]
    if plot_type == "perturbation":
        return [
            (
                {layer.name: np.array([r["coded_level"] for r in layer.data])},
                np.array([r["predicted"] for r in layer.data]),
            )
            for layer in layers
        ]
    (response, along) = spec.panels  # the ridge trace, and the path of steepest ascent
    value = "response" if plot_type == "ridge_trace" else "predicted"
    at = {layer.name: np.array([row["coded_level"] for row in layer.data]) for layer in along.layers}
    return [(at, np.array([row[value] for row in response.layers[0].data]))]


#: Every plot that evaluates a model but the profiler, whose panels are factors of labels as well as ranges.
PLOTS = (
    "contour",
    "surface_3d",
    "overlay",
    "desirability_contour",
    "square_plot",
    "perturbation",
    "ridge_trace",
    "steepest_ascent_path",
)


@pytest.fixture(autouse=True)
def _coarse_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw each surface on 6 x 6 points in place of 50 x 50: the values are the property, not how many there are."""
    monkeypatch.setattr(surfaces, "N_GRID", 6)


class Case:
    """One analysis, and what statsmodels predicts of the same model at coded settings of T, t and L."""

    def __init__(self, kind: str, n_levels: int, written: str, coding: str) -> None:
        self.runs = _runs(kind, n_levels)
        self.levels = LEVELS[kind][:n_levels]
        self.model = WRITTEN[written].format(ref=self.levels[1])
        self.is_number = "numbers" in kind
        self.takes_levels = not self.is_number or written in ("C()", "Treatment", "Sum")  # else along a line
        ends = [min(self.levels), max(self.levels)] if self.is_number else sorted(self.levels, key=str)[:2]
        self.low, self.high = ends
        self.asked = {"response_column": "y", "model": self.model, "analysis_type": "coefficients", "coding": coding}

    def fit(self) -> None:
        """Fit the model with the library and with statsmodels."""
        self.analysis = analyze_experiment(self.runs, **self.asked)
        if self.asked["coding"] == "auto":  # as a tool's caller sends it back
            self.analysis = json.loads(json.dumps(clean(self.analysis)))
        self.at_level = _oracle(self.runs, self.model)

    def coded(self, level: Any) -> float:  # noqa: ANN401
        """Return the coded value of a level: of a number, or of either of two labels."""
        if self.is_number:
            return 2 * (level - self.low) / (self.high - self.low) - 1
        return -1.0 if level is self.low else 1.0

    def expected(self, at: dict[str, Any], level: Any = None) -> np.ndarray:  # noqa: ANN401
        """Return the prediction at the settings a plot draws, with L at a level, not held (None) or moved."""
        temp, time = at.get("T", 0.0), at.get("t", 0.0)
        if level is not None:
            return self.at_level(temp, time, level)
        if self.takes_levels and "L" not in at:
            return np.mean([self.at_level(temp, time, one) for one in self.levels], axis=0)
        place = np.asarray(at.get("L", 0.0))
        low, high = (self.at_level(temp, time, end) for end in (self.low, self.high))
        return (1 - place) / 2 * low + (1 + place) / 2 * high


GRID = list(
    itertools.product([(k, n) for k, v in LEVELS.items() for n in (2, 3) if n <= len(v)], list(WRITTEN), CODINGS)
)
FITTED = [(*of, written, coding) for of, written, coding in GRID if not _refused(*of, written, coding)]


@functools.lru_cache(maxsize=4)
def _case(kind: str, n_levels: int, written: str, coding: str) -> Case:
    case = Case(kind, n_levels, written, coding)
    case.fit()
    return case


def _check(case: Case, plot_type: str, held: dict[str, Any], axes: list[str], level: Any = None) -> None:  # noqa: ANN401
    for at, drawn in _drawn(plot_type, case.analysis, held, axes):
        np.testing.assert_allclose(drawn, case.expected(at, level), rtol=1e-7, err_msg=f"{plot_type}, L held at {held}")


@pytest.mark.parametrize("of", FITTED, ids=str)
def test_the_factor_held_at_a_level_or_not_held(of: tuple) -> None:
    case = _case(*of)
    # By its name for a label, and by its coded value where it has one.
    ways = [(level, level) for level in case.levels if not case.is_number]
    ways += [(case.coded(level), level) for level in case.levels if case.is_number or len(case.levels) == 2]
    every = PLOTS if of[3] != "coded" else ("square_plot", "perturbation")  # the default's scale, asked for
    for plot_type in every:
        _check(case, plot_type, {}, ["T", "t"])
    for held, level in ways:
        for plot_type in every if level is case.levels[-1] else ("square_plot", "perturbation"):
            _check(case, plot_type, {"L": held}, ["T", "t"], level)


ONE_STEP_OFF = [of for of in FITTED if of[0] == "text" and of[2] in ("Sum", "named") and of[3] != "coded"]


@pytest.mark.parametrize("of", ONE_STEP_OFF, ids=str)
def test_a_term_that_is_zero_but_for_rounding_is_not_of_a_higher_order(
    of: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T:L averaged over the levels of a sum contrast is 0, or 1e-17 where a multiply and an add are fused (arm64).

    The plots judged that remainder against its own size, and refused the model as beyond second order on macOS.
    Here the levels' weights are moved one rounding step, which leaves a remainder of the same kind anywhere.
    """
    exact = FittedModel._fractions

    def one_step_off(self: FittedModel, name: str, settings: list[Any]) -> tuple[list[Any], np.ndarray]:
        levels, parts = exact(self, name, settings)
        spread = ~np.isin(parts, (0.0, 1.0)).all(axis=1)
        parts[spread, -1] = np.nextafter(parts[spread, -1], 1.0)
        return levels, parts

    monkeypatch.setattr(FittedModel, "_fractions", one_step_off)
    case = _case(*of)
    for plot_type in PLOTS:
        _check(case, plot_type, {}, ["T", "t"])


MOVED = [of for of in FITTED if of[1] == 2 or ("numbers" in of[0] and of[2] in ("bare", "named"))]


@pytest.mark.parametrize("of", MOVED, ids=str)
def test_the_factor_moved_along_its_coded_range(of: tuple) -> None:
    case = _case(*of)
    has_labels = not case.is_number  # a ridge moves through settings in between, and two labels have none
    for plot_type in PLOTS:
        if plot_type == "ridge_trace" and has_labels:
            with pytest.raises(ValueError, match=r"\['L'\] are categorical: .*with no setting between them"):
                _check(case, plot_type, {}, ["T", "L"])
            continue
        _check(case, plot_type, {}, ["T", "L"])
    _check(case, "cube_plot", {}, ["T", "t", "L"])


PROFILED = [of for of in FITTED if of[3] != "actual" and "numbers" not in of[0]]


@pytest.mark.parametrize("of", PROFILED, ids=str)
def test_the_profiler_has_a_point_at_each_level(of: tuple) -> None:
    """It takes a coded fit only, and a factor with a coded range or labels."""
    case = _case(*of)
    by_name = {str(level): case.expected({}, level)[0] for level in case.levels}
    assert len(by_name) == len(case.levels)
    for level in case.levels:
        ways = [level, case.coded(level)] if len(case.levels) == 2 else [level]
        for held in ways:
            spec = create_plot("profiler", analysis_results=case.analysis, hold_values={"L": held}).to_spec()
            assert spec.metadata["predicted"]["y"] == pytest.approx(by_name[str(level)], rel=1e-7)
        shown = spec.panels[_panel_of(spec, "L")].layers[0].data
        assert {row["x"]: row["y"] for row in shown} == pytest.approx(by_name, rel=1e-7)


def _panel_of(spec: Any, factor: str) -> int:  # noqa: ANN401
    return next(i for i, panel in enumerate(spec.panels) if panel.x_title == factor)


@pytest.mark.parametrize("of", [(*of, w, c) for of, w, c in GRID if _refused(*of, w, c)], ids=str)
def test_the_models_left_out_are_refused_by_the_analysis(of: tuple) -> None:
    case = Case(*of)
    with pytest.raises((ValueError, PatsyError)):
        analyze_experiment(case.runs, **case.asked)


@pytest.mark.parametrize("coding", CODINGS)
@pytest.mark.parametrize("model", ["interactions", "T * t + Block", "T * Block + t", "T * t + C(Block)"])
@pytest.mark.parametrize("blocks", [[1, 2, 3], ["b", "a", "c"], [10, 9]])
def test_a_block_is_held_at_its_label_or_averaged(model: str, coding: str, blocks: list[Any]) -> None:
    runs = pd.DataFrame(list(itertools.product((150.0, 200.0), (10.0, 30.0))) * 6, columns=["T", "t"])
    runs["Block"] = [blocks[i // 4 % len(blocks)] for i in range(len(runs))]
    runs["y"] = 50 + (runs["T"] - 175) / 5 + runs["t"] / 10 + np.arange(len(runs)) // 4 % len(blocks) * 10.0
    runs["y"] += np.random.default_rng(2).normal(0, 0.3, len(runs))
    analysis = analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients", coding=coding)
    same = (
        "T * t + C(Block)"
        if model == "interactions"
        else model.replace("C(Block)", "Block").replace("Block", "C(Block)")
    )
    fit = smf.ols(f"y ~ {same}", runs).fit()

    def predict(at: dict[str, Any], block: Any) -> np.ndarray:  # noqa: ANN401
        temp, time = np.broadcast_arrays(at.get("T", 0.0), at.get("t", 0.0))
        frame = pd.DataFrame({"T": 175 + 25 * temp, "t": 20 + 10 * time})
        return fit.predict(frame.assign(Block=block)).to_numpy()

    for plot_type in ("contour", "square_plot", "perturbation"):
        for at, drawn in _drawn(plot_type, analysis, {}, ["T", "t"]):
            np.testing.assert_allclose(drawn, np.mean([predict(at, b) for b in blocks], axis=0), rtol=1e-8)
        for block in blocks:
            for at, drawn in _drawn(plot_type, analysis, {"Block": block}, ["T", "t"]):
                np.testing.assert_allclose(drawn, predict(at, block), rtol=1e-8)
