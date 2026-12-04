"""The ``visualize_doe`` tool takes the options that ``visualize_doe()`` takes (#1618).

What is checked:

- the two cannot drift apart: every option of the function and of every plot class is a field of the
  tool, but for the ones left out on purpose, each with its reason;
- an option does through the tool what it does through the function: the two figures are equal, and
  both differ from the figure without the option;
- the tool is a trust boundary: an expression that is code is refused before it is evaluated.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments._tools.visualize_doe import VisualizeDoeInput
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.factor import Factor
from process_improve.experiments.region import DesignRegion
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots.registry import create_plot, get_available_plot_types
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import clean, execute_tool_call

# A central composite design in two factors, in coded units.
_AXIAL = float(np.sqrt(2.0))
_RUNS = pd.DataFrame(
    [
        (-1, -1), (1, -1), (-1, 1), (1, 1),
        (-_AXIAL, 0), (_AXIAL, 0), (0, -_AXIAL), (0, _AXIAL),
        (0, 0), (0, 0), (0, 0),
    ],
    columns=["A", "B"],
).astype(float)  # fmt: skip
_RUNS["y"] = (
    60 + 4 * _RUNS.A - 3 * _RUNS.B + 2 * _RUNS.A * _RUNS.B - 5 * _RUNS.A**2 - 2 * _RUNS.B**2
) + np.random.default_rng(1618).normal(0, 0.4, len(_RUNS))
_RUNS["Day"] = ["Mon", "Tue"] * 5 + ["Mon"]

_FACTORS = [Factor(name="A", low=140.0, high=160.0), Factor(name="B", low=1.5, high=2.5)]
_REGION = DesignRegion(_FACTORS, ["A + 20*B <= 195"])  # rules out the corner where A and B are both high

# Blends of three components within bounds, with a limit on two of them together.
_BLEND = DesignRegion(
    [Factor(name=name, low=low, high=high, type="mixture") for name, (low, high) in
     {"P": (0.2, 0.6), "Q": (0.1, 0.5), "R": (0.1, 0.6)}.items()],
    ["P + Q <= 0.8"],
)  # fmt: skip

# Options of the plot classes that the tool does not take, and why.
_NOT_FOR_THE_TOOL = {
    "random_state": "the tool draws the FDS plot from one fixed sample, so the same call gives the same figure",
    "n_samples": "the size of that sample is a cost, which a caller over an untrusted transport does not set",
}


# Effects with a standard error each, which the Pareto chart ranks by t ratio unless asked to rank by effect.
_EFFECTS = {
    "effects": {"A": 4.0, "B": -1.0, "A:B": 0.5},
    "effect_std_errors": {"A": 2.0, "B": 0.2, "A:B": 0.25},
    "model_summary": {"df_residual": 4},
}


@pytest.fixture(scope="module")
def fit() -> dict[str, Any]:
    """Return the quadratic fit of the composite design, with its factors' ranges."""
    found = analyze_experiment(
        _RUNS[["A", "B", "y"]], response_column="y", model="quadratic", analysis_type=["coefficients"]
    )
    return {**found, "factor_coding": {factor.name: {"low": factor.low, "high": factor.high} for factor in _FACTORS}}


@pytest.fixture(scope="module")
def blend() -> dict[str, Any]:
    """Return the runs of a blend within its region, and their quadratic Scheffe fit."""
    runs = pd.DataFrame(_BLEND.sample(14, np.random.default_rng(3)), columns=list("PQR"))
    runs["y"] = 10 + 5 * runs.P + 20 * runs.P * runs.Q + np.random.default_rng(4).normal(0, 0.3, len(runs))
    found = analyze_experiment(runs, response_column="y", model="scheffe_quadratic", analysis_type=["coefficients"])
    return {"analysis_results": found, "design_data": runs.to_dict("records"), "response_column": "y"}


def _options_of_the_plots() -> set[str]:
    """Return every keyword option of every registered plot class."""
    classes = {type(create_plot(name)) for name in get_available_plot_types()}
    return {
        name
        for cls in classes
        for base in cls.__mro__
        if "__init__" in vars(base)
        for name, parameter in inspect.signature(vars(base)["__init__"]).parameters.items()
        if parameter.kind is parameter.KEYWORD_ONLY
    }


def _options_of_the_function() -> set[str]:
    parameters = inspect.signature(visualize_doe).parameters.values()
    return {parameter.name for parameter in parameters if parameter.kind is parameter.KEYWORD_ONLY}


class TestTheToolAndTheFunctionTakeTheSameOptions:
    def test_every_option_is_a_field_of_the_tool_or_left_out_for_a_reason(self) -> None:
        """A new option of a plot fails here until the tool takes it, or it is left out with its reason."""
        options = _options_of_the_function() | _options_of_the_plots()
        assert options - set(VisualizeDoeInput.model_fields) == set(_NOT_FOR_THE_TOOL)

    def test_every_field_of_the_tool_is_an_option(self) -> None:
        """A field that no plot takes would be accepted and do nothing."""
        options = _options_of_the_function() | _options_of_the_plots()
        assert set(VisualizeDoeInput.model_fields) <= options

    def test_the_issue_s_four_options_are_fields(self) -> None:
        assert {"region", "model", "factor_labels", "extent"} <= set(VisualizeDoeInput.model_fields)


def _asked(plot_type: str, fit: dict[str, Any], blend: dict[str, Any]) -> dict[str, Any]:
    """Return what a plot type is asked with, before the option under test."""
    runs = _RUNS[["A", "B", "y"]].to_dict("records")
    box = {"analysis_results": fit, "design_data": runs, "response_column": "y", "factors_to_plot": ["A", "B"]}
    return {
        "contour": box,
        "surface_3d": box,
        "prediction_variance": {"design_data": _RUNS[["A", "B"]].to_dict("records"), "model": "quadratic"},
        "fds_plot": {"design_data": _RUNS[["A", "B"]].to_dict("records")},
        "design_points": {"design_data": _RUNS[["A", "B", "Day"]].to_dict("records")},
        "pareto": {"analysis_results": _EFFECTS},
        "correlation_map": {"design_data": _RUNS[["A", "B"]].to_dict("records")},
        "ternary": blend,
    }[plot_type] | {"plot_type": plot_type, "backend": "plotly"}


_CASES = {
    "factor_labels": ("contour", {"factor_labels": {"A": "Temperature [degC]", "B": "Pressure [bar]"}}),
    "model": ("fds_plot", {"model": "main_effects"}),
    "model as a formula": ("fds_plot", {"model": "A + B + A:B"}),
    "model, on the correlation map": ("correlation_map", {"model": "main_effects"}),
    "region": ("contour", {"region": _REGION.to_dict()}),
    "region, on a surface": ("surface_3d", {"region": _REGION.to_dict()}),
    "region, on the prediction variance": ("prediction_variance", {"region": _REGION.to_dict()}),
    "region of a blend": ("ternary", {"region": _BLEND.to_dict()}),
    "extent": ("contour", {"extent": 1.5}),
    "extent for each factor": ("contour", {"extent": {"A": 1.5, "B": 1.2}}),
    "units": ("contour", {"units": "actual"}),
    "overlays": ("contour", {"overlays": ["stationary_point", "canonical_axes"]}),
    "color_by": ("design_points", {"color_by": "Day"}),
    "rank_by": ("pareto", {"rank_by": "effect"}),
}


class TestAnOptionDoesThroughTheToolWhatItDoesThroughTheFunction:
    @pytest.mark.parametrize("case", list(_CASES))
    def test_the_figure_is_the_function_s_and_not_the_one_without_the_option(
        self, case: str, fit: dict[str, Any], blend: dict[str, Any]
    ) -> None:
        plot_type, option = _CASES[case]
        asked = _asked(plot_type, fit, blend)
        through_the_tool = execute_tool_call("visualize_doe", {**asked, **option})
        assert "error" not in through_the_tool
        direct = clean(visualize_doe(**{**asked, **option}))
        without = execute_tool_call("visualize_doe", asked)
        for part in ("plotly", "data"):
            assert through_the_tool[part] == direct[part]
        assert through_the_tool["plotly"] != without["plotly"]

    def test_the_labels_are_the_axis_titles(self, fit: dict[str, Any], blend: dict[str, Any]) -> None:
        labels = {"A": "Temperature [degC]", "B": "Pressure [bar]"}
        chart = execute_tool_call("visualize_doe", {**_asked("contour", fit, blend), "factor_labels": labels})
        layout = chart["plotly"]["layout"]
        assert labels["A"] in layout["xaxis"]["title"]["text"]
        assert labels["B"] in layout["yaxis"]["title"]["text"]

    def test_the_region_s_limit_is_shaded(self, fit: dict[str, Any], blend: dict[str, Any]) -> None:
        asked = {**_asked("contour", fit, blend), "region": _REGION.to_dict()}
        names = [trace.get("name") for trace in execute_tool_call("visualize_doe", asked)["plotly"]["data"]]
        assert "Cannot be run" in names

    def test_the_blends_a_region_rules_out_are_marked_and_left_out(
        self, fit: dict[str, Any], blend: dict[str, Any]
    ) -> None:
        asked = _asked("ternary", fit, blend)
        assert execute_tool_call("visualize_doe", asked)["data"]["metadata"]["cannot_run_fraction"] == 0
        drawn = execute_tool_call("visualize_doe", {**asked, "region": _BLEND.to_dict()})["data"]["metadata"]
        assert drawn["cannot_run_fraction"] > 0
        ends = [[drawn[end]["blend"][name] for name in "PQR"] for end in ("lowest", "highest")]
        assert _BLEND.feasible(np.array(ends)).all()

    def test_an_option_not_given_is_not_passed_to_a_plot_that_refuses_it(self) -> None:
        asked = {"plot_type": "pareto", "analysis_results": {"effects": {"A": 1.0, "B": -0.5}}}
        assert "error" not in execute_tool_call("visualize_doe", asked)

    @pytest.mark.parametrize("option", [{"units": "actual"}, {"overlays": ["stationary_point"]}, {"color_by": "Day"}])
    def test_an_option_given_to_a_plot_that_does_not_take_it_is_the_tool_s_error(self, option: dict[str, Any]) -> None:
        asked = {"plot_type": "pareto", "analysis_results": {"effects": {"A": 1.0, "B": -0.5}}, **option}
        (name,) = option
        assert execute_tool_call("visualize_doe", asked)["error"] == f"plot_type 'pareto' takes no option '{name}'."


class TestTheToolIsATrustBoundary:
    """A region's limits and a model are expressions: neither is evaluated as Python."""

    @staticmethod
    def _touches(marker: Path) -> str:
        return f"__import__('pathlib').Path({str(marker)!r}).touch()"

    def test_a_limit_that_is_code_is_refused_and_not_run(self, tmp_path: Path, fit: dict[str, Any]) -> None:
        marker = tmp_path / "ran"
        region = {**_REGION.to_dict(), "constraints": [f"A + {self._touches(marker)} <= 1"]}
        asked = {"plot_type": "contour", "analysis_results": fit, "factors_to_plot": ["A", "B"], "region": region}
        assert "Unsupported syntax in constraint" in execute_tool_call("visualize_doe", asked)["error"]
        assert not marker.exists()

    def test_a_model_that_is_code_is_refused_and_not_run(self, tmp_path: Path) -> None:
        marker = tmp_path / "ran"
        asked = {
            "plot_type": "fds_plot",
            "design_data": _RUNS[["A", "B"]].to_dict("records"),
            "model": f"A + B + I({self._touches(marker)})",
        }
        assert "dunder access is forbidden" in execute_tool_call("visualize_doe", asked)["error"]
        assert not marker.exists()

    def test_a_region_is_checked_also_for_a_plot_that_does_not_draw_it(self, tmp_path: Path) -> None:
        marker = tmp_path / "ran"
        region = {**_REGION.to_dict(), "constraints": [f"A + {self._touches(marker)} <= 1"]}
        asked = {"plot_type": "pareto", "analysis_results": {"effects": {"A": 1.0, "B": -0.5}}, "region": region}
        assert "Unsupported syntax in constraint" in execute_tool_call("visualize_doe", asked)["error"]
        assert not marker.exists()

    @pytest.mark.parametrize("region", [{"constraints": []}, {"factors": "A"}, {"factors": ["A", "B"]}])
    def test_a_region_without_its_factors_is_told_what_a_region_is(self, region: dict[str, Any]) -> None:
        """The error was the missing key's name alone."""
        asked = {"plot_type": "pareto", "analysis_results": {"effects": {"A": 1.0}}, "region": region}
        error = execute_tool_call("visualize_doe", asked)["error"]
        assert error.startswith("A region is {'factors': [...], 'constraints': [...]}")
        assert f"got factors={region.get('factors')!r}" in error

    @pytest.mark.parametrize(
        "option",
        [
            {"extent": 0.0},
            {"extent": -1.0},
            {"extent": float("nan")},
            {"extent": float("inf")},
            {"extent": {"A": 0.0}},
            {"units": "imperial"},
            {"overlays": ["ridge"]},
            {"factor_labels": {"A": 3}},
            {"region": "cuboidal"},
        ],
    )
    def test_a_value_of_the_wrong_kind_is_refused_by_the_input_model(self, option: dict[str, Any]) -> None:
        with pytest.raises(ToolInputInvalidError):
            execute_tool_call("visualize_doe", {"plot_type": "contour", **option})
