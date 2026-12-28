"""The plots of a fitted blend: the triangle of three components, and the Cox trace (#1576).

Beyond the structure of the charts, the numbers drawn are checked by routes that share nothing with
the plots' own:

- the model's response against statsmodels' prediction, for each Scheffe model, the full cubic included;
- the triangle by its geometry: a point's distance from a side is the proportion of the component opposite;
- every point of every contour, read back off the page as a blend, against the level the contour is named for;
- the blends that cannot be run, against the limits written out in the test.
"""

from __future__ import annotations

import itertools
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from process_improve.experiments._tools.visualize_doe import VisualizeDoeInput
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.designs_mixture_constrained import scheffe_formula_rhs
from process_improve.experiments.factor import Factor
from process_improve.experiments.region import DesignRegion
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots import mixture_plots
from process_improve.experiments.visualization.plots.mixture_plots import blend_response
from process_improve.experiments.visualization.plots.registry import create_plot, get_available_plot_types
from process_improve.tool_spec import execute_tool_call
from process_improve.visualization.adapters.echarts_adapter import EChartsAdapter
from process_improve.visualization.adapters.plotly_adapter import PlotlyAdapter
from process_improve.visualization.spec import ChartSpec, Encoding, LayerSpec, PanelSpec
from process_improve.visualization.types import DOEPlotType, MarkType

HEIGHT = np.sqrt(3.0) / 2.0  # of a triangle with sides of 1

# The elongation of yarn spun from blends of three polymers: Cornell, Experiments with Mixtures, 3rd edition,
# Table 2.3. The fitted model there is 11.7 x1 + 9.4 x2 + 16.4 x3 + 19.0 x1x2 + 11.4 x1x3 - 9.6 x2x3.
_YARN = pd.DataFrame(
    [
        (1, 0, 0, 11.0), (1, 0, 0, 12.4),
        (0.5, 0.5, 0, 15.0), (0.5, 0.5, 0, 14.8), (0.5, 0.5, 0, 16.1),
        (0, 1, 0, 8.8), (0, 1, 0, 10.0),
        (0, 0.5, 0.5, 10.0), (0, 0.5, 0.5, 9.7), (0, 0.5, 0.5, 11.8),
        (0, 0, 1, 16.8), (0, 0, 1, 16.0),
        (0.5, 0, 0.5, 17.7), (0.5, 0, 0.5, 16.4), (0.5, 0, 0.5, 16.6),
    ],
    columns=["x1", "x2", "x3", "y"],
).astype(float)  # fmt: skip
_YARN_MODEL = {"x1": 11.7, "x2": 9.4, "x3": 16.4, "x1:x2": 19.0, "x1:x3": 11.4, "x2:x3": -9.6}


def _fit(runs: pd.DataFrame, model: str = "scheffe_quadratic", effects: bool = True) -> dict[str, Any]:
    kinds = ["coefficients", "effects"] if effects else ["coefficients"]
    return analyze_experiment(runs, response_column="y", model=model, analysis_type=kinds)


def _spec(plot_type: str, runs: pd.DataFrame, found: dict[str, Any] | None = None, **options: Any) -> ChartSpec:  # noqa: ANN401
    found = _fit(runs) if found is None else found
    plot = create_plot(
        plot_type, analysis_results=found, design_data=runs.to_dict("records"), response_column="y", **options
    )
    return plot.to_spec()


def _layer(spec: ChartSpec, name: str) -> LayerSpec:
    return next(layer for layer in spec.panels[0].layers if layer.name == name)


def _fractions(points: list[dict[str, Any]]) -> np.ndarray:
    """Read points off the page as fractions of the triangle: the reverse of the plot's own projection."""
    x, y = (np.array([point[axis] for point in points], dtype=float) for axis in ("x", "y"))
    top = y / HEIGHT
    right = x - top / 2.0
    return np.column_stack([top, 1.0 - top - right, right])


def _blends(runs: int, components: str, seed: int) -> pd.DataFrame:
    """Random blends of some components, with a response that blends non-linearly."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.dirichlet(np.ones(len(components)), runs), columns=list(components))
    frame["y"] = 10.0 + 5.0 * frame.iloc[:, 0] + 20.0 * frame.iloc[:, 0] * frame.iloc[:, 1] + rng.normal(0, 0.3, runs)
    return frame


@pytest.fixture(scope="module")
def yarn() -> dict[str, Any]:
    return _fit(_YARN)


# A blend of three within bounds, and with a limit on two of them together: A + B <= 0.8 is C >= 0.2.
_BOUNDS = {"A": (0.2, 0.6), "B": (0.1, 0.5), "C": (0.1, 0.6)}
_LIMIT = "A + B <= 0.8"


def _region() -> DesignRegion:
    factors = [Factor(name=name, type="mixture", low=low, high=high) for name, (low, high) in _BOUNDS.items()]
    return DesignRegion(factors, [_LIMIT])


def _bounded_runs() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    runs = pd.DataFrame(_region().sample(14, rng), columns=list("ABC"))
    runs["y"] = 20 * runs.A + 12 * runs.B + 15 * runs.C + 30 * runs.A * runs.B - 12 * runs.B * runs.C
    runs["y"] += rng.normal(0, 0.3, len(runs))
    return runs


class TestBlendResponse:
    """The model's response at a blend, from its coefficient table."""

    def test_the_published_model_is_recovered(self, yarn: dict[str, Any]) -> None:
        fitted = {entry["term"]: entry["coefficient"] for entry in yarn["coefficients"]}
        assert fitted == pytest.approx(_YARN_MODEL, abs=1e-9)

    def test_the_response_at_the_centroid_by_hand(self, yarn: dict[str, Any]) -> None:
        by_hand = (11.7 + 9.4 + 16.4) / 3 + (19.0 + 11.4 - 9.6) / 9
        centroid = pd.DataFrame([[1 / 3, 1 / 3, 1 / 3]], columns=["x1", "x2", "x3"])
        assert blend_response(yarn["coefficients"], centroid)[0] == pytest.approx(by_hand, abs=1e-9)

    @pytest.mark.parametrize("components", ["ABC", "ABCD"])
    @pytest.mark.parametrize("model", ["scheffe_linear", "scheffe_quadratic", "scheffe_special_cubic", "scheffe_cubic"])
    def test_it_is_statsmodels_prediction_for_every_scheffe_model(self, model: str, components: str) -> None:
        runs = _blends(40, components, seed=11)
        fit = smf.ols(f"y ~ {scheffe_formula_rhs(list(components), model)}", runs).fit()
        table = [{"term": term, "coefficient": value} for term, value in fit.params.items()]
        new = _blends(25, components, seed=12)
        assert blend_response(table, new) == pytest.approx(fit.predict(new).to_numpy(), abs=1e-9)

    def test_the_full_cubic_term_is_used_and_not_dropped(self) -> None:
        blends = pd.DataFrame({"A": [0.7], "B": [0.2], "C": [0.1]})
        table = [{"term": "I(A * B * (A - B))", "coefficient": 100.0}]
        assert blend_response(table, blends)[0] == pytest.approx(100.0 * 0.7 * 0.2 * (0.7 - 0.2))


class TestWhatIsRefused:
    """A model that is not one of a blend, and a request the plots cannot meet."""

    @pytest.mark.parametrize("plot_type", ["ternary", "cox_trace"])
    def test_a_model_with_an_intercept(self, plot_type: str) -> None:
        results = {"coefficients": [{"term": "Intercept", "coefficient": 1.0}, {"term": "A", "coefficient": 2.0}]}
        plot = create_plot(plot_type, analysis_results={**results, "factor_names": ["A", "B", "C"]})
        with pytest.raises(ValueError, match=r"Scheffe model of a blend.*\['Intercept'\].*plot_type='contour'"):
            plot.to_spec()

    @pytest.mark.parametrize("plot_type", ["ternary", "cox_trace"])
    def test_no_coefficients(self, plot_type: str) -> None:
        with pytest.raises(ValueError, match="needs analysis_results with the coefficients"):
            create_plot(plot_type, analysis_results={}).to_spec()

    @pytest.mark.parametrize("plot_type", ["ternary", "cox_trace"])
    def test_components_beside_a_process_variable(self, plot_type: str, yarn: dict[str, Any]) -> None:
        runs = _YARN.assign(x3=_YARN.x3 - 0.5)  # no longer proportions that sum to 1
        plot = create_plot(plot_type, analysis_results=yarn, design_data=runs.to_dict("records"))
        with pytest.raises(ValueError, match="do not sum to 1"):
            plot.to_spec()

    def test_a_cox_trace_needs_a_reference_blend(self, yarn: dict[str, Any]) -> None:
        bare = {key: yarn[key] for key in ("coefficients", "factor_names")}
        with pytest.raises(ValueError, match=r"reference blend.*design_data.*analysis_type='effects'"):
            create_plot("cox_trace", analysis_results=bare).to_spec()

    def test_a_reference_blend_of_one_component_alone(self, yarn: dict[str, Any]) -> None:
        pure = {**yarn, "effect_reference": {"x1": 1.0, "x2": 0.0, "x3": 0.0}}
        with pytest.raises(ValueError, match="one component alone"):
            create_plot("cox_trace", analysis_results=pure).to_spec()

    def test_a_triangle_of_two_components(self) -> None:
        results = {"coefficients": [{"term": "A", "coefficient": 1.0}, {"term": "B", "coefficient": 2.0}]}
        plot = create_plot("ternary", analysis_results={**results, "factor_names": ["A", "B"]})
        with pytest.raises(ValueError, match=r"this model has two.*cox_trace"):
            plot.to_spec()

    @pytest.mark.parametrize("named", [["x1", "x2"], ["x1", "x2", "x2"], ["x1", "x2", "z"]])
    def test_factors_to_plot_that_are_not_three_components(self, named: list[str], yarn: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="three different components"):
            create_plot("ternary", analysis_results=yarn, factors_to_plot=named).to_spec()

    def test_a_region_that_is_not_of_the_blend(self, yarn: dict[str, Any]) -> None:
        box = DesignRegion([Factor(name=name, low=0, high=1) for name in ("x1", "x2", "x3")])
        with pytest.raises(ValueError, match=r"must be one of those mixture components.*box region"):
            create_plot("ternary", analysis_results=yarn, region=box).to_spec()
        with pytest.raises(ValueError, match="must be one of those mixture components"):
            create_plot("ternary", analysis_results=yarn, region=_region()).to_spec()  # of A, B and C

    def test_held_components_that_leave_no_room(self) -> None:
        runs = _blends(30, "ABCD", seed=5)
        with pytest.raises(ValueError, match="no room to vary"):
            _spec("ternary", runs, factors_to_plot=["A", "B", "C"], hold_values={"D": 1.0})

    def test_a_region_that_rules_out_the_whole_triangle(self) -> None:
        runs = _blends(30, "ABCD", seed=5)
        factors = [Factor(name=name, type="mixture", low=0.0, high=1.0) for name in "ABCD"]
        region = DesignRegion(factors, ["D <= 0.1"])
        with pytest.raises(ValueError, match="rules out every blend"):
            _spec("ternary", runs, factors_to_plot=["A", "B", "C"], hold_values={"D": 0.5}, region=region)


class TestCoxTrace:
    """The fitted response along each component's Cox direction."""

    def test_both_plots_are_registered(self) -> None:
        assert {"ternary", "cox_trace"} <= set(get_available_plot_types())
        assert {DOEPlotType.ternary.value, DOEPlotType.cox_trace.value} == {"ternary", "cox_trace"}

    def test_each_point_is_the_model_at_the_blend_on_the_cox_direction(self, yarn: dict[str, Any]) -> None:
        spec = _spec("cox_trace", _YARN, yarn)
        names, reference = ["x1", "x2", "x3"], np.full(3, 1 / 3)
        for i, name in enumerate(names):
            points = _layer(spec, name).data
            moved = reference[i] + np.array([point["change"] for point in points])
            blends = np.outer((1 - moved) / (1 - reference[i]), reference)  # the others keep their proportions
            blends[:, i] = moved
            assert blends.sum(axis=1) == pytest.approx(1.0)
            by_hand = sum(
                value * np.prod([blends[:, names.index(part)] for part in term.split(":")], axis=0)
                for term, value in _YARN_MODEL.items()
            )
            assert [point["response"] for point in points] == pytest.approx(by_hand, abs=1e-9)

    def test_the_effects_are_the_published_ones_and_the_analysis_own(self, yarn: dict[str, Any]) -> None:
        metadata = _spec("cox_trace", _YARN, yarn).metadata
        # From the middle of the side opposite to the corner: 1.2, -7.5 and 1.1 for the model above.
        assert metadata["effects"] == pytest.approx({"x1": 1.2, "x2": -7.5, "x3": 1.1}, abs=1e-9)
        assert metadata["effects"] == pytest.approx(yarn["effects"], abs=1e-9)
        assert metadata["effect_range"] == {"x1": [0.0, 1.0], "x2": [0.0, 1.0], "x3": [0.0, 1.0]}

    def test_every_line_crosses_at_the_reference_blend(self, yarn: dict[str, Any]) -> None:
        spec = _spec("cox_trace", _YARN, yarn)
        at_reference = spec.metadata["response_at_reference"]
        assert at_reference == pytest.approx((11.7 + 9.4 + 16.4) / 3 + (19.0 + 11.4 - 9.6) / 9)
        for name in ("x1", "x2", "x3"):
            crossing = [p["response"] for p in _layer(spec, name).data if abs(p["change"]) < 1e-12]
            assert crossing == pytest.approx([at_reference])
        marked = _layer(spec, "Reference blend").data
        assert [(p["change"], p["response"]) for p in marked] == [(0.0, pytest.approx(at_reference))]
        assert marked[0]["hover"] == "x1 0.333, x2 0.333, x3 0.333: y 14.81"

    def test_a_linear_model_gives_straight_lines_of_the_known_slope(self) -> None:
        found = _fit(_YARN, "scheffe_linear")
        beta = {entry["term"]: entry["coefficient"] for entry in found["coefficients"]}
        spec = _spec("cox_trace", _YARN, found)
        for name, own in beta.items():
            points = _layer(spec, name).data
            slopes = np.diff([p["response"] for p in points]) / np.diff([p["change"] for p in points])
            others = np.mean([value for other, value in beta.items() if other != name])
            assert slopes == pytest.approx(own - others)  # one slope: over a change of 1 it is the effect

    def test_the_reference_blend_comes_from_the_runs_without_the_effects(self, yarn: dict[str, Any]) -> None:
        bare = _fit(_YARN, effects=False)
        assert "effect_reference" not in bare
        assert _spec("cox_trace", _YARN, bare).to_data_dict() == _spec("cox_trace", _YARN, yarn).to_data_dict()

    def test_a_design_over_part_of_the_simplex_is_not_drawn_beyond_its_ranges(self) -> None:
        runs = _bounded_runs()
        spec = _spec("cox_trace", runs)
        reference = np.array([spec.metadata["reference"][name] for name in "ABC"])
        low, high = runs[list("ABC")].min().to_numpy(), runs[list("ABC")].max().to_numpy()
        for i, name in enumerate("ABC"):
            moved = reference[i] + np.array([point["change"] for point in _layer(spec, name).data])
            blends = np.outer((1 - moved) / (1 - reference[i]), reference)
            blends[:, i] = moved
            assert np.all(blends >= low - 1e-9)
            assert np.all(blends <= high + 1e-9)
            # and as far as they allow: at each end of the line, one component is at an end of its range
            for end in (blends[0], blends[-1]):
                assert np.isclose(end, low).any() or np.isclose(end, high).any()

    def test_each_line_is_named_at_its_end(self, yarn: dict[str, Any]) -> None:
        spec = _spec("cox_trace", _YARN, yarn, factor_labels={"x1": "Polyethylene"})
        named = _layer(spec, "Components").data
        assert [point["text"].strip() for point in named] == ["Polyethylene", "x2", "x3"]
        ends = [_layer(spec, name).data[-1] for name in ("Polyethylene", "x2", "x3")]
        assert [(p["change"], p["response"]) for p in named] == [(e["change"], e["response"]) for e in ends]
        assert spec.panels[0].y_title == "Fitted y"


class TestTheTriangle:
    """The geometry the ternary plot is drawn on."""

    def test_the_corners_make_a_triangle_with_sides_of_one(self) -> None:
        corners = mixture_plots._on_page(np.eye(3))
        assert corners == pytest.approx(np.array([[0.5, HEIGHT], [0.0, 0.0], [1.0, 0.0]]))
        for a, b in itertools.combinations(corners, 2):
            assert np.linalg.norm(a - b) == pytest.approx(1.0)

    def test_the_distance_from_a_side_is_the_fraction_of_the_component_opposite(self) -> None:
        fractions = np.random.default_rng(1).dirichlet(np.ones(3), 200)
        page, corners = mixture_plots._on_page(fractions), mixture_plots._on_page(np.eye(3))
        for s in range(3):
            a, b = corners[(s + 1) % 3], corners[(s + 2) % 3]  # the side opposite corner s
            side = b - a
            distance = np.abs(side[0] * (page[:, 1] - a[1]) - side[1] * (page[:, 0] - a[0]))  # the side is 1 long
            assert distance == pytest.approx(fractions[:, s] * HEIGHT)

    def test_reading_a_point_off_the_page_gives_its_fractions_back(self) -> None:
        fractions = np.random.default_rng(2).dirichlet(np.ones(3), 50)
        page = mixture_plots._on_page(fractions)
        assert _fractions([{"x": x, "y": y} for x, y in page]) == pytest.approx(fractions)

    def test_a_triangle_turns_fractions_into_blends_and_back(self) -> None:
        triangle = mixture_plots._Triangle(list("ABCD"), ["C", "A", "D"], {"B": 0.25}, np.array([0.1, 0.05, 0.0]), 0.6)
        fractions = np.random.default_rng(4).dirichlet(np.ones(3), 30)
        blends = triangle.blends(fractions)
        assert list(blends.columns) == list("ABCD")
        assert blends.sum(axis=1).to_numpy() == pytest.approx(1.0)
        assert (blends.B == 0.25).all()
        assert triangle.fractions(blends) == pytest.approx(fractions)
        assert triangle.blends(np.eye(3)).loc[0, "C"] == pytest.approx(0.7)  # its lowest proportion, and the span

    def test_the_lattice_and_its_small_triangles(self) -> None:
        steps = 6
        places = mixture_plots._lattice(steps)
        assert len(places) == (steps + 1) * (steps + 2) // 2
        assert (places.sum(axis=1) <= steps).all()
        triangles = mixture_plots._small_triangles(steps)
        assert len(triangles) == steps**2  # which tile the triangle: each has 1 / steps**2 of its area
        page = mixture_plots._places_on_page(triangles.reshape(-1, 2), steps).reshape(-1, 3, 2)
        (x0, y0), (x1, y1), (x2, y2) = (page[:, i].T for i in range(3))
        areas = np.abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2
        assert areas == pytest.approx(HEIGHT / 2 / steps**2)
        assert mixture_plots._small_triangles(1).tolist() == [[[0, 0], [1, 0], [0, 1]]]


class TestContours:
    """The contours of a surface over the lattice."""

    @staticmethod
    def _plane(steps: int, weights: tuple[float, float, float]) -> np.ndarray:
        """Return a surface that is linear in the three fractions, which its contours are then exact for."""
        surface = np.full((steps + 1, steps + 1), np.nan)
        for i, j in mixture_plots._lattice(steps):
            surface[i, j] = np.dot(weights, [i, j, steps - i - j]) / steps
        return surface

    @pytest.mark.parametrize("level", [0.37, 0.5, 0.05])  # 0.5 runs along a row of the lattice itself
    def test_a_plane_is_cut_along_the_whole_straight_line(self, level: float) -> None:
        steps = 20
        pieces = mixture_plots._contour_pieces(self._plane(steps, (1.0, 0.0, 0.0)), level)
        ends = mixture_plots._places_on_page(pieces.reshape(-1, 2), steps)
        assert ends[:, 1] / HEIGHT == pytest.approx(level)  # the first fraction is the level, at every end
        lengths = np.linalg.norm(np.diff(ends.reshape(-1, 2, 2), axis=1)[:, 0], axis=1)
        assert lengths.sum() == pytest.approx(1.0 - level)  # the chord of the triangle at that height

    def test_a_level_beyond_the_surface_has_no_contour(self) -> None:
        surface = self._plane(10, (1.0, 2.0, 3.0))
        assert len(mixture_plots._contour_pieces(surface, 0.99)) == 0
        assert len(mixture_plots._contour_pieces(surface, 3.01)) == 0
        assert len(mixture_plots._contour_pieces(surface, 2.0)) > 0

    def test_a_contour_stops_where_the_surface_is_not_drawn(self) -> None:
        surface = self._plane(10, (1.0, 0.0, 0.0))
        whole = len(mixture_plots._contour_pieces(surface, 0.45))
        surface[4, 0:3] = np.nan  # three places on the row below the level
        assert 0 < len(mixture_plots._contour_pieces(surface, 0.45)) < whole

    @pytest.mark.parametrize(
        ("low", "high", "expected"),
        [
            (9.224, 17.384, [10, 11, 12, 13, 14, 15, 16, 17]),
            (0.012, 0.047, [0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045]),
            (-3.1, 3.1, [-3, -2, -1, 0, 1, 2, 3]),
            (100.0, 800.0, [200, 300, 400, 500, 600, 700]),
            (5.0, 5.0, []),
            (5.0, 4.0, []),
        ],
    )
    def test_round_levels(self, low: float, high: float, expected: list[float]) -> None:
        levels = mixture_plots._round_levels(low, high)
        assert levels == pytest.approx(expected)
        assert all(low < level < high for level in levels)  # strictly inside: 100 and 800 are not levels

    def test_every_point_of_every_contour_is_at_its_level(self, yarn: dict[str, Any]) -> None:
        spec = _spec("ternary", _YARN, yarn)
        assert spec.metadata["levels"] == [10, 11, 12, 13, 14, 15, 16, 17]
        for level in spec.metadata["levels"]:
            points = [point for point in _layer(spec, f"y = {level:g}").data if point["y"] is not None]
            assert len(points) > 20
            blends = pd.DataFrame(_fractions(points), columns=["x1", "x2", "x3"])
            assert blends.to_numpy().min() >= -1e-9  # on the triangle
            table = [{"term": term, "coefficient": value} for term, value in _YARN_MODEL.items()]
            # Straight between lattice points 1/60 of a side apart, on a surface that curves by 38 at most.
            assert blend_response(table, blends) == pytest.approx(level, abs=38 / 8 / 60**2 * 1.01)

    def test_each_label_sits_on_its_contour_and_the_line_is_left_out_around_it(self, yarn: dict[str, Any]) -> None:
        spec = _spec("ternary", _YARN, yarn)
        labels = _layer(spec, "Levels").data
        assert [label["text"] for label in labels] == ["10", "11", "12", "13", "14", "15", "16", "17"]
        table = [{"term": term, "coefficient": value} for term, value in _YARN_MODEL.items()]
        at_labels = blend_response(table, pd.DataFrame(_fractions(labels), columns=["x1", "x2", "x3"]))
        assert at_labels == pytest.approx(spec.metadata["levels"], abs=0.01)
        for label, level in zip(labels, spec.metadata["levels"], strict=True):
            ends = [p for p in _layer(spec, f"y = {level:g}").data if p["y"] is not None]
            middles = (np.array([[p["x"], p["y"]] for p in ends[0::2]]) + [[p["x"], p["y"]] for p in ends[1::2]]) / 2
            assert np.linalg.norm(middles - [label["x"], label["y"]], axis=1).min() > mixture_plots._LABEL_GAP

    def test_a_response_that_is_the_same_everywhere_has_no_contours(self) -> None:
        flat = {
            "coefficients": [{"term": name, "coefficient": 7.0} for name in "ABC"],
            "factor_names": list("ABC"),
        }
        spec = create_plot("ternary", analysis_results=flat).to_spec()
        assert spec.metadata["levels"] == []
        assert _layer(spec, "Levels").data == []
        assert spec.metadata["lowest"]["response"] == pytest.approx(7.0)

    def test_a_level_that_no_drawn_triangle_crosses_is_left_out(self) -> None:
        surface = np.full((7, 7), np.nan)
        surface[0, 0], surface[6, 0] = 0.0, 10.0  # two places, and none drawn between them
        layers, levels = mixture_plots._contour_layers(surface, "y")
        assert levels == []
        assert [layer.name for layer in layers] == ["Levels"]


class TestTernary:
    """The ternary plot of three components."""

    def test_the_title_and_what_the_metadata_holds(self, yarn: dict[str, Any]) -> None:
        spec = _spec("ternary", _YARN, yarn, factor_labels={"x1": "Polyethylene"})
        assert spec.title == "Fitted y over the blends of Polyethylene, x2, x3"
        assert spec.plot_type == "ternary"
        assert spec.metadata["components"] == ["x1", "x2", "x3"]
        assert spec.metadata["held"] == {}
        assert spec.metadata["n_runs"] == 15
        assert spec.metadata["cannot_run_fraction"] == 0.0
        assert spec.panels[0].backend_hints == {"own_frame": True}

    def test_the_lowest_and_highest_are_the_models_over_the_triangle(self, yarn: dict[str, Any]) -> None:
        metadata = _spec("ternary", _YARN, yarn).metadata
        fine = pd.DataFrame(
            [(i, j, 300 - i - j) for i in range(301) for j in range(301 - i)], columns=["x1", "x2", "x3"]
        ).div(300)
        truth = blend_response(yarn["coefficients"], fine)
        # The lattice is coarser than this grid: within 0.01 of its lowest and highest, on a range of 8.
        assert metadata["lowest"]["response"] == pytest.approx(truth.min(), abs=0.01)
        assert metadata["highest"]["response"] == pytest.approx(truth.max(), abs=0.01)
        for end in ("lowest", "highest"):
            blend = pd.DataFrame([metadata[end]["blend"]])
            assert blend.sum(axis=1)[0] == pytest.approx(1.0)
            assert blend_response(yarn["coefficients"], blend)[0] == pytest.approx(metadata[end]["response"])

    def test_the_runs_are_where_they_were_made(self, yarn: dict[str, Any]) -> None:
        runs = _layer(_spec("ternary", _YARN, yarn), "Runs")
        assert _fractions(runs.data) == pytest.approx(_YARN[["x1", "x2", "x3"]].to_numpy(), abs=1e-12)
        assert runs.data[0]["hover"] == "x1 1, x2 0, x3 0: y 11"
        assert runs.data[2]["hover"] == "x1 0.5, x2 0.5, x3 0: y 15"

    def test_runs_without_their_response_are_named_by_their_blend(self, yarn: dict[str, Any]) -> None:
        blends = _YARN.drop(columns="y").to_dict("records")
        spec = create_plot("ternary", analysis_results=yarn, design_data=blends).to_spec()
        assert _layer(spec, "Runs").data[0]["hover"] == "x1 1, x2 0, x3 0"
        assert spec.metadata["n_runs"] == 15

    def test_without_the_runs_the_whole_simplex_is_drawn(self, yarn: dict[str, Any]) -> None:
        spec = create_plot("ternary", analysis_results=yarn).to_spec()
        assert spec.metadata["n_runs"] == 0
        assert "Runs" not in [layer.name for layer in spec.panels[0].layers]
        assert spec.title == "Fitted y over the blends of x1, x2, x3"  # the response's name, from the results
        assert spec.metadata["levels"] == [10, 11, 12, 13, 14, 15, 16, 17]

    def test_the_frame_names_each_corner_and_labels_each_grid_line(self, yarn: dict[str, Any]) -> None:
        spec = _spec("ternary", _YARN, yarn)
        labels = _layer(spec, "Proportions").data
        assert [label["text"] for label in labels[-3:]] == ["x1 = 1", "x2 = 1", "x3 = 1"]
        ticks, fractions = labels[:-3], _fractions(labels[:-3])
        assert [label["text"] for label in ticks] == ["0.2", "0.4", "0.6", "0.8"] * 3
        for n, label in enumerate(ticks):
            # A label is on its own grid line, drawn on beyond the triangle: there its component is at the label.
            assert fractions[n, n // 4] == pytest.approx(float(label["text"]))
            assert fractions[n].min() < 0  # beyond the triangle
        sides = np.array([(p["x"], p["y"]) for p in _layer(spec, "Sides").data[:4]])
        assert sides == pytest.approx(np.array([(0.5, HEIGHT), (0.0, 0.0), (1.0, 0.0), (0.5, HEIGHT)]))

    def test_the_first_component_named_is_at_the_top(self, yarn: dict[str, Any]) -> None:
        spec = _spec("ternary", _YARN, yarn, factors_to_plot=["x3", "x1", "x2"])
        assert spec.metadata["components"] == ["x3", "x1", "x2"]
        assert [label["text"] for label in _layer(spec, "Proportions").data[-3:]] == ["x3 = 1", "x1 = 1", "x2 = 1"]
        top_run = _fractions(_layer(spec, "Runs").data)[10]  # the run of x3 alone
        assert top_run == pytest.approx([1.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def spec() -> ChartSpec:
    """Draw the triangle of the blend within bounds and a limit."""
    return _spec("ternary", _bounded_runs(), region=_region())


class TestBeyondTheRuns:
    """Runs over part of the simplex: the fit is drawn over all of the triangle, and marked where no run supports it."""

    RUNS = pd.DataFrame({"A": [0, 0.1, 0, 0.1, 0.05], "B": [0.3, 0.3, 0.6, 0.6, 0.45]}).assign(
        C=lambda d: 1 - d["A"] - d["B"]
    )
    FIT: ClassVar[dict[str, Any]] = {
        "coefficients": [{"term": n, "coefficient": c} for n, c in (("A", 50.0), ("B", 5.0), ("C", 8.0))],
        "factor_names": ["A", "B", "C"],
    }

    def _drawn(self, **options: Any) -> ChartSpec:  # noqa: ANN401
        rows = self.RUNS.to_dict("records")
        return create_plot("ternary", analysis_results=self.FIT, design_data=rows, **options).to_spec()

    def test_the_highest_response_is_said_to_be_beyond_the_runs(self) -> None:
        """The best blend drawn has A at 0.4, four times the most that was run."""
        spec = self._drawn()
        highest = spec.metadata["highest"]
        assert highest["blend"] == pytest.approx({"A": 0.4, "B": 0.3, "C": 0.3})
        assert highest["response"] == pytest.approx(50 * 0.4 + 5 * 0.3 + 8 * 0.3)
        assert highest["beyond_the_runs"] is True
        lattice = np.array([(i, j, 60 - i - j) for i in range(61) for j in range(61 - i)]) / 60
        blends = np.array([0, 0.3, 0.3]) + 0.4 * lattice
        low, high = self.RUNS.to_numpy().min(axis=0), self.RUNS.to_numpy().max(axis=0)
        beyond = ((blends < low - 1e-6) | (blends > high + 1e-6)).any(axis=1)
        gray = _fractions(_layer(spec, "Beyond the runs").data)
        assert sorted(map(tuple, gray.round(9))) == sorted(map(tuple, lattice[beyond].round(9)))
        assert spec.metadata["beyond_the_runs_fraction"] == pytest.approx(beyond.mean())

    def test_a_region_is_marked_by_its_own_limits_and_the_highest_still_says_where_it_is(self) -> None:
        limits = {"A": (0, 0.2), "B": (0.3, 0.6), "C": (0.3, 0.7)}
        factors = [Factor(name=name, type="mixture", low=low, high=high) for name, (low, high) in limits.items()]
        spec = self._drawn(region=DesignRegion(factors))
        assert "Beyond the runs" not in [layer.name for layer in spec.panels[0].layers]
        assert spec.metadata["highest"]["blend"]["A"] == pytest.approx(0.2)
        assert spec.metadata["highest"]["beyond_the_runs"] is True
        assert spec.metadata["lowest"]["beyond_the_runs"] is False

    def test_runs_over_the_whole_simplex_leave_nothing_beyond_them(self, yarn: dict[str, Any]) -> None:
        spec = _spec("ternary", _YARN, yarn)
        assert "Beyond the runs" not in [layer.name for layer in spec.panels[0].layers]
        assert spec.metadata["beyond_the_runs_fraction"] == 0.0
        assert spec.metadata["highest"]["beyond_the_runs"] is False

    def test_a_run_without_a_result_supports_nothing(self) -> None:
        """A run at A = 0.4 that was never measured: the highest blend, at A = 0.4, is still beyond the runs."""
        runs = self.RUNS.assign(y=[9.0, 12.0, 8.0, 11.0, 10.0])
        planned = pd.concat([runs, pd.DataFrame([{"A": 0.4, "B": 0.3, "C": 0.3, "y": None}])], ignore_index=True)
        asked = {"analysis_results": self.FIT, "response_column": "y"}
        with_it = create_plot("ternary", design_data=planned.to_dict("records"), **asked).to_spec().metadata
        without = create_plot("ternary", design_data=runs.to_dict("records"), **asked).to_spec().metadata
        assert with_it["highest"]["beyond_the_runs"] is True
        assert with_it["beyond_the_runs_fraction"] == without["beyond_the_runs_fraction"]
        measured = planned.assign(y=planned["y"].fillna(20.0)).to_dict("records")
        assert create_plot("ternary", design_data=measured, **asked).to_spec().metadata["highest"] == (
            with_it["highest"] | {"beyond_the_runs": False}
        )

    def test_without_the_runs_nothing_is_said_of_them(self) -> None:
        metadata = create_plot("ternary", analysis_results=self.FIT).to_spec().metadata
        assert (metadata["beyond_the_runs_fraction"], metadata["highest"]["beyond_the_runs"]) == (None, None)


class TestTernaryRegion:
    """A blend within bounds and limits: the triangle from the lower bounds, and the blends that cannot be run."""

    def test_the_triangle_reaches_from_the_lower_bounds(self, spec: ChartSpec) -> None:
        labels = _layer(spec, "Proportions").data
        # The lower bounds sum to 0.4, so each component rises 0.6 above its own to its corner.
        assert [label["text"] for label in labels[-3:]] == ["A = 0.8", "B = 0.7", "C = 0.7"]
        # The grid lines are at round proportions, and not at round fractions of the way to a corner.
        ticks = labels[:-3]
        assert [float(tick["text"]) for tick in ticks] == [0.3, 0.4, 0.5, 0.6, 0.7] + [0.2, 0.3, 0.4, 0.5, 0.6] * 2
        low = np.array([bounds[0] for bounds in _BOUNDS.values()])
        on_lines = low + 0.6 * _fractions(ticks)
        assert [on_lines[n, n // 5] for n in range(15)] == pytest.approx([float(tick["text"]) for tick in ticks])

    def test_the_gray_blends_are_those_the_limits_rule_out(self, spec: ChartSpec) -> None:
        low = np.array([bounds[0] for bounds in _BOUNDS.values()])
        lattice = np.array([(i, j, 60 - i - j) for i in range(61) for j in range(61 - i)]) / 60
        a, b, c = (low + 0.6 * lattice).T
        ruled_out = (a > 0.6 + 1e-9) | (b > 0.5 + 1e-9) | (c > 0.6 + 1e-9) | (a + b > 0.8 + 1e-9)
        gray = _fractions(_layer(spec, "Cannot be run").data)
        assert sorted(map(tuple, gray.round(9))) == sorted(map(tuple, lattice[ruled_out].round(9)))
        assert spec.metadata["cannot_run_fraction"] == pytest.approx(ruled_out.mean())
        assert 0.3 < spec.metadata["cannot_run_fraction"] < 0.5

    def test_no_contour_is_drawn_over_a_blend_that_cannot_be_run(self, spec: ChartSpec) -> None:
        low = np.array([bounds[0] for bounds in _BOUNDS.values()])
        assert spec.metadata["levels"]
        for level in spec.metadata["levels"]:
            points = [point for point in _layer(spec, f"y = {level:g}").data if point["y"] is not None]
            blends = low + 0.6 * _fractions(points)
            assert _region().feasible(blends).all()

    def test_the_lowest_and_highest_are_blends_that_can_be_run(self, spec: ChartSpec) -> None:
        for end in ("lowest", "highest"):
            blend = np.array([[spec.metadata[end]["blend"][name] for name in "ABC"]])
            assert _region().feasible(blend).all()
        assert spec.metadata["lowest"]["response"] < min(spec.metadata["levels"])
        assert spec.metadata["highest"]["response"] > max(spec.metadata["levels"])

    def test_a_run_below_a_lower_bound_is_off_the_triangle_and_not_drawn(self, yarn: dict[str, Any]) -> None:
        components = [
            Factor(name="x1", type="mixture", low=0.0, high=1.0),
            Factor(name="x2", type="mixture", low=0.2, high=1.0),
            Factor(name="x3", type="mixture", low=0.0, high=1.0),
        ]
        drawn = _spec("ternary", _YARN, yarn, region=DesignRegion(components))
        runs = 0.8 * _fractions(_layer(drawn, "Runs").data) + [0.0, 0.2, 0.0]
        with_enough = _YARN[_YARN.x2 >= 0.2]
        assert runs == pytest.approx(with_enough[["x1", "x2", "x3"]].to_numpy(), abs=1e-12)
        assert drawn.metadata["n_runs"] == len(with_enough) == 8
        assert [p["text"] for p in _layer(drawn, "Proportions").data[-3:]] == ["x1 = 0.8", "x2 = 1", "x3 = 0.8"]

    def test_the_region_can_be_given_as_a_dict(self, spec: ChartSpec) -> None:
        again = _spec("ternary", _bounded_runs(), region=_region().to_dict())
        assert again.to_data_dict() == spec.to_data_dict()

    def test_without_a_region_the_triangle_reaches_from_the_least_of_each_component(self) -> None:
        runs = _bounded_runs()
        spec = _spec("ternary", runs)
        least = runs[list("ABC")].min()
        span = 1.0 - least.sum()
        corners = [label["text"] for label in _layer(spec, "Proportions").data[-3:]]
        assert corners == [f"{name} = {least[name] + span:.3g}" for name in "ABC"]
        assert "Cannot be run" not in [layer.name for layer in spec.panels[0].layers]
        assert _fractions(_layer(spec, "Runs").data).min() >= -1e-12  # every run is on the triangle


class TestTernaryOfFourComponents:
    """Three of four components or more, the others held."""

    RUNS = _blends(30, "ABCD", seed=5)

    def test_the_three_drawn_are_those_whose_cox_trace_moves_most(self) -> None:
        found = _fit(self.RUNS)
        traces = _spec("cox_trace", self.RUNS, found)
        moved = {name: np.ptp([point["response"] for point in _layer(traces, name).data]) for name in "ABCD"}
        least = min(moved, key=moved.__getitem__)
        spec = _spec("ternary", self.RUNS, found)
        assert spec.metadata["components"] == [name for name in "ABCD" if name != least]
        assert list(spec.metadata["held"]) == [least]

    def test_the_others_are_held_at_the_reference_blend(self) -> None:
        found = _fit(self.RUNS)
        spec = _spec("ternary", self.RUNS, found, factors_to_plot=["A", "B", "C"])
        assert spec.metadata["held"] == {"D": pytest.approx(found["effect_reference"]["D"])}
        assert spec.title == f"Fitted y over the blends of A, B, C, D held at {found['effect_reference']['D']:.3g}"
        for end in ("lowest", "highest"):
            assert sum(spec.metadata[end]["blend"].values()) == pytest.approx(1.0)
            assert spec.metadata[end]["blend"]["D"] == pytest.approx(found["effect_reference"]["D"])

    def test_hold_values_say_where_the_others_are_held(self) -> None:
        runs = pd.concat([self.RUNS, pd.DataFrame({"A": [0.5, 0.2], "B": [0.3, 0.2], "C": [0.2, 0.6], "D": 0.0})])
        runs = runs.fillna({"y": 12.0}).reset_index(drop=True)
        spec = _spec("ternary", runs, factors_to_plot=["A", "B", "C"], hold_values={"D": 0.0})
        assert spec.metadata["held"] == {"D": 0.0}
        # Only the two runs made without D are on this triangle.
        assert spec.metadata["n_runs"] == 2
        drawn = _layer(spec, "Runs").data
        assert [point["hover"] for point in drawn] == [
            "A 0.5, B 0.3, C 0.2, D 0: y 12",
            "A 0.2, B 0.2, C 0.6, D 0: y 12",
        ]
        low = runs[list("ABC")].min().to_numpy()
        blends = low + (1.0 - low.sum()) * _fractions(drawn)
        assert blends == pytest.approx(np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]]))

    def test_every_contour_point_is_at_its_level_with_the_other_held(self) -> None:
        found = _fit(self.RUNS)
        spec = _spec("ternary", self.RUNS, found, factors_to_plot=["A", "B", "C"], hold_values={"D": 0.2})
        low = self.RUNS[list("ABC")].min().to_numpy()
        for level in spec.metadata["levels"]:
            points = [point for point in _layer(spec, f"y = {level:g}").data if point["y"] is not None]
            blends = pd.DataFrame(low + (0.8 - low.sum()) * _fractions(points), columns=list("ABC")).assign(D=0.2)
            assert blends.sum(axis=1).to_numpy() == pytest.approx(1.0)
            assert blend_response(found["coefficients"], blends) == pytest.approx(level, abs=0.01)


class TestBackends:
    """Both backends draw the two plots, and the tool reaches them."""

    def test_plotly_draws_the_triangle_without_axes_and_on_one_scale(self, yarn: dict[str, Any]) -> None:
        out = visualize_doe(
            plot_type="ternary", analysis_results=yarn, design_data=_YARN.to_dict("records"), response_column="y"
        )
        layout = out["plotly"]["layout"]
        assert layout["xaxis"]["visible"] is False
        assert layout["yaxis"]["visible"] is False
        assert layout["yaxis"]["scaleanchor"] == "x"
        traces = {trace["name"]: trace for trace in out["plotly"]["data"]}
        assert traces["y = 12"]["showlegend"] is False  # its label names it
        assert traces["y = 12"]["hoverinfo"] == "name"
        assert traces["Sides"]["hoverinfo"] == "skip"
        assert traces["Runs"]["hoverinfo"] == "text"
        assert list(traces["Levels"]["text"]) == ["10", "11", "12", "13", "14", "15", "16", "17"]
        assert out["data"]["metadata"]["levels"] == [10, 11, 12, 13, 14, 15, 16, 17]

    def test_echarts_draws_the_triangle_without_axes_and_on_one_scale(self, yarn: dict[str, Any]) -> None:
        out = visualize_doe(
            plot_type="ternary", analysis_results=yarn, design_data=_YARN.to_dict("records"), response_column="y"
        )
        option = out["echarts"]
        x_axis, y_axis, grid = option["xAxis"], option["yAxis"], option["grid"]
        assert x_axis["show"] is False
        assert y_axis["show"] is False
        # A unit of x is as long as a unit of y, and the frame fits the panel.
        assert grid["width"] / (x_axis["max"] - x_axis["min"]) == pytest.approx(
            grid["height"] / (y_axis["max"] - y_axis["min"])
        )
        assert grid["left"] >= 0
        assert grid["left"] + grid["width"] <= 700
        assert grid["top"] + grid["height"] <= 560
        assert option["tooltip"] == {"trigger": "item"}
        series = {entry["name"]: entry for entry in option["series"]}
        assert [item["name"] for item in series["Levels"]["data"]] == ["10", "11", "12", "13", "14", "15", "16", "17"]
        assert series["Levels"]["label"]["show"] is True
        assert series["Levels"]["symbolSize"] == 0
        assert series["Runs"]["data"][0]["name"] == "x1 1, x2 0, x3 0: y 11"
        assert series["Runs"]["tooltip"] == {"formatter": "{b}"}
        assert series["Runs"]["itemStyle"]["borderColor"] == "#1a1a1a"
        assert series["Sides"]["silent"] is True

    def test_echarts_puts_a_text_beside_its_point_as_plotly_does(self, yarn: dict[str, Any]) -> None:
        out = visualize_doe(plot_type="cox_trace", analysis_results=yarn, backend="echarts")
        named = next(entry for entry in out["echarts"]["series"] if entry["name"] == "Components")
        assert [item["name"].strip() for item in named["data"]] == ["x1", "x2", "x3"]
        assert {item["label"]["position"] for item in named["data"]} == {"right"}
        assert out["plotly"] is None

    def test_echarts_puts_each_text_where_plotly_does(self) -> None:
        # Plotly's position says where the text is from its point. For a corner, ECharts names the corner
        # of the symbol that the text is tucked into, and a text has no symbol: it spreads away from it.
        where = {
            "top left": "insideBottomRight",
            "top center": "top",
            "top right": "insideBottomLeft",
            "middle left": "left",
            "middle center": "inside",
            "middle right": "right",
            "bottom left": "insideTopRight",
            "bottom center": "bottom",
            "bottom right": "insideTopLeft",
        }
        points = [{"x": n % 3, "y": n // 3, "text": position} for n, position in enumerate(where)]
        texts = LayerSpec(
            MarkType.text, points, Encoding(field="x"), Encoding(field="y"), name="Texts", style={"position": [*where]}
        )
        spec = ChartSpec(panels=[PanelSpec(layers=[texts])])
        drawn = EChartsAdapter().render(spec)["series"][0]["data"]
        assert {item["name"]: item["label"]["position"] for item in drawn} == where
        assert list(PlotlyAdapter().render(spec)["data"][0]["textposition"]) == [*where]

    def test_the_blends_that_cannot_be_run_take_no_tooltip(self) -> None:
        runs = _bounded_runs()
        out = visualize_doe(
            plot_type="ternary",
            analysis_results=_fit(runs),
            design_data=runs.to_dict("records"),
            response_column="y",
            region=_region(),
        )
        gray = next(entry for entry in out["echarts"]["series"] if entry["name"] == "Cannot be run")
        assert gray["silent"] is True
        assert gray["tooltip"] == {"show": False}
        trace = next(entry for entry in out["plotly"]["data"] if entry["name"] == "Cannot be run")
        assert trace["hoverinfo"] == "skip"
        assert len(trace["x"]) == len(gray["data"]) > 0

    def test_a_plot_with_axes_keeps_them(self, yarn: dict[str, Any]) -> None:
        out = visualize_doe(plot_type="cox_trace", analysis_results=yarn)
        assert out["plotly"]["layout"]["xaxis"].get("visible") is None
        assert out["plotly"]["layout"]["yaxis"].get("scaleanchor") is None
        assert "show" not in out["echarts"]["xAxis"]
        assert out["plotly"]["layout"]["xaxis"]["title"]["text"].startswith("Change in the component's proportion")

    def test_the_tool_draws_both(self, yarn: dict[str, Any]) -> None:
        results = {key: yarn[key] for key in ("coefficients", "factor_names", "effect_reference", "effect_range")}
        asked = {"analysis_results": results, "design_data": _YARN.to_dict("records"), "response_column": "y"}
        triangle = execute_tool_call("visualize_doe", {**asked, "plot_type": "ternary"})
        assert triangle["data"]["metadata"]["n_runs"] == 15
        traces = execute_tool_call("visualize_doe", {**asked, "plot_type": "cox_trace"})
        assert traces["data"]["metadata"]["effects"] == pytest.approx({"x1": 1.2, "x2": -7.5, "x3": 1.1})
        assert {"ternary", "cox_trace"} <= set(VisualizeDoeInput.model_fields["plot_type"].annotation.__args__)

    def test_the_tool_holds_the_other_components_at_proportions(self) -> None:
        runs = _blends(30, "ABCD", seed=5)
        found = _fit(runs)
        results = {key: found[key] for key in ("coefficients", "factor_names", "effect_reference", "effect_range")}
        out = execute_tool_call(
            "visualize_doe",
            {
                "plot_type": "ternary",
                "analysis_results": results,
                "factors_to_plot": ["A", "B", "D"],
                "hold_values": {"C": 0.1},
                "backend": "plotly",
            },
        )
        assert out["data"]["metadata"]["components"] == ["A", "B", "D"]
        assert out["data"]["metadata"]["held"] == {"C": 0.1}


class TestBoxPlotsNameTheTriangle:
    """The plots over a box refuse a blend, and now say which plots draw one."""

    def test_the_refusal_names_both_plots(self, yarn: dict[str, Any]) -> None:
        plot = create_plot("contour", analysis_results=yarn, factors_to_plot=["x1", "x2"])
        with pytest.raises(ValueError, match=r"plot_type='ternary'.*plot_type='cox_trace'"):
            plot.to_spec()
