"""The plot of a design's runs over each pair of its factors (``design_points``, #1581).

What is checked, by counting the runs in the test and not through the plot's own grouping:

- every panel holds every run once: the numbers of runs at its markers add up to the design;
- a projection of a two-level fraction is the replicated factorial that its resolution says it is;
- the runs that ``augment_design`` added are the runs it reports as new;
- markers of two groups at one place are side by side around that place, and say where they are.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any

import pandas as pd
import pytest

from process_improve.experiments import augment_design
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots.registry import create_plot, get_available_plot_types
from process_improve.tool_spec import execute_tool_call
from process_improve.visualization.colors import FACTOR_COLORS
from process_improve.visualization.types import DOEPlotType, MarkType

_CUBE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=["A", "B", "C"])

# A Box-Behnken design: the middle of each edge of the cube, and three runs at the center.
_BOX_BEHNKEN = pd.DataFrame(
    [
        (-1, -1, 0), (1, -1, 0), (-1, 1, 0), (1, 1, 0),
        (-1, 0, -1), (1, 0, -1), (-1, 0, 1), (1, 0, 1),
        (0, -1, -1), (0, 1, -1), (0, -1, 1), (0, 1, 1),
        (0, 0, 0), (0, 0, 0), (0, 0, 0),
    ],
    columns=["A", "B", "C"],
).astype(float)  # fmt: skip


def _spec(runs: pd.DataFrame | None = None, **options: Any) -> Any:  # noqa: ANN401
    """Return the chart of a design's runs."""
    rows = None if runs is None else runs.to_dict("records")
    return create_plot("design_points", design_data=rows, **options).to_spec()


def _markers(panel: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """Return every marker of a panel, each with the name of its group."""
    return [
        {**point, "group": layer.name}
        for layer in panel.layers
        if layer.mark == MarkType.scatter
        for point in layer.data
    ]


def _counted(runs: pd.DataFrame, a: str, b: str) -> Counter[tuple[float, float]]:
    """Return the number of runs at each place of two factors, counted run by run."""
    return Counter(zip(runs[a], runs[b], strict=True))


class TestTheRunsOfADesign:
    def test_the_plot_type_is_registered(self) -> None:
        assert "design_points" in get_available_plot_types()
        assert DOEPlotType.design_points.value == "design_points"

    def test_there_is_a_panel_for_each_pair_of_factors(self) -> None:
        spec = _spec(_BOX_BEHNKEN)
        assert [panel.title for panel in spec.panels] == ["A x B", "A x C", "B x C"]
        assert [(panel.x_title, panel.y_title) for panel in spec.panels] == [("A", "B"), ("A", "C"), ("B", "C")]
        assert (spec.layout, spec.columns) == ("grid", 3)
        assert spec.title == "Design points: 15 runs over 3 factors"
        assert spec.metadata["factors"] == ["A", "B", "C"]
        assert spec.metadata["n_runs"] == 15

    def test_two_factors_are_one_panel(self) -> None:
        spec = _spec(_CUBE[["A", "B"]])
        assert len(spec.panels) == 1
        assert spec.layout == "single"

    @pytest.mark.parametrize("design", [_CUBE, _BOX_BEHNKEN], ids=["factorial", "box_behnken"])
    def test_every_panel_holds_every_run_once(self, design: pd.DataFrame) -> None:
        spec = _spec(design)
        for panel, (a, b) in zip(spec.panels, itertools.combinations("ABC", 2), strict=True):
            drawn = Counter({(m["x"], m["y"]): m["n_runs"] for m in _markers(panel)})
            assert drawn == _counted(design, a, b)
            assert sum(drawn.values()) == len(design)

    def test_a_box_behnken_design_over_two_of_its_factors(self) -> None:
        """Four corners of one run, four edge middles of two (the third factor low and high), a center of three."""
        projection = _spec(_BOX_BEHNKEN).metadata["projections"][0]
        assert projection == {
            "factors": ["A", "B"],
            "n_places": 9,
            "fewest_runs_at_a_place": 1,
            "most_runs_at_a_place": 3,
        }

    def test_the_number_of_runs_is_written_in_a_marker_of_more_than_one(self) -> None:
        panel = _spec(_BOX_BEHNKEN).panels[0]
        written = next(layer for layer in panel.layers if layer.mark == MarkType.text)
        assert written.style["position"] == "middle center"
        assert {(p["x"], p["y"]): p["text"] for p in written.data} == {
            (-1.0, 0.0): "2",
            (1.0, 0.0): "2",
            (0.0, -1.0): "2",
            (0.0, 1.0): "2",
            (0.0, 0.0): "3",
        }

    def test_no_number_is_written_when_no_place_has_two_runs(self) -> None:
        panel = _spec(_CUBE[["A", "B"]].drop_duplicates()).panels[0]
        assert [layer.mark for layer in panel.layers] == [MarkType.scatter]

    def test_a_marker_s_tooltip_gives_its_place_its_group_and_its_runs(self) -> None:
        marker = _markers(_spec(_BOX_BEHNKEN, factor_labels={"A": "Temperature"}).panels[0])[0]
        assert marker["hover"] == "Temperature: -1<br>B: -1<br>Runs<br>runs: 1"


class TestProjections:
    """A two-level fraction of resolution R is a full factorial in any R - 1 of its factors."""

    def test_a_half_fraction_of_resolution_four_is_a_twice_run_factorial_in_every_pair(self) -> None:
        fraction = _CUBE.assign(D=_CUBE.A * _CUBE.B * _CUBE.C)  # D = ABC
        projections = _spec(fraction).metadata["projections"]
        assert [p["factors"] for p in projections] == [list(pair) for pair in itertools.combinations("ABCD", 2)]
        for projection in projections:
            assert (projection["n_places"], projection["fewest_runs_at_a_place"]) == (4, 2)
            assert projection["most_runs_at_a_place"] == 2

    def test_a_design_that_is_not_balanced_in_a_pair_says_so(self) -> None:
        """Without one corner, the pair that the corner's runs differ in loses the balance."""
        seven = _CUBE.iloc[:-1]
        projection = _spec(seven).metadata["projections"][0]
        assert (projection["fewest_runs_at_a_place"], projection["most_runs_at_a_place"]) == (1, 2)
        assert projection["n_places"] == 4


class TestTheGroups:
    def test_without_blocks_the_runs_are_one_group(self) -> None:
        spec = _spec(_CUBE)
        assert spec.metadata["grouped_by"] is None
        assert spec.metadata["groups"] == {"Runs": 8}

    def test_a_design_in_blocks_is_colored_by_block(self) -> None:
        blocked = _CUBE.assign(Block=[1, 2, 2, 1, 2, 1, 1, 2])  # the block is the sign of ABC
        spec = _spec(blocked)
        assert spec.metadata["grouped_by"] == "Block"
        assert spec.metadata["groups"] == {"Block 1": 4, "Block 2": 4}
        assert spec.metadata["factors"] == ["A", "B", "C"], "the block is not a factor"

    def test_one_block_is_one_group(self) -> None:
        assert _spec(_CUBE.assign(Block=1)).metadata["groups"] == {"Runs": 8}

    def test_color_by_names_any_column(self) -> None:
        runs = _CUBE.assign(Day=["Mon", "Mon", "Tue", "Tue", "Wed", "Wed", "Wed", "Wed"], Block=[1, 2] * 4)
        spec = _spec(runs, color_by="Day")
        assert spec.metadata["grouped_by"] == "Day"
        assert spec.metadata["groups"] == {"Day Mon": 2, "Day Tue": 2, "Day Wed": 4}
        assert spec.metadata["factors"] == ["A", "B", "C"], "neither the grouping column nor the block is a factor"

    def test_a_numeric_column_that_groups_the_runs_is_not_a_factor(self) -> None:
        runs = _CUBE.assign(Batch=[1, 1, 1, 1, 2, 2, 2, 2])
        assert _spec(runs, color_by="Batch").metadata["factors"] == ["A", "B", "C"]

    def test_a_column_that_is_not_there_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"color_by names 'Shift', which is not a column of the design"):
            _spec(_CUBE, color_by="Shift")

    def test_each_group_has_its_color_and_its_symbol(self) -> None:
        blocked = _CUBE.assign(Block=[1, 2, 2, 1, 2, 1, 1, 2])
        first, second = (layer for layer in _spec(blocked).panels[0].layers if layer.mark == MarkType.scatter)
        assert (first.name, second.name) == ("Block 1", "Block 2")
        assert (first.style["edge_color"], second.style["edge_color"]) == (FACTOR_COLORS[0], FACTOR_COLORS[1])
        assert (first.style["symbol"], second.style["symbol"]) == ("circle", "diamond")
        assert first.color == second.color == "#ffffff", "a white face, for the number written in it"


class TestRunsOfTwoGroupsAtOnePlace:
    """In a pair of factors, a run of each block is at every corner of the cube."""

    @pytest.fixture
    def panel(self) -> Any:  # noqa: ANN401
        blocked = _CUBE.assign(Block=[1, 2, 2, 1, 2, 1, 1, 2])
        return _spec(blocked).panels[0]

    def test_their_markers_are_side_by_side_around_the_place(self, panel: Any) -> None:  # noqa: ANN401
        markers = _markers(panel)
        assert len(markers) == 8, "two at each of the four corners"
        for corner in itertools.product([-1.0, 1.0], repeat=2):
            here = [m for m in markers if m["hover"].startswith(f"A: {corner[0]:g}<br>B: {corner[1]:g}<br>")]
            left, right = sorted(here, key=lambda m: m["x"])
            assert (left["group"], right["group"]) == ("Block 1", "Block 2"), "in the legend's order"
            assert (left["x"] + right["x"]) / 2 == pytest.approx(corner[0], abs=1e-12)
            assert right["x"] - left["x"] == pytest.approx(0.12, abs=1e-12), "of half the range of A, which is 1"
            assert left["y"] == right["y"] == corner[1]

    def test_a_marker_alone_at_its_place_is_on_it(self) -> None:
        assert {(m["x"], m["y"]) for m in _markers(_spec(_CUBE).panels[0])} == set(
            itertools.product([-1.0, 1.0], repeat=2)
        )

    def test_the_gap_follows_the_range_of_the_factor(self) -> None:
        """Runs from 100 to 200 are 6 apart, where runs from -1 to 1 are 0.12 apart."""
        runs = pd.DataFrame({"T": [100.0, 200.0] * 2, "P": [1.0, 1.0, 2.0, 2.0]})
        doubled = pd.concat([runs.assign(Block=1), runs.assign(Block=2)], ignore_index=True)
        xs = sorted(m["x"] for m in _markers(_spec(doubled).panels[0]) if m["y"] == 1.0)
        assert xs == pytest.approx([97.0, 103.0, 197.0, 203.0])


@pytest.fixture(scope="module")
def grown() -> dict[str, Any]:
    """Return a 2^3 factorial upgraded to a response-surface design."""
    return augment_design(_CUBE, "upgrade_to_rsm")


class TestAnAugmentedDesign:
    def test_the_original_runs_and_the_added_runs_are_two_groups(self, grown: dict[str, Any]) -> None:
        spec = create_plot("design_points", analysis_results=grown).to_spec()
        assert spec.metadata["grouped_by"] == "augmentation"
        assert spec.metadata["groups"] == {"Original runs": 8, "Added runs": len(grown["new_runs"])}
        assert spec.metadata["n_runs"] == grown["n_runs_after"]

    def test_the_added_markers_are_the_new_runs(self, grown: dict[str, Any]) -> None:
        """The places of the "Added runs" markers, with their numbers, are those of ``new_runs``."""
        spec = create_plot("design_points", analysis_results=grown).to_spec()
        new = pd.DataFrame(grown["new_runs"])
        for panel, (a, b) in zip(spec.panels, itertools.combinations("ABC", 2), strict=True):
            added = [m for m in _markers(panel) if m["group"] == "Added runs"]
            assert all("Added runs" in m["hover"] for m in added)
            # No original run is on an axis or at the center, so no added marker is moved aside.
            assert Counter({(m["x"], m["y"]): m["n_runs"] for m in added}) == _counted(new, a, b)

    def test_the_axial_runs_of_the_third_factor_are_at_the_center_of_the_other_two(self, grown: dict[str, Any]) -> None:
        """What a projection hides: the center of A x B holds the center runs and the two axial runs of C."""
        new = pd.DataFrame(grown["new_runs"])
        at_center = int(((new.A == 0) & (new.B == 0)).sum())
        assert at_center == int(((new.A == 0) & (new.B == 0) & (new.C == 0)).sum()) + 2
        spec = create_plot("design_points", analysis_results=grown).to_spec()
        center = next(m for m in _markers(spec.panels[0]) if (m["x"], m["y"]) == (0.0, 0.0))
        assert (center["group"], center["n_runs"]) == ("Added runs", at_center)

    def test_a_copy_of_the_design_is_beside_the_runs_it_copies(self) -> None:
        spec = create_plot(
            "design_points", analysis_results=augment_design(_CUBE, "replicate"), factors_to_plot=["A", "B"]
        ).to_spec()
        markers = _markers(spec.panels[0])
        assert Counter(m["group"] for m in markers) == {"Original runs": 4, "Added runs": 4}
        assert {m["n_runs"] for m in markers} == {2}
        assert spec.metadata["projections"][0]["fewest_runs_at_a_place"] == 4

    def test_color_by_is_asked_before_the_augmentation(self, grown: dict[str, Any]) -> None:
        """The upgraded design has a block for each stage."""
        spec = create_plot("design_points", analysis_results=grown, color_by="Block").to_spec()
        assert spec.metadata["grouped_by"] == "Block"
        assert sum(spec.metadata["groups"].values()) == grown["n_runs_after"]

    def test_the_augmented_design_alone_is_colored_by_its_blocks(self, grown: dict[str, Any]) -> None:
        spec = create_plot("design_points", design_data=grown["augmented_design"]).to_spec()
        assert spec.metadata["grouped_by"] == "Block"


class TestTheFactors:
    def test_the_response_the_run_order_and_a_categorical_column_are_left_out(self) -> None:
        runs = _CUBE.assign(RunOrder=range(1, 9), WholePlot=[1, 1, 2, 2, 3, 3, 4, 4], Catalyst=["x", "y"] * 4, y=1.5)
        spec = _spec(runs, response_column="y")
        assert spec.metadata["factors"] == ["A", "B", "C"]

    def test_factors_to_plot_names_the_factors_in_its_order(self) -> None:
        spec = _spec(_CUBE, factors_to_plot=["C", "A"])
        assert [panel.title for panel in spec.panels] == ["C x A"]

    @pytest.mark.parametrize("name", ["Catalyst", "Z"])
    def test_a_factor_that_is_not_a_numeric_column_is_refused(self, name: str) -> None:
        runs = _CUBE.assign(Catalyst=["x", "y"] * 4)
        with pytest.raises(ValueError, match=rf"factors_to_plot names '{name}', which is not a numeric column"):
            _spec(runs, factors_to_plot=["A", name])

    def test_one_factor_is_not_enough(self) -> None:
        assert _spec(_CUBE[["A"]]).title == "Design Points - need at least 2 numeric factors"

    def test_no_runs_is_said(self) -> None:
        assert _spec().title == "Design Points - no design data"


@pytest.fixture(scope="module")
def chart() -> dict[str, Any]:
    """Return the chart, for both backends, of a Box-Behnken design in two blocks."""
    blocked = _BOX_BEHNKEN.assign(Block=[1] * 8 + [2] * 7)
    return visualize_doe(plot_type="design_points", design_data=blocked.to_dict("records"))


class TestInEachBackend:
    def test_plotly_names_a_group_once_and_shows_and_hides_it_in_every_panel(self, chart: dict[str, Any]) -> None:
        markers = [trace for trace in chart["plotly"]["data"] if trace["mode"] == "markers"]
        assert len(markers) == 6, "two groups in each of three panels"
        assert [trace.get("showlegend") for trace in markers] == [True, True, False, False, False, False]
        assert [trace["legendgroup"] for trace in markers] == ["Block 1", "Block 2"] * 3
        assert markers[0]["marker"]["color"] == "#ffffff"
        assert markers[0]["marker"]["line"] == {"color": FACTOR_COLORS[0], "width": 2.5}
        written = [trace for trace in chart["plotly"]["data"] if trace["mode"] == "text"]
        assert all(trace["showlegend"] is False and trace["textposition"] == "middle center" for trace in written)

    def test_plotly_puts_each_panel_on_its_own_axes(self, chart: dict[str, Any]) -> None:
        layout = chart["plotly"]["layout"]
        assert [layout[axis]["title"]["text"] for axis in ("xaxis", "xaxis2", "xaxis3")] == ["A", "A", "B"]
        assert [layout[axis]["title"]["text"] for axis in ("yaxis", "yaxis2", "yaxis3")] == ["B", "C", "C"]

    def test_echarts_draws_the_same_layers(self, chart: dict[str, Any]) -> None:
        option = chart["echarts"]
        assert len(option["grid"]) == 3
        named = [series["name"] for series in option["series"]]
        assert named.count("Block 1") == named.count("Block 2") == 3
        first = option["series"][0]
        assert first["itemStyle"] == {"color": "#ffffff", "borderColor": FACTOR_COLORS[0], "borderWidth": 2.5}
        assert first["data"][0]["name"].startswith("A: ")

    def test_color_by_reaches_the_plot_through_visualize_doe(self) -> None:
        runs = _CUBE.assign(Day=["Mon", "Tue"] * 4)
        chart = visualize_doe(plot_type="design_points", design_data=runs.to_dict("records"), color_by="Day")
        assert chart["data"]["metadata"]["groups"] == {"Day Mon": 4, "Day Tue": 4}

    def test_another_plot_type_refuses_color_by(self) -> None:
        with pytest.raises(TypeError, match=r"plot_type 'pareto' takes no option 'color_by'"):
            visualize_doe(plot_type="pareto", analysis_results={"effects": {"A": 1.0}}, color_by="Block")


class TestTheTool:
    def test_the_tool_draws_the_runs_and_takes_color_by(self) -> None:
        runs = _CUBE.assign(Day=["Mon", "Tue"] * 4)
        asked = {"plot_type": "design_points", "design_data": runs.to_dict("records"), "color_by": "Day"}
        result = execute_tool_call("visualize_doe", asked)
        assert "error" not in result
        assert result["data"]["metadata"]["groups"] == {"Day Mon": 4, "Day Tue": 4}

    def test_the_tool_takes_the_result_of_an_augmentation(self) -> None:
        asked = {"plot_type": "design_points", "analysis_results": augment_design(_CUBE, "replicate")}
        result = execute_tool_call("visualize_doe", asked)
        assert result["data"]["metadata"]["groups"] == {"Original runs": 8, "Added runs": 8}

    def test_the_tool_does_not_pass_color_by_to_another_plot(self) -> None:
        """An option of one plot type is passed on only when given: the others refuse it."""
        asked = {"plot_type": "pareto", "analysis_results": {"effects": {"A": 1.0, "B": -0.5}}}
        result = execute_tool_call("visualize_doe", asked)
        assert "error" not in result

    def test_a_column_that_is_not_there_is_the_tool_s_error(self) -> None:
        asked = {"plot_type": "design_points", "design_data": _CUBE.to_dict("records"), "color_by": "Shift"}
        result = execute_tool_call("visualize_doe", asked)
        assert "color_by names 'Shift'" in result["error"]
