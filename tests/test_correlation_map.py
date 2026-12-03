"""The correlation map: the columns of a design's model, then the second-order terms outside it (#1579).

Every design is written out here, and every correlation the map draws is checked against the correlation of two
columns built in the test from the factors' settings, by ``numpy.corrcoef``: nothing is taken from the library's
own model matrix.
"""

from __future__ import annotations

import itertools
import json
import re

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots import create_plot
from process_improve.visualization.adapters.echarts_adapter import _on_a_category
from process_improve.visualization.colors import diverging_colorscale

# The 12-run Plackett-Burman design: each row a cyclic shift of the first, then a row of all low settings.
_FIRST_ROW = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]
_PB12 = pd.DataFrame(
    [np.roll(_FIRST_ROW, shift)[:5] for shift in range(11)] + [[-1] * 5], columns=list("ABCDE")
).astype(float)
# The half fraction of four factors with D = ABC: A·B and C·D are one column.
_HALF = pd.DataFrame([(a, b, c, a * b * c) for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)], columns=list("ABCD"))
# The Box-Behnken design in three factors: the middle of each edge of the cube, and three center runs.
_BBD = pd.DataFrame(
    [(a, b, 0) for a in (-1, 1) for b in (-1, 1)]
    + [(a, 0, c) for a in (-1, 1) for c in (-1, 1)]
    + [(0, b, c) for b in (-1, 1) for c in (-1, 1)]
    + [(0, 0, 0)] * 3,
    columns=list("ABC"),
).astype(float)
_CUBE = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))


def _map(design: pd.DataFrame, **options: object) -> tuple[list[str], np.ndarray, dict]:
    """Return the map's terms top-down, its matrix in that order, and its metadata."""
    spec = create_plot("correlation_map", design_data=design.to_dict("records"), **options).to_spec()
    style = spec.panels[0].layers[0].style
    matrix = np.array(style["z_matrix"], dtype=float)[::-1]  # its rows run up the y axis
    return spec.metadata["terms"], matrix, spec.metadata


def _drawn(metadata: dict) -> list[str]:
    return [term for term in metadata["terms"] if term not in metadata["constant_terms"]]


def _column(design: pd.DataFrame, term: str) -> np.ndarray:
    """Build a term's column from the settings: a product of factors, or a factor's square."""
    square = re.fullmatch(r"I\((\w+) \*\* 2\)", term)
    if square:
        return design[square[1]].to_numpy() ** 2
    return np.prod([design[name].to_numpy() for name in term.split(":")], axis=0)


def _by_hand(design: pd.DataFrame, terms: list[str]) -> np.ndarray:
    return np.corrcoef(np.column_stack([_column(design, term) for term in terms]), rowvar=False)


class TestEachCell:
    def test_each_cell_is_the_correlation_of_two_columns_built_from_the_settings(self) -> None:
        _, matrix, metadata = _map(_PB12, model="main_effects")
        terms = _drawn(metadata)
        assert terms[:5] == list("ABCDE")
        assert len(terms) == 5 + 10, "the five main effects, then their ten interactions; no square varies"
        assert matrix == pytest.approx(_by_hand(_PB12, terms), abs=1e-12)

    def test_a_plackett_burman_design_aliases_each_main_effect_partly_with_the_interactions_of_the_others(self) -> None:
        """Each main effect is at 1/3 in size with each interaction of two other factors, and at 0 with its own."""
        _, matrix, metadata = _map(_PB12, model="main_effects")
        terms = _drawn(metadata)
        for i, main in enumerate(terms[:5]):
            for j, interaction in enumerate(terms[5:], start=5):
                expected = 0.0 if main in interaction.split(":") else 1 / 3
                assert abs(matrix[i, j]) == pytest.approx(expected, abs=1e-12), (main, interaction)
        assert metadata["max_abs_r_model_and_alias"] == pytest.approx(1 / 3)

    def test_two_terms_a_fraction_cannot_tell_apart_are_at_plus_one(self) -> None:
        _, matrix, metadata = _map(_HALF, model="main_effects")
        terms = _drawn(metadata)
        assert matrix[terms.index("A:B"), terms.index("C:D")] == pytest.approx(1.0)
        assert matrix[: len("ABCD"), : len("ABCD")] == pytest.approx(np.eye(4)), "the main effects are clear"


class TestTheModelAndTheTermsOutsideIt:
    def test_the_model_s_terms_come_first_then_a_line_then_the_terms_outside_it(self) -> None:
        spec = create_plot("correlation_map", design_data=_HALF.to_dict("records"), model="main_effects").to_spec()
        labels = spec.panels[0].layers[0].style["x_grid"]
        assert labels == ["A", "B", "C", "D", "A·B", "A·C", "A·D", "B·C", "B·D", "C·D"]
        n = len(labels)
        assert sorted((a.axis, a.value) for a in spec.panels[0].annotations) == [("x", 3.5), ("y", n - 4 - 0.5)]
        assert "outside" in spec.title

    def test_a_model_that_holds_every_term_has_no_line(self) -> None:
        spec = create_plot("correlation_map", design_data=_BBD.to_dict("records")).to_spec()
        assert spec.metadata["model"] == "quadratic", "three settings of each factor: the richest model it fits"
        assert spec.metadata["alias_terms"] == []
        assert spec.panels[0].annotations == []
        assert "outside" not in spec.title

    @pytest.mark.parametrize(
        ("options", "model", "outside"),
        [
            ({}, "quadratic", []),
            ({"model": "interactions"}, "interactions", ["I(A ** 2)", "I(B ** 2)", "I(C ** 2)"]),
            ({"analysis_results": {"model_summary": {"formula": "y ~ A + B + C"}}}, "A + B + C", None),
        ],
        ids=["the richest it can fit", "the model asked for", "the fit's"],
    )
    def test_the_model_is_the_one_asked_for_else_the_fit_s_else_the_richest_the_design_can_fit(
        self, options: dict, model: str, outside: list[str] | None
    ) -> None:
        _, matrix, metadata = _map(_BBD, **options)
        assert metadata["model"] == model
        if outside is not None:
            assert metadata["alias_terms"] == outside
        assert matrix == pytest.approx(_by_hand(_BBD, _drawn(metadata)), abs=1e-12)

    def test_the_squares_of_a_box_behnken_design_are_correlated_at_minus_one_fourteenth(self) -> None:
        """Each square is 1 on 8 of the 15 runs, and two squares are 1 together on 4: r = -1/14."""
        _, matrix, metadata = _map(_BBD)
        terms = _drawn(metadata)
        assert matrix[terms.index("I(A ** 2)"), terms.index("I(B ** 2)")] == pytest.approx(-1 / 14)


class TestATermThatDoesNotVary:
    def test_it_has_no_row_and_is_named(self) -> None:
        _, matrix, metadata = _map(_CUBE, model="main_effects")
        assert metadata["constant_terms"] == ["I(A ** 2)", "I(B ** 2)", "I(C ** 2)"]
        assert _drawn(metadata) == ["A", "B", "C", "A:B", "A:C", "B:C"]
        assert matrix == pytest.approx(np.eye(6)), "a full factorial: every pair is orthogonal"

    def test_with_center_runs_the_squares_vary_and_the_design_cannot_tell_them_apart(self) -> None:
        with_centers = pd.concat([_CUBE, pd.DataFrame([[0.0] * 3] * 2, columns=list("ABC"))], ignore_index=True)
        _, matrix, metadata = _map(with_centers, model="main_effects")
        squares = [_drawn(metadata).index(f"I({name} ** 2)") for name in "ABC"]
        assert matrix[np.ix_(squares, squares)] == pytest.approx(np.ones((3, 3)))


class TestFactorsAndNames:
    def test_a_categorical_factor_of_three_levels_is_two_columns_that_a_balanced_design_keeps_apart(self) -> None:
        rows = pd.DataFrame(
            [(a, b, grade) for a in (-1.0, 1.0) for b in (-1.0, 1.0) for grade in ("low", "mid", "high")],
            columns=["A", "B", "grade"],
        )
        _, matrix, metadata = _map(rows, model="main_effects")
        grade = [i for i, term in enumerate(_drawn(metadata)) if term.startswith("grade[")]
        assert len(grade) == 2, "one column for each level but one"
        main = [*grade, _drawn(metadata).index("A"), _drawn(metadata).index("B")]
        assert matrix[np.ix_(main, main)] == pytest.approx(np.eye(4), abs=1e-12)

    def test_a_square_and_an_interaction_are_written_as_a_reader_writes_them(self) -> None:
        spec = create_plot("correlation_map", design_data=_BBD.to_dict("records")).to_spec()
        labels = spec.panels[0].layers[0].style["x_grid"]
        assert {"A²", "A·B"} <= set(labels)
        assert spec.panels[0].layers[0].style["y_grid"] == labels[::-1], "the first term reads at the top"

    def test_a_name_a_model_formula_cannot_take_is_refused_with_how_to_rename_it(self) -> None:
        rows = _CUBE.rename(columns={"A": "Catalyst load"}).to_dict("records")
        with pytest.raises(ValueError, match=r"Catalyst load.*cannot go in a model formula"):
            create_plot("correlation_map", design_data=rows).to_spec()

    def test_without_data_it_says_so(self) -> None:
        assert "no design data" in create_plot("correlation_map").to_spec().title
        only_response = create_plot("correlation_map", design_data=[{"y": 1.0}, {"y": 2.0}], response_column="y")
        assert "no factor columns" in only_response.to_spec().title


class TestTheScaleAndTheLabelsInBothBackends:
    def test_the_scale_is_r_from_minus_one_to_one(self) -> None:
        spec = create_plot("correlation_map", design_data=_HALF.to_dict("records")).to_spec()
        layer = spec.panels[0].layers[0]
        assert (layer.name, layer.style["zmin"], layer.style["zmax"]) == ("r", -1.0, 1.0)
        assert "|r|" not in spec.title

    def test_plotly_names_every_term_on_both_axes_in_the_scale_of_two_colors(self) -> None:
        plot = create_plot("correlation_map", design_data=_PB12.to_dict("records"), model="main_effects")
        figure = plot.to_plotly()
        trace = figure["data"][0]
        assert (trace["type"], trace["zmin"], trace["zmax"]) == ("heatmap", -1.0, 1.0)
        assert [[at, colour] for at, colour in trace["colorscale"]] == diverging_colorscale()
        for axis in ("xaxis", "yaxis"):
            assert (figure["layout"][axis]["tickmode"], figure["layout"][axis]["automargin"]) == ("linear", True)
        assert len(figure["layout"]["shapes"]) == 2, "the line between the model and the terms outside it"

    def test_echarts_names_every_term_in_the_scale_of_two_colors_and_draws_no_line_through_a_row(self) -> None:
        option = create_plot("correlation_map", design_data=_PB12.to_dict("records"), model="main_effects").to_echarts()
        json.dumps(option, allow_nan=False)
        assert option["visualMap"]["inRange"]["color"] == [colour for _, colour in diverging_colorscale()]
        assert option["xAxis"]["axisLabel"] == {"interval": 0, "rotate": 45}
        assert option["yAxis"]["axisLabel"] == {"interval": 0, "rotate": 0}
        # ECharts rounds a place on a category axis to a category: a line between two would split a row.
        assert option["series"][0]["markLine"]["data"] == []

    @pytest.mark.parametrize(
        ("item", "drawn"),
        [({"xAxis": 4.5}, False), ({"yAxis": 9.5}, False), ({"xAxis": 4.0}, True), ({"yAxis": 3}, True), ([{}], True)],
    )
    def test_echarts_keeps_a_line_on_a_whole_category(self, item: object, drawn: bool) -> None:
        assert _on_a_category(item) is drawn

    def test_visualize_doe_draws_it_for_the_model_asked_for(self) -> None:
        rows = _HALF.to_dict("records")
        chart = visualize_doe(plot_type="correlation_map", design_data=rows, model="main_effects")
        assert chart["data"]["metadata"]["model"] == "main_effects"
        assert chart["data"]["metadata"]["alias_terms"][0] == "A:B"
