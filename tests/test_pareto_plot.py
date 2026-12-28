"""The Pareto chart of a fitted model: ranked by t ratio with its two limits, or by effect (#1580)."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.visualization import visualize_doe
from process_improve.experiments.visualization.plots.significance import ParetoPlot, _simultaneous_limit
from process_improve.tool_spec import execute_tool_call
from process_improve.visualization.colors import DOE_PALETTE
from process_improve.visualization.spec import ChartSpec
from process_improve.visualization.types import MarkType

#: The name of the running line on the chart of effects, which says what it is a percentage of.
_CUMULATIVE = "Cumulative % of the sum of |effects|"

# A face-centered composite design in two factors, with three center runs: 11 runs, written out in full.
_COMPOSITE = pd.DataFrame(
    [[-1, -1], [1, -1], [-1, 1], [1, 1], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0], [0, 0], [0, 0]],
    columns=["A", "B"],
    dtype=float,
)

# A full factorial in three factors, each corner run twice: 16 runs, written out in full.
_CUBE_TWICE = pd.DataFrame(2 * list(itertools.product([-1.0, 1.0], repeat=3)), columns=["A", "B", "C"])


def _composite_fit(**options: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the quadratic fit of a response on the composite design, where the two rankings differ."""
    runs = _COMPOSITE.copy()
    noise = np.random.default_rng(1580).normal(0, 0.1, len(runs))
    runs["y"] = 20 + 1.5 * runs.A - 0.4 * runs.B - 2.2 * runs.A**2 - 1.2 * runs.B**2 + 0.7 * runs.A * runs.B + noise
    return analyze_experiment(
        runs, response_column="y", model="quadratic", analysis_type=["coefficients", "effects"], **options
    )


def _bars(spec: ChartSpec) -> list[tuple[str, float, str]]:
    """Return the bars in the order drawn, as (label, height, the name of its sign's layer)."""
    layers = [layer for layer in spec.panels[0].layers if layer.mark == MarkType.bar]
    return [
        (layer.data[position]["name"], layer.data[position][layer.y.field], layer.name)
        for position in range(len(layers[0].data))
        for layer in layers
        if layer.data[position][layer.y.field] is not None
    ]


def _t_ratios(design: pd.DataFrame, formula_columns: np.ndarray, responses: np.ndarray) -> tuple[np.ndarray, int]:
    """Return the t ratio of every model column but the intercept, for each row of responses, and the residual df.

    Least squares by its own formulas, apart from the library: the estimates are ``(X'X)^-1 X'y``, the variance
    is the residual sum of squares over its degrees of freedom, and a t ratio is an estimate over its standard error.
    """
    x = np.column_stack([np.ones(len(design)), formula_columns])
    inverse = np.linalg.inv(x.T @ x)
    estimates = responses @ x @ inverse
    df = len(design) - x.shape[1]
    variance = ((responses - estimates @ x.T) ** 2).sum(axis=1) / df
    return (estimates / np.sqrt(np.outer(variance, np.diag(inverse))))[:, 1:], df


class TestTheSimultaneousLimit:
    def test_of_one_term_it_is_the_individual_limit(self) -> None:
        assert _simultaneous_limit(1, 8, 0.05) == pytest.approx(stats.t.ppf(0.975, 8), rel=1e-12)

    @pytest.mark.parametrize(("n_terms", "df"), [(2, 1), (7, 3), (7, 8), (27, 32), (100, 5), (5, 4000)])
    @pytest.mark.parametrize("alpha", [0.10, 0.05, 0.01])
    def test_it_lies_between_the_individual_limit_and_the_two_bounds(self, n_terms: int, df: int, alpha: float) -> None:
        """Ratios on one estimate of sigma are large together, so the limit is inside Sidak's, which is inside
        Bonferroni's; and more terms than one need a limit beyond the individual one.
        """
        limit = _simultaneous_limit(n_terms, df, alpha)
        sidak = stats.t.ppf((1 + (1 - alpha) ** (1 / n_terms)) / 2, df)
        bonferroni = stats.t.ppf(1 - alpha / (2 * n_terms), df)
        assert stats.t.ppf(1 - alpha / 2, df) < limit < sidak < bonferroni

    @pytest.mark.parametrize(("n_terms", "df"), [(2, 5), (7, 3), (7, 8), (27, 32)])
    def test_uncorrelated_ratios_are_all_inside_it_with_the_stated_probability(self, n_terms: int, df: int) -> None:
        """Checked by another method: SciPy's multivariate t, which integrates over the ratios themselves."""
        box = np.full(n_terms, _simultaneous_limit(n_terms, df, 0.05))
        ratios = stats.multivariate_t(loc=np.zeros(n_terms), shape=np.eye(n_terms), df=df)
        assert ratios.cdf(box, lower_limit=-box, random_state=1) == pytest.approx(0.95, abs=5e-4)

    def test_with_many_degrees_of_freedom_it_is_the_limit_of_a_known_sigma(self) -> None:
        known = _simultaneous_limit(7, None, 0.05)
        assert known == pytest.approx(stats.norm.ppf((1 + 0.95 ** (1 / 7)) / 2), rel=1e-12)
        assert _simultaneous_limit(7, 1_000_000, 0.05) == pytest.approx(known, rel=1e-5)

    def test_it_is_well_inside_bonferroni_s_limit_with_few_degrees_of_freedom(self) -> None:
        """The numbers the docstring quotes: 7 terms on 3 degrees of freedom."""
        assert _simultaneous_limit(7, 3, 0.05) == pytest.approx(5.41, abs=0.005)
        assert stats.t.ppf(1 - 0.05 / 14, 3) == pytest.approx(6.58, abs=0.005)


class TestRankedByT:
    def test_the_bars_are_the_fit_s_own_t_ratios_in_order_of_size(self) -> None:
        fit = _composite_fit()
        chart = visualize_doe(plot_type="pareto", analysis_results=fit)
        terms = chart["data"]["metadata"]["terms"]
        own = {row["term"]: row["t_value"] for row in fit["coefficients"] if row["term"] != "Intercept"}
        assert chart["data"]["metadata"]["ranked_by"] == "t"
        assert {row["term"]: row["t"] for row in terms} == pytest.approx(own)
        sizes = [abs(row["t"]) for row in terms]
        assert sizes == sorted(sizes, reverse=True)
        assert all(row["t"] == pytest.approx(row["effect"] / row["std_error"]) for row in terms)

    def test_the_order_is_not_the_order_of_the_effects_when_the_standard_errors_differ(self) -> None:
        """An interaction's effect is twice its coefficient and a square's is its coefficient, each with its own
        standard error: here the interaction is a larger effect than the square of B, and weaker evidence.
        """
        fit = _composite_fit()
        by_t = [row["term"] for row in ParetoPlot(analysis_results=fit).to_spec().metadata["terms"]]
        by_effect = [
            row["term"] for row in ParetoPlot(analysis_results=fit, rank_by="effect").to_spec().metadata["terms"]
        ]
        assert by_effect == ["A", "I(A ** 2)", "A:B", "I(B ** 2)", "B"]
        assert by_t == ["A", "I(A ** 2)", "I(B ** 2)", "A:B", "B"]
        assert by_effect == sorted(fit["effects"], key=lambda term: abs(fit["effects"][term]), reverse=True)

    def test_the_limits_are_those_of_the_t_distribution_on_the_residual(self) -> None:
        fit = _composite_fit()
        df = fit["model_summary"]["df_residual"]
        assert df == 5  # 11 runs less the 6 terms of a quadratic model in two factors
        spec = ParetoPlot(analysis_results=fit).to_spec()
        limits = spec.metadata["limits"]
        assert limits == {
            "individual": pytest.approx(stats.t.ppf(0.975, df)),
            "simultaneous": pytest.approx(_simultaneous_limit(5, df, 0.05)),
            "alpha": 0.05,
            "df_residual": df,
        }
        drawn = {annotation.label: annotation.value for annotation in spec.panels[0].annotations}
        assert drawn == {
            "Individual limit (α=0.05)": limits["individual"],  # noqa: RUF001
            "Simultaneous limit (α=0.05)": limits["simultaneous"],  # noqa: RUF001
        }
        colors = [annotation.style["color"] for annotation in spec.panels[0].annotations]
        assert colors == [DOE_PALETTE["threshold_me"], DOE_PALETTE["threshold_sme"]]

    def test_the_limits_follow_the_confidence_level(self) -> None:
        spec = ParetoPlot(analysis_results=_composite_fit(), confidence_level=0.99).to_spec()
        assert spec.metadata["limits"]["individual"] == pytest.approx(stats.t.ppf(0.995, 5))
        assert spec.metadata["limits"]["simultaneous"] == pytest.approx(_simultaneous_limit(5, 5, 0.01))
        assert [annotation.label for annotation in spec.panels[0].annotations] == [
            "Individual limit (α=0.01)",  # noqa: RUF001
            "Simultaneous limit (α=0.01)",  # noqa: RUF001
        ]

    def test_a_sigma_that_was_given_is_judged_against_the_normal_distribution(self) -> None:
        fit = _composite_fit(sigma=0.4)
        assert fit["model_summary"]["prior_sigma"] == 0.4
        limits = ParetoPlot(analysis_results=fit).to_spec().metadata["limits"]
        assert limits["df_residual"] is None
        assert limits["individual"] == pytest.approx(stats.norm.ppf(0.975))
        assert limits["simultaneous"] == pytest.approx(stats.norm.ppf((1 + 0.95 ** (1 / 5)) / 2))

    def test_the_limits_are_not_drawn_when_they_are_not_asked_for_and_are_still_reported(self) -> None:
        spec = ParetoPlot(analysis_results=_composite_fit(), highlight_significant=False).to_spec()
        assert spec.panels[0].annotations == []
        assert set(spec.metadata["limits"]) == {"individual", "simultaneous", "alpha", "df_residual"}

    def test_ratios_without_a_distribution_to_judge_them_by_have_no_limits(self) -> None:
        """Effects and standard errors given by hand, with no model summary: bars, and no limit that is a guess."""
        results = {"effects": {"A": 4.0, "B": -1.0}, "effect_std_errors": {"A": 2.0, "B": 0.2}}
        spec = ParetoPlot(analysis_results=results).to_spec()
        assert _bars(spec) == [("B", 5.0, "Negative effect"), ("A", 2.0, "Positive effect")]
        assert spec.panels[0].annotations == []
        assert "limits" not in spec.metadata

    def test_it_has_no_cumulative_line_and_no_error_bars(self) -> None:
        panel = ParetoPlot(analysis_results=_composite_fit()).to_spec().panels[0]
        assert {layer.mark for layer in panel.layers} == {MarkType.bar}
        assert not panel.secondary_y
        assert all("error_y" not in layer.style for layer in panel.layers)
        assert panel.y_title == "|Effect| / standard error"

    def test_a_block_is_not_drawn_and_its_degree_of_freedom_is_not_the_residual_s(self) -> None:
        runs = _CUBE_TWICE.copy()
        runs["Block"] = [1] * 8 + [2] * 8
        runs["y"] = 30 + 2 * runs.A + 1.5 * (runs.Block == 2) + np.random.default_rng(3).normal(0, 0.5, 16)
        fit = analyze_experiment(runs, response_column="y", model="interactions", analysis_type=["effects"])
        spec = ParetoPlot(analysis_results=fit).to_spec()
        assert spec.metadata["terms"][0]["term"] == "A"
        assert sorted(row["term"] for row in spec.metadata["terms"]) == ["A", "A:B", "A:C", "B", "B:C", "C"]
        assert spec.metadata["limits"]["df_residual"] == 16 - 1 - 6 - 1  # the mean, six terms and the block


class TestTheBarsOfEachSign:
    def test_each_sign_is_a_layer_that_the_legend_names_in_its_color(self) -> None:
        fit = _composite_fit()
        layers = ParetoPlot(analysis_results=fit).to_spec().panels[0].layers
        assert [(layer.name, layer.color) for layer in layers] == [
            ("Positive effect", DOE_PALETTE["positive"]),
            ("Negative effect", DOE_PALETTE["negative"]),
        ]
        signs = {name: sign for name, _height, sign in _bars(ParetoPlot(analysis_results=fit).to_spec())}
        assert signs["A"] == "Positive effect"
        assert signs["A²"] == "Negative effect"

    def test_every_term_has_one_bar_and_both_layers_share_the_axis_of_terms(self) -> None:
        spec = ParetoPlot(analysis_results=_composite_fit()).to_spec()
        positive, negative = spec.panels[0].layers
        assert [row["name"] for row in positive.data] == [row["name"] for row in negative.data]
        drawn = [
            (row["abs_t"] is None, other["abs_t"] is None)
            for row, other in zip(positive.data, negative.data, strict=True)
        ]
        assert all(sorted(pair) == [False, True] for pair in drawn)
        assert spec.panels[0].backend_hints["bar_mode"] == "overlay"

    def test_effects_of_one_sign_are_one_layer(self) -> None:
        results = {"effects": {"A": 4.0, "B": 1.0}}
        layers = ParetoPlot(analysis_results=results).to_spec().panels[0].layers
        assert [layer.name for layer in layers] == ["Positive effect", _CUMULATIVE]

    def test_a_square_and_an_interaction_are_written_as_a_reader_writes_them(self) -> None:
        names = {name for name, _height, _sign in _bars(ParetoPlot(analysis_results=_composite_fit()).to_spec())}
        assert names == {"A", "B", "A²", "B²", "A·B"}

    def test_the_figure_widens_with_the_number_of_terms(self) -> None:
        few = ParetoPlot(analysis_results={"effects": {"A": 1.0, "B": -2.0}}).to_spec().panels[0]
        many = ParetoPlot(analysis_results={"effects": {f"x{i}": float(i) for i in range(40)}}).to_spec().panels[0]
        assert few.width == 700
        assert many.width == 150 + 26 * 40
        assert few.backend_hints["label_every_category"] == "x"


class TestWhichRanking:
    def test_by_t_when_every_effect_has_a_standard_error_and_lenth_s_method_was_not_asked_for(self) -> None:
        assert ParetoPlot(analysis_results=_composite_fit()).to_spec().metadata["ranked_by"] == "t"

    def test_by_effect_for_a_fit_without_standard_errors(self) -> None:
        cube = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
        cube["y"] = 20 + 4 * cube.A - 3 * cube.B * cube.C + np.random.default_rng(2).normal(0, 0.5, 8)
        fit = analyze_experiment(cube, response_column="y", model="A * B * C", analysis_type=["effects"])
        assert "effect_std_errors" not in fit  # eight runs and eight terms leave nothing to estimate the error by
        spec = ParetoPlot(analysis_results=fit).to_spec()
        assert spec.metadata["ranked_by"] == "effect"
        assert spec.title == "Pareto Chart of Effects"

    def test_by_effect_with_lenth_s_margins_when_the_analysis_has_them(self) -> None:
        runs = _CUBE_TWICE.copy()
        runs["y"] = 20 + 4 * runs.A + np.random.default_rng(5).normal(0, 0.5, 16)
        fit = analyze_experiment(
            runs, response_column="y", model="interactions", analysis_type=["effects", "lenth_method"]
        )
        assert "effect_std_errors" in fit
        spec = ParetoPlot(analysis_results=fit).to_spec()
        assert spec.metadata["ranked_by"] == "effect"
        assert [annotation.label for annotation in spec.panels[0].annotations] == [
            "ME, one effect (Lenth's t, α=0.05)",  # noqa: RUF001
            "SME, all effects (Lenth's t, α=0.05)",  # noqa: RUF001
        ]
        asked = ParetoPlot(analysis_results=fit, rank_by="t").to_spec()
        assert asked.metadata["ranked_by"] == "t"
        assert [annotation.label for annotation in asked.panels[0].annotations] == [
            "Individual limit (α=0.05)",  # noqa: RUF001
            "Simultaneous limit (α=0.05)",  # noqa: RUF001
        ]

    def test_by_effect_when_asked_keeps_the_standard_errors_as_error_bars(self) -> None:
        spec = ParetoPlot(analysis_results=_composite_fit(), rank_by="effect").to_spec()
        assert spec.metadata["ranked_by"] == "effect"
        assert spec.panels[0].secondary_y
        assert all("error_y" in layer.style for layer in spec.panels[0].layers if layer.mark == MarkType.bar)

    def test_by_t_without_standard_errors_is_refused_with_what_to_do(self) -> None:
        with pytest.raises(ValueError, match="rank_by='t' needs a standard error for each effect"):
            ParetoPlot(analysis_results={"effects": {"A": 1.0}}, rank_by="t").to_spec()
        partly = {"effects": {"A": 1.0, "B": 2.0}, "effect_std_errors": {"A": 0.5}}
        with pytest.raises(ValueError, match="rank_by='t' needs a standard error for each effect"):
            ParetoPlot(analysis_results=partly, rank_by="t").to_spec()
        assert ParetoPlot(analysis_results=partly).to_spec().metadata["ranked_by"] == "effect"

    @pytest.mark.parametrize("error", [0.0, -1.0, float("nan"), float("inf"), None, "0.5"])
    def test_a_standard_error_that_is_not_a_positive_number_is_no_standard_error(self, error: object) -> None:
        results = {"effects": {"A": 1.0}, "effect_std_errors": {"A": error}, "model_summary": {"df_residual": 4}}
        with pytest.raises(ValueError, match="needs a standard error"):
            ParetoPlot(analysis_results=results, rank_by="t").to_spec()

    def test_a_ranking_that_is_not_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="rank_by must be 't', 'effect' or None, got 'size'"):
            ParetoPlot(analysis_results=_composite_fit(), rank_by="size")

    def test_no_effects_is_still_an_empty_chart(self) -> None:
        assert ParetoPlot(analysis_results={}, rank_by="t").to_spec().title == "Pareto Chart - no effects data"

    def test_the_function_and_the_tool_take_the_option_and_no_other_plot_does(self) -> None:
        fit = _composite_fit()
        direct = visualize_doe(plot_type="pareto", analysis_results=fit, rank_by="effect")
        assert direct["data"]["metadata"]["ranked_by"] == "effect"
        asked = {"plot_type": "pareto", "analysis_results": fit, "rank_by": "effect", "backend": "plotly"}
        assert execute_tool_call("visualize_doe", asked)["data"]["metadata"]["ranked_by"] == "effect"
        with pytest.raises(TypeError, match="plot_type 'half_normal' takes no option 'rank_by'"):
            visualize_doe(plot_type="half_normal", analysis_results=fit, rank_by="t")


class TestTheErrorRate:
    """With no real effect, a bar is beyond each limit as often as the limit says (the roadmap's rule, #1596)."""

    N = 20_000

    def _limits_and_ratios(
        self, design: pd.DataFrame, model: str, columns: np.ndarray, seed: int
    ) -> tuple[dict[str, float], np.ndarray]:
        """Return the chart's limits for the design, and the t ratios of ``N`` responses that are noise alone."""
        noise = np.random.default_rng(seed).normal(50, 2, (self.N, len(design)))
        ratios, df = _t_ratios(design, columns, noise)

        # The chart of the first response: its ratios are those computed here, so its limits judge the same numbers.
        fit = analyze_experiment(design.assign(y=noise[0]), response_column="y", model=model, analysis_type=["effects"])
        metadata = ParetoPlot(analysis_results=fit).to_spec().metadata
        assert sorted(abs(row["t"]) for row in metadata["terms"]) == pytest.approx(sorted(np.abs(ratios[0])))
        assert metadata["limits"]["df_residual"] == df
        return metadata["limits"], ratios

    def test_on_an_orthogonal_design_both_limits_hold_their_level_exactly(self) -> None:
        a, b, c = (_CUBE_TWICE[name].to_numpy() for name in "ABC")
        columns = np.column_stack([a, b, c, a * b, a * c, b * c])
        limits, ratios = self._limits_and_ratios(_CUBE_TWICE, "interactions", columns, seed=11)
        tolerance = 4 * np.sqrt(0.05 * 0.95 / self.N)  # four standard errors of a rate of 5% over N responses

        beyond_individual = (np.abs(ratios) > limits["individual"]).mean(axis=0)
        assert beyond_individual == pytest.approx(np.full(6, 0.05), abs=tolerance)

        any_beyond_simultaneous = (np.abs(ratios) > limits["simultaneous"]).any(axis=1).mean()
        assert any_beyond_simultaneous == pytest.approx(0.05, abs=tolerance)

        # Judged by the individual limit, one bar or more is beyond it far more often than 5%: why there are two.
        assert (np.abs(ratios) > limits["individual"]).any(axis=1).mean() > 0.20

    def test_on_a_design_with_correlated_estimates_the_simultaneous_limit_errs_on_the_safe_side(self) -> None:
        a, b = _COMPOSITE.A.to_numpy(), _COMPOSITE.B.to_numpy()
        columns = np.column_stack([a, b, a * b, a**2, b**2])
        x = np.column_stack([np.ones(len(a)), columns])
        inverse = np.linalg.inv(x.T @ x)
        between_the_squares = inverse[4, 5] / np.sqrt(inverse[4, 4] * inverse[5, 5])
        assert abs(between_the_squares) > 0.1, "the two squares' estimates are correlated in this design"
        limits, ratios = self._limits_and_ratios(_COMPOSITE, "quadratic", columns, seed=12)
        tolerance = 4 * np.sqrt(0.05 * 0.95 / self.N)

        beyond_individual = (np.abs(ratios) > limits["individual"]).mean(axis=0)
        assert beyond_individual == pytest.approx(np.full(5, 0.05), abs=tolerance)

        any_beyond_simultaneous = (np.abs(ratios) > limits["simultaneous"]).any(axis=1).mean()
        assert any_beyond_simultaneous < 0.05 + tolerance
        assert any_beyond_simultaneous > 0.03, "and not by much: the limit is not a loose bound"

    def test_with_a_sigma_that_was_given_the_limits_of_the_normal_distribution_hold_their_level(self) -> None:
        sigma = 2.0
        a, b, c = (_CUBE_TWICE[name].to_numpy() for name in "ABC")
        columns = np.column_stack([a, b, c, a * b, a * c, b * c])
        noise = np.random.default_rng(13).normal(50, sigma, (self.N, 16))
        # With sigma known, an estimate of an orthogonal column is its contrast over 16, with variance sigma^2 / 16.
        ratios = (noise @ columns / 16) / (sigma / 4)
        fit = analyze_experiment(
            _CUBE_TWICE.assign(y=noise[0]),
            response_column="y",
            model="interactions",
            analysis_type=["effects"],
            sigma=sigma,
        )
        metadata = ParetoPlot(analysis_results=fit).to_spec().metadata
        assert sorted(abs(row["t"]) for row in metadata["terms"]) == pytest.approx(sorted(np.abs(ratios[0])))
        tolerance = 4 * np.sqrt(0.05 * 0.95 / self.N)
        limits = metadata["limits"]
        assert (np.abs(ratios) > limits["individual"]).mean(axis=0) == pytest.approx(np.full(6, 0.05), abs=tolerance)
        assert (np.abs(ratios) > limits["simultaneous"]).any(axis=1).mean() == pytest.approx(0.05, abs=tolerance)


class TestBothBackends:
    def test_plotly_draws_the_two_signs_in_one_place_with_both_limits_and_every_name(self) -> None:
        fit = _composite_fit()
        figure = ParetoPlot(analysis_results=fit).to_plotly()
        bars = [trace for trace in figure["data"] if trace["type"] == "bar"]
        assert [(trace["name"], trace["marker"]["color"]) for trace in bars] == [
            ("Positive effect", DOE_PALETTE["positive"]),
            ("Negative effect", DOE_PALETTE["negative"]),
        ]
        assert list(bars[0]["x"]) == list(bars[1]["x"])
        layout = figure["layout"]
        assert layout["barmode"] == "overlay"
        assert layout["xaxis"]["automargin"] is True
        assert layout["xaxis"]["tickmode"] == "linear"
        assert "tickmode" not in layout["yaxis"], "a value axis keeps its own ticks"
        limits = ParetoPlot(analysis_results=fit).to_spec().metadata["limits"]
        lines = sorted(shape["y0"] for shape in layout["shapes"])
        assert lines == pytest.approx([limits["individual"], limits["simultaneous"]])
        texts = {annotation["text"] for annotation in layout["annotations"]}
        assert texts == {"Individual limit (α=0.05)", "Simultaneous limit (α=0.05)"}  # noqa: RUF001

    def test_echarts_draws_the_two_signs_in_one_place_with_both_limits_and_every_name(self) -> None:
        fit = _composite_fit()
        option = ParetoPlot(analysis_results=fit).to_echarts()
        bars = [series for series in option["series"] if series["type"] == "bar"]
        assert [series["name"] for series in bars] == ["Positive effect", "Negative effect"]
        assert all(series["barGap"] == "-100%" for series in bars)
        assert option["xAxis"]["data"] == [
            name for name, _height, _sign in _bars(ParetoPlot(analysis_results=fit).to_spec())
        ]
        assert option["xAxis"]["axisLabel"] == {"interval": 0, "rotate": 0}
        limits = ParetoPlot(analysis_results=fit).to_spec().metadata["limits"]
        lines = [line for line in bars[0]["markLine"]["data"] if isinstance(line, dict)]
        assert sorted(line["yAxis"] for line in lines) == pytest.approx([limits["individual"], limits["simultaneous"]])
        # Written above the line's right end, inside the panel, where Plotly writes it.
        assert {line["label"]["position"] for line in lines} == {"insideEndTop"}

    def test_echarts_slants_the_names_when_there_are_many(self) -> None:
        results = {"effects": {f"x{i}": float(i) for i in range(12)}}
        assert ParetoPlot(analysis_results=results).to_echarts()["xAxis"]["axisLabel"] == {"interval": 0, "rotate": 45}

    def test_echarts_draws_the_cumulative_line_on_the_second_axis_and_solid_error_bars(self) -> None:
        option = ParetoPlot(analysis_results=_composite_fit(), rank_by="effect").to_echarts()
        cumulative = next(series for series in option["series"] if series["name"] == _CUMULATIVE)
        assert cumulative["yAxisIndex"] == 1
        assert [axis["name"] for axis in option["yAxis"]] == ["|Effect|", _CUMULATIVE]
        bars = [series for series in option["series"] if series["type"] == "bar"]
        assert all("yAxisIndex" not in series for series in bars)
        assert all(series["markLine"]["lineStyle"]["type"] == "solid" for series in bars)
