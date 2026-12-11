"""A mixture component's effect along Piepel's direction, beside Cox's (#1563).

The numbers are those of the two worked examples in print:

- Piepel, G. F. (1982), "Measuring component effects in constrained mixture experiments",
  Technometrics 24(1), 29-39: the region ``0.1 <= x1 <= 0.7``, ``0.1 <= x2 <= 0.2``,
  ``0.1 <= x3 <= 0.8`` and the fitted equation ``y = x1 - 2 x2 + 3 x3``.
- Cornell, J. A. (2002), *Experiments with Mixtures*, 3rd edition, section 5.9.2: the region
  ``0.1 <= x1 <= 0.4``, ``0.5 <= x2``, ``x3 <= 0.1``.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from process_improve.experiments import Factor, analyze_experiment, generate_design
from process_improve.experiments._analyses.mixture import cox_reference, effect_blend, effect_span
from process_improve.experiments.visualization.plots.registry import create_plot
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call

_NAMES = ["x1", "x2", "x3"]
#: The four extreme vertices of Piepel's region, and the coefficients of his equation.
_PIEPEL = pd.DataFrame([(0.1, 0.1, 0.8), (0.7, 0.1, 0.2), (0.1, 0.2, 0.7), (0.7, 0.2, 0.1)], columns=_NAMES)
_EQUATION = np.array([1.0, -2.0, 3.0])
#: The four extreme vertices of Cornell's region.
_CORNELL = pd.DataFrame([(0.1, 0.9, 0.0), (0.4, 0.6, 0.0), (0.1, 0.8, 0.1), (0.4, 0.5, 0.1)], columns=_NAMES)


def _effects(blends: pd.DataFrame, y: np.ndarray, direction: str, model: str = "scheffe_linear") -> dict:
    return analyze_experiment(
        blends, pd.Series(y, name="y"), model=model, analysis_type="effects", effect_direction=direction
    )


def _piepel(direction: str) -> dict:
    """Return the effects of Piepel's equation, fitted without error to the vertices and their centroid."""
    blends = pd.concat([_PIEPEL, _PIEPEL.mean().to_frame().T], ignore_index=True)
    return _effects(blends, blends.to_numpy() @ _EQUATION, direction)


class TestPiepelsExample:
    """Section 4 of the paper: the total effect of component 1 is -.82, where Cox's direction gives -.45."""

    def test_the_reference_blend_is_the_centroid_of_the_region(self) -> None:
        assert _piepel("piepel")["effect_reference"] == pytest.approx({"x1": 0.40, "x2": 0.15, "x3": 0.45})

    def test_the_total_effect_along_piepels_direction(self) -> None:
        found = _piepel("piepel")
        assert found["effect_direction"] == "piepel"
        assert "Piepel direction" in found["effects_note"]
        assert found["effect_range"]["x1"] == pytest.approx([0.1, 0.7])  # the component's whole range
        assert found["effects"]["x1"] == pytest.approx(-0.825)  # printed as -.82
        # The paper's formula: range / (1 - s'_i) times (b_i - sum of b_j s'_j), in the pseudocomponent centroid s'.
        pseudo = (np.array([0.40, 0.15, 0.45]) - 0.1) / 0.7
        ranges = [0.6, 0.1, 0.7]
        by_formula = [r / (1 - s) * (b - _EQUATION @ pseudo) for r, s, b in zip(ranges, pseudo, _EQUATION, strict=True)]
        assert list(found["effects"].values()) == pytest.approx(by_formula)

    def test_the_partial_effect_of_a_rise_of_four_tenths(self) -> None:
        """From (.1, .19, .71) to (.5, .14, .36), as printed to two decimals, the response falls by .55."""
        reference, low, _ = cox_reference(_PIEPEL)
        start = effect_blend(reference, low, 0, 0.1, "piepel")
        stop = effect_blend(reference, low, 0, 0.5, "piepel")
        assert start == pytest.approx([0.1, 0.1875, 0.7125])
        assert stop == pytest.approx([0.5, 0.1375, 0.3625])
        assert (stop - start) @ _EQUATION == pytest.approx(-0.55)

    def test_coxs_direction_leaves_the_region_so_its_effect_is_over_less_of_the_range(self) -> None:
        """Cox's line falls by 0.75 a unit of x1: -.45 over the range of 0.6, as printed, -0.30 inside the region."""
        found = _piepel("cox")
        assert found["effect_direction"] == "cox"
        assert "Cox direction" in found["effects_note"]
        assert found["effect_range"]["x1"] == pytest.approx([0.2, 0.6])  # x2 = 0.25 (1 - x1) stays within 0.1 to 0.2
        assert found["effects"]["x1"] == pytest.approx(-0.30)
        assert found["effects"]["x1"] / 0.4 * 0.6 == pytest.approx(-0.45)


def test_cornells_example_gives_the_blends_printed() -> None:
    """Section 5.9.2: the centroid (0.25, 0.70, 0.05), and x1 from (0.1, 0.82, 0.08) to (0.4, 0.58, 0.02)."""
    reference, low, high = cox_reference(_CORNELL)
    assert reference == pytest.approx([0.25, 0.70, 0.05])
    assert effect_span(reference, low, high, 0, "piepel") == pytest.approx((0.1, 0.4))
    assert effect_blend(reference, low, 0, 0.1, "piepel") == pytest.approx([0.1, 0.82, 0.08])
    assert effect_blend(reference, low, 0, 0.4, "piepel") == pytest.approx([0.4, 0.58, 0.02])
    assert effect_blend(reference, low, 0, 0.15, "piepel") == pytest.approx([0.15, 0.78, 0.07])  # a rise of 0.05


def test_the_standard_error_is_that_of_the_contrast_between_the_two_blends() -> None:
    """Piepel's (6.1): the square root of (x_H - x_L)' (X'X)^-1 (x_H - x_L) times the error variance."""
    blends = pd.concat([_PIEPEL, _PIEPEL.mean().to_frame().T, _PIEPEL], ignore_index=True)
    y = blends.to_numpy() @ _EQUATION + np.random.default_rng(7).normal(0, 0.1, len(blends))
    found = _effects(blends, y, "piepel")
    direct = sm.OLS(y, blends).fit()
    reference, low, _ = cox_reference(blends)
    for i, name in enumerate(_NAMES):
        start, stop = (effect_blend(reference, low, i, end, "piepel") for end in found["effect_range"][name])
        assert found["effects"][name] == pytest.approx((stop - start) @ direct.params)
        assert found["effect_std_errors"][name] == pytest.approx(
            np.sqrt((stop - start) @ direct.cov_params() @ (stop - start))
        )


def _screened(bounds: dict[str, dict]) -> tuple[pd.DataFrame, np.ndarray]:
    factors = [Factor(name=name, type="mixture", **bounds.get(name, {})) for name in _NAMES]
    blends = generate_design(factors, design_type="mixture_screening", random_state=1).design_actual[_NAMES]
    return blends, blends.to_numpy() @ np.array([10.0, 6.0, 4.0])


def test_on_the_whole_simplex_the_two_directions_are_the_same() -> None:
    blends, y = _screened({})
    cox, piepel = _effects(blends, y, "cox"), _effects(blends, y, "piepel")
    assert piepel["effects"] == pytest.approx(cox["effects"])
    for name in _NAMES:
        assert piepel["effect_range"][name] == pytest.approx(cox["effect_range"][name])


def test_under_lower_bounds_piepels_direction_runs_between_the_designs_own_blends() -> None:
    """A region of lower bounds alone: from the end-effect blend to the vertex, the component's whole range."""
    blends, y = _screened({"x1": {"low": 0.1}, "x2": {"low": 0.3}})  # 0.6 is left to blend
    found = _effects(blends, y, "piepel")
    for name, span in {"x1": [0.1, 0.7], "x2": [0.3, 0.9], "x3": [0.0, 0.6]}.items():
        assert found["effect_range"][name] == pytest.approx(span)
    reference, low, _ = cox_reference(blends)
    design = {tuple(row) for row in blends.round(9).to_numpy()}
    assert tuple(effect_blend(reference, low, 0, 0.7, "piepel").round(9)) == (0.7, 0.3, 0.0)  # the vertex
    assert tuple(effect_blend(reference, low, 0, 0.1, "piepel").round(9)) == (0.1, 0.6, 0.3)  # x1 left out
    assert {(0.7, 0.3, 0.0), (0.1, 0.6, 0.3)} <= design
    # Snee and Marquardt's effect: the range times (b_i less the mean of the others).
    assert found["effects"] == pytest.approx({"x1": 0.6 * (10 - 5), "x2": 0.6 * (6 - 7), "x3": 0.6 * (4 - 8)})
    # Cox's direction in the proportions stops where x2 reaches its lower bound.
    assert _effects(blends, y, "cox")["effect_range"]["x1"] == pytest.approx([0.1, 0.58])


def test_a_model_with_blending_terms_is_read_at_the_two_blends() -> None:
    """The effect is of the fitted model, its non-linear blending terms too."""
    blends = pd.concat([_PIEPEL, _PIEPEL.mean().to_frame().T, (_PIEPEL + _PIEPEL.iloc[[1, 2, 3, 0]].to_numpy()) / 2])
    blends = blends.reset_index(drop=True)

    def response(x: np.ndarray) -> np.ndarray:
        return x @ _EQUATION + 5.0 * x[..., 0] * x[..., 2]

    found = _effects(blends, response(blends.to_numpy()), "piepel", model="x1 + x2 + x3 + x1:x3 - 1")
    assert found["effects"]["x1"] == pytest.approx(
        response(np.array([0.7, 0.1125, 0.1875])) - response(np.array([0.1, 0.1875, 0.7125]))
    )


def test_one_blend_alone_has_nothing_to_blend() -> None:
    """Lower bounds that sum to 1 leave no pseudocomponents: the blend stays, over a span of no width."""
    blend = np.array([0.2, 0.3, 0.5])
    assert effect_span(blend, blend, blend, 0, "piepel") == pytest.approx((0.2, 0.2))
    assert effect_blend(blend, blend, 0, 0.2, "piepel") == pytest.approx(blend)


def test_a_direction_not_offered_is_refused() -> None:
    blends, y = _screened({})
    with pytest.raises(ValueError, match=r"effect_direction must be one of 'cox', 'piepel'; got 'orthogonal'"):
        _effects(blends, y, "orthogonal")


def test_a_model_of_factors_takes_no_direction() -> None:
    runs = pd.DataFrame({"A": [-1, 1, -1, 1, 0], "B": [-1, -1, 1, 1, 0], "y": [3.0, 5.0, 4.0, 8.0, 5.2]})
    options = {"model": "main_effects", "analysis_type": "effects", "response_column": "y"}
    assert analyze_experiment(runs, effect_direction="piepel", **options) == analyze_experiment(runs, **options)


class TestCoxTrace:
    """The trace plot is along Cox's direction, whichever direction the effects were taken along."""

    def test_it_finds_its_own_spans_from_the_runs(self) -> None:
        blends = pd.concat([_PIEPEL, _PIEPEL.mean().to_frame().T], ignore_index=True)
        runs = blends.assign(y=blends.to_numpy() @ _EQUATION)
        found = analyze_experiment(
            runs, response_column="y", model="scheffe_linear", analysis_type=["coefficients", "effects"],
            effect_direction="piepel",
        )  # fmt: skip
        plot = create_plot("cox_trace", analysis_results=found, design_data=runs.to_dict("records"))
        metadata = plot.to_spec().metadata
        assert metadata["effect_range"]["x1"] == pytest.approx([0.2, 0.6])
        assert metadata["effects"]["x1"] == pytest.approx(-0.30)
        with pytest.raises(ValueError, match="effects along the Cox direction"):
            create_plot("cox_trace", analysis_results=found).to_spec()


def test_the_tool_takes_the_direction() -> None:
    blends = pd.concat([_PIEPEL, _PIEPEL.mean().to_frame().T], ignore_index=True)
    rows = blends.assign(y=blends.to_numpy() @ _EQUATION).to_dict("records")
    asked = {"design_matrix": rows, "response_column": "y", "model": "scheffe_linear", "analysis_type": ["effects"]}
    assert execute_tool_call("analyze_experiment", asked)["effect_direction"] == "cox"
    out = execute_tool_call("analyze_experiment", {**asked, "effect_direction": "piepel"})
    assert out["effects"]["x1"] == pytest.approx(-0.825)
    with pytest.raises(ToolInputInvalidError, match="effect_direction"):
        execute_tool_call("analyze_experiment", {**asked, "effect_direction": "orthogonal"})


def test_a_component_the_design_holds_constant_sets_no_limit() -> None:
    """x1 is 0.3 in every blend: along Piepel's direction it stays there, and the others cover their ranges."""
    blends = pd.DataFrame(
        [(0.3, 0.2, 0.1, 0.4), (0.3, 0.2, 0.3, 0.2), (0.3, 0.3, 0.3, 0.1), (0.3, 0.4, 0.2, 0.1), (0.3, 0.5, 0.1, 0.1)],
        columns=["x1", "x2", "x3", "x4"],
    )
    coefficients = np.array([0.0, 1.0, 2.0, 4.0])
    with pytest.warns(RuntimeWarning, match="rank 3"):  # the constant component is the intercept of the others
        found = _effects(blends, blends.to_numpy() @ coefficients, "piepel")
    for name, span in {"x1": [0.3, 0.3], "x2": [0.2, 0.5], "x3": [0.1, 0.3], "x4": [0.1, 0.4]}.items():
        assert found["effect_range"][name] == pytest.approx(span)
    reference, low = blends.mean().to_numpy(), blends.min().to_numpy()
    for i, name in enumerate(blends.columns):
        start, stop = found["effect_range"][name]
        ends = [effect_blend(reference, low, i, x_i, "piepel") for x_i in (stop, start)]
        assert ends[0][0] == pytest.approx(0.3)
        assert found["effects"][name] == pytest.approx(coefficients @ (ends[0] - ends[1]))


def test_one_blend_whose_proportions_round_has_no_effect_to_read() -> None:
    """Four runs of one blend: its lower bounds sum to 1 less rounding, and nothing can move."""
    blends = pd.DataFrame([(0.12, 0.09, 0.57, 0.22)] * 4, columns=["x1", "x2", "x3", "x4"])
    with pytest.warns(RuntimeWarning, match="rank 1"):
        found = _effects(blends, np.array([1.0, 1.1, 0.9, 1.0]), "piepel")
    assert list(found["effects"].values()) == pytest.approx([0.0] * 4, abs=1e-12)
