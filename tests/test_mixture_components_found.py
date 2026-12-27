"""Mixture components beside process factors: the same runs give the same fit however a process factor is recorded."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import DesignRegion, Expt, Factor, analyze_experiment, generate_design
from process_improve.experiments._analyses import mixture
from process_improve.experiments._analyses.mixture import (
    _mixture_components,
    component_sets,
    components_off_the_coded_scale,
)

MODEL = "-1 + x1 + x2 + x3 + x1:x2 + x1:x3 + x2:x3 + x1:z + x2:z + x3:z"


def runs(low: float, high: float, decimals: int = 3) -> pd.DataFrame:
    """Return ten blends, printed to some decimals, at two settings of ``z``, whose response depends on both."""
    blends = (
        np.array(
            [
                [6, 0, 0],
                [0, 6, 0],
                [0, 0, 6],
                [3, 3, 0],
                [3, 0, 3],
                [0, 3, 3],
                [2, 2, 2],
                [4, 1, 1],
                [1, 4, 1],
                [1, 1, 4],
            ]
        )
        / 6
    )
    x, z = np.repeat(blends, 2, axis=0), np.tile([0.0, 1.0], 10)
    y = 40 + x @ [6.0, 2.0, -3.0] + 12 * x[:, 0] * x[:, 1] + 2.5 * z * x[:, 2]
    y += np.random.default_rng(7).normal(0, 0.4, len(y))
    return pd.DataFrame(x.round(decimals), columns=["x1", "x2", "x3"]).assign(z=low + (high - low) * z, y=y)


def summary(frame: pd.DataFrame, model: str = MODEL) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # that the printed blends do not sum to 1 exactly
        return analyze_experiment(frame, response_column="y", model=model)["model_summary"]


@pytest.mark.parametrize("decimals", [3, 12])
@pytest.mark.parametrize(("low", "high"), [(0, 1), (0.2, 0.8), (0.001, 0.009)])
def test_the_fit_does_not_depend_on_how_a_process_factor_is_recorded(low: float, high: float, decimals: int) -> None:
    small, large = summary(runs(low, high, decimals)), summary(runs(0, 100, decimals))
    for key in ("r_squared", "r_squared_adj", "df_model", "f_statistic"):
        assert small[key] == pytest.approx(large[key], rel=1e-9)
    # About the mean, worked out here: the total is that of the responses about theirs.
    frame = runs(low, high, decimals)
    x, z, y = frame[["x1", "x2", "x3"]].to_numpy(), frame["z"].to_numpy(), frame["y"].to_numpy()
    products = [x[:, i] * x[:, j] for i, j in ((0, 1), (0, 2), (1, 2))]
    matrix = np.column_stack([x, *products, x * z[:, None]])
    residual = y - matrix @ np.linalg.lstsq(matrix, y, rcond=None)[0]
    r_squared = 1 - residual @ residual / ((y - y.mean()) @ (y - y.mean()))
    assert small["r_squared"] == pytest.approx(r_squared)
    assert small["df_model"] == 8
    assert small["f_statistic"] == pytest.approx((r_squared / 8) / ((1 - r_squared) / 11))


def test_the_other_analyses_find_the_same_components() -> None:
    for frame in (runs(0, 1), runs(0, 100)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = analyze_experiment(
                frame, response_column="y", model=MODEL, analysis_type=["coefficients", "model_selection"]
            )
        assert found["mixture_components"] == ["x1", "x2", "x3"]
        assert found["model_selection"]["selected_terms"][:3] == ["x1", "x2", "x3"]


def test_a_process_factor_in_0_to_1_keeps_the_coded_coefficients_that_the_optimizer_reads() -> None:
    """optimize_responses evaluates a model at coded settings alone, so these fits keep their coded scale."""
    assert components_off_the_coded_scale(runs(0, 1), ["x1", "x2", "x3", "z"]) == []
    assert components_off_the_coded_scale(runs(0, 100), ["x1", "x2", "x3", "z"]) == ["x1", "x2", "x3"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        small = analyze_experiment(runs(0, 1), response_column="y", model="interactions", analysis_type="coefficients")
        with pytest.raises(ValueError, match="mixture components, which are"):
            analyze_experiment(runs(0, 100), response_column="y", model=MODEL, analysis_type="effects")
    assert small["coding"] == "coded"


def test_the_larger_set_is_taken_and_named_when_the_runs_leave_two() -> None:
    """``w`` is 1 less ``x1``, so x1 and w sum to 1 as the three components do."""
    frame = runs(0, 1, decimals=12).drop(columns="z")
    frame.insert(0, "w", 1 - frame["x1"])
    assert component_sets(frame, ["w", "x1", "x2", "x3"]) == [["x1", "x2", "x3"], ["w", "x1"]]
    with pytest.warns(UserWarning, match=r"x1, x2, x3 were taken .* but \(w, x1\) would do as well"):
        analyze_experiment(frame, response_column="y", model="-1 + x1 + x2 + x3 + w:x2")


def test_more_than_three_sets_are_not_all_named() -> None:
    frame = runs(0, 1, decimals=12).drop(columns="z").assign(u=lambda d: d["x3"], v=lambda d: d["x3"], w=lambda d: d.x3)
    with pytest.warns(UserWarning, match=r"but \(x1, x2, u\) and \(x1, x2, v\), among others, would do as well"):
        analyze_experiment(frame, response_column="y", model="-1 + x1 + x2 + x3 + x1:u + x1:v + x1:w")


def test_a_region_says_which_are_the_components() -> None:
    """``z`` copies x3: nothing in the runs tells them apart, and the declared types do, with no warning."""
    frame = runs(0, 1, decimals=12).assign(z=lambda d: d["x3"])[["z", "x1", "x2", "x3", "y"]]
    factors = [Factor(name="z", low=0, high=1), *(Factor(name=n, type="mixture") for n in ("x1", "x2", "x3"))]
    names = [f.name for f in factors]
    assert _mixture_components(frame, names) == ["z", "x1", "x2"]
    declared = Expt(frame)
    declared.pi_region = DesignRegion(factors).to_dict()
    assert _mixture_components(declared, names) == ["x1", "x2", "x3"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = analyze_experiment(
            declared, response_column="y", model="-1 + x1 + x2 + x3 + x1:z", analysis_type="coefficients"
        )
    assert found["mixture_components"] == ["x1", "x2", "x3"]


def test_a_region_of_process_factors_alone_says_that_none_is_a_component() -> None:
    frame = pd.DataFrame({"A": [0.2, 0.4, 0.6, 0.8], "B": [0.8, 0.6, 0.4, 0.2], "T": [10.0, 20.0, 20.0, 10.0]})
    assert _mixture_components(frame, ["A", "B", "T"]) == ["A", "B"]
    declared = Expt(frame)
    declared.pi_region = DesignRegion(
        [Factor(name="A", low=0, high=1), Factor(name="B", low=0, high=1), Factor(name="T", low=10, high=20)]
    ).to_dict()
    assert _mixture_components(declared, ["A", "B", "T"]) == []


def test_a_design_of_pure_blends_keeps_its_components() -> None:
    """Runs of pure blends are 0 or 1 alone, as a categorical factor's indicators are: only the design tells them."""
    factors = [*(Factor(name=n, type="mixture") for n in "ABC"), Factor(name="T", low=20, high=80)]
    made = generate_design(factors, design_type="d_optimal", model_type="main_effects", random_state=1)
    blends = made.design[["A", "B", "C"]].to_numpy(dtype=float)
    assert np.isin(blends, (0.0, 1.0)).all()
    assert _mixture_components(made.design, [*"ABC", "T"]) == ["A", "B", "C"]
    assert _mixture_components(pd.DataFrame(made.design.to_dict("list")), [*"ABC", "T"]) == []


def test_percentages_under_a_region_of_proportions_are_no_components() -> None:
    factors = [*(Factor(name=n, type="mixture") for n in ("x1", "x2", "x3")), Factor(name="z", low=0, high=1)]
    declared = Expt(runs(0, 1))
    declared.pi_region = DesignRegion(factors).to_dict()
    declared[["x1", "x2", "x3"]] *= 100
    assert _mixture_components(declared, [f.name for f in factors]) == []


def test_a_column_of_zeros_is_a_component_left_out() -> None:
    frame = runs(0, 1).assign(x4=0.0)
    assert component_sets(frame, ["x1", "x2", "x3", "x4", "z"]) == [["x1", "x2", "x3", "x4"]]


def test_two_columns_that_are_each_others_indicator_blend_nothing() -> None:
    frame = pd.DataFrame({"a": [0.0, 1.0, 0.0, 1.0], "b": [1.0, 0.0, 1.0, 0.0], "z": [0.1, 0.2, 0.3, 0.4]})
    assert component_sets(frame, ["a", "b", "z"]) == []


def test_a_blend_alone_has_no_other_factor_beside_it() -> None:
    assert component_sets(runs(0, 1), ["x1", "x2", "x3"]) == []


def test_runs_with_no_complete_setting_have_no_components() -> None:
    assert component_sets(runs(0, 1).assign(x1=np.nan), ["x1", "x2", "x3", "z"]) == []


def test_with_too_many_sets_to_search_only_all_the_columns_are_tried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mixture, "_MOST_SETS", 0)
    assert component_sets(runs(0, 100), ["x1", "x2", "x3", "z"]) == [["x1", "x2", "x3"]]
    assert component_sets(runs(0, 1), ["x1", "x2", "x3", "z"]) == []
