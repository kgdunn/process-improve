"""The analysis of a design with two kinds of plot: subplots inside whole plots, or rows and columns (#1571).

A balanced split-split-plot experiment has a classical analysis of variance, by sums of squares
in three strata: whole plots, subplots within whole plots, and runs within subplots. REML gives
the same F ratios, degrees of freedom and variance components when no variance is estimated as
zero, so the fit here is checked against that analysis, worked from projections.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, analyze_experiment, generate_design

FOUR = [Factor(name=n, low=-1, high=1) for n in ("oven", "mix", "time", "speed")]


def balanced() -> pd.DataFrame:
    """Return 16 runs: A set for each of 4 whole plots, B for each of their 2 subplots, C for each run."""
    rows = [
        (w + 1, 2 * w + s + 1, a, b, c)
        for w, a in enumerate([-1, 1, -1, 1])
        for s, b in enumerate([-1, 1])
        for c in (-1, 1)
    ]
    frame = pd.DataFrame(rows, columns=["WholePlot", "SubPlot", "A", "B", "C"])
    rng = np.random.default_rng(3)
    plots = rng.normal(0, 2.0, 4)[frame["WholePlot"] - 1] + rng.normal(0, 1.5, 8)[frame["SubPlot"] - 1]
    return frame.assign(y=10 + 2 * frame["A"] + 1.5 * frame["B"] + frame["C"] + plots + rng.normal(0, 0.5, 16))


def projection(columns: np.ndarray) -> np.ndarray:
    return columns @ np.linalg.pinv(columns)


def classical(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return the split-split-plot analysis of variance of the main effects, from sums of squares."""
    y = frame["y"].to_numpy()
    whole_plots = projection(np.eye(4)[frame["WholePlot"] - 1])
    subplots = projection(np.eye(8)[frame["SubPlot"] - 1])
    mean = projection(np.ones((16, 1)))
    effect = {name: float(y @ projection(frame[[name]].to_numpy(dtype=float)) @ y) for name in "ABC"}
    error = {
        "WholePlot": (float(y @ (whole_plots - mean) @ y) - effect["A"]) / 2,
        "SubPlot": (float(y @ (subplots - whole_plots) @ y) - effect["B"]) / 3,
        "residual": (float(y @ (np.eye(16) - subplots) @ y) - effect["C"]) / 7,
    }
    f_ratio = {"A": effect["A"] / error["WholePlot"], "B": effect["B"] / error["SubPlot"]}
    f_ratio["C"] = effect["C"] / error["residual"]
    # E(MS): sigma2 + 2 sigma2_s + 4 sigma2_w, sigma2 + 2 sigma2_s, sigma2.
    variances = {
        "WholePlot": (error["WholePlot"] - error["SubPlot"]) / 4,
        "SubPlot": (error["SubPlot"] - error["residual"]) / 2,
        "residual": error["residual"],
    }
    return {"F": f_ratio, "variances": variances}


def term_tests(result: dict) -> dict[str, dict]:
    return {row["source"]: row for row in result["split_plot"]["tests"]}


@pytest.mark.parametrize("names", [None, ["WholePlot", "SubPlot"], ["SubPlot", "WholePlot"]])
def test_reml_is_the_classical_analysis_of_a_balanced_split_split_plot_experiment(names):
    frame = balanced()
    expected = classical(frame)
    assert min(expected["variances"].values()) > 0, "no variance on its boundary"
    result = analyze_experiment(
        frame, response_column="y", analysis_type="split_plot", model="main_effects", whole_plot=names
    )
    found = term_tests(result)
    assert set(found) == {"A", "B", "C"}, "the plot columns are not factors"
    strata = {"A": ("WholePlot", 2), "B": ("SubPlot", 3), "C": ("residual", 7)}
    for term, (stratum, df) in strata.items():
        assert found[term]["stratum"] == stratum
        assert found[term]["df_denominator"] == pytest.approx(df, abs=1e-6)
        assert found[term]["F"] == pytest.approx(expected["F"][term], rel=1e-6)
    assert result["split_plot"]["error_df"] == {"WholePlot": 2, "SubPlot": 3, "residual": 7}
    for name, variance in expected["variances"].items():
        assert result["split_plot"]["variance_components"][name] == pytest.approx(variance, rel=1e-5)


def responses(runs: pd.DataFrame, plots: tuple[str, str]) -> pd.Series:
    rng = np.random.default_rng(1)
    shared = rng.normal(0, 2.0, 99)[runs[plots[0]]] + rng.normal(0, 1.0, 99)[runs[plots[1]]]
    return 50 + 3 * runs["oven"] + 2 * runs["mix"] + runs["time"] + shared + rng.normal(0, 0.5, len(runs))


def design(crossed: bool) -> pd.DataFrame:
    result = generate_design(
        FOUR,
        budget=24,
        model_type="main_effects",
        hard_to_change=["mix"],
        very_hard_to_change=["oven"],
        crossed=crossed,
        random_state=1,
    )
    plots = ("Row", "Column") if crossed else ("WholePlot", "SubPlot")
    return result.design.assign(y=responses(result.design, plots))


@pytest.mark.parametrize(("crossed", "plots"), [(False, ("WholePlot", "SubPlot")), (True, ("Row", "Column"))])
def test_the_analysis_finds_the_plots_of_a_design_from_generate_design(crossed, plots):
    runs = design(crossed)
    found = analyze_experiment(runs, response_column="y", analysis_type="split_plot", model="main_effects")
    named = analyze_experiment(
        runs, response_column="y", analysis_type="split_plot", model="main_effects", whole_plot=list(plots)
    )
    assert set(term_tests(found)) == {"oven", "mix", "time", "speed"}
    assert {name: row["stratum"] for name, row in term_tests(found).items()} == {
        "oven": plots[0],
        "mix": plots[1],
        "time": "residual",
        "speed": "residual",
    }
    assert set(found["split_plot"]["variance_components"]) == {*plots, "residual"}
    for name, row in term_tests(named).items():
        assert term_tests(found)[name]["F"] == pytest.approx(row["F"])


def test_the_error_degrees_of_freedom_of_nested_plots_are_not_counted_twice():
    """Four whole plots, eight subplots, 24 runs: 4 - 2, then 8 - 4 - 1, then 24 - 8 - 2."""
    result = analyze_experiment(design(False), response_column="y", analysis_type="split_plot", model="main_effects")
    assert result["split_plot"]["error_df"] == {"WholePlot": 2, "SubPlot": 3, "residual": 14}


def test_the_error_degrees_of_freedom_of_crossed_plots():
    """Four rows and six columns: 4 - 2, then 6 - 2, then 24 - (4 + 6 - 1) - 2."""
    result = analyze_experiment(design(True), response_column="y", analysis_type="split_plot", model="main_effects")
    assert result["split_plot"]["error_df"] == {"Row": 2, "Column": 4, "residual": 13}


@pytest.mark.parametrize(
    ("crossed", "named"), [(False, "'WholePlot' and 'SubPlot' columns"), (True, "'Row' and 'Column' columns")]
)
def test_least_squares_on_a_design_with_two_kinds_of_plot_warns(crossed, named):
    with pytest.warns(UserWarning, match=f"grouped into whole plots by the {named}, but"):
        result = analyze_experiment(design(crossed), response_column="y", analysis_type="anova", model="main_effects")
    sources = [row["source"] for row in result["anova_table"]]
    assert sources == ["oven", "mix", "time", "speed", "Residual"], "the plot columns are not factors"


def test_a_subplot_column_that_is_not_inside_the_whole_plots_is_a_factor():
    frame = balanced().assign(SubPlot=lambda runs: runs["B"])
    result = analyze_experiment(frame.drop(columns="B"), response_column="y", analysis_type="split_plot")
    assert "SubPlot" in term_tests(result)
    assert set(result["split_plot"]["variance_components"]) == {"whole_plot", "residual", "eta"}


def factorial_with(names: tuple[str, str, str]) -> pd.DataFrame:
    result = generate_design(
        [Factor(name=n, low=-1, high=1) for n in names], design_type="full_factorial", n_center_points=0
    )
    runs = result.design
    rng = np.random.default_rng(0)
    return runs.assign(y=runs[names[0]] + 2 * runs[names[1]] + rng.normal(0, 0.1, len(runs)))


def test_factors_named_row_and_column_stay_factors():
    """No other column changes only with Row, so these are not the plots of a strip-plot design."""
    runs = factorial_with(("Row", "Column", "A"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = analyze_experiment(runs, response_column="y", analysis_type="coefficients", model="main_effects")
    assert [row["term"] for row in result["coefficients"]] == ["Intercept", "Row", "Column", "A"]


def test_rows_with_a_factor_of_their_own_and_columns_without_one_stay_factors():
    runs = factorial_with(("Row", "Column", "A")).assign(B=lambda frame: -frame["Row"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(ValueError, match="needs each run's whole plot"):
            analyze_experiment(runs, response_column="y", analysis_type="split_plot", model="main_effects")
