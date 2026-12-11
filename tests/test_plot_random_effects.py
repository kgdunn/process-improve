"""The design-quality plots of a split-plot design use ``X' V^-1 X``, as ``evaluate_design`` does (#1679).

A 2^3 in four whole plots of four runs, with the hard-to-change factor A set once per whole
plot. With the whole plots' variance equal to the run variance, A's coefficient is estimated
between the whole plots and has the larger variance; B and C, within them, keep theirs.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments.compare import compare_designs
from process_improve.experiments.evaluate import evaluate_design
from process_improve.experiments.visualization.plots.registry import create_plot
from process_improve.tool_spec import discover_tools, execute_tool_call

RATIO = {"WholePlot": 1.0}


def _split_plot() -> pd.DataFrame:
    """Return the 2^3, twice, in four whole plots: A is set once per whole plot, B and C within it."""
    rows = [
        {"A": a, "B": b, "C": c, "WholePlot": plot}
        for plot, (a, _) in enumerate(itertools.product((-1, 1), (0, 1)))
        for b, c in itertools.product((-1, 1), repeat=2)
    ]
    return pd.DataFrame(rows)


def _power_at(spec: object, sn_ratio: float) -> dict[str, float]:
    """Return each term's power at *sn_ratio* on a power curve."""
    found = {}
    for layer in spec.panels[0].layers:  # type: ignore[attr-defined]
        point = next(p for p in layer.data if p["sn_ratio"] == pytest.approx(sn_ratio))
        found.update(dict.fromkeys(layer.name.split(", "), point["power"]))
    return found


def test_the_power_curve_of_a_split_plot_design_is_the_power_evaluate_design_and_compare_designs_report() -> None:
    design = _split_plot()
    rows = design.to_dict("records")
    spec = create_plot("power_curve", design_data=rows, model="main_effects", random_effects=RATIO).to_spec()
    # A difference of one sigma is a coefficient of half a sigma.
    expected = evaluate_design(design, model="main_effects", metric="power", effect_size=0.5, random_effects=RATIO)
    assert _power_at(spec, 1.0) == pytest.approx(expected["power"], rel=1e-12)
    design.attrs["whole_plot_variance_ratio"] = 1.0
    compared = compare_designs({"split": design}, "main_effects", effect_size=0.5)
    assert _power_at(spec, 1.0)["A"] == pytest.approx(compared.values["split [n=16]"]["power_main"], rel=1e-12)
    independent = _power_at(create_plot("power_curve", design_data=rows, model="main_effects").to_spec(), 1.0)
    assert _power_at(spec, 1.0)["A"] < independent["A"], "the whole-plot factor is tested between the whole plots"
    assert _power_at(spec, 1.0)["B"] == pytest.approx(independent["B"]), "a subplot factor is tested within them"
    assert spec.metadata["random_effects"] == RATIO
    assert spec.metadata["n_terms"] == 4, "the whole plots are not a factor"


def test_a_ratio_of_zero_draws_the_curve_of_independent_runs() -> None:
    rows = _split_plot().to_dict("records")
    spec = create_plot("power_curve", design_data=rows, model="main_effects", random_effects={"WholePlot": 0.0})
    independent = create_plot("power_curve", design_data=rows, model="main_effects")
    assert spec.to_spec().panels[0].layers[0].data == independent.to_spec().panels[0].layers[0].data


def test_random_blocks_named_by_another_column_are_not_a_factor() -> None:
    design = _split_plot().rename(columns={"WholePlot": "Batch"})
    rows = design.to_dict("records")
    spec = create_plot("power_curve", design_data=rows, model="main_effects", random_effects={"Batch": 1.0}).to_spec()
    expected = evaluate_design(
        design, model="main_effects", metric="power", effect_size=0.5, random_effects={"Batch": 1.0}
    )
    assert spec.metadata["n_terms"] == 4
    assert _power_at(spec, 1.0) == pytest.approx(expected["power"], rel=1e-12)


def test_the_fds_curve_of_a_split_plot_design_is_evaluate_design_s() -> None:
    design = _split_plot()
    spec = create_plot(
        "fds_plot", design_data=design.to_dict("records"), model="main_effects", random_effects=RATIO, random_state=3
    ).to_spec()
    expected = evaluate_design(
        design,
        model="main_effects",
        metric="fds",
        n_samples=20_000,
        fds_resolution=101,
        random_state=3,
        random_effects=RATIO,
    )["fds"]["curve"]
    drawn = [point["spv"] for point in spec.panels[0].layers[0].data]
    np.testing.assert_allclose(drawn, expected["scaled_prediction_variance"], rtol=1e-12)
    assert spec.metadata["random_effects"] == RATIO


def test_the_prediction_variance_of_a_split_plot_design_uses_the_whole_plots() -> None:
    """At the corner A = B = 1 (C held at 0) the scaled variance is N x' (X' V^-1 X)^-1 x."""
    design = _split_plot()
    spec = create_plot(
        "prediction_variance", design_data=design.to_dict("records"), model="main_effects", random_effects=RATIO
    ).to_spec()
    X = np.column_stack([np.ones(len(design)), design[["A", "B", "C"]].to_numpy(float)])
    Z = np.eye(4)[design["WholePlot"]]
    information = X.T @ np.linalg.solve(np.eye(len(design)) + Z @ Z.T, X)
    corner = np.array([1.0, 1.0, 1.0, 0.0])
    expected = len(design) * corner @ np.linalg.solve(information, corner)
    assert spec.panels[0].layers[0].style["z_matrix"][-1][-1] == pytest.approx(expected, rel=1e-12)
    assert spec.metadata["random_effects"] == RATIO


@pytest.mark.parametrize(
    ("random_effects", "error", "match"),
    [
        (["WholePlot"], TypeError, "must map a column to a variance ratio"),
        ({"Plot": 1.0}, ValueError, "not a column of the design"),
        ({"WholePlot": -1.0}, ValueError, "at least 0"),
        ({"WholePlot": "1.0"}, ValueError, "at least 0"),
    ],
    ids=["not-a-mapping", "missing-column", "negative-ratio", "text-ratio"],
)
def test_a_bad_random_effects_is_refused(random_effects: object, error: type[Exception], match: str) -> None:
    rows = _split_plot().to_dict("records")
    with pytest.raises(error, match=match):
        create_plot("power_curve", design_data=rows, model="main_effects", random_effects=random_effects).to_spec()


def test_the_response_is_refused_as_a_random_effect() -> None:
    rows = _split_plot().assign(y=np.arange(16.0)).to_dict("records")
    with pytest.raises(ValueError, match="names the response 'y'"):
        create_plot("power_curve", design_data=rows, response_column="y", random_effects={"y": 1.0}).to_spec()


def test_a_run_with_no_group_label_is_refused_not_put_in_the_last_group() -> None:
    design = _split_plot()
    design.loc[0, "WholePlot"] = np.nan
    with pytest.raises(ValueError, match="'WholePlot' has runs with no group label"):
        create_plot("power_curve", design_data=design.to_dict("records"), random_effects=RATIO).to_spec()
    with pytest.raises(ValueError, match="no group label"):
        evaluate_design(design, model="main_effects", metric="power", random_effects=RATIO)


def test_the_power_curve_without_the_design_refuses_random_effects() -> None:
    summary = {"model_summary": {"n_obs": 16, "n_terms": 4}}
    with pytest.raises(ValueError, match="random_effects needs design_data"):
        create_plot("power_curve", analysis_results=summary, random_effects=RATIO).to_spec()


def test_the_visualize_doe_tool_passes_random_effects_to_the_plots_that_take_it() -> None:
    discover_tools()
    asked = {"design_data": _split_plot().to_dict("records"), "random_effects": RATIO, "backend": "plotly"}
    drawn = execute_tool_call("visualize_doe", {"plot_type": "power_curve", "model": "main_effects", **asked})
    assert "error" not in drawn
    assert drawn["data"]["metadata"]["random_effects"] == RATIO
    refused = execute_tool_call("visualize_doe", {"plot_type": "correlation_map", **asked})
    assert "random_effects" in refused["error"]
