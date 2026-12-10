"""The power with sigma known in ``compare_designs``, the power curve and the outputs that record it (#1679, item 10).

``evaluate_design(sigma_known=True)`` tests each coefficient on the normal; the comparison of designs and the
power curve take the same option, and each output says which test its powers are of.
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
from tests.test_evaluate_power_sigma_known import _two_sided_power


def _cube(k: int) -> pd.DataFrame:
    return pd.DataFrame(list(itertools.product((-1, 1), repeat=k)), columns=list("ABC")[:k])


def _half() -> pd.DataFrame:
    """Return the 2^(3-1) fraction C = AB: four runs, which a main-effects model saturates."""
    cube = _cube(3)
    return cube[cube["A"] * cube["B"] == cube["C"]].reset_index(drop=True)


@pytest.mark.parametrize("sigma_known", [False, True])
def test_the_comparison_s_power_is_the_t_test_or_with_sigma_known_the_z_test(sigma_known: bool) -> None:
    """A coefficient of 0.5 sigma in a 2^3: a noncentrality of 0.5 sqrt(8), on 4 error df or infinitely many."""
    found = compare_designs({"cube": _cube(3)}, "main_effects", effect_size=0.5, sigma_known=sigma_known)
    expected = _two_sided_power(0.5 * np.sqrt(8), np.inf if sigma_known else 4)
    assert found.values["cube [n=8]"]["power_main"] == pytest.approx(expected, rel=1e-9)
    evaluated = evaluate_design(
        _cube(3), model="main_effects", metric="power", effect_size=0.5, sigma_known=sigma_known
    )
    assert found.values["cube [n=8]"]["power_main"] == pytest.approx(evaluated["power"]["A"], rel=1e-12)
    assert found.sigma_known is sigma_known
    assert found.to_dict()["sigma_known"] is sigma_known


def test_a_saturated_design_has_a_power_in_the_comparison_only_with_sigma_known() -> None:
    unknown = compare_designs({"half": _half()}, "main_effects")
    assert unknown.values["half [n=4]"]["power_main"] is None
    assert any("sigma_known" in note for note in unknown.notes["half [n=4]"]), "the note names what would give one"
    known = compare_designs({"half": _half()}, "main_effects", sigma_known=True)
    assert known.values["half [n=4]"]["power_main"] == pytest.approx(_two_sided_power(2.0, np.inf), rel=1e-9)
    assert not any("degrees of freedom" in note for note in known.notes["half [n=4]"])


def test_the_comparison_refuses_a_sigma_known_that_is_not_a_bool() -> None:
    with pytest.raises(TypeError, match="sigma_known must be True or False"):
        compare_designs({"cube": _cube(3)}, "main_effects", sigma_known="yes")  # type: ignore[arg-type]


def test_the_compare_designs_tool_takes_sigma_known() -> None:
    discover_tools()
    rows = _half().to_dict("records")
    found = execute_tool_call(
        "compare_designs", {"designs": {"half": rows}, "model": "main_effects", "sigma_known": True}
    )
    assert found["sigma_known"] is True
    assert found["values"]["half [n=4]"]["power_main"] == pytest.approx(_two_sided_power(2.0, np.inf), rel=1e-9)


def test_the_power_curve_of_a_saturated_design_is_drawn_with_sigma_known() -> None:
    """Draw the curve of a 2^2 with its interaction, which leaves no residual, on the z test.

    Each coefficient's variance is sigma^2 / 4, so at delta / sigma = 2 the z test's noncentrality is 2.
    """
    rows = _cube(2).to_dict("records")
    with pytest.raises(ValueError, match="sigma_known=True"):
        create_plot("power_curve", design_data=rows, model="interactions").to_spec()
    spec = create_plot("power_curve", design_data=rows, model="interactions", sigma_known=True).to_spec()
    assert spec.metadata["sigma_known"] is True
    assert spec.metadata["residual_df"] == 0
    assert "sigma known" in spec.panels[0].title
    point = next(p for p in spec.panels[0].layers[0].data if p["sn_ratio"] == pytest.approx(2.0))
    assert point["power"] == pytest.approx(_two_sided_power(2.0, np.inf), rel=1e-9)


def test_the_power_curve_with_sigma_unknown_keeps_the_t_test() -> None:
    spec = create_plot("power_curve", design_data=_cube(3).to_dict("records"), model="main_effects").to_spec()
    assert spec.metadata["sigma_known"] is False
    assert "residual df=4" in spec.panels[0].title
    point = next(p for p in spec.panels[0].layers[0].data if p["sn_ratio"] == pytest.approx(1.0))
    assert point["power"] == pytest.approx(_two_sided_power(0.5 * np.sqrt(8), 4), rel=1e-9)


def test_the_power_curve_refuses_a_sigma_known_that_is_not_a_bool() -> None:
    with pytest.raises(TypeError, match="sigma_known must be True or False"):
        create_plot("power_curve", design_data=_cube(2).to_dict("records"), sigma_known="yes")


def test_the_visualize_doe_tool_passes_sigma_known_to_the_power_curve_only() -> None:
    discover_tools()
    rows = _cube(2).to_dict("records")
    asked = {"design_data": rows, "model": "interactions", "sigma_known": True, "backend": "plotly"}
    drawn = execute_tool_call("visualize_doe", {"plot_type": "power_curve", **asked})
    assert "error" not in drawn
    assert drawn["data"]["metadata"]["sigma_known"] is True
    refused = execute_tool_call("visualize_doe", {"plot_type": "fds_plot", **asked})
    assert "sigma_known" in refused["error"]


@pytest.mark.parametrize("sigma_known", [False, True])
def test_the_power_outputs_say_which_test_they_used(sigma_known: bool) -> None:
    found = evaluate_design(
        _cube(3),
        model="main_effects",
        metric=["power", "screening_power", "replicates_for_power"],
        effect_size=0.5,
        sigma_known=sigma_known,
    )
    assert found["power_sigma_known"] is sigma_known
    assert found["screening_power"]["sigma_known"] is sigma_known
    assert found["replicates_for_power"]["sigma_known"] is sigma_known


def test_the_power_curve_refuses_fewer_runs_than_terms_even_with_sigma_known() -> None:
    """A known sigma replaces the residual, but no fit has more terms than runs."""
    with pytest.raises(ValueError, match="6 terms for 4 runs"):
        create_plot(
            "power_curve", analysis_results={"model_summary": {"n_obs": 4, "n_terms": 6}}, sigma_known=True
        ).to_spec()


@pytest.mark.parametrize(
    ("design", "note"),
    [(_half(), "saturated"), (_cube(3).iloc[[0, 1, 2]], "rank-deficient")],
    ids=["saturated", "rank-deficient"],
)
def test_a_power_not_computed_still_says_which_test_was_asked(design: pd.DataFrame, note: str) -> None:
    found = evaluate_design(design, model="main_effects", metric="power", effect_size=0.5, sigma_known=np.False_)
    assert found["power"] is None
    assert note in found["notes"]["power"]
    assert found["power_sigma_known"] is False, "a bool, as JSON writes it, whatever bool was given"
