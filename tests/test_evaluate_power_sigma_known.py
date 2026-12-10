"""Power with sigma known, and the copies of a design a test needs for a given power (#1679 item 10)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments.evaluate import evaluate_design
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import discover_tools, execute_tool_call


def _cube(k: int = 3) -> pd.DataFrame:
    return pd.DataFrame(list(itertools.product((-1, 1), repeat=k)), columns=list("ABCDEFG"[:k]))


def _two_sided_power(noncentrality: float, df: float, alpha: float = 0.05) -> float:
    """Power of a two-sided t test (a z test when *df* is infinite), from the noncentral t or the normal."""
    if np.isinf(df):
        z = stats.norm.ppf(1 - alpha / 2)
        return float(stats.norm.cdf(noncentrality - z) + stats.norm.cdf(-noncentrality - z))
    t = stats.t.ppf(1 - alpha / 2, df)
    return float(1 - stats.nct.cdf(t, df, noncentrality) + stats.nct.cdf(-t, df, noncentrality))


@pytest.mark.parametrize("sigma_known", [False, True])
def test_power_is_the_t_test_or_with_sigma_known_the_z_test(sigma_known: bool) -> None:
    """A coefficient of 0.5 sigma in a 2^3: a noncentrality of 0.5 sqrt(8), on 4 error df or infinitely many."""
    found = evaluate_design(_cube(), model="main_effects", metric="power", effect_size=0.5, sigma_known=sigma_known)
    expected = _two_sided_power(0.5 * np.sqrt(8), np.inf if sigma_known else 4)
    assert found["power"]["A"] == pytest.approx(expected, rel=1e-9)


def test_a_saturated_design_has_a_power_only_with_sigma_known() -> None:
    unknown = evaluate_design(_cube(), model="A * B * C", metric="power", effect_size=1.0)
    assert unknown["power"] is None
    assert "sigma_known" in unknown["notes"]["power"]
    known = evaluate_design(_cube(), model="A * B * C", metric="power", effect_size=1.0, sigma_known=True)
    assert known["power"]["A:B:C"] == pytest.approx(_two_sided_power(np.sqrt(8), np.inf), rel=1e-9)


@pytest.mark.parametrize("sigma_known", [False, True])
def test_the_copies_are_the_fewest_whose_stacked_design_reaches_the_target(sigma_known: bool) -> None:
    """Checked against the power of the design stacked that many times, and one copy fewer."""
    design = _cube()
    found = evaluate_design(
        design, model="main_effects", metric="replicates_for_power", effect_size=0.5, sigma_known=sigma_known
    )["replicates_for_power"]
    copies = found["coefficients"]["A"]
    assert copies["replicates"] == (4 if sigma_known else 5)
    assert copies["runs"] == 8 * copies["replicates"]

    def stacked_power(m: int) -> float:
        stacked = pd.concat([design] * m, ignore_index=True)
        power = evaluate_design(stacked, model="main_effects", metric="power", effect_size=0.5, sigma_known=sigma_known)
        return power["power"]["A"]

    assert copies["power"] == pytest.approx(stacked_power(copies["replicates"]), rel=1e-9)
    assert copies["power"] >= 0.8 > stacked_power(copies["replicates"] - 1)
    assert found["target_power"] == 0.8
    assert found["sigma_known"] is sigma_known


def test_a_saturated_design_needs_a_second_copy_for_an_error_estimate() -> None:
    found = evaluate_design(_cube(), model="A * B * C", metric="replicates_for_power", effect_size=1.0)
    assert found["replicates_for_power"]["coefficients"]["A:B:C"]["replicates"] == 2


def test_the_target_power_and_sigma_set_the_copies() -> None:
    """At sigma = 2 a coefficient of 1 is half a sigma; a target of 0.95 needs more copies than 0.8."""
    at_half_sigma = evaluate_design(
        _cube(), model="main_effects", metric="replicates_for_power", effect_size=1.0, sigma=2.0
    )["replicates_for_power"]
    assert at_half_sigma["coefficients"]["A"]["replicates"] == 5
    strict = evaluate_design(
        _cube(), model="main_effects", metric="replicates_for_power", effect_size=0.5, target_power=0.95
    )["replicates_for_power"]
    assert strict["coefficients"]["A"]["replicates"] == 7
    assert strict["coefficients"]["A"]["power"] >= 0.95


def test_a_categorical_factor_is_also_counted_whole() -> None:
    runs = pd.DataFrame([(a, m) for a in (-1, 1) for m in ("x", "y", "z")], columns=["A", "M"])
    found = evaluate_design(runs, model="main_effects", metric="replicates_for_power", effect_size=1.0)
    whole = found["replicates_for_power"]["terms"]["M"]
    stacked = pd.concat([runs] * whole["replicates"], ignore_index=True)
    power = evaluate_design(stacked, model="main_effects", metric="power", effect_size=1.0)
    assert whole["power"] == pytest.approx(power["effect_power"]["M"], rel=1e-9)


def test_no_effect_size_and_an_effect_out_of_reach_say_so() -> None:
    no_size = evaluate_design(_cube(), model="main_effects", metric="replicates_for_power")
    assert no_size["replicates_for_power"] is None
    assert "effect_size" in no_size["notes"]["replicates_for_power"]
    tiny = evaluate_design(_cube(), model="main_effects", metric="replicates_for_power", effect_size=0.001)
    assert tiny["replicates_for_power"]["coefficients"]["A"] == {"replicates": None, "runs": None, "power": None}
    assert tiny["notes"]["replicates_for_power"].startswith("A, B, C: no power of 0.8 in 1000 copies")


@pytest.mark.parametrize("target_power", [0.0, 1.0, 1.5])
def test_a_target_power_outside_zero_and_one_is_refused(target_power: float) -> None:
    with pytest.raises(ValueError, match="target_power"):
        evaluate_design(_cube(), metric="replicates_for_power", effect_size=1.0, target_power=target_power)


def test_screening_power_reads_the_normal_with_sigma_known() -> None:
    """Hypothesis 1 tests a factor beside the constant: in a 2^3 its coefficient's variance is sigma^2 / 8."""
    found = evaluate_design(_cube(), metric="screening_power", effect_size=1.0, sigma_known=True)
    linear = next(h for h in found["screening_power"]["hypotheses"] if h["hypothesis"] == 1)
    assert linear["average_power"][0] == pytest.approx(_two_sided_power(np.sqrt(8), np.inf), rel=1e-9)


def test_the_tool_takes_sigma_known_and_the_target_power() -> None:
    discover_tools()
    rows = _cube().to_dict(orient="records")
    found = execute_tool_call(
        "evaluate_design",
        {
            "design_matrix": rows,
            "model": "main_effects",
            "metric": "replicates_for_power",
            "effect_size": 0.5,
            "sigma_known": True,
            "target_power": 0.8,
        },
    )
    assert found["replicates_for_power"]["coefficients"]["A"]["runs"] == 32
    with pytest.raises(ToolInputInvalidError, match="target_power"):
        execute_tool_call(
            "evaluate_design", {"design_matrix": rows, "metric": "replicates_for_power", "target_power": 1}
        )
