"""Power with sigma known, and the copies of a design a test needs for a given power (#1679 item 10)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments.evaluate import evaluate_all, evaluate_design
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


@pytest.mark.parametrize("effect_size", [0.0, np.nan, np.inf])
def test_an_effect_size_no_copies_can_find_is_refused_in_a_note(effect_size: float) -> None:
    found = evaluate_design(_cube(), model="main_effects", metric="replicates_for_power", effect_size=effect_size)
    assert found["replicates_for_power"] is None
    assert "a finite number other than 0" in found["notes"]["replicates_for_power"]


def test_a_rank_deficient_design_gets_no_copies_and_says_why() -> None:
    found = evaluate_design(_cube(2), model="quadratic", metric="replicates_for_power", effect_size=1.0)
    assert found["replicates_for_power"] is None
    assert "rank-deficient" in found["notes"]["replicates_for_power"]


@pytest.mark.parametrize("target_power", [0.0, 0.05, 1.0, 1.5])
def test_a_target_power_not_above_alpha_and_below_one_is_refused(target_power: float) -> None:
    with pytest.raises(ValueError, match="target_power must lie above alpha"):
        evaluate_design(_cube(), metric="replicates_for_power", effect_size=1.0, target_power=target_power)


def test_sigma_known_must_be_a_bool() -> None:
    with pytest.raises(TypeError, match="sigma_known must be True or False"):
        evaluate_design(_cube(), metric="power", effect_size=1.0, sigma_known="no")


def test_a_term_is_tested_whole_on_the_residual_with_sigma_known_too() -> None:
    """The ANOVA tests a term whole on the residual, given sigma or not: a saturated model tests none whole."""
    runs = pd.DataFrame([(a, m) for a in (-1, 1) for m in ("x", "y", "z")], columns=["A", "M"])
    saturated = evaluate_design(
        runs, model="A * M", metric=["power", "replicates_for_power"], effect_size=2.0, sigma_known=True
    )
    assert set(saturated["power"]) == {"A", "M[S.x]", "M[S.y]", "A:M[S.x]", "A:M[S.y]"}
    assert "effect_power" not in saturated
    whole = saturated["replicates_for_power"]["terms"]["M"]
    assert whole["replicates"] == 2, "one copy leaves the F test no residual"
    stacked = pd.concat([runs] * 2, ignore_index=True)
    power = evaluate_design(stacked, model="A * M", metric="power", effect_size=2.0, sigma_known=True)
    assert whole["power"] == pytest.approx(power["effect_power"]["M"], rel=1e-9)


@pytest.mark.parametrize("sigma_known", [False, True])
def test_each_copy_of_a_blocked_design_is_run_in_blocks_of_its_own(sigma_known: bool) -> None:
    """A 2^4 in 8 blocks of 2: each copy's blocks cost the residual 8 degrees of freedom."""
    cube = _cube(4)
    signs = cube[["A", "B", "C", "D"]].to_numpy()
    keys = np.column_stack([signs[:, 0] * signs[:, 1], signs[:, 1] * signs[:, 2], signs[:, 2] * signs[:, 3]]) > 0
    design = cube.assign(Block=1 + keys @ np.array([1, 2, 4]))
    model = "A + B + C + D + Block"
    found = evaluate_design(
        design, model=model, metric="replicates_for_power", effect_size=0.53, sigma_known=sigma_known
    )["replicates_for_power"]["coefficients"]["A"]
    copies = found["replicates"]
    stacked = pd.concat([design.assign(Block=design.Block + 100 * i) for i in range(copies)], ignore_index=True)
    power = evaluate_design(stacked, model=model, metric="power", effect_size=0.53, sigma_known=sigma_known)
    assert found["power"] == pytest.approx(power["power"]["A"], rel=1e-9)
    assert copies == (2 if sigma_known else 3)


def test_the_copies_keep_the_designs_aliases() -> None:
    from process_improve.experiments import Factor, generate_design

    factors = [Factor(name=n, low=-1, high=1) for n in "ABCDEFGHIJK"]
    plackett_burman = generate_design(factors, design_type="plackett_burman").design
    found = evaluate_design(plackett_burman, model="main_effects", metric="replicates_for_power", effect_size=1.0)
    assert "inflates the residual error" in found["power_assumes"]
    known = evaluate_design(
        plackett_burman, model="main_effects", metric="replicates_for_power", effect_size=1.0, sigma_known=True
    )
    assert "inflates the residual error" not in known["power_assumes"]


def test_evaluate_all_passes_sigma_known_and_the_target_power_on() -> None:
    found = evaluate_all(_cube(), model="main_effects", effect_size=0.5, sigma_known=True, target_power=0.9)
    assert found["replicates_for_power"]["sigma_known"] is True
    assert found["replicates_for_power"]["target_power"] == 0.9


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
