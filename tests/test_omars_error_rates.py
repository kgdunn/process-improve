"""How often the staged analysis finds a second-order effect that is not there (#1598)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import analyze_omars
from process_improve.experiments import omars as omars_module
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call

#: One run of each mirror pair of a 17-run definitive screening design of six factors: six
#: columns of a conference matrix of order 8. The design is these, their mirror images, and a center run.
_HALF = np.array(
    [
        [-1, 0, 1, 1, -1, 1],
        [1, 1, 0, -1, -1, 1],
        [1, -1, 1, -1, 1, 1],
        [1, -1, -1, 1, -1, 1],
        [1, -1, 1, 1, 0, -1],
        [-1, -1, -1, 0, 1, 1],
        [-1, -1, 1, -1, -1, 0],
        [0, -1, -1, -1, -1, -1],
    ]
)
DESIGN = pd.DataFrame(np.vstack((_HALF, -_HALF, np.zeros((1, 6)))), columns=list("ABCDEF"))
#: Its error degrees of freedom, and the degrees of freedom of its second-order space.
ERROR_DF, SECOND_ORDER_DF = 2, 8
LEVELS = (0.05, 0.10, 0.20)
#: The tests that read the 4,000 analyses run on one worker, so the analyses are run once.
_ONE_WORKER = pytest.mark.xdist_group("omars_analyses_of_noise")


def _fraction(p_values: np.ndarray, level: float) -> float:
    return float(np.mean(p_values <= level))


def _within(fraction: float, level: float, n: int, slack: float = 0.0) -> bool:
    """Say whether a fraction of ``n`` decisions is within 3.5 standard errors of ``level`` (and ``slack``)."""
    return abs(fraction - level) <= 3.5 * np.sqrt(level * (1 - level) / n) + slack


@pytest.fixture(scope="module")
def analyses_of_noise() -> pd.DataFrame:
    """Return the gate's two p-values, and the main effects found, in 4,000 analyses of pure noise."""
    rng = np.random.default_rng(1598)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the design has the structure the analysis needs
        for _ in range(4_000):
            y = rng.standard_normal(len(DESIGN))
            found = {
                kind: analyze_omars(DESIGN, y, second_order_p_values=kind, max_subset_terms=0)
                for kind in ("f", "simulated")
            }
            rows.append(
                {
                    "f": found["f"].second_order_overall_p_value,
                    "simulated": found["simulated"].second_order_overall_p_value,
                    "main_effects_found": len(found["f"].active_main_effects),
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.slow
@_ONE_WORKER
@pytest.mark.parametrize("level", LEVELS)
def test_the_simulated_p_value_rejects_pure_noise_at_its_level(analyses_of_noise: pd.DataFrame, level: float) -> None:
    fraction = _fraction(analyses_of_noise["simulated"], level)
    assert _within(fraction, level, len(analyses_of_noise), slack=0.003)  # the slack: the null is a sample too


@pytest.mark.slow
@_ONE_WORKER
@pytest.mark.parametrize(("level", "rate"), [(0.05, 0.109), (0.10, 0.169), (0.20, 0.275)])
def test_the_f_test_rejects_pure_noise_more_often_than_its_level(
    analyses_of_noise: pd.DataFrame, level: float, rate: float
) -> None:
    """The rates the documentation gives, from two million analyses of the pieces."""
    assert _within(_fraction(analyses_of_noise["f"], level), rate, len(analyses_of_noise))


@pytest.mark.slow
@_ONE_WORKER
@pytest.mark.parametrize("level", LEVELS)
def test_the_f_test_holds_its_level_when_no_main_effect_was_found_by_chance(
    analyses_of_noise: pd.DataFrame, level: float
) -> None:
    """Given that every main effect was pooled, the pooled sum of squares is the error it is taken for."""
    clean = analyses_of_noise[analyses_of_noise["main_effects_found"] == 0]
    assert len(clean) > 3_000
    assert _within(_fraction(clean["f"], level), level, len(clean))
    by_chance = analyses_of_noise[analyses_of_noise["main_effects_found"] > 0]
    assert _fraction(by_chance["f"], level) > 3 * level  # the whole excess is here


@pytest.mark.slow
def test_the_search_adds_a_term_to_the_one_that_is_there_at_its_level() -> None:
    """One large square and noise: the test that follows it holds its level, so a second term is that rare."""
    rng = np.random.default_rng(15980)
    n, level, added = 1_500, 0.20, {"f": 0, "simulated": 0}
    for _ in range(n):
        y = 40 * DESIGN["A"] ** 2 + rng.standard_normal(len(DESIGN))
        for kind in added:
            found = analyze_omars(DESIGN, y, alpha_second_subset=level, second_order_p_values=kind, max_subset_terms=2)
            terms = found.active_quadratics + found.active_interactions
            assert "A^2" in terms
            added[kind] += len(terms) > 1
    assert _within(added["simulated"] / n, level, n, slack=0.003)
    assert added["f"] / n > level + 0.04


def test_the_null_of_no_tested_main_effect_is_uniform() -> None:
    """With nothing to pool, the F-test is exact, and its p-values in analyses of noise are uniform."""
    null = omars_module._noise_p_values(ERROR_DF, 0, 0.05, SECOND_ORDER_DF)
    assert len(null) == omars_module._NULL_DRAWS
    assert np.allclose(np.quantile(null, LEVELS), LEVELS, atol=0.004)


@pytest.mark.parametrize("alpha_main", [0.05, 0.20])
def test_the_null_with_tested_main_effects_has_small_p_values_too_often(alpha_main: float) -> None:
    null = omars_module._noise_p_values(ERROR_DF, 6, alpha_main, SECOND_ORDER_DF)
    fractions = np.searchsorted(null, LEVELS, side="right") / len(null)
    assert (fractions > np.array(LEVELS) * 1.3).all()
    documented = {0.05: (0.109, 0.169, 0.275), 0.20: (0.220, 0.314, 0.441)}[alpha_main]
    assert np.allclose(fractions, documented, atol=0.006)


def _response(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.asarray(3 * DESIGN["A"] + 2 * DESIGN["B"] * DESIGN["C"] + rng.standard_normal(len(DESIGN)))


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_a_simulated_p_value_is_never_below_the_f_one(seed: int) -> None:
    y = _response(seed)
    f, simulated = (analyze_omars(DESIGN, y, second_order_p_values=kind) for kind in ("f", "simulated"))
    assert f.details["second_order_p_values"] == "f"
    assert simulated.details["second_order_p_values"] == "simulated"
    assert simulated.second_order_overall_p_value >= f.second_order_overall_p_value
    assert simulated.main_effect_p_values == f.main_effect_p_values
    assert (simulated.updated_error_df, simulated.updated_rmse) == (f.updated_error_df, f.updated_rmse)
    again = analyze_omars(DESIGN, y, second_order_p_values="simulated")
    assert again == simulated  # the null is seeded by the degrees of freedom


def test_the_default_is_the_f_distribution() -> None:
    y = _response(1)
    assert analyze_omars(DESIGN, y) == analyze_omars(DESIGN, y, second_order_p_values="f")


def test_with_every_main_effect_forced_nothing_is_pooled_and_the_two_agree() -> None:
    """A forced main effect is never pooled, so the F-test is exact and the simulation says the same."""
    y = np.random.default_rng(5).standard_normal(len(DESIGN))
    f, simulated = (
        analyze_omars(DESIGN, y, force_main_effects=list("ABCDEF"), second_order_p_values=kind, max_subset_terms=0)
        for kind in ("f", "simulated")
    )
    assert f.updated_error_df == ERROR_DF
    assert simulated.second_order_overall_p_value == pytest.approx(f.second_order_overall_p_value, abs=0.004)


def test_an_unknown_kind_of_p_value_is_refused() -> None:
    with pytest.raises(ValueError, match=r"second_order_p_values must be one of \('f', 'simulated'\), got 'exact'"):
        analyze_omars(DESIGN, _response(1), second_order_p_values="exact")


def test_the_tool_takes_the_kind_of_p_value() -> None:
    rows = DESIGN.assign(y=_response(2)).to_dict("records")
    f, simulated = (
        execute_tool_call(
            "analyze_omars", {"design_matrix": rows, "response_column": "y", "second_order_p_values": kind}
        )
        for kind in ("f", "simulated")
    )
    assert (f["details"]["second_order_p_values"], simulated["details"]["second_order_p_values"]) == ("f", "simulated")
    assert simulated["second_order_overall_p_value"] >= f["second_order_overall_p_value"]
    with pytest.raises(ToolInputInvalidError, match="second_order_p_values"):
        execute_tool_call(
            "analyze_omars", {"design_matrix": rows, "response_column": "y", "second_order_p_values": "exact"}
        )
