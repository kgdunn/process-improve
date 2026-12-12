"""analyze_omars on a design that leaves no degrees of freedom for error: the main effects are judged by their size.

The procedure is that of Jones and Nachtsheim (2017, Section 3.2), with a test that no main effect is
active, a simulated reference for the test that every main effect is active, and tests of each main
effect against the second-order space. These tests check each step against a plain computation, the
levels the module's documentation states, and the cases at the edge: nothing active, everything
active, an exact fit, no second-order space.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import Factor, analyze_omars, generate_design
from process_improve.experiments import omars as staged
from process_improve.experiments.designs_response_surface import dsd_conference_order

ALPHA = 0.05


def _design(n_factors: int) -> pd.DataFrame:
    """Return the minimal definitive screening design of ``n_factors`` factors with one center run: ``2 m + 1`` runs."""
    factors = [Factor(name=name, low=-1, high=1) for name in "ABCDEFGHIJ"[:n_factors]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the warning that the design leaves no degrees of freedom for error
        budget = 2 * dsd_conference_order(n_factors) + 1
        design = generate_design(factors, design_type="dsd", n_center_points=1, budget=budget)
    return pd.DataFrame(design.design)[[f.name for f in factors]].reset_index(drop=True)


def _coordinates(design: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return each second-order term of the design in an orthonormal basis of the second-order space, and the basis."""
    coded = design.to_numpy(dtype=float)
    terms = np.column_stack(
        [coded[:, i] * coded[:, j] for i in range(coded.shape[1]) for j in range(i, coded.shape[1])]
    )
    beside = np.column_stack([np.ones(len(coded)), coded])
    cleared = terms - beside @ np.linalg.lstsq(beside, terms, rcond=None)[0]
    basis = staged._basis(cleared, 1e-8)
    return (basis.T @ cleared).T, basis


@pytest.fixture(scope="module")
def thirteen_runs() -> pd.DataFrame:
    return _design(6)


def _response(design: pd.DataFrame, effects: dict[str, float], seed: int, sigma: float = 1.0) -> np.ndarray:
    """Return a response with the named effects (``"A"``, ``"A:B"`` or ``"A^2"``) and noise of sd ``sigma``."""
    y = np.random.default_rng(seed).normal(0, sigma, len(design))
    for term, size in effects.items():
        first, _, second = term.replace("^2", ":").partition(":")
        y = y + size * design[first].to_numpy() * design[second or first].to_numpy() ** (1 if ":" in term else 0)
    return y


# ---------------------------------------------------------------------------
# What the analysis returns
# ---------------------------------------------------------------------------


def test_the_active_main_effects_and_an_interaction_are_found(thirteen_runs: pd.DataFrame) -> None:
    y = _response(thirteen_runs, {"A": 6, "C": -4, "A:C": 5}, seed=1)
    result = analyze_omars(thirteen_runs, y, interaction_heredity="strong", quadratic_heredity="strong")
    assert result.success
    assert result.initial_error_df == 0
    assert math.isnan(result.initial_rmse)
    assert result.active_main_effects == ["A", "C"]
    assert result.details["found_by_size"] == ["A", "C"]
    assert result.details["found_against_second_order"] == []  # the interaction makes that error estimate too large
    assert result.updated_error_df == 4  # the four main effects that are not active
    assert result.active_interactions == ["A:C"]
    assert result.active_quadratics == []


def test_a_main_effect_at_or_below_the_level_is_active(thirteen_runs: pd.DataFrame) -> None:
    """Its p-value is the one against the second-order space, corrected, and not below the test of none active."""
    result = analyze_omars(thirteen_runs, _response(thirteen_runs, {"A": 6, "C": -4}, seed=1))
    p_values = result.main_effect_p_values
    assert result.active_main_effects == ["A", "C"] == result.details["found_against_second_order"]
    assert all((p_values[name] <= ALPHA) == (name in ("A", "C")) for name in thirteen_runs.columns)
    assert min(p_values.values()) >= result.details["no_main_effect_p_value"]


def test_the_p_values_are_holm_s_against_the_second_order_space(thirteen_runs: pd.DataFrame) -> None:
    y = _response(thirteen_runs, {"A": 6, "C": -4}, seed=1)
    result = analyze_omars(thirteen_runs, y)
    terms, basis = _coordinates(thirteen_runs)
    coded = thirteen_runs.to_numpy(dtype=float)
    squares = (coded.T @ y) ** 2 / (coded**2).sum(axis=0)
    mean_square = float(((basis.T @ y) ** 2).sum()) / 6
    raw = np.sort(stats.f.sf(squares / mean_square, 1, 6))
    holm = np.minimum(1, 2 * np.maximum.accumulate(raw * np.arange(6, 0, -1)))  # doubled: the tests run at half
    expected = np.maximum(holm, result.details["no_main_effect_p_value"])
    assert sorted(result.main_effect_p_values.values()) == pytest.approx(expected, abs=1e-6)
    assert terms.shape == (21, 6)


def test_pure_noise_gives_no_main_effect(thirteen_runs: pd.DataFrame) -> None:
    result = analyze_omars(thirteen_runs, _response(thirteen_runs, {}, seed=3))
    assert result.success
    assert result.active_main_effects == []
    assert result.details["no_main_effect_p_value"] > ALPHA
    assert "found_by_size" not in result.details
    assert "every_main_effect_p_value" not in result.details
    assert result.updated_error_df == 6  # every main effect is the error of the second-order tests


def test_every_main_effect_active_leaves_the_second_order_terms_untested(thirteen_runs: pd.DataFrame) -> None:
    """Six main effects of one size: their size cannot tell them from noise, the second-order space can."""
    result = analyze_omars(thirteen_runs, _response(thirteen_runs, dict.fromkeys("ABCDEF", 3.0), seed=6))
    assert result.active_main_effects == list("ABCDEF")
    assert result.details["found_by_size"] == ["A"]
    assert sorted(result.details["found_against_second_order"]) == list("ABCDEF")
    assert result.details["second_order"] == (
        "not tested: every main effect is active, so there is no estimate of the error"
    )
    assert result.updated_error_df == 0
    assert math.isnan(result.updated_rmse)
    assert math.isnan(result.second_order_overall_p_value)


def test_every_main_effect_active_beside_an_interaction(thirteen_runs: pd.DataFrame) -> None:
    """Forward selection takes the interaction out of the error the smallest main effect is tested against."""
    effects = {"A": 3.68, "B": 4.02, "C": 3.02, "D": 3.0, "E": 3.55, "F": 4.63, "A:B": 4.0}
    result = analyze_omars(thirteen_runs, _response(thirteen_runs, effects, seed=0))
    assert result.details["found_by_size"] == ["B"]  # six of one size: their size says nothing
    assert result.details["found_against_second_order"] == []  # the interaction is in that error estimate
    assert result.details["every_main_effect_p_value"] <= ALPHA
    assert result.active_main_effects == list("ABCDEF")


def test_large_second_order_effects_can_hide_every_main_effect(thirteen_runs: pd.DataFrame) -> None:
    """Six main effects of one size beside larger second-order effects: no test here can find them."""
    effects = {**dict.fromkeys("ABCDEF", 10.0), "A:B": 30.0, "C^2": 30.0}
    result = analyze_omars(thirteen_runs, _response(thirteen_runs, effects, seed=6))
    assert result.active_main_effects == []
    assert result.details["no_main_effect_p_value"] > ALPHA


def test_an_exact_fit_of_one_main_effect(thirteen_runs: pd.DataFrame) -> None:
    """Rounding error in the other main effects is not read as a very small error."""
    result = analyze_omars(thirteen_runs, 3.0 * thirteen_runs["A"].to_numpy())
    assert result.active_main_effects == ["A"] == result.details["found_by_size"]
    assert result.main_effect_p_values == {"A": 0.0, **dict.fromkeys("BCDEF", 1.0)}
    assert "every_main_effect_p_value" not in result.details  # nothing is left of the second-order space
    assert result.details["second_order"] == (
        "not tested: the inactive main effects do not vary, so there is no estimate of the error"
    )


def test_a_constant_response_has_nothing_active(thirteen_runs: pd.DataFrame) -> None:
    result = analyze_omars(thirteen_runs, np.full(13, 7.0))
    assert result.success
    assert result.active_main_effects == []
    assert result.details["no_main_effect_p_value"] == 1.0
    assert set(result.main_effect_p_values.values()) == {1.0}


def test_a_forced_main_effect_and_main_effects_only(thirteen_runs: pd.DataFrame) -> None:
    y = _response(thirteen_runs, {"A": 6}, seed=1)
    result = analyze_omars(thirteen_runs, y, force_main_effects=["D"], second_order=False)
    assert result.active_main_effects == ["A", "D"]
    assert result.forced_main_effects == ["D"]
    assert result.updated_error_df == 0
    assert math.isnan(result.updated_rmse)


def test_no_second_order_term_left_to_select(thirteen_runs: pd.DataFrame) -> None:
    """Every term dropped: the test that every main effect is active has no forward selection to run."""
    names = list(thirteen_runs.columns)
    every = [f"{a}^2" for a in names] + [f"{a}:{b}" for i, a in enumerate(names) for b in names[i + 1 :]]
    result = analyze_omars(thirteen_runs, _response(thirteen_runs, {"A": 6, "C": -4}, seed=1), effects_to_drop=every)
    assert result.active_main_effects == ["A", "C"]
    assert "every_main_effect_p_value" not in result.details
    assert result.active_interactions == result.active_quadratics == []


def test_simulated_second_order_p_values_are_refused(thirteen_runs: pd.DataFrame) -> None:
    result = analyze_omars(thirteen_runs, _response(thirteen_runs, {"A": 6}, seed=1), second_order_p_values="simulated")
    assert not result.success
    assert result.details["reason"] == (
        "full second-order model leaves no error degrees of freedom, which second_order_p_values='simulated' needs"
    )


def test_one_factor_is_refused() -> None:
    """Three runs of one factor: the mean, the main effect and the square take every degree of freedom."""
    result = analyze_omars(pd.DataFrame({"A": [-1.0, 0.0, 1.0]}), np.array([1.0, 2.0, 4.0]))
    assert not result.success
    assert result.details["reason"] == "full second-order model leaves no error degrees of freedom"


def test_a_two_level_factorial_of_two_factors() -> None:
    """Four runs: one degree of freedom of second-order space, so no forward selection and no term to select."""
    design = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "B": [-1.0, -1.0, 1.0, 1.0]})
    result = analyze_omars(design, np.array([1.0, 9.0, 1.2, 9.1]))
    assert result.success
    assert result.initial_error_df == 0
    assert result.details["largest_first_p_values"] == [pytest.approx(0.01201, abs=1e-6)]  # F(1, 1) of A against B
    assert "every_main_effect_p_value" not in result.details
    assert result.active_main_effects == ["A"]  # 8 against 0.15, and an interaction of 0.05
    assert analyze_omars(design, np.array([1.0, 3.0, 4.2, 9.1])).active_main_effects == []


def test_no_second_order_space_beside_the_blocks() -> None:
    """A 2^2 factorial with its interaction confounded with the blocks: only the size of the main effects is left."""
    design = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "B": [-1.0, -1.0, 1.0, 1.0]})
    result = analyze_omars(design, np.array([1.0, 9.0, 1.2, 9.1]), blocks=[1, 2, 2, 1])
    assert result.success
    assert result.details["n_blocks"] == 2
    assert result.details["full_second_order_rank"] == 0
    assert set(result.main_effect_p_values.values()) == {1.0}  # no second-order space to test them against
    assert result.details["found_against_second_order"] == []
    assert result.active_main_effects == ["A"] == result.details["found_by_size"]
    assert math.isnan(result.second_order_overall_p_value)


# ---------------------------------------------------------------------------
# Each step against a plain computation
# ---------------------------------------------------------------------------


def test_the_basis_is_orthonormal_and_spans_the_columns() -> None:
    columns = np.random.default_rng(0).normal(size=(9, 4)) @ np.random.default_rng(1).normal(size=(4, 7))
    basis = staged._basis(columns, 1e-8)
    assert basis.shape == (9, 4)  # seven columns of rank four
    assert basis.T @ basis == pytest.approx(np.identity(4), abs=1e-12)
    assert basis @ (basis.T @ columns) == pytest.approx(columns, abs=1e-10)
    assert staged._basis(1e-12 * columns, 1e-8).shape == (9, 0)  # rounding error is not a direction


def test_the_largest_first_p_values_are_f_tests() -> None:
    """Six sums of squares, largest first: the two largest against the other four is an F on 2 and 4."""
    squares = np.array([40.0, 25.0, 3.0, 2.0, 1.0, 0.5])
    p_values = np.exp(staged._largest_first_log_p_values(squares))
    assert p_values.shape == (5,)
    assert p_values[1] == pytest.approx(stats.f.sf((65.0 / 2) / (6.5 / 4), 2, 4))
    assert p_values[4] == pytest.approx(stats.f.sf((71.0 / 5) / 0.5, 5, 1))
    assert np.exp(staged._largest_first_log_p_values(np.vstack([squares, squares]))[1]) == pytest.approx(p_values)
    assert staged._largest_first_log_p_values(np.zeros(3)).tolist() == [0.0, 0.0]  # no variation: p-values of one
    exact = staged._largest_first_log_p_values(np.array([9.0, 0.0, 0.0]))
    assert exact.tolist() == [-np.inf, -np.inf]  # an exact fit; the first of them is taken, so one main effect


def test_forward_selection_leaves_what_least_squares_leaves(thirteen_runs: pd.DataFrame) -> None:
    terms, _ = _coordinates(thirteen_runs)
    responses = np.random.default_rng(5).normal(size=(4, 6))
    found = staged._forward_residual_ss(terms, responses, 3)
    for response, residual_ss in zip(responses, found, strict=True):
        chosen: list[int] = []
        for _ in range(3):
            fits = [terms[[*chosen, k]].T for k in range(len(terms))]
            left = [float(((response - fit @ np.linalg.lstsq(fit, response)[0]) ** 2).sum()) for fit in fits]
            chosen.append(int(np.argmin(left)))
        assert residual_ss == pytest.approx(min(left), rel=1e-9)


def test_the_noise_distributions_are_reproducible(thirteen_runs: pd.DataFrame) -> None:
    terms, _ = _coordinates(thirteen_runs)
    smallest = staged._noise_smallest_p_values(6)
    assert smallest.shape == (100_000,)
    assert np.all(np.diff(smallest) >= 0)
    assert np.exp(np.quantile(smallest, 0.05)) == pytest.approx(0.00128, abs=0.0002)  # the smallest of five
    every = staged._noise_every_active(terms.tobytes(), 6, 3)
    assert every.shape == (20_000,)
    assert np.all(np.diff(every) >= 0)


# ---------------------------------------------------------------------------
# The levels the documentation states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("n_factors", "rejected"), [(4, 0.34), (6, 0.61), (8, 0.71), (10, 0.77)])
def test_an_f_distribution_does_not_hold_for_the_test_that_every_main_effect_is_active(
    n_factors: int, rejected: float
) -> None:
    """The mean square after forward selection is far below the error variance, so the paper's F rejects too often."""
    terms, _ = _coordinates(_design(n_factors))
    left_df = n_factors - n_factors // 2
    null = staged._noise_every_active(terms.tobytes(), n_factors, n_factors // 2)
    assert float((null > stats.f.ppf(0.95, 1, left_df)).mean()) == pytest.approx(rejected, abs=0.02)


def test_the_paper_s_rule_alone_finds_half_of_the_main_effects_in_pure_noise() -> None:
    squares = -np.sort(-np.random.default_rng(11).chisquare(1, size=(20_000, 6)), axis=1)
    counts = staged._largest_first_log_p_values(squares).argmin(axis=1) + 1
    assert counts.min() == 1  # it takes at least one in every analysis
    assert float(counts.mean()) / 6 == pytest.approx(0.48, abs=0.03)


def _found(n_factors: int, n_analyses: int, seed: int, n_inactive: int | None = None) -> tuple[float, float]:
    """Return the fraction of analyses that find a main effect, and that find every one.

    ``n_inactive`` main effects are noise and the others very large; ``None`` makes every one noise.
    """
    terms, _ = _coordinates(_design(n_factors))
    rng = np.random.default_rng(seed)
    some = every = 0
    for _ in range(n_analyses):
        squares = rng.chisquare(1, n_factors)
        if n_inactive is not None:
            squares[n_inactive:] += 1e4
        active, _, _ = staged._main_effects_without_error(squares, rng.normal(size=terms.shape[1]), terms, ALPHA)
        some += bool(active)
        every += len(active) == n_factors
    return some / n_analyses, every / n_analyses


@pytest.mark.slow
@pytest.mark.parametrize("n_factors", [4, 6, 8])
def test_pure_noise_gives_a_main_effect_at_the_level_or_less(n_factors: int) -> None:
    some, _ = _found(n_factors, 6000, seed=n_factors)
    assert some <= ALPHA + 3 * math.sqrt(ALPHA * (1 - ALPHA) / 6000)  # 0.058
    assert some >= 0.035  # and not far below it: the two halves of the level are both used


@pytest.mark.slow
@pytest.mark.parametrize("n_factors", [4, 6, 8])
def test_one_inactive_main_effect_is_called_active_at_the_level_or_less(n_factors: int) -> None:
    """The least favourable case of "every main effect is active": one is noise, the others are very large."""
    some, every = _found(n_factors, 6000, seed=100 + n_factors, n_inactive=1)
    assert some == 1.0
    assert every <= ALPHA + 3 * math.sqrt(ALPHA * (1 - ALPHA) / 6000)
    assert every >= 0.03


@pytest.mark.slow
def test_three_of_six_main_effects_are_found(thirteen_runs: pd.DataFrame) -> None:
    """Effects of two standard deviations and more, no second-order effect: power, and a false one rarely."""
    rng = np.random.default_rng(42)
    found = false = 0
    for seed in range(300):
        sizes = (2 + rng.exponential(1.0, 3)) * rng.choice([-1, 1], 3)
        active = analyze_omars(thirteen_runs, _response(thirteen_runs, dict(zip("ABC", sizes, strict=True)), seed))
        found += len(set(active.active_main_effects) & set("ABC"))
        false += len(set(active.active_main_effects) & set("DEF"))
    assert found / 900 > 0.97
    assert false / 900 < 0.10
