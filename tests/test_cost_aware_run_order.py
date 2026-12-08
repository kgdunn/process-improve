"""cost_aware_run_order: the order of most information whose changes of costly factors keep a budget (#1372)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import cost_aware_run_order, trend_robust_run_order
from process_improve.experiments import run_order as ro
from process_improve.experiments._analyses.split_plot import fit_reml

CUBE = pd.DataFrame(list(itertools.product((-1, 1), repeat=3)) * 2, columns=["T", "P", "C"])


def test_with_no_costly_factor_the_order_is_the_trend_robust_one():
    found = cost_aware_run_order(CUBE.iloc[:8], {"T": 0.0}, budget=0.0, model="main_effects", random_state=3)
    assert found["order"] == trend_robust_run_order(CUBE.iloc[:8], model="main_effects", random_state=3)["order"]
    assert found["cost"] == 0.0
    assert found["changes"] == {}
    assert list(found["design"].columns) == ["T", "P", "C"]


def test_the_cheapest_order_changes_the_costliest_factor_least():
    """T changes once; P twice, keeping its level across T's change (a snake); C freely (#1372)."""
    found = cost_aware_run_order(CUBE, {"T": 10.0, "P": 3.0}, budget=16.0, model="interactions", random_state=0)
    assert found["cheapest_cost"] == 16.0
    assert found["cost"] == 16.0
    assert found["changes"] == {"T": 1, "P": 2}


def test_a_three_level_snake_changes_the_inner_factor_twice_in_each_stretch_of_the_outer():
    grid = pd.DataFrame(list(itertools.product((-1, 0, 1), repeat=2)), columns=["A", "B"])
    found = cost_aware_run_order(grid, {"A": 5.0, "B": 1.0}, budget=16.0, model="main_effects", random_state=0)
    assert found["cheapest_cost"] == 16.0, "A changes twice (10) and B twice in each of A's three stretches (6)"
    assert found["changes"] == {"A": 2, "B": 6}


def test_a_budget_below_the_cheapest_order_is_refused_with_its_cost():
    with pytest.raises(ValueError, match="below the cost of the cheapest order found, 16: give a budget of 16"):
        cost_aware_run_order(CUBE, {"T": 10.0, "P": 3.0}, budget=15.0, model="interactions")


@pytest.mark.parametrize("budget", [10.0, 30.0, 70.0, 150.0])
def test_every_order_keeps_its_budget_and_numbers_its_stretches_where_the_factor_changes(budget):
    found = cost_aware_run_order(CUBE, {"T": 10.0}, budget=budget, model="interactions", random_state=1)
    runs = found["design"]
    assert found["cost"] <= budget
    assert found["cost"] == 10.0 * found["changes"]["T"]
    changed = (runs["T"].diff().fillna(0) != 0).cumsum() + 1
    assert runs["T_stretch"].tolist() == changed.tolist()
    pd.testing.assert_frame_equal(runs[["T", "P", "C"]], CUBE.astype(float).iloc[found["order"]].reset_index(drop=True))


def test_the_search_finds_the_best_order_of_a_small_design():
    """Every order of the 2^3 is scored; the best within a budget of two changes of T is the one found."""
    cube = CUBE.iloc[:8]
    _, _, columns = ro.model_columns(cube.astype(float), "main_effects")
    x = np.column_stack([np.ones(8), columns])
    levels, costs = cube[["T"]].to_numpy(dtype=float), np.array([1.0])
    best = max(
        ro._log_information(x[list(order)], levels[list(order)], 1.0)
        for order in itertools.permutations(range(8))
        if ro._change_cost(levels[list(order)], costs) <= 2.0
    )
    found = cost_aware_run_order(cube, {"T": 1.0}, budget=2.0, model="main_effects", random_state=0)
    assert found["log_information"] == pytest.approx(best)


def test_the_same_seed_gives_the_same_order():
    one, two = (cost_aware_run_order(CUBE, {"T": 4.0, "C": 1.0}, budget=20.0, random_state=9) for _ in range(2))
    assert one["order"] == two["order"]


def test_a_stretch_column_is_the_grouping_a_split_plot_fit_takes():
    """With one costly factor its stretches are whole plots: REML separates their variance from the runs'."""
    found = cost_aware_run_order(CUBE, {"T": 1.0}, budget=3.0, model="main_effects", random_state=2)
    runs, rng = found["design"], np.random.default_rng(0)
    plots = runs["T_stretch"].to_numpy() - 1
    y = 10 + 2 * runs["T"] + runs["P"] - runs["C"] + rng.normal(0, 2, plots.max() + 1)[plots] + rng.normal(0, 0.3, 16)
    x = np.column_stack([np.ones(16), runs[["T", "P", "C"]].to_numpy()])
    fit = fit_reml(y.to_numpy(), x, plots)
    assert fit.sigma2_wp > fit.sigma2
    assert np.isfinite(fit.beta).all()


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"design": CUBE.to_numpy()}, "design must be a DataFrame of 2 to 64 runs"),
        ({"design": CUBE.iloc[:1]}, "design must be a DataFrame of 2 to 64 runs"),
        ({"design": pd.concat([CUBE] * 5)}, "design must be a DataFrame of 2 to 64 runs"),
        ({"design": CUBE.assign(T=["hot"] * 16)}, "must be a finite number"),
        ({"change_cost": {"oven": 1.0}}, "change_cost maps each costly factor"),
        ({"change_cost": {"T": -1.0}}, "change_cost maps each costly factor"),
        ({"change_cost": {"T": True}}, "change_cost maps each costly factor"),
        ({"change_cost": [("T", 1.0)]}, "change_cost maps each costly factor"),
        ({"budget": -1.0}, "budget must be a number of 0 or more"),
        ({"budget": float("nan")}, "budget must be a number of 0 or more"),
        ({"variance_ratio": 0.0}, "variance_ratio must be a positive number"),
        ({"model": "cubic"}, "model must be one of"),
        ({"design": CUBE.iloc[:3], "model": "interactions"}, "cannot estimate the 'interactions' model"),
    ],
)
def test_what_it_cannot_work_with_is_refused_in_a_sentence(change, refusal):
    asked = {"design": CUBE, "change_cost": {"T": 1.0}, "budget": 5.0, **change}
    with pytest.raises(ValueError, match=refusal):
        cost_aware_run_order(**asked)
