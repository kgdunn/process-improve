"""cost_aware_design: a design and its run order of most information within a budget for runs and changes (#1372)."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import (
    Factor,
    cost_aware_design,
    generate_design,
    multistratum_anova,
    trend_robust_run_order,
)
from process_improve.experiments import designs_cost_aware as dca
from process_improve.experiments.designs_split_plot import SplitPlotOptions, split_plot_design

FACTORS = [Factor(name=name, low=-1, high=1) for name in ("T", "P", "C")]


def _smallest_budget(**kwargs: object) -> float:
    """Return the budget the refusal of a budget of 0 gives."""
    with pytest.raises(ValueError, match="give a budget of") as refused:
        cost_aware_design(FACTORS, budget=0.0, **kwargs)
    return float(re.search(r"give a budget of (\S+) or more", str(refused.value)).group(1))


def test_with_no_costly_factor_the_design_is_generate_designs_in_the_trend_robust_order():
    found = cost_aware_design(FACTORS, {"T": 0.0}, budget=8.0, model="main_effects", random_state=3)
    rng = np.random.default_rng(3)
    design = generate_design(FACTORS, design_type="d_optimal", budget=8, model_type="main_effects", random_state=rng)
    frame = pd.DataFrame(design.design[["T", "P", "C"]]).astype(float).reset_index(drop=True)
    order = trend_robust_run_order(frame, model="main_effects", degree=3, random_state=rng)["order"]
    pd.testing.assert_frame_equal(found["design"], frame.iloc[order].reset_index(drop=True))
    assert (found["n_runs"], found["cost"], found["changes"], found["cheapest_cost"]) == (8, 8.0, {}, 4.0)


@pytest.mark.parametrize(
    ("model", "n_runs", "whole_plots"), [("main_effects", 12, 3), ("interactions", 16, 4), ("quadratic", 20, 5)]
)
def test_with_one_costly_factor_it_holds_as_much_as_the_split_plot_search(model, n_runs, whole_plots):
    """Its stretches are whole plots: in these cases its D-efficiency to the split-plot design is 0.99 or more.

    The search does not promise this for every case (#1372).
    """
    found = cost_aware_design(
        FACTORS, {"T": 1.0}, budget=whole_plots - 1, run_cost=0.0, n_runs=n_runs, model=model, random_state=0
    )
    options = SplitPlotOptions(criterion="d_optimal", model_type=model, n_whole_plots=whole_plots, variance_ratio=1.0)
    _, split_plot = split_plot_design(FACTORS, ["T"], n_runs, options, random_state=0)
    n_terms = {"main_effects": 4, "interactions": 7, "quadratic": 10}[model]
    assert math.exp((found["log_information"] - split_plot["log_det_information"]) / n_terms) >= 0.99
    assert found["changes"]["T"] <= whole_plots - 1


@pytest.mark.parametrize(
    ("change_cost", "model", "run_cost", "cheapest"),
    [
        # Each costly factor changes once, one at a time; 4 runs for 4 terms.
        ({"T": 10.0, "P": 3.0}, "main_effects", 1.0, 4.0 + 13.0),
        # The four corners of T and P: T once and P twice; 7 runs for 7 terms.
        ({"T": 10.0, "P": 3.0}, "interactions", 1.0, 7.0 + 16.0),
        # Three levels of T, at no cost a run.
        ({"T": 5.0}, "quadratic", 0.0, 10.0),
    ],
)
def test_a_budget_below_the_cheapest_design_is_refused_with_its_cost_and_that_cost_holds(
    change_cost, model, run_cost, cheapest
):
    assert _smallest_budget(change_cost=change_cost, model=model, run_cost=run_cost) == cheapest
    found = cost_aware_design(FACTORS, change_cost, budget=cheapest, run_cost=run_cost, model=model, random_state=0)
    assert found["cheapest_cost"] == cheapest
    assert found["cost"] <= cheapest
    assert np.isfinite(found["log_information"])


def test_above_nine_settings_of_the_costly_factors_the_path_is_built_one_setting_at_a_time():
    """Three costly factors of a quadratic have 27 settings: the path takes 10, each adding a term."""
    change_cost = {"T": 2.0, "P": 3.0, "C": 5.0}
    smallest = _smallest_budget(change_cost=change_cost, model="quadratic", run_cost=0.0)
    assert smallest == 27.0
    found = cost_aware_design(FACTORS, change_cost, budget=smallest, run_cost=0.0, n_runs=10, random_state=0)
    assert found["cost"] <= smallest
    assert np.isfinite(found["log_information"])


@pytest.mark.parametrize("budget", [40.0, 60.0])
def test_every_design_keeps_its_budget_and_numbers_its_stretches_where_the_factor_changes(budget):
    found = cost_aware_design(FACTORS, {"T": 10.0, "P": 3.0}, budget=budget, model="interactions", random_state=1)
    runs = found["design"]
    changes = {name: int((runs[name].diff().fillna(0) != 0).sum()) for name in ("T", "P")}
    assert found["changes"] == changes
    assert found["cost"] == pytest.approx(found["n_runs"] + 10.0 * changes["T"] + 3.0 * changes["P"])
    assert found["cost"] <= budget
    for name in ("T", "P"):
        assert runs[f"{name}_stretch"].tolist() == ((runs[name].diff().fillna(0) != 0).cumsum() + 1).tolist()


def test_a_bigger_budget_buys_more_information():
    small, big = (
        cost_aware_design(FACTORS, {"T": 4.0}, budget=budget, model="interactions", random_state=2)["log_information"]
        for budget in (20.0, 40.0)
    )
    assert big > small


def test_each_costly_factor_is_tested_against_its_own_stretches():
    """The user guide's example: T's effect falls in T's stretches and P's in P's, each with a residual (#1372)."""
    found = cost_aware_design(
        FACTORS, {"T": 10.0, "P": 3.0}, budget=60.0, n_runs=16, model="interactions", random_state=1
    )
    model = "T + P + C + T:P + T:C + P:C"
    strata = multistratum_anova(found["design"], model=model, strata="T_stretch + P_stretch")["df"]
    assert (strata["T_stretch"]["T"], strata["T_stretch"]["Residual"]) == (1, 1)
    assert "P" in strata["P_stretch"]
    assert strata["P_stretch"]["Residual"] >= 1
    assert strata["Within"]["C"] == 1


def test_tied_costs_give_the_same_design_in_either_order():
    one, two = (
        cost_aware_design(FACTORS, costs, budget=40.0, model="interactions", random_state=0)
        for costs in ({"T": 2.0, "P": 2.0}, {"P": 2.0, "T": 2.0})
    )
    pd.testing.assert_frame_equal(one["design"], two["design"])
    assert list(one["changes"]) == list(two["changes"]) == ["T", "P"]


def test_the_refusal_of_a_budget_names_the_runs_given():
    with pytest.raises(ValueError, match="cheapest design of 40 runs that estimates"):
        cost_aware_design(FACTORS, {np.str_("T"): 1.0}, budget=30.0, n_runs=40, model="interactions")


def test_the_same_seed_gives_the_same_design():
    one, two = (
        cost_aware_design(FACTORS, {"T": 4.0, "C": 1.0}, budget=30.0, model="interactions", random_state=9)["design"]
        for _ in range(2)
    )
    pd.testing.assert_frame_equal(one, two)


def test_a_search_that_finds_no_estimable_design_says_so(monkeypatch):
    monkeypatch.setattr(dca, "_climb", lambda _terms, levels, *_: np.zeros_like(levels))
    with pytest.raises(ValueError, match="No design the search found within a budget of 30 estimates"):
        cost_aware_design(FACTORS, {"T": 4.0}, budget=30.0, model="interactions", random_state=0)


def test_a_design_that_cannot_estimate_the_model_is_refused_whatever_its_rounded_determinant(monkeypatch):
    """Identical runs are refused by their rank: macOS's BLAS left their singular information a finite log det."""
    monkeypatch.setattr(dca, "_climb", lambda _terms, levels, *_: np.zeros_like(levels))
    monkeypatch.setattr(dca, "_log_information", lambda *_args: np.float64(0.0))
    with pytest.raises(ValueError, match="No design the search found within a budget of 30 estimates"):
        cost_aware_design(FACTORS, {"T": 4.0}, budget=30.0, model="interactions", random_state=0)


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"factors": []}, "factors must be a list of at least one Factor"),
        ({"factors": ("T", "P")}, "factors must be a list of at least one Factor"),
        ({"factors": [*FACTORS, FACTORS[0]]}, "Every factor needs a name of its own"),
        ({"factors": [*FACTORS, Factor(name="lot", type="categorical", levels=["a", "b"])]}, "takes continuous"),
        ({"change_cost": {"oven": 1.0}}, "change_cost maps each costly factor, a factor, to a cost"),
        ({"budget": -1.0}, "budget must be a finite number of 0 or more"),
        ({"variance_ratio": 0.0}, "variance_ratio must be a number above 0 and at most 1e"),
        ({"variance_ratio": 1e7}, "variance_ratio must be a number above 0 and at most 1e"),
        (
            {
                "factors": [Factor(name=f"x{i}", low=-1, high=1) for i in range(10)],
                "change_cost": {"x0": 1.0},
                "model": "quadratic",
            },
            "has 66 terms, more than the 64 runs",
        ),
        ({"run_cost": -1.0}, "run_cost must be a finite number of 0 or more"),
        ({"run_cost": True}, "run_cost must be a finite number of 0 or more"),
        ({"model": "cubic"}, "model must be one of"),
        ({"n_runs": 6}, "n_runs must be a whole number from the model's 7 terms to 64"),
        ({"n_runs": 65}, "n_runs must be a whole number"),
        ({"n_runs": 8.0}, "n_runs must be a whole number"),
        ({"n_runs": True}, "n_runs must be a whole number"),
        (
            {"factors": [*FACTORS, Factor(name="T_stretch", low=-1, high=1)]},
            "'T_stretch' is the name of a stretch column",
        ),
    ],
)
def test_what_it_cannot_work_with_is_refused_in_a_sentence(change, refusal):
    asked = {"factors": FACTORS, "change_cost": {"T": 1.0}, "budget": 30.0, "model": "interactions", **change}
    with pytest.raises(ValueError, match=refusal):
        cost_aware_design(**asked)
