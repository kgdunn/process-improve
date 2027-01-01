"""A model without an intercept keeps each term its runs can tell apart, and a term with no runs in a cell is tested."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from process_improve.experiments import analyze_experiment, lm


def _blends(seed: int = 0) -> pd.DataFrame:
    """Return 9 blends of two parts, whose results follow a quadratic blending model."""
    x1 = np.linspace(0, 1, 9)
    noise = 0.05 * np.random.default_rng(seed).normal(size=9)
    return pd.DataFrame({"x1": x1, "x2": 1 - x1, "y": 10 * x1 + 4 * (1 - x1) + 6 * x1 * (1 - x1) + noise})


@pytest.mark.parametrize("formula", ["y ~ 0 + x1 + x2", "y ~ x1 + x2 - 1", "y ~ 0 + x1 + x2 + x1:x2"])
def test_both_parts_of_a_blend_are_fitted(formula: str) -> None:
    """``x2 = 1 - x1`` was taken for an alias of ``x1``: ``x1`` alone was fitted, with no word said."""
    model, given = lm(formula, _blends()), smf.ols(formula, _blends()).fit()
    assert model.get_parameters(drop_intercept=False).to_dict() == pytest.approx(given.params.to_dict())
    assert not any(model.aliasing.values())


def test_the_intercept_still_makes_the_second_part_an_alias() -> None:
    parameters = lm("y ~ x1 + x2", _blends()).get_parameters(drop_intercept=False)
    assert list(parameters.index) == ["Intercept", "x1"]


def test_each_level_of_a_factor_has_a_mean_without_an_intercept() -> None:
    """With two levels the second column is one less the first, and was dropped: the mean of ``v`` was 0."""
    runs = pd.DataFrame({"P": list("uuvvuv"), "y": [1.0, 2.0, 7.0, 9.0, 3.0, 8.0]})
    means = lm("y ~ 0 + C(P)", runs).get_parameters(drop_intercept=False)
    assert means.to_numpy() == pytest.approx([2.0, 8.0])


@pytest.mark.parametrize(
    ("formula", "dropped"),
    [
        ("y ~ 0 + C(P) + a + b", "b"),  # a mean for every level, and b = 30 - a beside them
        ("y ~ 0 + x1 + x2 + x3 + a + b", "b"),  # the parts of a blend add up to 1
        ("y ~ 0 + a + c", "c"),  # c = 2 a
    ],
)
def test_a_term_that_the_others_give_is_still_dropped(formula: str, dropped: str) -> None:
    rng = np.random.default_rng(3)
    runs = pd.DataFrame(rng.dirichlet([1, 1, 1], 14), columns=["x1", "x2", "x3"])
    runs["P"], runs["a"] = list("uvwuvwuvwuvwuv"), rng.uniform(10, 20, 14)
    runs["b"], runs["c"], runs["y"] = 30 - runs["a"], 2 * runs["a"], rng.normal(size=14)
    model = lm(formula, runs)
    assert dropped not in model.get_parameters(drop_intercept=False).index
    given = smf.ols(formula, runs).fit()
    assert model._OLS.fittedvalues.to_numpy() == pytest.approx(given.fittedvalues.to_numpy()), "nothing else is lost"
    assert len(model.get_parameters(drop_intercept=False)) == given.model.rank


def test_two_columns_that_hardly_vary_are_no_aliases_without_an_intercept() -> None:
    """Their directions are close, so the limit for an exact alias must be far closer."""
    rng = np.random.default_rng(1)
    runs = pd.DataFrame({"a": 300 + rng.normal(size=10), "b": 100 + rng.normal(size=10)})
    runs["y"] = 2 * runs["a"] - runs["b"]
    assert lm("y ~ 0 + a + b", runs).get_parameters(drop_intercept=False).to_numpy() == pytest.approx([2, -1])


# --------------------------------------------------------------------------- a combination that was never run
def _with_an_empty_cell() -> pd.DataFrame:
    """Return a 2 x 3 x 2 factorial without the runs at ``A = 1`` and ``P = w``."""
    runs = pd.DataFrame(list(product((-1, 1), "uvw", (-1, 1))), columns=["A", "P", "B"])
    runs = runs[~((runs["A"] == 1) & (runs["P"] == "w"))].reset_index(drop=True)
    return runs.assign(y=np.random.default_rng(0).normal(size=len(runs)))


def test_the_analysis_of_variance_of_a_design_with_an_empty_cell() -> None:
    """``A:P`` has one of its two degrees of freedom left. The table stopped with an IndexError from statsmodels.

    Each row is the comparison of two fits: the terms that do not contain the term, without it and with it.
    """
    runs = _with_an_empty_cell()
    with pytest.warns(UserWarning, match="rank"):
        found = analyze_experiment(runs, response_column="y", model="A*P+B", analysis_type="anova")
    rows = {row["source"]: row for row in found["anova_table"]}
    full = smf.ols("y ~ A*P + B", runs).fit()
    for term, without, with_it in (
        ("B", "A*P", "A*P + B"),
        ("A:P", "A + P + B", "A*P + B"),
        ("P", "A + B", "A + P + B"),
    ):
        smaller, larger = (smf.ols(f"y ~ {model}", runs).fit() for model in (without, with_it))
        row = next(row for name, row in rows.items() if name.split(" ")[0] == term)
        assert row["df"] == larger.model.rank - smaller.model.rank
        assert row["sum_sq"] == pytest.approx(smaller.ssr - larger.ssr)
        assert row["F"] == pytest.approx((smaller.ssr - larger.ssr) / row["df"] / full.mse_resid)
    assert rows["Residual"]["df"] == full.df_resid == 4
    assert "A:P is tested on 1 of its 2 degrees of freedom" in found["anova_note"]


def test_a_design_with_every_cell_has_the_table_of_statsmodels() -> None:
    runs = pd.DataFrame(list(product((-1, 1), "uvw", (-1, 1))), columns=["A", "P", "B"])
    runs["y"] = np.random.default_rng(2).normal(size=12)
    found = analyze_experiment(runs, response_column="y", model="A*P+B", analysis_type="anova")
    given = anova_lm(smf.ols("y ~ A*P + B", runs).fit(), typ=2)
    assert {row["source"]: row["sum_sq"] for row in found["anova_table"]} == pytest.approx(given["sum_sq"].to_dict())
    assert "anova_note" not in found
