"""A mixture design says how many terms its Scheffé model has and what its runs leave to test that model with."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, analyze_experiment, augment_design, generate_design


def blend(q: int) -> list[Factor]:
    return [Factor(name=f"x{i + 1}", type="mixture") for i in range(q)]


def _terms(q: int, model: str) -> int:
    """Count the terms of Scheffé's canonical polynomials (Cornell 2002, section 2.2)."""
    return {
        "scheffe_linear": q,
        "scheffe_quadratic": q + math.comb(q, 2),
        "scheffe_special_cubic": q + math.comb(q, 2) + math.comb(q, 3),
        "scheffe_cubic": math.comb(q + 2, 3),
    }[model]


@pytest.mark.parametrize("model", ["scheffe_linear", "scheffe_quadratic", "scheffe_special_cubic", "scheffe_cubic"])
@pytest.mark.parametrize("q", [3, 4, 5, 6])
def test_the_default_designs_of_the_simplex(q: int, model: str) -> None:
    made = generate_design(blend(q), design_type="mixture", model_type=model)
    spare = 0 if q == 3 and "cubic" in model else 1
    assert (made.metadata["pi_n_terms"], made.metadata["pi_df_residual"]) == (_terms(q, model), spare)
    assert made.n_runs == _terms(q, model) + spare


def test_the_number_is_that_of_the_analysis_with_replicates_too() -> None:
    made = generate_design(blend(3), design_type="mixture", model_type="scheffe_special_cubic", n_replicates=2)
    y = pd.Series(np.random.default_rng(3).normal(size=made.n_runs), name="y")
    summary = analyze_experiment(made, y, model="scheffe_special_cubic")["model_summary"]
    assert made.metadata["pi_df_residual"] == summary["df_residual"] == 7
    assert made.metadata["pi_n_terms"] == summary["n_terms"] == 7


def test_check_blends_give_a_saturated_design_three_degrees_of_freedom() -> None:
    """As the docstring says: the axial blends (4, 1, 1) / 6 and its like, one for each component."""
    made = generate_design(blend(3), design_type="mixture", model_type="scheffe_special_cubic")
    assert made.metadata["pi_df_residual"] == 0
    more = pd.DataFrame(augment_design(made.design, "add_axial_points")["augmented_design"])[["x1", "x2", "x3"]]
    assert more.iloc[7:].to_numpy() == pytest.approx((np.ones((3, 3)) + 3 * np.eye(3)) / 6)
    y = np.random.default_rng(3).normal(size=len(more))
    summary = analyze_experiment(more.assign(y=y), response_column="y", model="scheffe_special_cubic")["model_summary"]
    assert summary["df_residual"] == 3


def test_a_component_held_at_one_value_costs_the_model_its_terms() -> None:
    limits = ["0.2 <= x1 <= 0.2"]
    made = generate_design(blend(4), design_type="extreme_vertices", constraints=limits)
    assert (made.metadata["pi_n_terms"], made.metadata["pi_df_residual"]) == (_terms(3, "scheffe_quadratic"), 1)


def test_other_designs_have_no_such_entry() -> None:
    process = [*blend(3), Factor(name="T", low=20, high=80)]
    assert "pi_n_terms" not in generate_design(process, design_type="d_optimal").metadata
