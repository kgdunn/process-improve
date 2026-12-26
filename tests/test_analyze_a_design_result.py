"""``analyze_experiment`` takes the ``DesignResult`` that ``generate_design`` returns, as ``evaluate_design`` does."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, analyze_experiment, generate_design

FACTORS = [Factor(name="T", low=150, high=200), Factor(name="P", low=1, high=5)]


def _responses(n_runs: int) -> pd.Series:
    return pd.Series(np.random.default_rng(1).normal(50.0, 4.0, n_runs), name="y")


def test_a_design_result_is_analyzed_as_its_design() -> None:
    made = generate_design(FACTORS, design_type="full_factorial")
    y = _responses(made.n_runs)
    found = analyze_experiment(made, y, analysis_type="coefficients")
    # The coefficients of the coded runs, by least squares written out here.
    t, p = made.design["T"].to_numpy(float), made.design["P"].to_numpy(float)
    expected = np.linalg.lstsq(np.column_stack([np.ones(len(y)), t, p, t * p]), y.to_numpy(), rcond=None)[0]
    assert [row["coefficient"] for row in found["coefficients"]] == pytest.approx(expected)
    assert found == analyze_experiment(made.design, y, analysis_type="coefficients")
    assert list(made.design.columns) == ["RunOrder", "T", "P"], "the design is left as it was"


def test_a_design_result_brings_the_region_of_a_mixture() -> None:
    """On Cox's line of A through (0.15, 0.2, 0.65), A - B = 0.2 is met at A = 37/105."""
    components = [Factor(name=n, type="mixture") for n in "ABC"]
    made = generate_design(components, design_type="mixture", constraints=["A + B <= 0.6", "A - B <= 0.2"])
    found = analyze_experiment(made, _responses(made.n_runs), analysis_type="effects")
    assert found["effect_range"]["A"] == pytest.approx([0.0, 37 / 105])


def test_a_design_result_without_responses_is_refused_by_name() -> None:
    made = generate_design(FACTORS, design_type="full_factorial")
    with pytest.raises(ValueError, match="Must provide either 'responses' or 'response_column'"):
        analyze_experiment(made)
    with pytest.raises(ValueError, match="Response column 'y' not found"):
        analyze_experiment(made, response_column="y")
