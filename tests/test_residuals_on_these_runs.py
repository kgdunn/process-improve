"""The p-values of the residuals' tests hold on the runs of a small design, whose residuals are not independent."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import analyze_experiment
from process_improve.experiments._analyses.diagnostics import _not_normal, _p_value_on_these_runs, _shapiro_weights
from tests._rates import assert_rate


def _with_interactions(centres: int) -> np.ndarray:
    """Return the model matrix of a 2^3 with center runs: intercept, main effects and two-factor interactions."""
    runs = np.vstack([np.array(list(product((-1.0, 1.0), repeat=3))), np.zeros((centres, 3))])
    return np.column_stack([np.ones(len(runs)), runs, *(runs[:, a] * runs[:, b] for a, b in combinations(range(3), 2))])


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 11, 12, 30, 200])
def test_the_statistic_is_scipy_s(n: int) -> None:
    values = np.random.default_rng(n).normal(size=(5, n)) ** 3
    by_scipy = [stats.shapiro(row).statistic for row in values]
    # To the digits of scipy 1.15, whose normal quantiles hold nine; those of later releases agree to fifteen
    np.testing.assert_allclose(1 - _not_normal(values, np.empty((n, 0))), by_scipy, rtol=1e-8)
    assert _shapiro_weights(n) @ _shapiro_weights(n) == pytest.approx(1, rel=1e-3)


def test_normal_noise_on_a_small_design_is_called_not_normal_once_in_20() -> None:
    """A 2^3 with three center runs: the published p-value is below 0.05 in 8 tables of 10."""
    exog = _with_interactions(3)
    rest = np.eye(len(exog)) - exog @ np.linalg.pinv(exog)
    published = []

    def rejected(rng: np.random.Generator) -> bool:
        w, p_value = stats.shapiro(rest @ rng.standard_normal(len(exog)))
        published.append(p_value < 0.05)
        return _p_value_on_these_runs(exog, 1 - w, _not_normal) < 0.05

    assert_rate(rejected, 0.05, draws=1000)
    assert np.mean(published) > 0.7


def test_residuals_of_one_size_have_no_p_value() -> None:
    """One degree of freedom left in a 2^3: four residuals are c and four are -c, whatever the results."""
    runs = pd.DataFrame(list(product((-1.0, 1.0), repeat=3)), columns=list("ABC"))
    runs["y"] = np.random.default_rng(1).normal(size=8)
    found = analyze_experiment(runs, response_column="y", model="interactions", analysis_type="residual_diagnostics")
    shapiro = found["residual_diagnostics"]["shapiro_wilk"]
    assert shapiro["p_value"] < 0.05
    assert shapiro["p_value_by_simulation"] is None


def test_results_far_from_normal_are_still_found() -> None:
    """A response of a few large values among 32 runs, by either p-value."""
    runs = pd.DataFrame(list(product((-1.0, 1.0), repeat=5)), columns=list("ABCDE"))
    runs["y"] = np.random.default_rng(5).exponential(size=32) ** 2
    found = analyze_experiment(runs, response_column="y", model="main_effects", analysis_type="residual_diagnostics")
    shapiro = found["residual_diagnostics"]["shapiro_wilk"]
    assert shapiro["p_value"] < 0.01
    assert shapiro["p_value_by_simulation"] < 0.01
