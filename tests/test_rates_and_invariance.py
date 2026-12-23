"""The two shared helpers of the tests: a stated error rate checked by simulation, and a result that must not change.

``tests/_rates.py`` and ``tests/_invariance.py`` say what each is for. The cases here show the helpers fail when they
should, and give each a first use on code that is right, so a broken helper is noticed here and not in a lane's test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.univariate.metrics import ttest_paired
from tests._invariance import assert_unchanged, canonical, scale_column, shift_column, shuffle_rows
from tests._rates import assert_rate


def test_a_rate_that_is_the_stated_one_passes_and_is_returned() -> None:
    assert assert_rate(lambda rng: rng.random() < 0.05, 0.05) == pytest.approx(0.05, abs=0.02)


@pytest.mark.parametrize("true_rate", [0.02, 0.10])
def test_a_rate_that_is_not_the_stated_one_fails_and_says_what_was_counted(true_rate: float) -> None:
    with pytest.raises(AssertionError, match=r"of 2000 draws.*the stated rate is 0\.0500"):
        assert_rate(lambda rng: rng.random() < true_rate, 0.05)


def test_the_count_is_the_same_in_every_run() -> None:
    assert assert_rate(lambda rng: rng.random() < 0.3, 0.3, seed=4) == assert_rate(
        lambda rng: rng.random() < 0.3, 0.3, seed=4
    )


def _paired(rng: np.random.Generator, *, true_mean: float = 0.0) -> dict:
    return ttest_paired(pd.Series(rng.normal(true_mean, 2.0, 8)), conflevel=0.95)


def test_the_paired_t_test_rejects_a_true_hypothesis_at_its_level() -> None:
    assert_rate(lambda rng: _paired(rng)["p value"] < 0.05, 0.05)


def test_the_paired_t_tests_interval_misses_the_true_difference_at_its_level() -> None:
    def misses(rng: np.random.Generator) -> bool:
        result = _paired(rng, true_mean=3.0)
        return not result["ConfInt: Lo"] <= 3.0 <= result["ConfInt: Hi"]

    assert_rate(misses, 0.05)


def _slope_and_p(table: pd.DataFrame) -> list[float]:
    """Fit ``y = a + b x`` and return the t ratio of the slope and R2, neither of which has units."""
    x, y = table["x"].to_numpy(), table["y"].to_numpy()
    design = np.column_stack([np.ones_like(x), x])
    coefficients, residual_ss, *_ = np.linalg.lstsq(design, y, rcond=None)
    variance = residual_ss[0] / (len(y) - 2)
    standard_error = np.sqrt(variance * np.linalg.inv(design.T @ design)[1, 1])
    return [coefficients[1] / standard_error, 1.0 - residual_ss[0] / np.sum((y - y.mean()) ** 2)]


@pytest.fixture
def line() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x = np.arange(12.0)
    return pd.DataFrame({"x": x, "y": 4.0 + 0.5 * x + rng.normal(0.0, 0.3, 12)})


def test_a_fit_that_keeps_its_numbers_passes_each_change(line: pd.DataFrame) -> None:
    assert_unchanged(_slope_and_p, line, shuffle_rows(line))
    assert_unchanged(_slope_and_p, line, scale_column(line, "y", 1e6))
    assert_unchanged(_slope_and_p, line, scale_column(line, "x", 1e-6))
    assert_unchanged(_slope_and_p, line, shift_column(line, "y", 1e3), rtol=1e-6)


def test_a_result_that_depends_on_the_units_fails(line: pd.DataFrame) -> None:
    def flat_below_an_absolute_threshold(table: pd.DataFrame) -> list[bool]:
        return [bool(np.allclose(table["y"] - table["y"].mean(), 0.0))]  # the fault the helper is for

    with pytest.raises(AssertionError, match="the result changed with the data's form"):
        assert_unchanged(flat_below_an_absolute_threshold, line, scale_column(line, "y", 1e-9))


def test_shuffled_rows_keep_their_labels_and_are_in_another_order(line: pd.DataFrame) -> None:
    shuffled = shuffle_rows(line)
    assert list(shuffled.index) != list(line.index)
    pd.testing.assert_frame_equal(shuffled.sort_index(), line)


def test_the_canonical_form_is_shared_by_results_that_hold_the_same_numbers() -> None:
    one = {"rows": [{"run": 1, "y": 0.1 + 0.2}, {"run": 2, "y": 5.0}], "total": 1e6, "ss": [4e5, 3e-12]}
    other = {"total": 1e6 * (1 + 1e-12), "rows": [{"run": 2, "y": 5.0}, {"run": 1, "y": 0.3}], "ss": [-1e-11, 4e5]}
    assert canonical(one) == canonical(other)
    assert canonical(one) != canonical({**one, "total": 1.001e6})
    assert canonical({"p": float("nan"), "label": None}) == {"label": None, "p": None}


def test_the_canonical_form_keeps_each_value_with_its_label() -> None:
    """Two lists of one length in one dict are the columns of a table, and are sorted as its rows."""
    table = {"terms": ["A", "B"], "coefficients": [1.0, 2.0]}
    assert canonical(table) == canonical({"terms": ["B", "A"], "coefficients": [2.0, 1.0]})
    assert canonical(table) != canonical({"terms": ["A", "B"], "coefficients": [2.0, 1.0]})


def test_the_canonical_form_keeps_a_small_number_beside_a_large_one_of_another_kind() -> None:
    """The floor is each key's own: a p-value is not rounding error because a sum of squares is large."""
    anova = {"ss": 1e12, "p_value": 0.04, "theta": [6.6e-5, 2.0e-5]}
    assert canonical(anova) != canonical({**anova, "p_value": 0.9})
    assert canonical(anova) != canonical({**anova, "theta": [6.6e-5, 9.0e-5]})
