"""Tests for the SEC-07 matrix-conditioning guards in ``process_improve._linalg``.

``np.linalg.inv`` returns overflow-driven garbage on an ill-conditioned matrix
without raising. ``safe_inverse`` / ``is_singular`` detect that up front.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

import process_improve
from process_improve._linalg import (
    DEFAULT_COND_LIMIT,
    DEFAULT_RTOL,
    IllConditionedWarning,
    is_negligible,
    is_singular,
    one_blas_thread,
    relative_tolerance,
    safe_inverse,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


class TestIsSingular:
    def test_well_conditioned_identity(self) -> None:
        assert not is_singular(np.eye(3))

    def test_well_conditioned_random(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.normal(size=(4, 4)) + 4 * np.eye(4)
        assert not is_singular(a)

    def test_exactly_singular(self) -> None:
        a = np.array([[1.0, 2.0], [2.0, 4.0]])  # rank 1
        assert is_singular(a)

    def test_ill_conditioned(self) -> None:
        # A nearly rank-deficient matrix that np.linalg.inv would not reject.
        a = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-16]])
        assert is_singular(a)

    def test_non_square(self) -> None:
        assert is_singular(np.ones((2, 3)))

    def test_non_finite(self) -> None:
        assert is_singular(np.array([[np.nan, 0.0], [0.0, 1.0]]))


class TestSafeInverse:
    def test_matches_inv_for_well_conditioned(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.normal(size=(3, 3)) + 3 * np.eye(3)
        # Bit-identical to a bare inv for well-conditioned input.
        np.testing.assert_array_equal(safe_inverse(a), np.linalg.inv(a))

    def test_raises_on_singular(self) -> None:
        a = np.array([[1.0, 2.0], [2.0, 4.0]])
        with pytest.raises(np.linalg.LinAlgError, match="singular or ill-conditioned"):
            safe_inverse(a, what="X'X")

    def test_error_message_includes_what_and_limit(self) -> None:
        a = np.zeros((2, 2))
        with pytest.raises(np.linalg.LinAlgError) as exc:
            safe_inverse(a, what="super-score covariance")
        msg = str(exc.value)
        assert "super-score covariance" in msg
        assert f"{DEFAULT_COND_LIMIT:.2e}" in msg

    def test_unguarded_inv_of_singular_is_not_finite(self) -> None:
        # Documents the failure mode the guard prevents: inv of a singular
        # matrix is non-finite (or raises), never a usable result.
        a = np.array([[1.0, 2.0], [2.0, 4.0]])
        with np.errstate(all="ignore"):
            try:
                inv = np.linalg.inv(a)
                assert not np.all(np.isfinite(inv))
            except np.linalg.LinAlgError:
                pass  # exactly-singular path: inv raises, also fine


def _blas_threads() -> set[int]:
    return {pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"}


@contextlib.contextmanager
def _at_two_threads() -> Iterator[None]:
    """Run BLAS at two threads for the block, or skip where it cannot run two."""
    if not _blas_threads():
        pytest.skip("numpy loaded no BLAS library that threadpoolctl can limit")
    with threadpool_limits(limits=2, user_api="blas"):
        if _blas_threads() != {2}:
            pytest.skip("this BLAS cannot run two threads")
        yield


def test_overlapping_blocks_restore_the_process_count_once() -> None:
    """Two calls in two threads whose blocks overlap, as in an MCP server's workers (#1780)."""
    with _at_two_threads():
        first, second = one_blas_thread(), one_blas_thread()
        first.__enter__()
        second.__enter__()
        try:
            assert _blas_threads() == {1}
        finally:
            first.__exit__(None, None, None)  # the first to start ends first: the other still needs one thread
        try:
            assert _blas_threads() == {1}
        finally:
            second.__exit__(None, None, None)
        assert _blas_threads() == {2}


def test_a_block_that_raises_still_restores_the_count() -> None:
    with _at_two_threads():
        with pytest.raises(ValueError, match="inside"), one_blas_thread():
            raise ValueError("inside")
        assert _blas_threads() == {2}


def test_the_package_limits_blas_threads_only_through_one_blas_thread() -> None:
    """A bare threadpool_limits restores the count at its own end, under any block still running (#1780)."""
    package = Path(process_improve.__file__).parent
    bare = sorted(
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if path.name != "_linalg.py" and "threadpool_limits" in path.read_text(encoding="utf-8")
    )
    assert bare == []


@pytest.mark.parametrize("matrix", [np.array([[np.nan]]), np.ones((2, 3))])
def test_an_infinite_limit_still_refuses_a_matrix_with_no_condition_number(matrix: np.ndarray) -> None:
    assert is_singular(matrix, cond_limit=np.inf)
    with pytest.raises(np.linalg.LinAlgError):
        safe_inverse(matrix, cond_limit=np.inf)


class TestWarnAbove:
    """``warn_above`` is where a caller that reports standard errors says too few digits are left (INF-30 of #1977)."""

    # A condition number of 1e12: np.linalg.inv returns numbers, and about four of their digits are right.
    NEARLY_COLLINEAR = np.array([[1.0, 1.0], [1.0, 1.0 + 4e-12]])

    def test_an_ill_conditioned_matrix_is_inverted_with_a_warning_that_says_what_is_left(self) -> None:
        with pytest.warns(
            IllConditionedWarning, match=r"X'X is ill-conditioned \(condition number 1\.0e\+12\): about 4 of"
        ):
            inverse = safe_inverse(self.NEARLY_COLLINEAR, what="X'X", warn_above=1e10)
        np.testing.assert_array_equal(inverse, np.linalg.inv(self.NEARLY_COLLINEAR))

    def test_no_warning_below_the_level_or_when_none_is_asked_for(self, recwarn: pytest.WarningsRecorder) -> None:
        safe_inverse(self.NEARLY_COLLINEAR)
        safe_inverse(self.NEARLY_COLLINEAR, warn_above=1e13)
        safe_inverse(np.eye(3), warn_above=1e10)
        assert not recwarn.list

    def test_a_singular_matrix_is_still_refused(self) -> None:
        with pytest.raises(np.linalg.LinAlgError, match="singular or ill-conditioned"):
            safe_inverse(np.array([[1.0, 2.0], [2.0, 4.0]]), warn_above=1e10)

    def test_the_warning_names_the_callers_line(self) -> None:
        with pytest.warns(IllConditionedWarning) as caught:
            safe_inverse(self.NEARLY_COLLINEAR, warn_above=1e10)
        assert caught[0].filename == __file__


class TestRelativeTolerance:
    """A threshold for "zero to rounding error" that moves with the units of the data."""

    @pytest.mark.parametrize("units", [1e-9, 1.0, 1e9])
    def test_the_answer_does_not_change_with_the_units(self, units: float) -> None:
        data = np.array([120.0, 80.0, -95.0]) * units
        assert relative_tolerance(data) == pytest.approx(DEFAULT_RTOL * 120.0 * units)
        assert is_negligible(1e-7 * units, data)  # rounding error on sums of values near 100
        assert not is_negligible(0.5 * units, data)  # a real difference, at any scale

    def test_an_absolute_threshold_does_change_with_the_units(self) -> None:
        """What the helper replaces: half a unit in a hundred is not zero; in small units ``np.allclose`` says it is."""
        assert not np.allclose(0.5, 0.0)
        assert np.allclose(0.5 * 1e-9, 0.0)

    def test_each_value_is_judged_and_the_shape_is_kept(self) -> None:
        negligible = is_negligible([[1e-12, 3.0], [0.0, -2e-9]], relative_to=[10.0, -40.0])
        np.testing.assert_array_equal(negligible, [[True, False], [True, True]])

    def test_only_an_exact_zero_is_negligible_beside_data_that_are_all_zero_or_absent(self) -> None:
        for nothing in ([0.0, 0.0], [], [np.nan, np.inf]):
            assert relative_tolerance(nothing) == 0.0
            assert is_negligible(0.0, nothing)
            assert not is_negligible(1e-300, nothing)

    def test_a_value_that_is_not_finite_is_never_negligible_and_sets_no_scale(self) -> None:
        assert not is_negligible(np.nan, [1.0])
        assert not is_negligible(np.inf, [1.0])
        assert relative_tolerance([np.inf, np.nan, 2.0], rtol=0.5) == 1.0


#: The calls of ``np.linalg.inv`` in each module, outside ``_linalg``. An inverse that a standard error, an interval
#: or a p-value is computed from goes through ``safe_inverse``, which refuses a singular matrix and can warn about
#: an ill-conditioned one; a bare ``inv`` returns numbers for both. Lower a count when a call is replaced, and take
#: the line out at zero. A new call needs a reason to be here and not in ``safe_inverse``.
RAW_INVERSIONS: dict[str, int] = {
    "experiments/_analyses/glm.py": 1,
    "experiments/_analyses/model_selection.py": 1,
    "experiments/_analyses/split_plot.py": 5,
    "experiments/_blocking.py": 1,
    "experiments/across_blocks.py": 1,
    "experiments/compare.py": 1,
    "experiments/designs_alias.py": 1,
    "experiments/designs_constrained.py": 6,
    "experiments/designs_cost_aware.py": 1,
    "experiments/designs_life_test.py": 1,
    "experiments/designs_mixture.py": 2,
    "experiments/designs_nonlinear.py": 4,
    "experiments/designs_omars_ilp.py": 2,
    "experiments/designs_space_filling.py": 3,
    "experiments/designs_split_plot.py": 2,
    "experiments/evaluate.py": 1,
    "experiments/life_test_analysis.py": 1,
    "experiments/model_comparison.py": 1,
    "experiments/optimal_measures.py": 2,
    "experiments/reference_catalogue.py": 7,
    "experiments/sequential.py": 1,
    "experiments/surface_checks.py": 1,
    "experiments/variance_dispersion.py": 1,
    "regression/_variance_components.py": 2,
    "sensory/_conditional_logit.py": 1,
}


def test_no_module_gains_a_raw_inversion_and_a_replaced_one_lowers_its_count() -> None:
    source = Path(process_improve.__file__).parent
    found = {}
    for path in sorted(source.rglob("*.py")):
        count = path.read_text(encoding="utf-8").count("linalg.inv(")
        if count and path.name != "_linalg.py":
            found[path.relative_to(source).as_posix()] = count
    assert found == RAW_INVERSIONS


def test_the_browser_apps_python_code_has_one_raw_inversion_and_gains_no_other() -> None:
    """``web/bootstrap.py`` is not in the package, so the count above does not reach it."""
    app = Path(process_improve.__file__).parents[2] / "web" / "bootstrap.py"
    assert app.read_text(encoding="utf-8").count("linalg.inv(") == 1
