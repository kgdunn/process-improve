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
from process_improve._linalg import DEFAULT_COND_LIMIT, is_singular, one_blas_thread, safe_inverse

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
