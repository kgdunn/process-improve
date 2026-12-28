"""The built-in classical arrays reproduce pyDOE3's element for element, so designs do not change.

The equivalence tests need pyDOE3; the input checks do not. The package's arrays were copied from pyDOE3's, so
the equivalence shows a change and not an error. That each array is the design it is named for is checked below,
from what defines the design.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from types import ModuleType

import numpy as np
import pytest

from process_improve.experiments import _classical


@pytest.fixture(scope="module")
def pydoe3() -> ModuleType:
    return pytest.importorskip("pyDOE3")


@pytest.mark.parametrize("k", range(1, 11))
def test_ff2n_matches_pydoe3(pydoe3: ModuleType, k: int) -> None:
    np.testing.assert_array_equal(_classical.ff2n(k), pydoe3.ff2n(k))


@pytest.mark.parametrize(
    "gen",
    [
        "a b ab",
        "A B AB",
        "a b -ab c +abc",
        "a b c abc",
        "a b c d abc abd",
        "a b c d e abcd -abce bcde",
        "a b c ab ac bc",
    ],
)
def test_fracfact_matches_pydoe3(pydoe3: ModuleType, gen: str) -> None:
    np.testing.assert_array_equal(_classical.fracfact(gen), pydoe3.fracfact(gen))


@pytest.mark.parametrize("k", range(1, 48))
def test_pbdesign_matches_pydoe3(pydoe3: ModuleType, k: int) -> None:
    try:
        expected = pydoe3.pbdesign(k)
    except (AssertionError, ValueError, IndexError):
        with pytest.raises(ValueError, match="No Plackett-Burman construction"):
            _classical.pbdesign(k)
        return
    np.testing.assert_array_equal(_classical.pbdesign(k), expected)


@pytest.mark.parametrize(("k", "center"), [(k, c) for k in range(3, 18) for c in (None, 0, 3)])
def test_bbdesign_matches_pydoe3(pydoe3: ModuleType, k: int, center: int | None) -> None:
    np.testing.assert_array_equal(_classical.bbdesign(k, center=center), pydoe3.bbdesign(k, center=center))


@pytest.mark.parametrize(
    ("k", "center", "alpha", "face"),
    [
        (k, center, alpha, face)
        for k in range(2, 7)
        for center in ((4, 4), (0, 0), (2, 1))
        for alpha, face in itertools.product(("orthogonal", "rotatable"), ("circumscribed", "inscribed", "faced"))
    ],
)
def test_ccdesign_matches_pydoe3(pydoe3: ModuleType, k: int, center: tuple[int, int], alpha: str, face: str) -> None:
    np.testing.assert_allclose(
        _classical.ccdesign(k, center=center, alpha=alpha, face=face),
        pydoe3.ccdesign(k, center=center, alpha=alpha, face=face),
        rtol=0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    ("gen", "message"),
    [
        ("ab ac", "At least one unconfounded main factor"),
        ("a a", "confounded with each other"),
        ("a c", "Use the letters"),
        ("a b ab ab", "not unique"),
        ("a b ac", "not valid"),
    ],
)
def test_fracfact_rejects_bad_generators(gen: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _classical.fracfact(gen)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: _classical.fracfact("a  b"), "does not match the number of factors"),
        (lambda: _classical.pbdesign(0), "positive integer"),
        (lambda: _classical.bbdesign(2), "at least 3"),
        (lambda: _classical.ccdesign(1), "greater than 1"),
        (lambda: _classical.ccdesign(3, alpha="wide"), 'Invalid value for "alpha"'),
        (lambda: _classical.ccdesign(3, face="outside"), 'Invalid value for "face"'),
        (lambda: _classical.ccdesign(3, center=(1, 2, 3)), "expected 2, but got 3"),
    ],
    ids=["fracfact-spacing", "pb-zero", "bb-two", "ccd-one", "ccd-alpha", "ccd-face", "ccd-center"],
)
def test_invalid_arguments_raise(build: Callable[[], object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize("n_factors", [k for k in range(1, 48) if 4 * (k // 4 + 1) not in (28, 36, 44)])
def test_a_plackett_burman_design_has_balanced_orthogonal_columns(n_factors: int) -> None:
    """The columns of N runs have ``X'X = N I`` with the column of the mean among them."""
    design = _classical.pbdesign(n_factors)
    assert design.shape[1] == n_factors
    x = np.column_stack([np.ones(len(design)), design])
    np.testing.assert_array_equal(x.T @ x, len(design) * np.eye(n_factors + 1))


@pytest.mark.parametrize("k", range(3, 18))
def test_a_box_behnken_design_estimates_each_factor_alike(k: int) -> None:
    """Three levels, every run at one distance from the center, and orthogonal columns of the main effects."""
    design = _classical.bbdesign(k, center=0)
    assert set(np.unique(design)) == {-1, 0, 1}
    assert len(np.unique((design**2).sum(axis=1))) == 1
    products = design.T @ design
    np.testing.assert_array_equal(products, np.diag(np.diag(products)))
    np.testing.assert_array_equal(design.sum(axis=0), np.zeros(k))


@pytest.mark.parametrize("k", range(2, 7))
def test_a_composite_design_is_rotatable_or_in_orthogonal_blocks_as_asked(k: int) -> None:
    """Rotatable: ``sum x_i^4 = 3 sum x_i^2 x_j^2``. "orthogonal": the cube and the star as two orthogonal blocks.

    For that, each block with its center runs holds a part of ``sum x_i^2`` equal to its part of the runs.
    """
    design = _classical.ccdesign(k, center=(4, 4), alpha="rotatable", face="circumscribed")
    products = design.T @ design  # a cube run with one sign wrong leaves the squares as they are, and not these
    np.testing.assert_allclose(products, np.diag(np.diag(products)), atol=1e-12)
    squares = design**2
    assert np.sum(squares[:, 0] ** 2) == pytest.approx(3 * np.sum(squares[:, 0] * squares[:, 1]), rel=1e-12)
    squares = _classical.ccdesign(k, center=(4, 2), alpha="orthogonal", face="circumscribed") ** 2
    cube = squares[: 2**k + 4]
    assert cube[:, 0].sum() / squares[:, 0].sum() == pytest.approx(len(cube) / len(squares), rel=1e-12)
