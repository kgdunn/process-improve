"""A region that limits make flat or thin is sampled uniformly (#1661).

``A + B >= 0.3`` with ``A + B <= 0.3`` leaves a plane, which rejection never hits, so
hit-and-run chains take over. Their directions had an isotropic part, and a direction
that leaves the plane has a chord of length zero: the chains stayed at their starts,
which are random weightings of the vertices and not uniform. A slab thinner than about
1% of the region failed the same way, more mildly. Every expected value here is a closed
form of the uniform distribution.
"""

from __future__ import annotations

import numpy as np
import pytest

from process_improve.experiments import Factor
from process_improve.experiments._uniform_sampling import _ALONG, UniformSampler, _box_chord, _linear_row
from process_improve.experiments.region import DesignRegion

#: What a moment of 40,000 dependent draws may miss its closed form by: 4 or more of its standard
#: deviations over seeds, which are 0.9% at most, and 1.5% in a wedge. The defect missed by 20% and more.
_NEAR = 0.04
_NEAR_IN_A_WEDGE = 0.08
_DRAWS = 40_000


def _blends(*limits: str) -> DesignRegion:
    return DesignRegion([Factor(name=name, type="mixture") for name in "ABCD"], list(limits))


def _settings(names: str, *limits: str) -> DesignRegion:
    return DesignRegion([Factor(name=name, low=0, high=1) for name in names], list(limits))


def _sample(region: DesignRegion) -> np.ndarray:
    points = region.sample(_DRAWS, np.random.default_rng(0))
    assert region.feasible(points).all()
    return points


@pytest.mark.parametrize("width", [0.0, 1e-10, 1e-8, 1e-6, 1e-4])
def test_blends_between_two_limits_that_meet_or_nearly_meet_are_uniform(width: float) -> None:
    """With ``A + B`` held at 0.3, ``A`` is uniform on 0 to 0.3 and ``C`` on 0 to 0.7 (the issue's case)."""
    points = _sample(_blends("A + B >= 0.3", f"A + B <= {0.3 + width!r}"))
    np.testing.assert_allclose(np.mean(points[:, 0] ** 2), 0.3**2 / 3, rtol=_NEAR)  # 0.0240 before
    np.testing.assert_allclose(np.mean(points[:, 2] ** 2), 0.7**2 / 3, rtol=_NEAR)  # 0.1322 before
    np.testing.assert_allclose(points[:, 0].mean(), 0.15, rtol=_NEAR)
    assert points[:, 0].min() < 0.003
    assert points[:, 0].max() > 0.297


@pytest.mark.parametrize("width", [0.0, 1e-10, 1e-8, 1e-6, 1e-4])
def test_settings_between_two_limits_that_meet_or_nearly_meet_are_uniform(width: float) -> None:
    """With ``T + U`` held at 1, coded ``T`` is uniform on -1 to 1, and so is the free ``V``: variance 1/3."""
    points = _sample(_settings("TUV", "T + U >= 1", f"T + U <= {1 + width!r}"))
    np.testing.assert_allclose(points.var(axis=0), 1 / 3, rtol=_NEAR)  # 0.069 and 0.067 before
    np.testing.assert_allclose(points.mean(axis=0), 0.0, atol=_NEAR)
    assert points[:, 0].min() < -0.98  # the sampled T did not reach the ends of its range
    assert points[:, 0].max() > 0.98


@pytest.mark.parametrize("opening", [1e-3, 1e-7, 1e-10])
def test_a_thin_wedge_is_weighted_by_its_thickness(opening: float) -> None:
    """Between ``T + U <= 1`` and ``T + (1 + opening) U >= 1`` the thickness grows with ``U``: its density is ``2 U``.

    So ``U`` has mean 2/3 and variance 1/18 (coded: 1/3 and 4/18). Neither limit is parallel to
    the other, so chains kept to one plane would weight the wedge by where they started.
    """
    points = _sample(_settings("TUV", "T + U <= 1", f"T + {1 + opening!r}*U >= 1"))
    np.testing.assert_allclose(points[:, 1].mean(), 1 / 3, rtol=_NEAR_IN_A_WEDGE)
    np.testing.assert_allclose(points[:, 1].var(), 4 / 18, rtol=_NEAR_IN_A_WEDGE)
    np.testing.assert_allclose(points[:, 2].var(), 1 / 3, rtol=_NEAR_IN_A_WEDGE)


def test_two_planes_at_once_leave_a_uniform_rectangle() -> None:
    """``T + U = 1`` and ``V + W = 0.5`` in four factors: coded ``T`` on -1 to 1, coded ``V`` on -1 to 0."""
    points = _sample(_settings("TUVW", "T + U >= 1", "T + U <= 1", "V + W >= 0.5", "V + W <= 0.5"))
    np.testing.assert_allclose(points[:, 0].var(), 1 / 3, rtol=_NEAR)
    np.testing.assert_allclose(points[:, 2].mean(), -0.5, rtol=_NEAR)
    np.testing.assert_allclose(points[:, 2].var(), 1 / 12, rtol=_NEAR)


def test_limits_that_fix_two_components_leave_the_others_uniform() -> None:
    """``A + B >= 0.3`` with ``A <= 0.1`` and ``B <= 0.2`` fixes both: no pair of limits is an equality by itself."""
    points = _sample(_blends("A + B >= 0.3", "A <= 0.1", "B <= 0.2"))
    np.testing.assert_allclose(points[:, :2], [[0.1, 0.2]] * _DRAWS, atol=1e-9)
    np.testing.assert_allclose(points[:, 2].mean(), 0.35, rtol=_NEAR)
    np.testing.assert_allclose(points[:, 2].var(), 0.7**2 / 12, rtol=_NEAR)


def test_a_limit_that_leaves_one_component_out_gives_a_uniform_triangle() -> None:
    """``A + B + C >= 1`` puts ``D`` at 0: the others are uniform on their simplex, mean 1/3 and variance 1/18."""
    points = _sample(_blends("A + B + C >= 1"))
    np.testing.assert_allclose(points[:, 3], 0.0, atol=1e-9)
    np.testing.assert_allclose(points[:, :3].mean(axis=0), 1 / 3, rtol=_NEAR)
    np.testing.assert_allclose(points[:, :3].var(axis=0), 1 / 18, rtol=_NEAR)


def test_a_piece_that_is_flat_where_the_region_is_not_is_sampled_along_its_length() -> None:
    """With ``T + U + 0.1 W`` held at 1, the piece that leaves ``W`` out is the line ``T + U = 1``.

    On it coded ``T`` is uniform on -1 to 1. Where ``W`` is used (4 to 10), ``T`` and ``U`` are
    uniform on the triangle ``T + U <= 0.6``: coded ``T`` has variance ``4 * 0.6**2 / 18``. A
    direction from the spread of all the known points left the line, so those chains did not move.
    """
    factors = [Factor(name="T", low=0, high=1), Factor(name="U", low=0, high=1)]
    factors.append(Factor(name="W", low=0, high=10, min_when_used=4))
    points = _sample(DesignRegion(factors, ["T + U + 0.1*W >= 1", "T + U + 0.1*W <= 1"]))
    left_out = points[:, 2] <= -1 + 1e-9
    assert 0.1 < left_out.mean() < 0.9
    np.testing.assert_allclose(points[left_out, 0].var(), 1 / 3, rtol=_NEAR_IN_A_WEDGE)  # 0.63 before
    np.testing.assert_allclose(points[~left_out, 0].var(), 4 * 0.6**2 / 18, rtol=_NEAR_IN_A_WEDGE)
    np.testing.assert_allclose(points[~left_out, 2].mean(), 0.2, rtol=_NEAR_IN_A_WEDGE)


def test_limits_that_meet_only_within_the_tolerance_are_sampled() -> None:
    """``0.1 + 0.2`` is ``0.30000000000000004``: the two limits leave no point exactly, and one plane in effect."""
    points = _sample(_blends(f"A + B >= {0.1 + 0.2!r}", "A + B <= 0.3"))
    np.testing.assert_allclose(np.mean(points[:, 0] ** 2), 0.3**2 / 3, rtol=_NEAR)


def test_a_limit_the_direction_runs_along_does_not_cut_the_chord() -> None:
    """At a point on ``x + y <= 1`` a direction along it, off by rounding, keeps its whole chord in the box."""
    sampler = UniformSampler(
        [_linear_row(np.array([1.0, 1.0]), 1.0)], (np.zeros(2), np.ones(2)), lambda m: np.zeros((m, 2))
    )
    x = np.array([[0.5, 0.5]])
    along = np.array([[1.0, -1.0]]) / np.sqrt(2)
    for tilt in (0.0, 1e-16, -1e-16):  # the limit's left side grows, or falls, by rounding only
        t_lo, t_hi = sampler._chord(x, along + tilt)
        np.testing.assert_allclose([t_lo[0], t_hi[0]], [-np.sqrt(0.5), np.sqrt(0.5)])
    t_lo, t_hi = sampler._chord(x, np.array([[1.0, 1.0]]) / np.sqrt(2))  # into the limit: no room ahead
    np.testing.assert_allclose([t_lo[0], t_hi[0]], [-np.sqrt(0.5), 0.0], atol=1e-15)


def test_a_coordinate_the_direction_does_not_move_is_not_cut_by_its_bounds() -> None:
    """A coordinate at its bound, with a step in it that is rounding only, leaves the chord to the other bounds."""
    x = np.array([[0.0, 0.5]])
    low, high = np.zeros(2), np.ones(2)
    t_lo, t_hi = _box_chord(x, np.array([[_ALONG / 10, 1.0]]), low, high)
    np.testing.assert_allclose([t_lo[0], t_hi[0]], [-0.5, 0.5])
    t_lo, t_hi = _box_chord(x, np.array([[_ALONG * 10, 1.0]]), low, high)  # a real step: the bound cuts
    np.testing.assert_allclose([t_lo[0], t_hi[0]], [0.0, 0.5])
