"""Small composite designs: Hartley's design for two factors, and cubes on Plackett-Burman columns (#788, A16).

Box and Draper (2007), section 15.6, Tables 15.12 and 15.13.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments import designs_response_surface as rs
from process_improve.experiments.designs_screening import _plackett_burman_matrix

# The axial runs are beyond the coded ranges -1 to +1 by design.
pytestmark = pytest.mark.filterwarnings("ignore:This 'ccd' design sets factors beyond the ranges given")


def _factors(k: int) -> list[Factor]:
    return [Factor(name=f"X{i + 1}", low=-1, high=1) for i in range(k)]


def _quadratic(runs: np.ndarray) -> np.ndarray:
    """Return the full quadratic model matrix, built here and not by the library."""
    k = runs.shape[1]
    pairs = [runs[:, i] * runs[:, j] for i, j in itertools.combinations(range(k), 2)]
    return np.column_stack([np.ones(len(runs)), runs, runs**2, *pairs])


def _coded(result: object, k: int) -> np.ndarray:
    return result.design[[f"X{i + 1}" for i in range(k)]].to_numpy(float)  # type: ignore[attr-defined]


def _n_terms(k: int) -> int:
    return (k + 1) * (k + 2) // 2


class TestHartleyTwoFactors:
    """Hartley's (1959) six points: the half fraction I = AB and the four axial runs."""

    def test_six_runs_and_the_half_fraction(self) -> None:
        with pytest.warns(UserWarning, match="need a center run"):
            result = generate_design(_factors(2), design_type="ccd", cube="fractional", n_center_points=0)
        runs = _coded(result, 2)
        assert result.n_runs == 6
        cube = runs[np.all(runs != 0, axis=1)]
        assert sorted(map(tuple, cube)) == [(-1.0, -1.0), (1.0, 1.0)]
        assert result.metadata["defining_relation"] == ["I=X1:X2"]

    def test_without_a_center_run_the_quadratic_does_not_fit(self) -> None:
        """Two cube runs and four axial runs give the even terms only three different settings."""
        with pytest.warns(UserWarning, match="need a center run"):
            result = generate_design(_factors(2), design_type="ccd", cube="fractional", n_center_points=0)
        assert np.linalg.matrix_rank(_quadratic(_coded(result, 2))) == _n_terms(2) - 1

    @pytest.mark.parametrize("alpha", ["orthogonal", "rotatable", "face_centered", "spherical", 1.5])
    def test_with_a_center_run_the_quadratic_fits(self, alpha: str | float) -> None:
        result = generate_design(_factors(2), design_type="ccd", cube="fractional", alpha=alpha, n_center_points=1)
        assert result.n_runs == 7
        assert np.linalg.matrix_rank(_quadratic(_coded(result, 2))) == _n_terms(2)
        assert result.metadata["full_quadratic_estimable"] is True
        assert result.metadata["resolution"] == 2

    def test_without_a_center_run_the_metadata_says_it_does_not_fit(self) -> None:
        with pytest.warns(UserWarning, match="need a center run"):
            result = generate_design(_factors(2), design_type="ccd", cube="fractional", n_center_points=0)
        assert result.metadata["full_quadratic_estimable"] is False

    def test_in_two_blocks_the_cube_block_needs_a_center_run(self) -> None:
        """Without one, the cube block's mean is X1:X2 on every run."""
        with pytest.warns(UserWarning, match="cube block's mean is the interaction"):
            lost = generate_design(
                _factors(2), design_type="ccd", cube="fractional", n_center_points=1, n_blocks=2, alpha=1.5
            )
        kept = generate_design(
            _factors(2), design_type="ccd", cube="fractional", n_center_points=[1, 1], n_blocks=2, alpha=1.5
        )
        assert lost.metadata["full_quadratic_estimable"] is False
        assert kept.metadata["full_quadratic_estimable"] is True
        blocks = kept.design["Block"].to_numpy()
        terms = np.column_stack([_quadratic(_coded(kept, 2)), blocks == blocks[0]])
        assert np.linalg.matrix_rank(terms) == _n_terms(2) + 1

    def test_more_than_two_blocks_are_refused(self) -> None:
        with pytest.raises(ValueError, match="two-run cube"):
            generate_design(_factors(2), design_type="ccd", cube="fractional", n_blocks=3)

    def test_generators_are_refused(self) -> None:
        with pytest.raises(ValueError, match="Hartley's half fraction"):
            generate_design(_factors(2), design_type="ccd", cube="fractional", generators=["X2=-X1"])


class TestPlackettBurmanCube:
    """``cube="plackett_burman"``: k columns of a Plackett-Burman design (Draper 1985; Draper and Lin 1990)."""

    def test_five_factors_take_five_columns_of_the_12_run_design(self) -> None:
        """Box and Draper: these require 22 runs, the same number as Westlake's (Table 15.13)."""
        result = generate_design(_factors(5), design_type="ccd", cube="plackett_burman", n_center_points=0)
        runs = _coded(result, 5)
        meta = result.metadata
        assert result.n_runs == 22
        assert meta["plackett_burman_runs"] == 12
        assert len(meta["columns"]) == 5
        design, _ = _plackett_burman_matrix(12)
        cube = runs[np.all(np.abs(runs) == 1, axis=1)]
        expected = design[:, [c - 1 for c in meta["columns"]]]
        assert sorted(map(tuple, cube)) == sorted(map(tuple, expected))
        assert np.linalg.matrix_rank(_quadratic(runs)) == _n_terms(5)

    def test_any_choice_of_five_columns_fits_with_the_star_and_a_center_run(self) -> None:
        """Box and Draper: all 462 choices are nonsingular, 66 of them with a repeated run."""
        design, _ = _plackett_burman_matrix(12)
        rest = rs._stack_ccd(np.empty((0, 5)), rs.orthogonal_alpha(12, 23), (0, 1))
        choices = list(itertools.combinations(range(11), 5))
        repeated = sum(len(np.unique(design[:, c], axis=0)) < 12 for c in choices)
        ranks = {np.linalg.matrix_rank(_quadratic(np.vstack([design[:, c], rest]))) for c in choices}
        assert (len(choices), repeated, ranks) == (462, 66, {_n_terms(5)})

    @pytest.mark.parametrize("k", range(3, 11))
    def test_the_composite_fits_the_full_quadratic_model(self, k: int) -> None:
        result = generate_design(_factors(k), design_type="ccd", cube="plackett_burman")
        runs, meta = _coded(result, k), result.metadata
        n_cube = meta["plackett_burman_runs"]
        assert n_cube % 4 == 0
        assert n_cube + 2 * k + 3 >= _n_terms(k)
        assert result.n_runs == n_cube + 2 * k + 3
        assert np.linalg.matrix_rank(_quadratic(runs)) == _n_terms(k)
        cube = runs[np.all(np.abs(runs) == 1, axis=1)]
        assert len(cube) == n_cube
        assert np.allclose(cube.T @ cube, n_cube * np.eye(k))  # the columns of an orthogonal array
        assert meta["repeated_cube_runs"] == n_cube - len(np.unique(cube, axis=0))

    @pytest.mark.parametrize(("k", "hartley"), [(5, 26), (7, 46), (9, 82)])
    def test_fewer_runs_than_hartleys_composite_design(self, k: int, hartley: int) -> None:
        """Hartley's numbers of points in Box and Draper's Table 15.12, without center runs."""
        result = generate_design(_factors(k), design_type="ccd", cube="plackett_burman", n_center_points=0)
        assert result.n_runs < hartley

    def test_a_larger_design_when_the_smallest_fits_no_choice_tried(self) -> None:
        """Eight factors with three center runs: the 28-run design fits no set of columns tried."""
        result = generate_design(_factors(8), design_type="ccd", cube="plackett_burman")
        assert result.metadata["plackett_burman_runs"] > 28

    def test_many_center_runs_count_as_one_setting(self) -> None:
        """Fourteen center runs add one to the rank, not fourteen: seven factors still need 24 cube runs."""
        result = generate_design(_factors(7), design_type="ccd", cube="plackett_burman", n_center_points=14)
        assert result.metadata["plackett_burman_runs"] == 24
        assert np.linalg.matrix_rank(_quadratic(_coded(result, 7))) == _n_terms(7)

    @pytest.mark.parametrize("rule", ["orthogonal", "uniform_precision"])
    def test_center_runs_by_rule_count_the_plackett_burman_cube(self, rule: str) -> None:
        result = generate_design(_factors(5), design_type="ccd", cube="plackett_burman", n_center_points=rule)
        expected = rs.ccd_center_points(rule, 12, 5)
        assert result.n_runs == 12 + 10 + expected
        assert np.max(np.abs(_coded(result, 5))) == pytest.approx(12**0.25)

    def test_no_design_tried_fits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(rs, "_DESIGNS_TRIED", 1)
        with pytest.raises(ValueError, match="No Plackett-Burman cube of up to 28 runs"):
            generate_design(_factors(8), design_type="ccd", cube="plackett_burman")

    def test_every_run_on_one_sphere_is_refused(self) -> None:
        with pytest.raises(ValueError, match="lies on one sphere"):
            generate_design(
                _factors(5), design_type="ccd", cube="plackett_burman", alpha="spherical", n_center_points=0
            )

    def test_two_factors_are_refused(self) -> None:
        with pytest.raises(ValueError, match="at least 3 factors"):
            generate_design(_factors(2), design_type="ccd", cube="plackett_burman")

    def test_inscribed_is_refused(self) -> None:
        with pytest.raises(ValueError, match="inscribed"):
            generate_design(_factors(5), design_type="ccd", cube="plackett_burman", alpha="inscribed")

    @pytest.mark.parametrize("alpha", ["rotatable", "face_centered", 1.8])
    def test_the_axial_distance_is_the_one_asked_for(self, alpha: str | float) -> None:
        result = generate_design(_factors(5), design_type="ccd", cube="plackett_burman", alpha=alpha)
        expected = {"rotatable": 12**0.25, "face_centered": 1.0}.get(alpha, alpha)  # type: ignore[call-overload]
        assert np.max(np.abs(_coded(result, 5))) == pytest.approx(expected)

    def test_replicated(self) -> None:
        result = generate_design(_factors(5), design_type="ccd", cube="plackett_burman", n_replicates=2)
        assert result.n_runs == 2 * 22 + 3

    @pytest.mark.parametrize(("k", "n_center_points"), [(4, 1), (5, 3), (6, 1), (10, 1)])
    def test_in_two_blocks_the_quadratic_fits_beside_the_block_mean(self, k: int, n_center_points: int) -> None:
        result = generate_design(
            _factors(k), design_type="ccd", cube="plackett_burman", n_blocks=2, n_center_points=n_center_points
        )
        runs = _coded(result, k)
        axial = np.sum(runs != 0, axis=1) == 1
        blocks = result.design["Block"].to_numpy()
        assert result.metadata["alpha_rule"] == "orthogonal_blocks"
        assert len(set(blocks[axial])) == 1
        assert set(blocks[axial]).isdisjoint(blocks[np.all(np.abs(runs) == 1, axis=1)])
        terms = np.column_stack([_quadratic(runs), blocks == blocks[0]])
        assert np.linalg.matrix_rank(terms) == _n_terms(k) + 1

    def test_more_than_two_blocks_are_refused(self) -> None:
        with pytest.raises(ValueError, match="Plackett-Burman cube is blocked as its cube and its axial runs"):
            generate_design(_factors(5), design_type="ccd", cube="plackett_burman", n_blocks=3)

    def test_generators_name_the_cube_asked_for(self) -> None:
        with pytest.raises(ValueError, match="cube='plackett_burman' does not use them"):
            generate_design(_factors(5), design_type="ccd", cube="plackett_burman", resolution=5)
