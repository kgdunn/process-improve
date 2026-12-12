"""Tests for the generate_design() unified design generation API."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments._orthogonal_arrays import orthogonal_array
from process_improve.experiments.crossed_arrays import cross_arrays
from process_improve.experiments.designs import _DESIGN_REGISTRY, _OPTIMAL_FAMILIES, _auto_select, generate_design
from process_improve.experiments.designs_screening import plackett_burman_runs, projection_columns
from process_improve.experiments.factor import Constraint, Factor, FactorType

_HAS_PYOPTEX = False
try:
    import pyoptex  # noqa: F401

    _HAS_PYOPTEX = True
except ImportError:
    pass

_skip_no_pyoptex = pytest.mark.skipif(not _HAS_PYOPTEX, reason="pyoptex not installed")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _continuous_factors(n: int, names: str | None = None) -> list[Factor]:
    """Create n continuous factors with default ranges."""
    if names and len(names) >= n:
        return [Factor(name=names[i], low=0, high=10) for i in range(n)]
    return [Factor(name=f"X{i + 1}", low=0, high=10) for i in range(n)]


# ---------------------------------------------------------------------------
# Factor / Constraint validation
# ---------------------------------------------------------------------------


class TestFactor:
    """Test the Factor Pydantic model validation."""

    def test_continuous_factor(self) -> None:
        """Continuous factor should store low, high, center, and range."""
        f = Factor(name="T", low=150, high=200, units="degC")
        assert f.type == FactorType.continuous
        assert f.center == 175.0
        assert f.range == (150, 200)

    def test_continuous_requires_low_high(self) -> None:
        """Continuous factor without low/high should raise ValueError."""
        with pytest.raises(ValueError, match="require 'low' and 'high'"):
            Factor(name="T")

    def test_continuous_low_ge_high(self) -> None:
        """Continuous factor with low >= high should raise ValueError."""
        with pytest.raises(ValueError, match="must be less than"):
            Factor(name="T", low=200, high=100)

    def test_categorical_factor(self) -> None:
        """Categorical factor should store levels."""
        f = Factor(name="Cat", type="categorical", levels=["A", "B", "C"])
        assert f.type == FactorType.categorical
        assert f.levels == ["A", "B", "C"]

    def test_categorical_requires_levels(self) -> None:
        """Categorical factor without levels should raise ValueError."""
        with pytest.raises(ValueError, match="require 'levels'"):
            Factor(name="Cat", type="categorical")

    def test_mixture_factor_defaults(self) -> None:
        """Mixture factor should default to low=0, high=1."""
        f = Factor(name="x1", type="mixture")
        assert f.low == 0.0
        assert f.high == 1.0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"low": float("nan"), "high": 1}, "finite"),
            ({"low": 0, "high": float("inf")}, "finite"),
            ({"type": "mixture", "low": 0.8, "high": 0.2}, "must be less than"),
            ({"type": "mixture", "low": -0.2}, "0 <= low < high <= 1"),
            ({"type": "mixture", "high": 2}, "0 <= low < high <= 1"),
            ({"type": "mixture", "low": float("nan")}, "finite"),
            ({"type": "categorical", "levels": ["a", None]}, "cannot be missing"),
            ({"type": "categorical", "levels": [1, float("nan")]}, "cannot be missing"),
            ({"type": "categorical", "levels": ["a", "b", "a"]}, "distinct"),
        ],
    )
    def test_invalid_bounds_and_levels_raise(self, kwargs: dict, match: str) -> None:
        """NaN bounds turned every row of the design into NaN; bad mixture bounds failed late or not at all."""
        with pytest.raises(ValueError, match=match):
            Factor(name="F", **kwargs)

    def test_from_data_on_missing_data_raises(self) -> None:
        import pandas as pd

        with pytest.raises(ValueError, match="finite"):
            Factor.from_data(pd.Series([float("nan")] * 3, name="A"))

    def test_from_data_continuous_infers_range(self) -> None:
        """from_data should infer low/high from the data when not given."""
        import pandas as pd

        series = pd.Series([4.0, 6.5, 8.0, 5.0], name="Pressure")
        f = Factor.from_data(series, type="continuous")
        assert f.name == "Pressure"
        assert f.type == FactorType.continuous
        assert f.range == (4.0, 8.0)

    def test_from_data_continuous_explicit_range(self) -> None:
        """Explicit low/high should override the inferred range."""
        import pandas as pd

        f = Factor.from_data(pd.Series([5, 6, 7]), name="B", type="continuous", low=4, high=8)
        assert f.range == (4, 8)

    def test_from_data_categorical_infers_levels(self) -> None:
        """from_data should infer categorical levels from unique values."""
        import pandas as pd

        series = pd.Series(["ST", "VD", "ST", "VD"], name="Mode")
        f = Factor.from_data(series, type="categorical")
        assert f.type == FactorType.categorical
        assert f.levels == ["ST", "VD"]

    def test_from_data_categorical_with_explicit_levels(self) -> None:
        """An explicit `levels` argument overrides the inferred unique values."""
        import pandas as pd

        f = Factor.from_data(
            pd.Series(["A", "B"], name="x"),
            type="categorical",
            levels=["A", "B", "C"],
        )
        assert f.levels == ["A", "B", "C"]

    def test_from_data_requires_name(self) -> None:
        """from_data should error when no name is available."""
        with pytest.raises(ValueError, match="name"):
            Factor.from_data([1, 2, 3], type="continuous")

    def test_constraint(self) -> None:
        """Constraint should default to type='linear'."""
        c = Constraint(expression="A + B <= 1.0")
        assert c.type == "linear"


# ---------------------------------------------------------------------------
# DesignResult
# ---------------------------------------------------------------------------


class TestDesignResult:
    """Test the DesignResult container."""

    def test_repr(self) -> None:
        """DesignResult repr should include type, runs, and factors."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        r = repr(result)
        assert "full_factorial" in r
        assert "runs=4" in r
        assert "factors=2" in r


# ---------------------------------------------------------------------------
# Full Factorial
# ---------------------------------------------------------------------------


class TestFullFactorial:
    """Test full factorial design generation."""

    def test_2_factors(self) -> None:
        """2-factor full factorial should produce 4 runs."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        assert result.n_runs == 4
        assert result.n_factors == 2
        assert result.design_type == "full_factorial"
        assert result.factor_names == ["A", "B"]

    def test_3_factors(self) -> None:
        """3-factor full factorial should produce 8 runs."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        assert result.n_runs == 8

    def test_with_center_points(self) -> None:
        """Full factorial with center points should add extra runs."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=3)
        assert result.n_runs == 7  # 4 factorial + 3 center

    def test_coded_values(self) -> None:
        """Coded design values should be -1 or +1."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        for col in result.factor_names:
            vals = result.design[col].unique()
            assert set(vals) <= {-1.0, 1.0}

    def test_actual_values(self) -> None:
        """Actual design values should match factor low/high."""
        factors = [Factor(name="T", low=100, high=200), Factor(name="P", low=1, high=5)]
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)
        t_vals = set(result.design_actual["T"].unique())
        p_vals = set(result.design_actual["P"].unique())
        assert t_vals == {100.0, 200.0}
        assert p_vals == {1.0, 5.0}

    def test_reproducible_randomization(self) -> None:
        """Same seed should produce the same run order."""
        factors = _continuous_factors(3, "ABC")
        r1 = generate_design(factors, design_type="full_factorial", random_state=123, n_center_points=0)
        r2 = generate_design(factors, design_type="full_factorial", random_state=123, n_center_points=0)
        assert r1.run_order == r2.run_order
        # run_order should be a permutation
        assert sorted(r1.run_order) == list(range(1, r1.n_runs + 1))

    def test_different_seeds_different_order(self) -> None:
        """Different seeds should produce different run orders."""
        factors = _continuous_factors(4)  # 16 runs to reduce chance of collision
        r1 = generate_design(factors, design_type="full_factorial", random_state=1, n_center_points=0)
        r2 = generate_design(factors, design_type="full_factorial", random_state=999, n_center_points=0)
        # run_order should be a permutation of original rows (1-based)
        assert sorted(r1.run_order) == list(range(1, r1.n_runs + 1))
        assert sorted(r2.run_order) == list(range(1, r2.n_runs + 1))
        # With 16 runs, extremely unlikely to be the same with different seeds
        assert r1.run_order != r2.run_order

    def test_replication(self) -> None:
        """Replication should double the number of runs."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0, n_replicates=2)
        assert result.n_runs == 8  # 4 * 2

    def test_blocking(self) -> None:
        """Blocking should add a Block column."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="full_factorial", n_center_points=0, n_blocks=2)
        assert result.blocks is not None
        assert set(result.blocks) == {1, 2}
        assert "Block" in result.design.columns


# ---------------------------------------------------------------------------
# Fractional Factorial
# ---------------------------------------------------------------------------


class TestFractionalFactorial:
    """Test fractional factorial design generation."""

    def test_5_factors_res_3(self) -> None:
        """5-factor resolution III fractional factorial should have 8 runs."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(factors, design_type="fractional_factorial", resolution=3, n_center_points=0)
        assert result.n_runs == 8  # 2^(5-2)
        assert result.n_factors == 5

    def test_coded_values(self) -> None:
        """Fractional factorial coded values should be -1 or +1."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(factors, design_type="fractional_factorial", resolution=3, n_center_points=0)
        for col in result.factor_names:
            vals = result.design[col].unique()
            assert set(vals) <= {-1.0, 1.0}

    def test_with_generators(self) -> None:
        """Explicit generators should produce the specified confounding pattern."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        result = generate_design(
            factors,
            design_type="fractional_factorial",
            generators=["D=ABC"],
            n_center_points=0,
        )
        assert result.n_runs == 8  # 2^3 = 8 (since D=ABC is a 2^(4-1))
        assert result.generators == ["D=ABC"]


# ---------------------------------------------------------------------------
# Plackett-Burman
# ---------------------------------------------------------------------------


class TestPlackettBurman:
    """Test Plackett-Burman screening design."""

    def test_7_factors(self) -> None:
        """7-factor PB should produce 8 runs."""
        factors = _continuous_factors(7)
        result = generate_design(factors, design_type="plackett_burman", n_center_points=0)
        assert result.n_runs == 8
        assert result.n_factors == 7

    def test_11_factors(self) -> None:
        """11-factor PB should produce 12 runs."""
        factors = _continuous_factors(11)
        result = generate_design(factors, design_type="plackett_burman", n_center_points=0)
        assert result.n_runs == 12

    def test_coded_values(self) -> None:
        """PB coded values should be -1 or +1."""
        factors = _continuous_factors(7)
        result = generate_design(factors, design_type="plackett_burman", n_center_points=0)
        for col in result.factor_names:
            vals = result.design[col].unique()
            assert set(vals) <= {-1.0, 1.0}

    @pytest.mark.parametrize(
        ("k", "construction", "sizes"), [(23, "I+C(paley_q=23)", {0, 8}), (35, "cyclic_row_36", {4, 12})]
    )
    def test_24_and_36_runs_are_the_cyclic_designs_plackett_and_burman_printed(
        self, k: int, construction: str, sizes: set[int]
    ) -> None:
        """Not the 12-run design doubled, nor Paley's second construction: no product of three columns is aliased.

        |J|, the absolute sum of a product of three columns, takes only the sizes of the designs written
        from Plackett and Burman's rows (Montgomery's Table 8.23); the doubled 24-run design has |J| = 24.
        """
        result = generate_design(_continuous_factors(k), design_type="plackett_burman", n_center_points=0)
        assert result.metadata["construction"] == construction
        x = result.design[result.factor_names].to_numpy(dtype=float)
        j_sizes = {abs(round(np.prod(x[:, list(c)], axis=1).sum())) for c in itertools.combinations(range(k), 3)}
        assert j_sizes == sizes
        assert np.allclose(x.T @ x, len(x) * np.eye(k))

    @pytest.mark.parametrize(
        ("budget", "options", "n_runs"),
        [
            (12, {"n_center_points": 0}, 12),
            (15, {}, 15),
            (27, {"n_replicates": 2}, 27),
            (20, {"n_center_points": 0}, 20),
        ],
        ids=["12 runs", "and the 3 center points", "twice, and the 3 center points", "20 runs"],
    )
    def test_the_budget_sizes_the_design(self, budget: int, options: dict, n_runs: int) -> None:
        """Six factors are not held to 8 runs (#1586)."""
        result = generate_design(_continuous_factors(6), design_type="plackett_burman", budget=budget, **options)
        assert result.n_runs == n_runs

    def test_six_factors_in_12_runs_alias_no_main_effect_completely_with_an_interaction(self) -> None:
        """|r| = 1/3 between each main effect and each two-factor interaction it is aliased with, not 1 as in 8 runs."""
        result = generate_design(_continuous_factors(6), design_type="plackett_burman", budget=12, n_center_points=0)
        x = result.design[result.factor_names].to_numpy(dtype=float)
        products = np.column_stack([x[:, i] * x[:, j] for i, j in itertools.combinations(range(6), 2)])
        assert np.abs(x.T @ products).max() == 12 / 3

    @pytest.mark.parametrize(
        ("k", "budget", "n_runs", "message"),
        [
            (4, 12, 8, r"at most 8 runs here, the runs of the half fraction \(use design_type='full_factorial'"),
            (6, 10, 8, r"multiple of 4 runs that a Hadamard matrix is built for, so 8 is the largest that fits"),
            (2, 8, 4, r"2 factors has at most 4 runs here \(use"),
        ],
        ids=["the half fraction", "a multiple of 4", "the smallest design"],
    )
    def test_a_budget_it_does_not_fill_warns(self, k: int, budget: int, n_runs: int, message: str) -> None:
        """The design is the largest that fits, at most the half fraction; fewer runs than the budget leaves warn."""
        with pytest.warns(UserWarning, match=message):
            result = generate_design(
                _continuous_factors(k), design_type="plackett_burman", budget=budget, n_center_points=0
            )
        assert result.n_runs == n_runs

    def test_a_budget_below_the_smallest_design_is_refused(self) -> None:
        """Six factors need 8 runs."""
        with pytest.raises(
            ValueError, match=r"7 run\(s\) for a Plackett-Burman design of 6 .* smallest such design has 8"
        ):
            generate_design(_continuous_factors(6), design_type="plackett_burman", budget=7, n_center_points=0)

    def test_six_factors_in_32_runs_are_the_half_fraction_of_resolution_vi(self) -> None:
        """Too many sets of columns to try them all: columns added one at a time, then exchanged, find it."""
        result = generate_design(_continuous_factors(6), design_type="plackett_burman", budget=32, n_center_points=0)
        assert result.metadata["column_search"] == "exchange"
        x = result.design[result.factor_names].to_numpy(dtype=float)
        aliased = [
            w for r in range(1, 7) for w in itertools.combinations(range(6), r) if np.prod(x[:, list(w)], axis=1).sum()
        ]
        assert aliased == [(0, 1, 2, 3, 4, 5)]  # the one word, I = ABCDEF

    def test_twelve_factors_in_24_runs_alias_less_than_the_first_twelve_columns(self) -> None:
        """Columns taken from all twelve, one at a time, then exchanged: lower A3 than the first twelve columns."""
        result = generate_design(_continuous_factors(12), design_type="plackett_burman", budget=24, n_center_points=0)
        assert result.metadata["column_search"] == "exchange"
        full = generate_design(_continuous_factors(23), design_type="plackett_burman", n_center_points=0)
        x, first = (r.design[r.factor_names].to_numpy(dtype=float) for r in (result, full))

        def a3(columns: np.ndarray) -> int:
            return sum(
                round(np.prod(columns[:, list(c)], axis=1).sum()) ** 2 for c in itertools.combinations(range(12), 3)
            )

        assert a3(x) < a3(first[:, :12])

    def test_a_design_of_more_runs_than_are_searched_keeps_its_first_columns(self) -> None:
        """Its agreement moments could overflow, so the columns are not searched."""
        assert projection_columns(np.ones((260, 5)), 3) == ([0, 1, 2], "first")
        assert (plackett_burman_runs(10, 239), plackett_burman_runs(10, 1000)) == (232, 256)  # 236 is not built


# ---------------------------------------------------------------------------
# Box-Behnken
# ---------------------------------------------------------------------------


class TestBoxBehnken:
    """Test Box-Behnken response surface design."""

    def test_3_factors(self) -> None:
        """3-factor BB should produce 15 runs (with 3 center points)."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="box_behnken", n_center_points=3)
        assert result.n_runs == 15
        assert result.n_factors == 3

    def test_4_factors(self) -> None:
        """4-factor BB should produce 27 runs (with 3 center points)."""
        factors = _continuous_factors(4)
        result = generate_design(factors, design_type="box_behnken", n_center_points=3)
        assert result.n_factors == 4
        assert result.n_runs == 27

    def test_values_in_range(self) -> None:
        """BB coded values should be within [-1, +1]."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="box_behnken", n_center_points=3)
        for col in result.factor_names:
            vals = result.design[col].values
            assert np.all(np.abs(vals) <= 1.0 + 1e-10)

    def test_requires_3_factors(self) -> None:
        """BB should require at least 3 factors."""
        factors = _continuous_factors(2, "AB")
        with pytest.raises(ValueError, match="at least 3"):
            generate_design(factors, design_type="box_behnken")


# ---------------------------------------------------------------------------
# CCD
# ---------------------------------------------------------------------------


class TestCCD:
    """Test Central Composite Design."""

    def test_2_factors_rotatable(self) -> None:
        """Rotatable CCD should have alpha > 1."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha="rotatable")
        assert result.n_factors == 2
        assert result.alpha is not None
        assert result.alpha > 1.0

    def test_3_factors(self) -> None:
        """3-factor CCD should produce more than 14 runs."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="ccd", n_center_points=3)
        assert result.n_factors == 3
        assert result.n_runs > 14

    def test_face_centered(self) -> None:
        """Face-centered CCD should have alpha == 1."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha="face_centered")
        assert result.alpha == pytest.approx(1.0)

    def test_axial_points_present(self) -> None:
        """Rotatable CCD should have values outside [-1, +1]."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha="rotatable")
        max_abs = max(result.design[col].abs().max() for col in result.factor_names)
        assert max_abs > 1.0

    def test_axial_runs_beyond_the_ranges_are_recorded_and_warned_about(self) -> None:
        """A rotatable CCD asked for -0.68 wt% silane, without a word."""
        factors = [Factor(name="Silane", low=0, high=2, units="wt%"), Factor(name="Ra", low=1, high=5)]
        with pytest.warns(UserWarning, match=r"Silane from -0\.4142 to 2\.414 wt% against a range of 0 to 2"):
            result = generate_design(factors, design_type="ccd", alpha="rotatable")
        beyond = result.metadata["runs_beyond_ranges"]
        assert beyond["Silane"] == {"lowest": pytest.approx(1 - 2**0.5), "highest": pytest.approx(1 + 2**0.5)}
        assert set(beyond) == {"Silane", "Ra"}

    @pytest.mark.parametrize("alpha", ["face_centered", "inscribed"])
    def test_a_ccd_inside_the_ranges_is_silent(self, alpha: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = generate_design(_continuous_factors(3, "ABC"), design_type="ccd", alpha=alpha)
        assert "runs_beyond_ranges" not in result.metadata

    def test_a_hard_limit_makes_the_default_ccd_face_centred(self) -> None:
        """A rotatable CCD steps past a range that is a limit of the process: 0.59 bar on a 1 to 3 bar vessel."""
        factors = [
            Factor(name="Pressure", low=1, high=3, units="bar", hard_limits=True),
            Factor(name="T", low=20, high=60),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = generate_design(factors, design_type="ccd")
        assert result.alpha == pytest.approx(1.0)
        assert result.design_actual["Pressure"].between(1, 3).all()
        assert "hard limit" in result.metadata["alpha_reason"]

    def test_a_ccd_past_a_hard_limit_is_refused(self) -> None:
        factors = [
            Factor(name="Pressure", low=1, high=3, units="bar", hard_limits=True),
            Factor(name="T", low=20, high=60),
        ]
        with pytest.raises(ValueError, match=r"past their hard limits: Pressure from 0\.5858 to 3\.414 bar"):
            generate_design(factors, design_type="ccd", alpha="rotatable")

    def test_an_alpha_asked_for_is_kept_inside_hard_limits(self) -> None:
        factors = [Factor(name="Pressure", low=1, high=3, hard_limits=True), Factor(name="T", low=20, high=60)]
        result = generate_design(factors, design_type="ccd", alpha="inscribed")
        assert "alpha_reason" not in result.metadata
        assert result.design_actual["Pressure"].between(1, 3).all()

    def test_inscribed(self) -> None:
        """Inscribed CCD keeps all points within the coded cube."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha="inscribed")
        assert result.n_factors == 2

    def test_inscribed_reports_the_axial_to_cube_ratio(self) -> None:
        """The inscribed CCD shrinks the cube to +/-1/alpha; alpha is the ratio, not the 1.0 of the axial runs."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="ccd", alpha="inscribed")
        coded = result.design[result.factor_names].to_numpy(dtype=float)
        cube = coded[np.all(coded != 0, axis=1)]
        assert result.alpha == pytest.approx(8**0.25)
        assert np.allclose(np.abs(cube), 1 / result.alpha)
        assert result.metadata["face"] == "inscribed"
        assert result.metadata["alpha_rule"] == "inscribed"

    @pytest.mark.parametrize(
        ("k", "cube", "generators"),
        [(2, "full", None), (3, "full", None), (5, "fractional", ["E=ABCD"]), (8, "fractional", ["G=ABCD", "H=ABEF"])],
    )
    def test_spherical_puts_the_axial_runs_at_the_corners_distance(
        self, k: int, cube: str, generators: list[str] | None
    ) -> None:
        """Box and Draper's Table 15.2: alpha = k ** 0.5, so every run but the center is on one sphere."""
        names = "ABCDEFGH"[:k]
        result = generate_design(
            _continuous_factors(k, names), design_type="ccd", alpha="spherical", cube=cube, generators=generators
        )
        coded = result.design[result.factor_names].to_numpy(dtype=float)
        radius = np.linalg.norm(coded, axis=1)
        assert result.alpha == pytest.approx(k**0.5)
        assert np.allclose(radius[radius > 0], k**0.5)
        assert result.metadata["alpha_rule"] == "spherical"
        assert result.metadata["face"] == "circumscribed"

    @pytest.mark.parametrize(
        ("alpha", "face", "rule"),
        [
            ("rotatable", "circumscribed", "rotatable"),
            ("face_centered", "faced", "face_centered"),
            (1.5, "circumscribed", "user"),
        ],
    )
    @pytest.mark.parametrize("cube", ["full", "fractional"])
    def test_face_names_the_geometry_in_both_cube_types(
        self, alpha: str | float, face: str, rule: str, cube: str
    ) -> None:
        """'face' meant the geometry for a full cube but the alpha rule for a fractional one."""
        result = generate_design(_continuous_factors(5, "ABCDE"), design_type="ccd", alpha=alpha, cube=cube)
        assert result.metadata["face"] == face
        assert result.metadata["alpha_rule"] == rule

    @pytest.mark.parametrize("alpha", ["rotatable", "face_centered", "inscribed", None, 1.5])
    def test_one_factor_raises_value_error(self, alpha: str | float | None) -> None:
        """pyDOE3 guards n > 1 with an assert, so the outcome depended on python -O."""
        with pytest.raises(ValueError, match="at least 2 factors"):
            generate_design(_continuous_factors(1, "A"), design_type="ccd", alpha=alpha)

    def test_orthogonal_default(self) -> None:
        """An explicit 'orthogonal' alpha is accepted."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha="orthogonal")
        assert result.n_factors == 2

    def test_numeric_alpha(self) -> None:
        """A numeric alpha value is accepted directly."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha=2.0)
        assert result.n_factors == 2

    def test_fractional_cube_5_factors(self) -> None:
        """5-factor fractional CCD: 16-run cube + 10 axial + 6 center = 32 runs."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(
            factors, design_type="ccd", cube="fractional", alpha="face_centered", n_center_points=6
        )
        assert result.n_runs == 32
        assert result.resolution is not None
        assert result.resolution >= 5
        assert result.generators
        assert result.defining_relation

    def test_fractional_cube_6_factors(self) -> None:
        """6-factor fractional CCD: 2^(6-1)=32-run cube + 12 axial + center."""
        factors = _continuous_factors(6, "ABCDEF")
        result = generate_design(
            factors, design_type="ccd", cube="fractional", alpha="face_centered", n_center_points=6
        )
        assert result.n_runs == 32 + 12 + 6
        assert result.resolution is not None
        assert result.resolution >= 5

    def test_fractional_cube_face_centered_in_unit_cube(self) -> None:
        """A face-centered fractional CCD keeps every run inside the coded [-1, 1] cube."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(
            factors, design_type="ccd", cube="fractional", alpha="face_centered", n_center_points=6
        )
        max_abs = max(result.design[col].abs().max() for col in result.factor_names)
        assert max_abs <= 1.0

    def test_fractional_cube_generators_override(self) -> None:
        """An explicit cube generator reproduces the specified 16-run cube."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(
            factors,
            design_type="ccd",
            cube="fractional",
            generators=["E=ABCD"],
            alpha="face_centered",
            n_center_points=6,
        )
        assert result.n_runs == 32
        assert result.generators == ["E=ABCD"]

    def test_fractional_cube_rotatable_alpha(self) -> None:
        """A rotatable fractional CCD uses alpha = (cube runs) ** 0.25."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(factors, design_type="ccd", cube="fractional", alpha="rotatable", n_center_points=6)
        assert result.alpha == pytest.approx(16**0.25)  # 16-run cube -> alpha = 2.0

    def test_fractional_cube_that_aliases_interactions_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        """E = ABC aliases AB with CE and so on: the full quadratic model is not estimable, a reduced one is."""
        factors = _continuous_factors(5, "ABCDE")
        with caplog.at_level("WARNING"):
            result = generate_design(factors, design_type="ccd", cube="fractional", generators=["E=ABC"])
        assert "not estimable" in caplog.text
        assert result.metadata["full_quadratic_estimable"] is False
        assert "A:B = C:E" in result.metadata["aliased_interactions"]
        assert len(result.metadata["aliased_interactions"]) == 3

    def test_default_half_fraction_that_aliases_interactions_raises(self) -> None:
        """Four factors: the half fraction I = ABCD aliases AB with CD, so the default cube is refused."""
        with pytest.raises(ValueError, match="aliases two-factor interactions in pairs"):
            generate_design(_continuous_factors(4, "ABCD"), design_type="ccd", cube="fractional")

    @pytest.mark.parametrize(("k", "generators", "n_cube"), [(3, None, 4), (4, ["D=AB"], 8)])
    def test_small_composite_design(self, k: int, generators: list[str] | None, n_cube: int) -> None:
        """Hartley's small composite designs: cube runs aliasing interactions only with main effects.

        Three factors in 4 + 6 runs and four in 8 + 8 (Nunez Ares and Goos 2020, Table 1), center runs aside.
        """
        factors = _continuous_factors(k, "ABCD"[:k])
        result = generate_design(
            factors, design_type="ccd", cube="fractional", generators=generators, n_center_points=0
        )
        assert result.n_runs == n_cube + 2 * k
        assert result.metadata["full_quadratic_estimable"] is True
        x = result.design[result.factor_names].to_numpy(dtype=float)
        pairs = [x[:, i] * x[:, j] for i in range(k) for j in range(i + 1, k)]
        quadratic = np.column_stack([np.ones(len(x)), x, x**2, *pairs])
        assert np.linalg.matrix_rank(quadratic) == quadratic.shape[1]  # the full quadratic model is estimable

    def test_full_cube_default_unchanged(self) -> None:
        """The default full cube is unchanged: 32 cube + 10 axial + 6 center = 48 runs."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(factors, design_type="ccd", n_center_points=6)
        assert result.n_runs == 48

    def test_fractional_cube_numeric_alpha(self) -> None:
        """A numeric alpha is used directly as the axial distance of a fractional CCD."""
        factors = _continuous_factors(5, "ABCDE")
        result = generate_design(factors, design_type="ccd", cube="fractional", alpha=1.75, n_center_points=6)
        assert result.alpha == pytest.approx(1.75)

    def test_fractional_cube_orthogonal_alpha(self) -> None:
        """An orthogonal fractional CCD computes a finite axial distance (string and default)."""
        factors = _continuous_factors(5, "ABCDE")
        explicit = generate_design(factors, design_type="ccd", cube="fractional", alpha="orthogonal", n_center_points=6)
        default = generate_design(factors, design_type="ccd", cube="fractional", n_center_points=6)
        assert explicit.alpha is not None
        assert explicit.alpha > 0
        # alpha=None falls through to the same orthogonal default.
        assert default.alpha == pytest.approx(explicit.alpha)

    def test_fractional_cube_inscribed_rejected(self) -> None:
        """'inscribed' is not supported with a fractional cube."""
        factors = _continuous_factors(5, "ABCDE")
        with pytest.raises(ValueError, match="inscribed"):
            generate_design(factors, design_type="ccd", cube="fractional", alpha="inscribed")

    def test_fractional_cube_of_two_factors_is_hartleys(self) -> None:
        """Two factors take Hartley's half fraction I = AB: two cube runs, four axial runs and the center runs."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", cube="fractional", alpha="face_centered")
        assert result.n_runs == 2 + 4 + 3
        assert result.metadata["defining_relation"] == ["I=AB"]

    def test_fractional_cube_by_resolution(self) -> None:
        """A fractional cube can be requested by resolution instead of explicit generators."""
        factors = _continuous_factors(6, "ABCDEF")
        result = generate_design(
            factors,
            design_type="ccd",
            cube="fractional",
            resolution=5,
            alpha="face_centered",
            n_center_points=6,
        )
        # 2^(6-1)=32-run cube + 12 axial + 6 center.
        assert result.n_runs == 32 + 12 + 6
        # The minimum-aberration 32-run cube, F = ABCDE, is resolution VI: more than asked.
        assert result.generators == ["F=ABCDE"]
        assert result.resolution == 6

    def test_invalid_cube_value(self) -> None:
        """An unknown cube value is rejected."""
        factors = _continuous_factors(3, "ABC")
        with pytest.raises(ValueError, match="cube must be"):
            generate_design(factors, design_type="ccd", cube="banana")


# ---------------------------------------------------------------------------
# DSD (Definitive Screening Design)
# ---------------------------------------------------------------------------


class TestCentreRunsAndReplicates:
    """``n_center_points`` counts the center runs of the whole design; replicates repeat the other runs (#513)."""

    @staticmethod
    def _centre_runs(result, names: str) -> int:
        coded = result.design[list(names)].to_numpy(dtype=float)
        return int(np.all(np.isclose(coded, 0.0), axis=1).sum())

    def test_a_replicated_factorial_keeps_its_centre_runs(self) -> None:
        result = generate_design(_continuous_factors(3, "ABC"), "full_factorial", n_center_points=3, n_replicates=2)
        assert result.n_runs == 2 * 8 + 3
        assert self._centre_runs(result, "ABC") == 3

    @pytest.mark.parametrize("design_type", ["ccd", "box_behnken", "dsd"])
    def test_designs_with_centre_runs_of_their_own(self, design_type: str) -> None:
        once = generate_design(_continuous_factors(3, "ABC"), design_type, n_center_points=3)
        twice = generate_design(_continuous_factors(3, "ABC"), design_type, n_center_points=3, n_replicates=2)
        assert self._centre_runs(twice, "ABC") == self._centre_runs(once, "ABC") == 3
        assert twice.n_runs == 2 * (once.n_runs - 3) + 3

    @pytest.mark.parametrize(("cube", "names"), [("full", "ABC"), ("fractional", "ABCDE")])
    def test_a_replicated_ccd_keeps_its_squares_orthogonal(self, cube: str, names: str) -> None:
        """The orthogonal axial distance allows for replicated cube and axial runs but single center runs."""
        result = generate_design(
            _continuous_factors(len(names), names), "ccd", cube=cube, n_center_points=3, n_replicates=2
        )
        squares = result.design[list(names)].to_numpy(dtype=float) ** 2
        correlation = np.corrcoef((squares - squares.mean(axis=0)).T)
        np.testing.assert_allclose(correlation[np.triu_indices(len(names), 1)], 0.0, atol=1e-12)

    def test_a_categorical_dsd_has_no_centre_runs_to_keep_single(self) -> None:
        """With no continuous factor no run is at the center, so replication repeats every run."""
        factors = [Factor(name=name, type="categorical", levels=["L", "H"]) for name in "ABC"]
        once = generate_design(factors, "dsd")
        assert generate_design(factors, "dsd", n_replicates=2).n_runs == 2 * once.n_runs

    @pytest.mark.parametrize("method", ["dsd", "orth"])
    def test_a_dsd_with_one_numeric_factor_replicates_the_pair_at_its_center(self, method: str) -> None:
        """The pair with the one numeric factor at 0 is a fold-over pair, not center runs (#1631)."""
        factors = [Factor(name="x", low=-1, high=1)] + [
            Factor(name=n, type="categorical", levels=["a", "b"]) for n in ("c0", "c1")
        ]
        once = generate_design(factors, "dsd", categorical_method=method)
        n_own, own_copies = {"dsd": (2, 1), "orth": (4, 2)}[method]  # ORTH-augment's are replicated (#1633)
        twice = generate_design(factors, "dsd", categorical_method=method, n_replicates=2)
        assert twice.n_runs == 2 * (once.n_runs - n_own) + own_copies * n_own
        assert self._centre_runs(twice, "x") == 2 * 2 + own_copies * n_own
        more = generate_design(factors, "dsd", categorical_method=method, n_center_points=n_own + 1)
        assert more.n_runs == once.n_runs + 1

    @pytest.mark.parametrize("categorical", ["F", "FG", "FGHJ"])
    def test_a_replicated_orth_augment_dsd_keeps_every_main_effect_orthogonal(self, categorical: str) -> None:
        """ORTH-augment's center runs balance its categorical columns, so each replicate takes its own (#1633)."""
        factors = _continuous_factors(5, "ABCDE") + [
            Factor(name=n, type="categorical", levels=["x", "y"]) for n in categorical
        ]
        once = generate_design(factors, "dsd", categorical_method="orth")
        for n_replicates in (2, 3):
            result = generate_design(factors, "dsd", categorical_method="orth", n_replicates=n_replicates)
            assert result.n_runs == n_replicates * once.n_runs
            coded = result.design[[f.name for f in factors]].replace({"x": -1, "y": 1}).to_numpy(dtype=float)
            model = np.column_stack([np.ones(len(coded)), coded])
            information = model.T @ model
            assert np.abs(information - np.diag(np.diag(information))).max() < 1e-12
        n_own = len(once.design) - 2 * once.metadata["conference_order"]
        given = generate_design(
            factors, "dsd", categorical_method="orth", n_replicates=2, n_center_points=2 * n_own + 2
        )
        assert given.n_runs == 2 * once.n_runs + 2

    def test_the_budget_counts_centre_runs_once(self) -> None:
        assert generate_design(_continuous_factors(3, "ABC"), "full_factorial", budget=19, n_replicates=2).n_runs == 19
        with pytest.raises(ValueError, match="budget"):
            generate_design(_continuous_factors(3, "ABC"), "full_factorial", budget=18, n_replicates=2)


class TestTheBudgetCountsEveryRun:
    """``budget`` is the most runs the finished design has, replicates and center runs included (#1636)."""

    @staticmethod
    def _distinct_runs(result, names: str) -> np.ndarray:
        return np.unique(result.design[list(names)].to_numpy(dtype=float).round(9), axis=0)

    @pytest.mark.parametrize(
        ("design_type", "n_own_centre_runs", "n_runs"),
        [("dsd", 1, 25), ("omars", 1, 29), ("d_optimal", 0, 30), ("i_optimal", 0, 30), ("sobol", 0, 30)],
    )
    def test_each_replicate_is_the_design_for_its_part_of_the_budget(
        self, design_type: str, n_own_centre_runs: int, n_runs: int
    ) -> None:
        """Two replicates in 30 runs: the design for 15 runs, its own center run made once.

        The DSD is the 13-run design of order 6 (order 8 needs 2 x 16 + 1 = 33 runs), and the OMARS
        design has 14 runs beside its center run. Each was built for 30 runs and then doubled.
        """
        factors = _continuous_factors(4, "ABCD")
        replicated = generate_design(factors, design_type, budget=30, n_replicates=2, random_state=1)
        once = generate_design(factors, design_type, budget=15, random_state=1)
        assert replicated.n_runs == n_runs == 2 * once.n_runs - n_own_centre_runs
        np.testing.assert_array_equal(self._distinct_runs(replicated, "ABCD"), self._distinct_runs(once, "ABCD"))

    @pytest.mark.parametrize(("budget", "order"), [(13, 4), (15, 6)])
    def test_a_dsd_counts_the_center_runs_it_is_given(self, budget: int, order: int) -> None:
        """Three center runs: order 6 (12 fold-over runs) needs 15 runs, so 13 runs hold order 4 (8 runs)."""
        result = generate_design(_continuous_factors(4, "ABCD"), "dsd", budget=budget, n_center_points=3)
        assert result.metadata["conference_order"] == order
        assert result.n_runs == 2 * order + 3 <= budget

    def test_a_dsd_in_blocks_counts_a_center_run_for_each_block(self) -> None:
        """Three blocks of the order-6 DSD and a center run in each are 15 runs; order 8 would need 19."""
        result = generate_design(_continuous_factors(4, "ABCD"), "dsd", budget=17, n_blocks=3, random_state=1)
        assert result.n_runs == 15
        assert result.metadata["conference_order"] == 6

    def test_an_automatically_chosen_optimal_design_counts_the_replicates(self) -> None:
        """The 24-run factorial does not fit twice in 20 runs, so a D-optimal design of 10 runs is made twice."""
        factors = [
            *_continuous_factors(3, "ABC"),
            Factor(name="Z", type=FactorType.categorical, levels=["a", "b", "c"]),
        ]
        result = generate_design(factors, budget=20, n_replicates=2, random_state=1)
        assert result.design_type == "d_optimal"
        assert result.n_runs == 20

    def test_a_budget_too_small_for_one_replicate_names_the_whole_budget(self) -> None:
        """Eight runs in two replicates leave four for each, fewer than the 11 coefficients of the model."""
        with pytest.raises(ValueError, match=r"budget=4 is the part of budget=8 for one of n_replicates=2"):
            generate_design(_continuous_factors(4, "ABCD"), "d_optimal", budget=8, n_replicates=2)


class TestOrthogonalAlpha:
    """The axial distance that makes a CCD's squared columns orthogonal."""

    def test_a_design_replicated_whole_keeps_its_alpha(self) -> None:
        from process_improve.experiments.designs_response_surface import orthogonal_alpha

        assert orthogonal_alpha(16, 34, n_axial_replicates=2) == pytest.approx(orthogonal_alpha(8, 17))

    @pytest.mark.parametrize(("replicates", "n_center"), [(1, 3), (2, 3), (3, 1)])
    def test_it_makes_the_squares_orthogonal(self, replicates: int, n_center: int) -> None:
        from process_improve.experiments.designs_response_surface import orthogonal_alpha

        cube = np.array([[a, b] for a in (-1.0, 1.0) for b in (-1.0, 1.0)])
        n_runs = replicates * (4 + 4) + n_center
        alpha = orthogonal_alpha(replicates * 4, n_runs, n_axial_replicates=replicates)
        star = np.array([[-alpha, 0], [alpha, 0], [0, -alpha], [0, alpha]])
        runs = np.vstack([np.tile(np.vstack([cube, star]), (replicates, 1)), np.zeros((n_center, 2))])
        squares = runs**2
        centred = squares - squares.mean(axis=0)
        assert centred[:, 0] @ centred[:, 1] == pytest.approx(0.0, abs=1e-12)


class TestDSD:
    """Test Definitive Screening Design."""

    @pytest.mark.parametrize(("k", "fake"), [(3, 3), (4, 2)])
    def test_3_or_4_factors_take_13_runs(self, k: int, fake: int) -> None:
        """Without a budget, 3 or 4 factors take the order-6 design: 13 runs, the extra columns fake factors."""
        result = generate_design(_continuous_factors(k, "ABCD"[:k]), design_type="dsd")
        assert result.n_runs == 13
        assert (result.metadata["conference_order"], result.metadata["fake_factors"]) == (6, fake)
        assert "budget=9 gives the 9-run design" in result.metadata["note"]

    @pytest.mark.parametrize("k", [3, 4])
    def test_3_or_4_factors_in_9_runs_with_a_budget(self, k: int) -> None:
        """budget=9 gives the minimal design: 2k+3 = 9 runs for k=3, 2k+1 = 9 for k=4 (Jones-Nachtsheim)."""
        result = generate_design(_continuous_factors(k, "ABCD"[:k]), design_type="dsd", budget=9, n_center_points=0)
        assert result.n_runs == 9
        assert "note" not in result.metadata

    @pytest.mark.parametrize(("budget", "fits"), [(9, 0), (None, 4)])
    def test_13_runs_fit_a_full_quadratic_in_every_3_of_4_factors(self, budget: int | None, fits: int) -> None:
        """The reason for the default: 10 coefficients do not fit in 9 runs; every 3-factor projection of 13 does."""
        names = list("ABCD")
        made = generate_design(_continuous_factors(4, "ABCD"), design_type="dsd", budget=budget)
        x = np.asarray(made.design[names], float)
        full = 0
        for cols in itertools.combinations(range(4), 3):
            p = x[:, cols]
            pairs = [p[:, i] * p[:, j] for i, j in itertools.combinations(range(3), 2)]
            model = np.column_stack([np.ones(len(p)), p, p**2, *pairs])
            full += np.linalg.matrix_rank(model) == model.shape[1]
        assert full == fits

    def test_main_effects_orthogonal(self) -> None:
        """Paley-constructed DSD should have mutually orthogonal main effects."""
        factors = _continuous_factors(6)
        result = generate_design(factors, design_type="dsd", n_center_points=0)
        x = result.design[result.factor_names].values.astype(float)
        gram = x.T @ x
        off_diag = gram - np.diag(np.diag(gram))
        assert np.abs(off_diag).max() < 1e-9
        # Paley construction should have been used (no cyclic fallback warning).
        assert result.metadata["construction"].startswith("paley")

    def test_requires_3_factors(self) -> None:
        """DSD should require at least 3 factors."""
        factors = _continuous_factors(2, "AB")
        with pytest.raises(ValueError, match="at least 3"):
            generate_design(factors, design_type="dsd")

    def test_values_in_range(self) -> None:
        """DSD coded values should be within [-1, +1]."""
        factors = _continuous_factors(5)
        result = generate_design(factors, design_type="dsd", n_center_points=0)
        for col in result.factor_names:
            vals = result.design[col].values
            assert np.all(np.abs(vals) <= 1.0 + 1e-10)


# ---------------------------------------------------------------------------
# Taguchi
# ---------------------------------------------------------------------------


class TestTaguchi:
    """Test Taguchi orthogonal-array designs (2-level)."""

    def test_three_factors_picks_l4(self) -> None:
        """Three 2-level factors should select the L4 orthogonal array."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="taguchi", n_center_points=0)
        assert result.n_runs == 4
        assert result.metadata["orthogonal_array"] == "L4(2^3)"

    def test_seven_factors_picks_l8(self) -> None:
        """Seven 2-level factors should select the L8 orthogonal array."""
        factors = _continuous_factors(7)
        result = generate_design(factors, design_type="taguchi", n_center_points=0)
        assert result.n_runs == 8
        assert result.metadata["orthogonal_array"] == "L8(2^7)"

    def test_coded_values_are_plus_minus_one(self) -> None:
        """All 2-level Taguchi entries must be in {-1, +1}."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="taguchi", n_center_points=0)
        values = result.design[result.factor_names].values
        assert set(np.unique(values).tolist()) <= {-1.0, 1.0}

    def test_main_effects_orthogonal(self) -> None:
        """Taguchi OA columns must be mutually orthogonal."""
        factors = _continuous_factors(7)
        result = generate_design(factors, design_type="taguchi", n_center_points=0)
        x = result.design[result.factor_names].values.astype(float)
        gram = x.T @ x
        off_diag = gram - np.diag(np.diag(gram))
        assert np.abs(off_diag).max() < 1e-9


def _word_length_pattern(x: np.ndarray, lengths: tuple[int, ...] = (3, 4)) -> tuple[float, ...]:
    """Return A_j of a balanced design for each j in ``lengths`` (Xu and Wu 2001), from each column's levels.

    Each column's levels get orthonormal contrasts (QR of their Vandermonde matrix), scaled so their mean
    square over the levels is 1; A_j sums, over every set of j columns and every product of one contrast from
    each, the squared mean of the product over the runs. This is independent of the agreement moments the
    library minimizes.
    """
    contrasts = []
    for column in x.T:
        _, level = np.unique(column, return_inverse=True)
        n_levels = int(level.max()) + 1
        q, _ = np.linalg.qr(np.vander(np.arange(n_levels), n_levels, increasing=True).astype(float))
        contrasts.append(np.sqrt(n_levels) * q[level, 1:])
    pattern = []
    for j in lengths:
        total = 0.0
        for subset in itertools.combinations(contrasts, j):
            products = subset[0]
            for c in subset[1:]:  # every product of one contrast from each column, as columns
                products = (products[:, :, None] * c[:, None, :]).reshape(len(c), -1)
            total += (products.mean(axis=0) ** 2).sum()
        pattern.append(round(total, 9))
    return tuple(pattern)


class TestTaguchiArrayAndColumns:
    """The array can be named, and the factors take its least aliased columns (#1569, #1594)."""

    @staticmethod
    def _factors(k: int, n_levels: int) -> list[Factor]:
        levels = {} if n_levels == 2 else {"levels": list(np.linspace(-1, 1, n_levels))}
        return [Factor(name=f"X{i + 1}", low=-1, high=1, **levels) for i in range(k)]

    def test_four_factors_in_an_l8_are_resolution_iv(self) -> None:
        """Columns 1, 2, 4 and 7: D = -ABC, so no main effect is aliased with a two-factor interaction."""
        result = generate_design(self._factors(4, 2), design_type="taguchi")
        x = result.design[result.factor_names].to_numpy(dtype=float)
        assert (result.metadata["orthogonal_array"], result.metadata["columns"]) == ("L8(2^7)", [0, 1, 3, 6])
        assert _word_length_pattern(x) == (0.0, 1.0)
        first_four = 2.0 * orthogonal_array("L8(2^7)")[:, :4] - 1
        assert _word_length_pattern(first_four)[0] == 1.0  # columns 1 to 4 were resolution III: C = AB

    @pytest.mark.parametrize(
        ("array", "n_levels", "k"),
        [
            ("L8(2^7)", 2, 5),
            ("L8(2^7)", 2, 6),
            ("L12(2^11)", 2, 4),
            ("L12(2^11)", 2, 5),
            ("L16(2^15)", 2, 5),
            pytest.param("L16(2^15)", 2, 6, marks=pytest.mark.slow),  # 5005 sets of six columns to try
            ("L9(3^4)", 3, 3),
            ("L27(2^1 3^12)", 3, 4),
            ("L27(2^1 3^12)", 3, 5),
            ("L16(4^5)", 4, 3),
            ("L25(5^6)", 5, 4),
        ],
    )
    def test_the_columns_have_the_least_aliasing_of_any(self, array: str, n_levels: int, k: int) -> None:
        """(A3, A4) of the design is the least over every set of k columns of the array, found by trying each."""
        result = generate_design(self._factors(k, n_levels), design_type="taguchi", orthogonal_array=array)
        assert result.metadata["orthogonal_array"] == array
        stored = orthogonal_array(array)
        same = [j for j in range(stored.shape[1]) if stored[:, j].max() + 1 == n_levels]
        least = min(_word_length_pattern(stored[:, list(c)]) for c in itertools.combinations(same, k))
        assert _word_length_pattern(result.design[result.factor_names].to_numpy(dtype=float)) == least

    @pytest.mark.parametrize(
        ("array", "n_levels", "k", "pattern"),
        [("L16(2^15)", 2, 5, (0.0, 0.0)), ("L27(2^1 3^12)", 3, 4, (0.0, 2.0))],
        ids=["2^(5-1) of resolution V", "3^(4-1) of resolution IV"],
    )
    def test_a_larger_array_gives_a_higher_resolution(
        self, array: str, n_levels: int, k: int, pattern: tuple[float, float]
    ) -> None:
        """Named for more runs than the smallest array, the factors are clear of more interactions."""
        result = generate_design(self._factors(k, n_levels), design_type="taguchi", orthogonal_array=array[:3])
        assert _word_length_pattern(result.design[result.factor_names].to_numpy(dtype=float)) == pattern

    def test_an_l8_outer_array_for_three_noise_factors_is_the_full_factorial(self) -> None:
        """Byrne and Taguchi's layout: an L9 inner array crossed with an L8 outer array, 72 runs, not L9 x L4."""
        inner = generate_design(self._factors(4, 3), design_type="taguchi")
        outer = generate_design(
            [Factor(name=n, low=-1, high=1) for n in "EFG"], design_type="taguchi", orthogonal_array="L8"
        )
        corners = {tuple(row) for row in outer.design[list("EFG")].to_numpy(dtype=float)}
        assert corners == set(itertools.product([-1.0, 1.0], repeat=3))
        assert (inner.metadata["orthogonal_array"], len(cross_arrays(inner, outer))) == ("L9(3^4)", 72)

    @pytest.mark.parametrize(("n_levels", "array"), [(2, "L16(2^15)"), (4, "L16(4^5)")])
    def test_a_name_without_its_bracket_takes_the_array_that_holds_the_factors(self, n_levels: int, array: str) -> None:
        result = generate_design(self._factors(3, n_levels), design_type="taguchi", orthogonal_array="L16")
        assert result.metadata["orthogonal_array"] == array

    @staticmethod
    def _mixed(counts: dict[int, int]) -> list[Factor]:
        """``counts[s]`` factors of ``s`` levels for each ``s``, named F0, F1, ..."""
        n_levels = [s for s, k in counts.items() for _ in range(k)]
        return [
            Factor(name=f"F{i}", low=-1, high=1, **({} if s == 2 else {"levels": list(np.linspace(-1, 1, s))}))
            for i, s in enumerate(n_levels)
        ]

    @pytest.mark.parametrize(
        ("array", "counts"),
        [
            ("L18(6^1 3^6)", {6: 1, 3: 3}),
            ("L32(2^1 4^9)", {2: 1, 4: 3}),
            ("L36(3^23)", {2: 1, 3: 2}),
            ("L50(2^1 5^11)", {2: 1, 5: 3}),
        ],
    )
    def test_factors_of_several_level_counts_take_the_least_aliased_columns(
        self, array: str, counts: dict[int, int]
    ) -> None:
        """(A3, A4) of the design is the least over every choice of columns of the factors' level counts."""
        factors = self._mixed(counts)
        result = generate_design(factors, design_type="taguchi", orthogonal_array=array)
        stored = orthogonal_array(array)
        groups = [[j for j in range(stored.shape[1]) if stored[:, j].max() + 1 == s] for s in counts]
        choices = itertools.product(
            *(itertools.combinations(g, k) for g, k in zip(groups, counts.values(), strict=True))
        )
        least = min(_word_length_pattern(stored[:, list(itertools.chain(*c))]) for c in choices)
        assert _word_length_pattern(result.design[result.factor_names].to_numpy(dtype=float)) == least

    def test_two_two_level_and_two_three_level_factors_in_an_l36_are_clear_of_two_factor_interactions(self) -> None:
        """The first columns of each count alias main effects with interactions (A3 = 5/6); the chosen ones do not."""
        factors = self._mixed({2: 2, 3: 2})
        result = generate_design(factors, design_type="taguchi", orthogonal_array="L36")
        assert _word_length_pattern(result.design[result.factor_names].to_numpy(dtype=float)) == (0.0, 0.0)
        assert _word_length_pattern(orthogonal_array("L36(3^23)")[:, [0, 1, 11, 12]])[0] == 0.833333333

    @pytest.mark.parametrize(
        ("array", "counts", "least"),
        [
            (None, {2: 4, 3: 3}, 1.236111111),  # the default L36; the least of all 72,600 sets
            ("L36(3^23)", {2: 5, 3: 8}, 34.444444444),
            ("L54(2^1 3^25)", {2: 1, 3: 5}, 0.0),  # clear of two-factor interactions, which the first columns are not
            pytest.param("L54(2^1 3^25)", {2: 1, 3: 12}, None, marks=pytest.mark.slow),
        ],
    )
    def test_too_many_choices_to_try_are_improved_from_several_starts(
        self, array: str | None, counts: dict[int, int], least: float | None
    ) -> None:
        """Beyond the sets that can each be tried, exchanges from several starts lower A3, to the least where known."""
        factors = self._mixed(counts)
        result = generate_design(factors, design_type="taguchi", orthogonal_array=array)
        stored = orthogonal_array(result.metadata["orthogonal_array"])
        first = [
            j for s, k in counts.items() for j in [c for c in range(stored.shape[1]) if stored[:, c].max() + 1 == s][:k]
        ]
        (chosen,) = _word_length_pattern(result.design[result.factor_names].to_numpy(dtype=float), (3,))
        assert chosen < _word_length_pattern(stored[:, first], (3,))[0]
        assert least is None or chosen == least
        assert len(set(result.metadata["columns"])) == len(factors)  # a column each

    def test_factors_of_several_level_counts_keep_their_columns(self) -> None:
        """Taguchi's L18 for one two-level and seven three-level factors: columns in order, the 6-level one shared."""
        factors = [Factor(name="A", low=-1, high=1), *self._factors(7, 3)]
        result = generate_design(factors, design_type="taguchi", orthogonal_array="L18")
        assert result.metadata["columns"] == [0, 1, 2, 3, 4, 5, 6, 0]

    @pytest.mark.parametrize(
        ("n_three", "columns"),
        [(2, None), (3, [0, 1, 4, 5]), (4, [0, 1, 4, 5, 0]), (5, None)],
    )
    def test_a_two_level_factor_in_a_six_level_column_takes_the_least_aliased_columns(
        self, n_three: int, columns: list[int] | None
    ) -> None:
        """L18: the six-level column split into its digits, and the least aliased columns of that view (#1594).

        The least is over either two-level digit of the six-level column (``l % 2`` or ``l // 3``), each with every
        choice of the three-level columns and the column's three-level digit, ``l % 3``.
        """
        result = generate_design(self._mixed({2: 1, 3: n_three}), design_type="taguchi", orthogonal_array="L18")
        stored = orthogonal_array("L18(6^1 3^6)")
        three = np.column_stack([stored[:, 0] % 3, stored[:, 1:]])
        least = min(
            _word_length_pattern(np.column_stack([two, three[:, list(c)]]))
            for two in (stored[:, 0] % 2, stored[:, 0] // 3)
            for c in itertools.combinations(range(7), n_three)
        )
        chosen = _word_length_pattern(result.design[result.factor_names].to_numpy(dtype=float))
        assert chosen == least
        in_order = np.column_stack([stored[:, 0] % 2, stored[:, 1 : n_three + 1]])
        assert chosen <= _word_length_pattern(in_order)
        if n_three == 3:  # in order, a main effect is aliased with an interaction more than three times as much
            assert (chosen, _word_length_pattern(in_order)[0]) == ((0.5, 1.5), 1.833333333)
        assert columns is None or result.metadata["columns"] == columns

    @pytest.mark.parametrize(("counts", "a3_in_order"), [({4: 2, 2: 4}, 7.0), ({4: 1, 2: 7}, 9.0)])
    def test_two_level_factors_take_the_least_aliased_digits_of_four_level_columns(
        self, counts: dict[int, int], a3_in_order: float
    ) -> None:
        """L16(4^5): each 4-level column is also two 2-level digits, and the factors take the least aliased (#1594).

        In order, the 2-level factors took both digits of the first columns the 4-level factors left.
        """
        result = generate_design(self._mixed(counts), design_type="taguchi", orthogonal_array="L16(4^5)")
        stored = orthogonal_array("L16(4^5)")
        least = min(
            _word_length_pattern(np.column_stack([stored[:, list(whole)], *two]))
            for whole in itertools.combinations(range(5), counts[4])
            for two in itertools.combinations(
                [digit for c in range(5) if c not in whole for digit in (stored[:, c] % 2, stored[:, c] // 2)],
                counts[2],
            )
        )
        chosen = _word_length_pattern(result.design[result.factor_names].to_numpy(dtype=float))
        assert chosen == least
        assert chosen[0] < a3_in_order

    def test_a_search_too_large_to_try_every_set_keeps_the_columns_given(self) -> None:
        """Eight 4-level and six 2-level factors in L64(4^21): too many sets to try, so the columns stay in order."""
        result = generate_design(self._mixed({4: 8, 2: 6}), design_type="taguchi", orthogonal_array="L64")
        assert result.metadata["columns"] == list(range(14))

    def test_columns_with_nothing_aliased_are_kept_without_a_search(self) -> None:
        """Two 2-level factors in L16(4^5) alias nothing in the columns given, so no search replaces them."""
        result = generate_design(self._mixed({2: 2}), design_type="taguchi", orthogonal_array="L16(4^5)")
        assert result.metadata["columns"] == [0, 1]

    @pytest.mark.parametrize(
        ("design_type", "array", "message"),
        [
            ("taguchi", "L7", r"Unknown orthogonal_array='L7'; give one of L4\(2\^3\), .* such as 'L8'"),
            ("taguchi", "L4", r"'L4' has no column for each of the 4 factors .*: L4\(2\^3\) has 3 of 2 levels\."),
            ("taguchi", "L9", r"\[2, 2, 2, 2\] levels: L9\(3\^4\) has 4 of 3 levels\. Name a larger array"),
            ("full_factorial", "L8", r"names the array of a Taguchi design; design_type='full_factorial' does not"),
            (None, "L8", r"design_type=None does not use it\. Use design_type='taguchi'"),
        ],
        ids=["unknown", "too small", "wrong levels", "another design type", "no design type"],
    )
    def test_refusals(self, design_type: str | None, array: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            generate_design(self._factors(4, 2), design_type=design_type, orthogonal_array=array)


# ---------------------------------------------------------------------------
# D-Optimal
# ---------------------------------------------------------------------------


class TestDOptimal:
    """Test D-optimal design generation."""

    def test_basic(self) -> None:
        """D-optimal should produce a non-empty design."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="d_optimal", budget=8, n_center_points=0)
        assert result.n_runs >= 1
        assert result.n_factors == 2
        assert result.design_type == "d_optimal"

    def test_default_budget(self) -> None:
        """D-optimal with default budget should produce a non-empty design."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="d_optimal", n_center_points=0)
        assert result.n_runs >= 1
        assert result.n_factors == 3

    @_skip_no_pyoptex
    def test_pyoptex_backend(self) -> None:
        """D-optimal via pyoptex should report the backend in metadata."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="d_optimal", budget=8, n_center_points=0, backend="pyoptex")
        assert result.metadata.get("backend") == "pyoptex"
        assert result.metadata.get("metric_value") is not None

    def test_coded_values_in_range(self) -> None:
        """D-optimal coded values should be within [-1, +1]."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="d_optimal", budget=10, n_center_points=0)
        for col in result.factor_names:
            vals = result.design[col].values
            assert np.all(np.abs(vals) <= 1.0 + 1e-10)

    @pytest.mark.parametrize("given", [{"expression": "A + B <= 0.5"}, "A + B <= 0.5"])
    def test_constraints_as_dicts_or_expressions(self, given: dict | str) -> None:
        """A JSON round trip of a Constraint (a recommend_strategy stage's design_params) gives a dict."""
        factors = [Factor(name=n, low=0, high=1) for n in "AB"]
        result = generate_design(factors, design_type="d_optimal", budget=6, constraints=[given])
        assert (result.design_actual["A"] + result.design_actual["B"]).max() <= 0.5 + 1e-9


# ---------------------------------------------------------------------------
# I-Optimal (pyoptex)
# ---------------------------------------------------------------------------


@_skip_no_pyoptex
class TestIOptimal:
    """Test I-optimal design generation (requires pyoptex)."""

    def test_basic(self) -> None:
        """I-optimal should produce the requested number of runs."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="i_optimal", budget=8, n_center_points=0, backend="pyoptex")
        assert result.n_runs == 8
        assert result.n_factors == 2
        assert result.metadata.get("backend") == "pyoptex"
        assert result.metadata.get("optimality_criterion") == "i_optimal"

    def test_3_factors(self) -> None:
        """I-optimal with 3 factors should work."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="i_optimal", budget=10, n_center_points=0)
        assert result.n_runs == 10
        assert result.n_factors == 3


# ---------------------------------------------------------------------------
# A-Optimal (pyoptex)
# ---------------------------------------------------------------------------


@_skip_no_pyoptex
class TestAOptimal:
    """Test A-optimal design generation (requires pyoptex)."""

    def test_basic(self) -> None:
        """A-optimal should produce the requested number of runs."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="a_optimal", budget=8, n_center_points=0, backend="pyoptex")
        assert result.n_runs == 8
        assert result.n_factors == 2
        assert result.metadata.get("backend") == "pyoptex"
        assert result.metadata.get("optimality_criterion") == "a_optimal"

    def test_3_factors(self) -> None:
        """A-optimal with 3 factors should work."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(factors, design_type="a_optimal", budget=10, n_center_points=0)
        assert result.n_runs == 10


# ---------------------------------------------------------------------------
# Split-plot (hard-to-change factors via pyoptex)
# ---------------------------------------------------------------------------


@_skip_no_pyoptex
class TestSplitPlot:
    """Test split-plot design generation with hard-to-change factors."""

    def test_hard_to_change_preserves_grouping(self) -> None:
        """Hard-to-change factor should be constant within whole plots."""
        factors = _continuous_factors(3, "ABC")
        result = generate_design(
            factors,
            design_type="d_optimal",
            budget=12,
            hard_to_change=["A"],
            n_center_points=0,
        )
        assert result.n_runs == 12
        assert result.metadata.get("hard_to_change") == ["A"]

        # Check that A is grouped: within each 3-run block, A should be constant
        a_vals = result.design["A"].values
        n_whole_plots = max(4, 12 // 3)
        runs_per_plot = 12 // n_whole_plots
        for plot_idx in range(n_whole_plots):
            start = plot_idx * runs_per_plot
            end = start + runs_per_plot
            block = a_vals[start:end]
            assert len(set(block)) == 1, f"A not constant in whole plot {plot_idx}: {block}"

    def test_split_plot_metadata(self) -> None:
        """Split-plot design should report hard_to_change in metadata."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(
            factors,
            design_type="d_optimal",
            budget=8,
            hard_to_change=["A"],
            n_center_points=0,
        )
        assert result.metadata.get("hard_to_change") == ["A"]
        assert result.metadata.get("backend") == "split_plot_exchange"


class TestHardToChangeRefused:
    """``hard_to_change`` on a design type that cannot build split plots raises instead of being dropped."""

    @pytest.mark.parametrize("design_type", sorted(set(_DESIGN_REGISTRY) - _OPTIMAL_FAMILIES))
    def test_non_optimal_design_type_raises(self, design_type: str) -> None:
        """Every design type outside the optimal families refuses it, naming the factors and the way out."""
        with pytest.raises(ValueError, match=r"hard_to_change=\['A'\] asks for a split-plot design.*d_optimal"):
            generate_design(_continuous_factors(4, "ABCD"), design_type=design_type, hard_to_change=["A"])

    def test_empty_list_is_not_a_request(self) -> None:
        """An empty list asks for no split plots, so a CCD is built as usual."""
        result = generate_design(_continuous_factors(3, "ABC"), design_type="ccd", hard_to_change=[])
        assert result.design_type == "ccd"

    @pytest.mark.filterwarnings("ignore:hard_to_change.*is ignored:UserWarning")
    def test_unset_design_type_still_chooses_d_optimal(self) -> None:
        """With design_type unset, a split-plot request is still routed to the D-optimal family."""
        result = generate_design(_continuous_factors(3, "ABC"), budget=12, hard_to_change=["A"])
        assert result.design_type == "d_optimal"

    def test_mixture_components_get_no_optimal_hint(self) -> None:
        """All-mixture factors are auto-routed to a mixture design, and the message does not point at d_optimal."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(3)]
        with pytest.raises(ValueError, match="Split-plot mixture designs are not supported") as info:
            generate_design(factors, hard_to_change=["x0"])
        assert "Use design_type" not in str(info.value)


# ---------------------------------------------------------------------------
# Mixture
# ---------------------------------------------------------------------------


class TestMixture:
    """Test mixture design generation."""

    def test_3_components(self) -> None:
        """3-component simplex-centroid should produce 7 points."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(3)]
        result = generate_design(factors, design_type="mixture")
        assert result.n_factors == 3
        assert result.n_runs == 7

    def test_rows_sum_to_one(self) -> None:
        """All mixture design rows should sum to 1."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(3)]
        result = generate_design(factors, design_type="mixture")
        for i in range(result.n_runs):
            row_sum = sum(result.design_actual[f.name].iloc[i] for f in factors)
            assert row_sum == pytest.approx(1.0, abs=1e-10)

    def test_2_components(self) -> None:
        """2-component simplex-centroid should produce 3 points."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(2)]
        result = generate_design(factors, design_type="mixture")
        assert result.n_factors == 2
        assert result.n_runs == 3

    def test_requires_2_components(self) -> None:
        """Mixture design should require at least 2 components."""
        factors = [Factor(name="x1", type="mixture")]
        with pytest.raises(ValueError, match="at least 2"):
            generate_design(factors, design_type="mixture")

    def test_default_run_count_follows_the_model(self) -> None:
        """The default (quadratic Scheffe) design is the {k, 2} lattice plus the centroid, not 2^k - 1 runs."""
        for k in (3, 4, 5):
            factors = [Factor(name=f"x{i}", type="mixture") for i in range(k)]
            result = generate_design(factors, design_type="mixture")
            assert result.n_runs == k * (k + 1) // 2 + 1
            expected = "simplex_centroid" if k == 3 else "simplex_lattice_degree_2_plus_centroid"
            assert result.metadata["method"] == expected

    def test_values_in_unit_interval(self) -> None:
        """All mixture proportions must lie in [0, 1]."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(4)]
        result = generate_design(factors, design_type="mixture")
        proportions = result.design_actual[result.factor_names].values
        assert proportions.min() >= -1e-12
        assert proportions.max() <= 1.0 + 1e-12

    def test_budget_below_the_default_design_gives_a_d_optimal_subset(self) -> None:
        """A budget is a ceiling: below the 6-run default design, the runs come from the D-optimal engine."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(5)]
        result = generate_design(factors, design_type="mixture", budget=5, model_type="scheffe_linear")
        assert result.metadata["method"] == "d_optimal_extreme_vertices"
        assert result.n_runs == 5
        with pytest.raises(ValueError, match=r"budget=4 run.*which has 5 coefficients"):  # below the 5 terms (#957)
            generate_design(factors, design_type="mixture", budget=4, model_type="scheffe_linear")


# ---------------------------------------------------------------------------
# Auto-selection
# ---------------------------------------------------------------------------


class TestAutoSelect:
    """Test automatic design type selection."""

    def test_small_full_factorial(self) -> None:
        """Auto-select should pick full_factorial for <= 5 factors with no budget."""
        factors = _continuous_factors(3, "ABC")
        result = _auto_select(factors, budget=None, constraints=None, hard_to_change=None)
        assert result == "full_factorial"

    def test_mixture_factors(self) -> None:
        """Auto-select should pick mixture for all-mixture factors."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(3)]
        result = _auto_select(factors, budget=None, constraints=None, hard_to_change=None)
        assert result == "mixture"

    def test_constraints_trigger_d_optimal(self) -> None:
        """Auto-select should pick d_optimal when constraints present."""
        factors = _continuous_factors(3, "ABC")
        constraints = [Constraint(expression="A + B <= 1")]
        result = _auto_select(factors, budget=None, constraints=constraints, hard_to_change=None)
        assert result == "d_optimal"

    def test_hard_to_change_triggers_d_optimal(self) -> None:
        """Auto-select should pick d_optimal when hard-to-change factors present."""
        factors = _continuous_factors(3, "ABC")
        result = _auto_select(factors, budget=None, constraints=None, hard_to_change=["A"])
        assert result == "d_optimal"

    def test_many_factors_small_budget(self) -> None:
        """Auto-select should pick plackett_burman for many factors with small budget."""
        factors = _continuous_factors(10)
        result = _auto_select(factors, budget=21, constraints=None, hard_to_change=None)
        assert result == "plackett_burman"

    def test_budget_allows_half_fraction(self) -> None:
        """Auto-select picks fractional_factorial when the half fraction and its 3 center points fit."""
        factors = _continuous_factors(5, "ABCDE")
        result = _auto_select(factors, budget=19, constraints=None, hard_to_change=None)
        assert result == "fractional_factorial"

    def test_budget_below_half_fraction_with_centre_points(self) -> None:
        """16 runs hold the 2^(5-1) fraction but not its center points; the 8-run Plackett-Burman fits."""
        factors = _continuous_factors(5, "ABCDE")
        assert _auto_select(factors, budget=16, constraints=None, hard_to_change=None) == "plackett_burman"
        assert generate_design(factors, budget=16, n_center_points=0).design_type == "fractional_factorial"

    def test_auto_select_through_generate_design(self) -> None:
        """generate_design with no design_type should auto-select."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors)
        assert result.design_type == "full_factorial"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    """Test error cases."""

    def test_empty_factors(self) -> None:
        """Empty factor list should raise ValueError."""
        with pytest.raises(ValueError, match=r"[Aa]t least one factor"):
            generate_design([])

    def test_unknown_design_type(self) -> None:
        """Unknown design_type should raise ValueError."""
        factors = _continuous_factors(2, "AB")
        with pytest.raises(ValueError, match="Unknown design_type"):
            generate_design(factors, design_type="nonexistent")

    @_skip_no_pyoptex
    def test_i_optimal_works_with_pyoptex(self) -> None:
        """I-optimal should work when pyoptex is available."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="i_optimal", budget=6, n_center_points=0)
        assert result.n_runs == 6


# ---------------------------------------------------------------------------
# Integration: generate design -> fit model
# ---------------------------------------------------------------------------


class TestIntegration:
    """Integration tests: generate a design and verify it works with lm()."""

    def test_full_factorial_to_lm(self) -> None:
        """Generate a full factorial, add response, fit model, check coefficients."""
        from process_improve.experiments.models import lm
        from process_improve.experiments.structures import c, gather

        factors = [Factor(name="A", low=0, high=10), Factor(name="B", low=0, high=10)]
        result = generate_design(factors, design_type="full_factorial", n_center_points=0)

        # Add a fake response: y = 10 + 5*A + 3*B
        design = result.design.copy()
        design["y"] = 10 + 5 * design["A"] + 3 * design["B"]

        # Fit a model
        a_col = c(*design["A"].tolist(), name="A")
        b_col = c(*design["B"].tolist(), name="B")
        y_col = c(*design["y"].tolist(), name="y")
        expt = gather(A=a_col, B=b_col, y=y_col)
        model = lm("y ~ A + B", expt)

        params = model.get_parameters(drop_intercept=False)
        assert params["A"] == pytest.approx(5.0, abs=1e-6)
        assert params["B"] == pytest.approx(3.0, abs=1e-6)
        assert params["Intercept"] == pytest.approx(10.0, abs=1e-6)

    def test_ccd_has_axial_and_center(self) -> None:
        """CCD should contain cube, axial, and center points."""
        factors = _continuous_factors(2, "AB")
        result = generate_design(factors, design_type="ccd", alpha="rotatable", n_center_points=4)

        design = result.design
        # Should have points at 0,0 (center)
        center_mask = (design["A"] == 0) & (design["B"] == 0)
        assert center_mask.sum() >= 2

        # Should have axial points (values beyond +/-1)
        max_val = max(design["A"].abs().max(), design["B"].abs().max())
        assert max_val > 1.0


# ---------------------------------------------------------------------------
# Tool spec wrapper
# ---------------------------------------------------------------------------


class TestToolSpec:
    """Test the LLM tool spec wrapper for generate_design."""

    def test_generate_design_tool(self) -> None:
        """Tool wrapper should return design as list of dicts."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "generate_design",
            {
                "factors": [
                    {"name": "T", "low": 150, "high": 200, "units": "degC"},
                    {"name": "P", "low": 1, "high": 5, "units": "bar"},
                ],
                "design_type": "full_factorial",
                "n_center_points": 0,
            },
        )
        assert "error" not in result
        assert result["n_runs"] == 4
        assert result["design_type"] == "full_factorial"
        assert len(result["design_coded"]) == 4
        assert len(result["design_actual"]) == 4

    def test_generate_design_tool_auto(self) -> None:
        """Tool wrapper with no design_type should auto-select."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "generate_design",
            {
                "factors": [
                    {"name": "A", "low": 0, "high": 10},
                    {"name": "B", "low": 0, "high": 10},
                    {"name": "C", "low": 0, "high": 10},
                ],
            },
        )
        assert "error" not in result
        assert result["design_type"] == "full_factorial"

    def test_generate_design_tool_error(self) -> None:
        """Tool wrapper should return error dict on invalid input."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call("generate_design", {"factors": [{"name": "T"}]})
        assert "error" in result


def test_a_generator_word_may_join_its_factors_with_a_star() -> None:
    """``"D=A*B*C"`` is ``"D=ABC"`` (#1595), and long names are joined the same way, as block generators are."""
    letters = [Factor(name=name, low=-1, high=1) for name in "ABCD"]
    options = {"design_type": "fractional_factorial", "n_center_points": 0, "random_state": 1}
    plain = generate_design(letters, generators=["D=ABC"], **options)
    starred = generate_design(letters, generators=["D=A*B*C"], **options)
    pd.testing.assert_frame_equal(pd.DataFrame(plain.design), pd.DataFrame(starred.design))
    negated = generate_design(letters, generators=["D=-A:B:C"], **options)
    assert (negated.design["D"] == -plain.design["D"]).all()
    named = [Factor(name=name, low=-1, high=1) for name in ("Temp", "Feed", "Speed", "Time")]
    design = generate_design(named, generators=["Time=Temp*Feed*Speed"], **options).design
    assert (design["Time"] == design["Temp"] * design["Feed"] * design["Speed"]).all()
    with pytest.raises(ValueError, match="refers to 'Z', which is not a factor name"):
        generate_design(letters, generators=["D=A*B*Z"], **options)
