"""Checks on a fitted response surface before it is read (#797).

The note on a fit too imprecise to read, third-order contrasts, pooled pure error, the confidence region of
the stationary point, and the canonical form of a ridge fitted directly (#971 K4).
"""

from __future__ import annotations

import doctest
import importlib
import itertools
import math
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import (
    Factor,
    analyze_experiment,
    curvature_contrast,
    fit_canonical_form,
    generate_design,
    optimize_responses,
    pooled_pure_error,
    reference_catalogue,
    stationary_point_region,
    surface_checks,
    third_order_contrasts,
)

#: Box, Hunter and Hunter, Table 15.4: the composite design in two blocks, the cube with two center runs and then
#: the axial runs at plus or minus 1.4 (coded, as printed) with two more. The response is the yield, %.
_COMPOSITE = pd.DataFrame(
    [
        (1, -1, -1, 78.8), (1, 1, -1, 84.5), (1, -1, 1, 91.2), (1, 1, 1, 77.4), (1, 0, 0, 89.7), (1, 0, 0, 86.8),
        (2, -1.4, 0, 83.3), (2, 1.4, 0, 81.2), (2, 0, -1.4, 81.2), (2, 0, 1.4, 79.5), (2, 0, 0, 87.0), (2, 0, 0, 86.0),
    ],
    columns=["Block", "time", "temperature", "y"],
)  # fmt: skip
#: Box, Hunter and Hunter, Table 15.1: the first design of the investigation, a 2^2 with three center runs.
_FIRST = pd.DataFrame(
    [(-1, -1, 54.3), (1, -1, 60.3), (-1, 1, 64.6), (1, 1, 68.0), (0, 0, 60.3), (0, 0, 64.3), (0, 0, 62.3)],
    columns=["time", "temperature", "y"],
)
_FACTORS = ["time", "temperature"]


class TestThePrecisionNote:
    """Box and Wetz: read a fitted surface only when its fitted values change by several standard errors (#797 R1)."""

    @staticmethod
    def _summary(runs: pd.DataFrame, **options: object) -> dict:
        return analyze_experiment(runs, response_column="y", analysis_type="coefficients", **options)["model_summary"]

    def test_bhh_exercise_15_8_the_plane_is_estimated_well_enough_to_read(self) -> None:
        """The fitted values span 2(2.35 + 4.50) = 13.7, which is 14 times their average standard error, sqrt(0.964)."""
        summary = self._summary(_FIRST, model="main_effects", sigma=1.5)
        assert summary["adequate_precision"] == pytest.approx(13.7 / math.sqrt(3 * 1.5**2 / 7))
        assert "model_note" not in summary

    def test_the_same_plane_against_ten_times_the_noise_is_noted(self) -> None:
        """With sigma = 10 the span of 13.7 is 2.09 average standard errors, below Design-Expert's 4."""
        note = self._summary(_FIRST, model="main_effects", sigma=10.0)["model_note"]
        assert note.startswith("Adequate precision is 2.09: the fitted values change over the runs by less than 4")
        assert "not estimated precisely enough to read its contours or its optimum" in note

    def test_without_a_sigma_the_ratio_is_read_against_the_residual(self) -> None:
        """The residual's s = 1.59 leaves the plane at 13.2 standard errors: no note."""
        summary = self._summary(_FIRST, model="main_effects")
        assert summary["adequate_precision"] == pytest.approx(13.16, abs=0.01)
        assert "model_note" not in summary

    def test_a_saturated_fit_has_no_standard_error_to_compare_with(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # statsmodels divides by the 0 residual df
            summary = self._summary(_FIRST.iloc[:4], model="interactions")
        assert math.isnan(summary["adequate_precision"])
        assert "model_note" not in summary

    def test_it_follows_the_note_on_the_default_model(self) -> None:
        """Twelve Plackett-Burman runs fall back to main effects; read against sigma = 100 they are noise as well."""
        factors = [Factor(name=f"X{i}", low=-1, high=1) for i in range(1, 9)]
        design = generate_design(factors, design_type="plackett_burman", n_center_points=0).design
        runs = design.drop(columns="RunOrder").assign(y=range(12))
        with pytest.warns(UserWarning, match="main-effects model was fitted instead"):
            note = self._summary(runs, sigma=100.0)["model_note"]
        fallback, _, precision = note.partition(" Adequate precision is ")
        assert fallback.endswith("to choose the interactions the data support.")
        assert precision.startswith("0.104: ")


class TestThirdOrderContrasts:
    def test_box_hunter_and_hunter_s_contrasts_at_alpha_root_two(self) -> None:
        """BHH (15.20, 15.21): b111 - b122 = 1.28 +- 1.06 and b222 - b112 = -1.93 +- 1.06, with sigma = 1.5."""
        runs = _COMPOSITE.replace({1.4: math.sqrt(2), -1.4: -math.sqrt(2)})
        out = third_order_contrasts(runs, "y", _FACTORS, sigma=1.5)["contrasts"]
        assert (round(out["time"]["contrast"], 2), round(out["temperature"]["contrast"], 2)) == (1.28, -1.93)
        assert round(out["time"]["std_error"], 2) == round(out["temperature"]["std_error"], 2) == 1.06

    def test_the_printed_runs_at_one_point_four_with_the_noise_from_the_centre_runs(self) -> None:
        """At the axial distance the table prints, 1.4, and with the pure error of the center runs within blocks."""
        out = third_order_contrasts(_COMPOSITE, "y", _FACTORS)
        time, temperature = out["contrasts"]["time"], out["contrasts"]["temperature"]
        assert (time["axial_slope"], time["factorial_slope"]) == pytest.approx((-2.1 / 2.8, -2.025))
        assert (time["contrast"], temperature["contrast"]) == pytest.approx((1.275, -1.9321), abs=5e-5)
        # the pairs 89.7, 86.8 and 87.0, 86.0, each about its own block's mean: 4.705 on 2 df
        assert (out["sigma"], out["sigma_df"]) == (pytest.approx(math.sqrt(4.705 / 2)), 2)
        assert time["std_error"] == pytest.approx(out["sigma"] * math.sqrt(2 / 2.8**2 + 1 / 4))

    def test_without_a_block_column_the_centre_runs_are_one_set(self) -> None:
        out = third_order_contrasts(_COMPOSITE.rename(columns={"Block": "day"}), "y", _FACTORS)
        assert out["sigma_df"] == 3

    def test_under_a_second_order_model_the_contrasts_are_zero(self) -> None:
        runs = _composite_of(lambda a, b: 60 + 2 * a - b + 1.5 * a * b - 3 * a**2 - b**2)
        for contrast in third_order_contrasts(runs, "y", ["a", "b"], sigma=1.0)["contrasts"].values():
            assert contrast["contrast"] == pytest.approx(0.0, abs=1e-12)

    def test_a_contrast_is_alpha_squared_less_one_times_b_iii_less_the_b_ijj(self) -> None:
        """At alpha = sqrt(2), with b111 = 0.5 and b122 = 0.3: (2 - 1)(0.5) - 0.3 = 0.2 along a."""
        runs = _composite_of(lambda a, b: 10 + 2 * a + b + 0.5 * a**3 + 0.3 * a * b**2)
        out = third_order_contrasts(runs, "y", ["a", "b"], sigma=1.0)["contrasts"]
        assert out["a"]["contrast"] == pytest.approx(0.2)
        assert out["b"]["contrast"] == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("k", [2, 3, 4, 5])
    def test_every_design_it_accepts_gives_zero_on_a_second_order_surface(self, k: int) -> None:
        """Random second-order surfaces, over designs with runs lost, run twice and axial runs moved (EX7A-06).

        Each cube is the full factorial or the half fraction with ``xk = x1 ... x(k-1)``, of resolution III for
        three factors. A design is refused, or its contrasts are 0 on every surface.
        """
        rng = np.random.default_rng(k)
        full = np.array(list(itertools.product([-1.0, 1.0], repeat=k)))
        half = full[full.prod(axis=1) > 0]
        axial = np.vstack([sign * 1.7 * np.eye(k) for sign in (-1, 1)])
        moved = axial.copy()
        moved[0] *= 0.8
        accepted = 0
        for cube, star in itertools.product(
            (
                full,
                half,
                full[1:],
                half[1:],
                np.vstack([full, full[:1]]),
                np.vstack([full, half]),
                full[: 2 ** (k - 1)],
            ),
            (axial, moved, np.vstack([axial, axial[:1]])),
        ):
            x = np.vstack([cube, star, np.zeros((2, k))])
            names = [f"x{i + 1}" for i in range(k)]
            runs = pd.DataFrame(x, columns=names)
            for _ in range(5):
                intercept, linear, quadratic = rng.normal(), rng.normal(size=k), rng.normal(size=(k, k))
                runs["y"] = intercept + x @ linear + np.einsum("ij,jk,ik->i", x, quadratic, x)
                try:
                    out = third_order_contrasts(runs, "y", names, sigma=1.0)
                except ValueError:
                    break
                accepted += 1
                assert [c["contrast"] for c in out["contrasts"].values()] == pytest.approx([0.0] * k, abs=1e-12)
        # with either balanced star: the full cube and, from four factors, the half; the two together, for k even or odd
        assert accepted == 5 * 2 * {2: 1, 3: 1, 4: 3, 5: 3}[k]

    def test_axial_distances_that_agree_to_four_figures_are_equal(self) -> None:
        """1.4142 against the root of 2, and at the limit of the tolerance a contrast below 0.002 of b_ii."""
        rng = np.random.default_rng(0)
        largest = 0.0
        for alpha, other in [
            (math.sqrt(2), 1.4142),
            (math.sqrt(2), 1.414),
            *((a, a * 0.99901) for a in (1.0, 1.7, 2.0)),
        ]:
            runs = _composite_of(lambda _a, _b: 0.0).replace({math.sqrt(2): other, -math.sqrt(2): -alpha})
            for _ in range(200):
                b, (b11, b22, b12) = rng.normal(size=2), rng.normal(size=3)
                x, z = runs["a"], runs["b"]
                runs["y"] = b[0] * x + b[1] * z + b11 * x**2 + b22 * z**2 + b12 * x * z
                found = third_order_contrasts(runs, "y", ["a", "b"], sigma=1.0)["contrasts"]
                largest = max(largest, abs(found["a"]["contrast"] / b11), abs(found["b"]["contrast"] / b22))
        assert 0.0015 < largest < 0.002

    def test_a_missing_result_is_a_run_lost(self) -> None:
        """A center run lost changes nothing; a cube run lost is refused, whether its row is there or not."""
        runs = _composite_of(lambda a, b: 60 + 2 * a - b + 1.5 * a * b)
        centre = runs.assign(y=runs["y"].where(runs[["a", "b"]].any(axis=1)))
        out = third_order_contrasts(centre, "y", ["a", "b"], sigma=1.0)["contrasts"]
        assert out["a"]["contrast"] == pytest.approx(0.0, abs=1e-12)
        lost = runs.assign(y=runs["y"].where(runs["a"] + runs["b"] != 2))
        for table in (lost, lost.dropna()):
            with pytest.raises(ValueError, match="equally often, and every two factors orthogonal"):
                third_order_contrasts(table, "y", ["a", "b"], sigma=1.0)

    @pytest.mark.parametrize(
        ("runs", "options", "message"),
        [
            (_COMPOSITE.drop(index=0), {"sigma": 1.0}, "equally often, and every two factors orthogonal"),
            (pd.concat([_COMPOSITE, _COMPOSITE[3:4]]), {"sigma": 1.0}, "equally often, and every two factors"),
            (
                _COMPOSITE.replace({-1.4: -1.2}),
                {},
                "need the same distance .* it is 1.2 below the center and 1.4 above it",
            ),
            (
                pd.DataFrame(
                    [(-1, -1, 1), (1, -1, -1), (-1, 1, -1), (1, 1, 1), (-2, 0, 0), (2, 0, 0), (0, 0, 0)],
                    columns=["a", "b", "c"],
                ).assign(y=0.0),
                {"factor_cols": ["a", "b", "c"], "sigma": 1.0},
                "alias the slope of 'a' with the interaction of 'b' and 'c'",
            ),
            (_COMPOSITE, {"factor_cols": ["time"]}, "two factors or more"),
            (_COMPOSITE.query("time != 1 and time != -1"), {}, "no factorial cube"),
            (_FIRST, {}, "'time' needs an axial run on each side"),
            (_COMPOSITE.drop_duplicates(_FACTORS), {}, "no replicated runs"),
            (_COMPOSITE, {"sigma": 0.0}, "sigma must be a positive number"),
        ],
    )
    def test_what_is_not_a_composite_design_is_refused(self, runs: pd.DataFrame, options: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            third_order_contrasts(runs, "y", **{"factor_cols": _FACTORS, **options})


def _composite_of(response: Callable[[float, float], float]) -> pd.DataFrame:
    """Return a two-factor composite design at alpha = sqrt(2), with two center runs, and the response given."""
    a = math.sqrt(2)
    points = [(-1, -1), (1, -1), (-1, 1), (1, 1), (-a, 0), (a, 0), (0, -a), (0, a), (0, 0), (0, 0)]
    return pd.DataFrame([(x, z, response(x, z)) for x, z in points], columns=["a", "b", "y"])


#: Box and Draper, Table 13.7: a composite design in two blocks, the 2^2 twice with one center run, then the axial
#: runs at alpha = 2 with five center runs. The response was made from a known surface plus error.
_TWO_BLOCKS = pd.DataFrame(
    [
        (1, -1, -1, 37.5), (1, -1, -1, 38.3), (1, 1, -1, 34.7), (1, 1, -1, 35.1), (1, -1, 1, 27.7), (1, -1, 1, 29.2),
        (1, 1, 1, 12.2), (1, 1, 1, 11.4), (1, 0, 0, 30.1), (2, -2, 0, 30.2), (2, 2, 0, 16.1), (2, 0, -2, 31.4),
        (2, 0, 2, 16.7), (2, 0, 0, 30.5), (2, 0, 0, 29.9), (2, 0, 0, 29.9), (2, 0, 0, 29.8), (2, 0, 0, 30.2),
    ],
    columns=["Block", "x1", "x2", "y"],
)  # fmt: skip


class TestCurvatureContrast:
    def test_box_and_draper_s_contrast_and_its_standard_deviation(self) -> None:
        """(13.8.26) to (13.8.29): c2 - c2' = 1.3925, with a standard deviation of 0.7520 at their s^2 = 0.457."""
        out = curvature_contrast(_TWO_BLOCKS, "y", ["x1", "x2"], sigma=math.sqrt(0.457))
        assert out["cube_curvature"] == pytest.approx(28.2625 - 30.1)
        assert out["star_curvature"] == pytest.approx(2 / 4 * (23.6 - 30.06))
        assert out["contrast"] == pytest.approx(1.3925)
        assert out["std_error"] == pytest.approx(0.7520, abs=5e-5)
        assert (out["alpha"], out["sigma_df"]) == (2.0, None)

    def test_by_default_the_noise_is_the_pure_error_within_each_block(self) -> None:
        """The printed runs give a pure error of 2.177 on 8 degrees of freedom: cube pairs and star centers."""
        out = curvature_contrast(_TWO_BLOCKS.rename(columns={"Block": "Blocks"}), "y", ["x1", "x2"], block_col="Blocks")
        assert out["sigma"] ** 2 * out["sigma_df"] == pytest.approx(2.177)
        assert out["sigma_df"] == 8

    def test_bhh_s_composite_design_with_its_centre_runs_in_each_block(self) -> None:
        """Table 15.4: the cube block's curvature against its two center runs, the star block's against its two."""
        out = curvature_contrast(_COMPOSITE, "y", _FACTORS, sigma=1.0)
        star = 2 / 1.4**2 * ((83.3 + 81.2 + 81.2 + 79.5) / 4 - 86.5)
        assert out["contrast"] == pytest.approx((78.8 + 84.5 + 91.2 + 77.4) / 4 - 88.25 - star)
        assert out["std_error"] == pytest.approx(math.sqrt(1 / 4 + 1 / 2 + (2 / 1.4**2) ** 2 * (1 / 4 + 1 / 2)))

    def test_a_second_order_surface_and_a_block_shift_give_no_contrast(self) -> None:
        x1, x2, block = _TWO_BLOCKS["x1"], _TWO_BLOCKS["x2"], _TWO_BLOCKS["Block"]
        runs = _TWO_BLOCKS.assign(
            y=30 - 4 * x1 - 6 * x2 - 1.7 * x1**2 - 1.4 * x2**2 - 3.4 * x1 * x2 + 5.0 * (block == 2)
        )
        assert curvature_contrast(runs, "y", ["x1", "x2"], sigma=1.0)["contrast"] == pytest.approx(0.0, abs=1e-12)

    def test_a_quartic_term_gives_its_coefficient_times_one_less_alpha_squared(self) -> None:
        """The cube puts x1^4 at 1 on each run; the star block, scaled by k / alpha^2, puts it at alpha^2."""
        runs = _TWO_BLOCKS.assign(y=0.5 * _TWO_BLOCKS["x1"] ** 4)
        assert curvature_contrast(runs, "y", ["x1", "x2"], sigma=1.0)["contrast"] == pytest.approx(0.5 * (1 - 2.0**2))

    def test_four_factors_on_a_half_fraction_measure_the_sum_of_the_quadratic_coefficients_twice(self) -> None:
        """A 2^(4-1) cube with D = ABC, axial runs at alpha = 2: each block gives b11 + b22 + b33 + b44 = -2.2."""
        cube = [(a, b, c, a * b * c) for a, b, c in itertools.product((-1, 1), repeat=3)]
        axial = [tuple(sign * 2 * (i == j) for j in range(4)) for i in range(4) for sign in (-1, 1)]
        x = pd.DataFrame(cube + [(0,) * 4] * 2 + axial + [(0,) * 4] * 3, columns=["a", "b", "c", "d"])
        x["Block"] = [1] * 10 + [2] * 11
        quadratic = [-0.4, -0.9, 0.3, -1.2]
        y = 50 + x[["a", "b", "c", "d"]] @ [1.5, -2.0, 0.7, 0.2] + (x[["a", "b", "c", "d"]] ** 2) @ quadratic
        y += 0.8 * x["a"] * x["b"] - 0.6 * x["c"] * x["d"] + 3.0 * (x["Block"] == 2)
        out = curvature_contrast(x.assign(y=y), "y", ["a", "b", "c", "d"], sigma=1.0)
        assert out["cube_curvature"] == pytest.approx(sum(quadratic))
        assert out["star_curvature"] == pytest.approx(sum(quadratic))
        assert out["std_error"] == pytest.approx(math.sqrt(1 / 8 + 1 / 2 + (4 / 4) ** 2 * (1 / 8 + 1 / 3)))

    def test_the_pure_error_is_within_the_block_column_named(self) -> None:
        """An unrelated column called Block does not split the replicates of the block column given."""
        runs = _TWO_BLOCKS.rename(columns={"Block": "Blocks"}).assign(Block=range(18))
        assert curvature_contrast(runs, "y", ["x1", "x2"], block_col="Blocks")["sigma_df"] == 8

    @pytest.mark.parametrize(
        ("runs", "options", "message"),
        [
            (_TWO_BLOCKS, {"factor_cols": ["x1"]}, "two factors or more"),
            (_TWO_BLOCKS.drop(columns="Block"), {}, "no 'Block' column"),
            (_TWO_BLOCKS.assign(Block=[2, *[1] * 8, *[2] * 9]), {}, "each need one block of their own"),
            (_TWO_BLOCKS.assign(Block=1), {}, "each need one block of their own"),
            (_TWO_BLOCKS.drop(index=8), {}, "Each block needs a center run"),
            (_TWO_BLOCKS.assign(x1=_TWO_BLOCKS["x1"].replace(-2, -1.5)), {}, "one distance from the center"),
            (_TWO_BLOCKS.drop_duplicates(subset=["Block", "x1", "x2"]), {}, "no replicated runs"),
            (_TWO_BLOCKS.assign(y=_TWO_BLOCKS["y"].mask(_TWO_BLOCKS.index == 3)), {}, r"missing in rows \[3\]"),
            (pd.concat([_TWO_BLOCKS, pd.DataFrame({"Block": [1], "x1": [0.5], "x2": [0.5], "y": [30.0]})]), {}, "18"),
            (_TWO_BLOCKS.assign(x1=_TWO_BLOCKS["x1"] * 10 + 50), {}, "coded units"),
            (pd.concat([_TWO_BLOCKS, pd.DataFrame({"Block": [3], "x1": [0], "x2": [0], "y": [30.0]})]), {}, r"\[3\]"),
            (_TWO_BLOCKS.drop(index=0), {}, "balanced|equally often"),
            (_TWO_BLOCKS.drop(index=9), {}, r"\[0, 1\] at -alpha and \[1, 1\] at \+alpha"),
            (_TWO_BLOCKS.assign(x1=_TWO_BLOCKS["x1"].replace(-2, 2)), {}, r"\[0, 1\] at -alpha and \[2, 1\]"),
        ],
    )
    def test_what_is_not_a_two_block_composite_design_is_refused(
        self, runs: pd.DataFrame, options: dict, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            curvature_contrast(runs, "y", **{"factor_cols": ["x1", "x2"], **options})


class TestPooledPureError:
    def test_box_hunter_and_hunter_pool_the_centre_runs_of_three_designs(self) -> None:
        """BHH (15.16): (2 x 4.00 + 1 x 4.21)/3 = 4.07; (15.24) with the axial block's pair, 3.18, s = 1.78."""
        blocks = [_COMPOSITE[_COMPOSITE["Block"] == block] for block in (1, 2)]
        two = pooled_pure_error([_FIRST, blocks[0]], "y", _FACTORS)
        assert round(two["ms_pure_error"], 2) == 4.07
        assert two["per_design"] == [{"ss": pytest.approx(8.0), "df": 2}, {"ss": pytest.approx(4.205), "df": 1}]
        three = pooled_pure_error([_FIRST, *blocks], "y", _FACTORS)
        assert (round(three["ms_pure_error"], 2), round(three["std_dev"], 2), three["df_pure_error"]) == (3.18, 1.78, 4)

    def test_runs_of_two_designs_at_one_setting_are_not_replicates(self) -> None:
        """Each design's center runs are compared with their own mean, not with the other design's."""
        one = pd.DataFrame({"x": [0, 0], "y": [10.0, 12.0]})
        other = pd.DataFrame({"x": [0, 0], "y": [20.0, 22.0]})
        assert pooled_pure_error([one, other], "y", ["x"])["ms_pure_error"] == pytest.approx(2.0)

    @pytest.mark.parametrize(
        ("designs", "message"),
        [([], "at least one design"), ([_COMPOSITE.drop_duplicates(_FACTORS)], "No design has replicated runs")],
    )
    def test_nothing_to_pool_is_refused(self, designs: list, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            pooled_pure_error(designs, "y", _FACTORS)


class TestTheIndexSaysNothing:
    """Joining the parts of a design with ``pd.concat`` repeats their row labels, which say nothing (EX7A-07)."""

    #: A 2^2 in duplicate and three center runs, joined as they come: the labels 0, 1 and 2 stand twice.
    RUNS = pd.concat(
        [
            pd.DataFrame(
                [(-1, -1, 10.0), (1, -1, 20.0), (-1, 1, 30.0), (1, 1, 40.0),
                 (-1, -1, 12.0), (1, -1, 21.0), (-1, 1, 33.0), (1, 1, 41.0)],
                columns=["A", "B", "y"],
            ),
            pd.DataFrame([(0, 0, 25.0), (0, 0, 27.0), (0, 0, 26.0)], columns=["A", "B", "y"]),
        ]
    )  # fmt: skip
    #: By hand: half the squared difference of each pair, and 1 + 1 + 0 about the center's mean of 26.
    SUM_OF_SQUARES = (4 + 1 + 9 + 1) / 2 + 2.0
    DF = 4 + 2

    def test_the_pooled_pure_error_is_the_sum_by_hand(self) -> None:
        out = pooled_pure_error([self.RUNS], "y", ["A", "B"])
        assert (out["ss_pure_error"], out["df_pure_error"]) == (pytest.approx(self.SUM_OF_SQUARES), self.DF)

    def test_the_checks_take_that_sigma(self) -> None:
        """Both contrasts of a composite design, its cube, center and axial runs joined, with sigma from the runs."""
        star = pd.DataFrame(
            [(-2, 0, 5.0), (2, 0, 9.0), (0, -2, 4.0), (0, 2, 11.0), (0, 0, 24.0), (0, 0, 28.0)],
            columns=["A", "B", "y"],
        )
        runs = pd.concat([self.RUNS.assign(Block=1), star.assign(Block=2)])
        sigma = math.sqrt((self.SUM_OF_SQUARES + 8.0) / (self.DF + 1))  # the second block's pair: 2^2 + 2^2 on one
        for out in (third_order_contrasts(runs, "y", ["A", "B"]), curvature_contrast(runs, "y", ["A", "B"])):
            assert (out["sigma"], out["sigma_df"]) == (pytest.approx(sigma), self.DF + 1)

    @pytest.mark.parametrize("analysis", ["curvature_test", "lack_of_fit"])
    def test_analyze_experiment_tests_against_it(self, analysis: str) -> None:
        def table(runs: pd.DataFrame) -> dict:
            found = analyze_experiment(runs, response_column="y", model="main_effects", analysis_type=analysis)[
                analysis
            ]
            assert found["ms_pure_error"] == pytest.approx(self.SUM_OF_SQUARES / self.DF)
            return found

        assert table(self.RUNS) == pytest.approx(table(self.RUNS.reset_index(drop=True)))

    def test_analyze_experiment_scales_its_standard_errors_by_it(self) -> None:
        """An orthogonal design: the standard error of a coefficient is s over the root of its column's 8 squares."""
        out = analyze_experiment(
            self.RUNS, response_column="y", model="main_effects", analysis_type="coefficients", error="pure_error"
        )
        found = {entry["term"]: entry["std_error"] for entry in out["coefficients"]}
        assert found["A"] == pytest.approx(math.sqrt(self.SUM_OF_SQUARES / self.DF / 8))


def _composite_runs(k: int = 2, centre: int = 5) -> pd.DataFrame:
    """Return the factor settings of a rotatable composite design in k factors, with ``centre`` center runs."""
    cube = list(itertools.product([-1.0, 1.0], repeat=k))
    reach = (2**k) ** 0.25
    axial = [tuple(sign * reach * (i == j) for j in range(k)) for i in range(k) for sign in (-1, 1)]
    return pd.DataFrame(cube + axial + [(0.0,) * k] * centre, columns=[f"x{i + 1}" for i in range(k)])


#: Second-order surfaces in x1 and x2 with a known stationary point: b0, b (linear) and B (b_ii on the diagonal, half
#: b_ij off it).
_MAXIMUM = (80.0, np.array([2.0, -1.5]), np.array([[-3.0, 0.5], [0.5, -2.0]]))
_SADDLE = (80.0, np.array([2.0, -1.5]), np.array([[-3.0, 0.5], [0.5, 2.0]]))
#: One draw of the noise, sigma = 1, for the 13 runs of the two-factor composite design.
_NOISE = np.random.default_rng(13).normal(0.0, 1.0, 13)


def _surface(x: np.ndarray, truth: tuple) -> np.ndarray:
    b0, b, quadratic = truth
    return b0 + x @ b + np.einsum("ni,ij,nj->n", x, quadratic, x)


def _true_point(truth: tuple) -> np.ndarray:
    return np.linalg.solve(2 * truth[2], -truth[1])


class TestStationaryPointRegion:
    """Box and Hunter (1954): where the fitted gradient does not differ significantly from zero (#797 R5)."""

    def test_the_gradient_is_zero_at_the_estimate_which_is_inside(self) -> None:
        runs = _composite_runs().assign(y=lambda d: _surface(d.to_numpy(), _MAXIMUM) + _NOISE)
        region = stationary_point_region(runs, "y", ["x1", "x2"])
        assert region["classification"] == "maximum"
        assert float(region["statistic"](region["stationary_point"])) == pytest.approx(0.0, abs=1e-20)
        assert bool(region["contains"](region["stationary_point"]))
        assert region["critical_value"] == pytest.approx(stats.f.ppf(0.95, 2, 7))
        assert (region["sigma_df"], region["confidence_level"]) == (7, 0.95)

    def test_box_hunter_and_hunter_s_composite_design_is_nearly_a_ridge(self) -> None:
        """The stationary point is 3.7 and 3.0 coded units out, along a ridge, so neither is known to within 15."""
        runs = _COMPOSITE.drop(columns="Block").replace({1.4: math.sqrt(2), -1.4: -math.sqrt(2)})
        region = stationary_point_region(runs, "y", _FACTORS)
        found = optimize_responses(
            [analyze_experiment(runs, response_column="y", model="quadratic", analysis_type="coefficients")],
            method="stationary_point",
        )["stationary_point"]
        assert region["stationary_point"] == pytest.approx(found["stationary_point_coded"])
        assert min(region["std_error"].values()) > 15
        # along the ridge, through the estimate and the center, and on beyond the estimate
        ridge = np.outer([0.0, 1.0, 2.0], list(region["stationary_point"].values()))
        assert region["contains"](ridge).all()
        assert not region["contains"]([1.0, 0.0])

    @pytest.mark.slow
    @pytest.mark.parametrize("truth", [_MAXIMUM, _SADDLE], ids=["maximum", "saddle"])
    def test_the_region_covers_the_true_stationary_point_as_often_as_it_says(self, truth: tuple) -> None:
        """The F test is exact at the true point under normal errors, so 95% of regions cover it, for a saddle too."""
        runs = _composite_runs()
        mean, true_point = _surface(runs.to_numpy(), truth), _true_point(truth)
        rng = np.random.default_rng(797)
        regions = (
            stationary_point_region(runs.assign(y=mean + rng.normal(0, 1.0, len(runs))), "y", ["x1", "x2"])
            for _ in range(800)
        )
        covered = [bool(region["contains"](true_point)) for region in regions]
        assert np.mean(covered) == pytest.approx(0.95, abs=0.02)  # 800 regions: a standard error of 0.008

    @pytest.mark.slow
    def test_the_delta_method_standard_errors_are_the_spread_of_the_estimates(self) -> None:
        runs = _composite_runs()
        mean = _surface(runs.to_numpy(), _MAXIMUM)
        rng = np.random.default_rng(1954)
        fits = [
            stationary_point_region(runs.assign(y=mean + rng.normal(0, 0.5, len(runs))), "y", ["x1", "x2"])
            for _ in range(800)
        ]
        points = np.array([list(fit["stationary_point"].values()) for fit in fits])
        reported = np.array([list(fit["std_error"].values()) for fit in fits])
        assert points.std(axis=0, ddof=1) == pytest.approx(np.median(reported, axis=0), rel=0.1)

    def test_with_one_factor_the_region_is_fieller_s_interval(self) -> None:
        """The x at which (b1 + 2 b11 x)^2 = F s^2 var(b1 + 2 b11 x) / s^2: the roots of a quadratic in x."""
        x = np.repeat([-1.0, 0.0, 1.0], 3)
        runs = pd.DataFrame({"x": x, "y": 10 + x - 2 * x**2 + np.tile([0.4, -0.3, -0.1], 3)})
        region = stationary_point_region(runs, "y", ["x"])
        model = np.column_stack([np.ones_like(x), x, x**2])
        (_, b1, b11), *_ = np.linalg.lstsq(model, runs["y"], rcond=None)
        v = np.linalg.inv(model.T @ model)[1:, 1:] * region["sigma"] ** 2  # cov(b1, b11)
        f = region["critical_value"]
        # (b1 + 2 b11 x)^2 - f (v11 + 4 v12 x + 4 v22 x^2) = 0
        roots = np.sort(np.roots([4 * b11**2 - 4 * f * v[1, 1], 4 * b1 * b11 - 4 * f * v[0, 1], b1**2 - f * v[0, 0]]))
        assert region["statistic"](roots[:, None]) == pytest.approx([f, f])
        assert region["contains"]([[roots[0] + 1e-6], [roots[1] - 1e-6]]).all()
        assert not region["contains"]([[roots[0] - 1e-6], [roots[1] + 1e-6]]).any()
        assert region["stationary_point"]["x"] == pytest.approx(-b1 / (2 * b11))

    def test_along_a_stationary_ridge_the_point_is_not_determined(self) -> None:
        """80 - 1.5 (x1 - x2)^2: every point of the line x1 = x2 is a maximum."""
        runs = _composite_runs().assign(y=lambda d: 80 - 1.5 * (d["x1"] - d["x2"]) ** 2)
        region = stationary_point_region(runs, "y", ["x1", "x2"], sigma=1.0)
        assert region["classification"] == "stationary_ridge"
        assert region["std_error"] is None
        assert region["stationary_point"] == pytest.approx({"x1": 0.0, "x2": 0.0}, abs=1e-12)
        assert region["contains"]([[5.0, 5.0], [-20.0, -20.0]]).all()
        assert not region["contains"]([2.0, -2.0])

    def test_a_rising_ridge_has_no_stationary_point(self) -> None:
        """80 + 2 (x1 + x2) - 1.5 (x1 - x2)^2 climbs along x1 = x2 for ever, so nothing there is stationary."""
        runs = _composite_runs().assign(y=lambda d: 80 + 2 * (d["x1"] + d["x2"]) - 1.5 * (d["x1"] - d["x2"]) ** 2)
        region = stationary_point_region(runs, "y", ["x1", "x2"], sigma=1.0)
        assert region["classification"] == "rising_ridge"
        assert region["stationary_point"] is None
        assert region["std_error"] is None
        assert not region["contains"]([0.0, 0.0]), "the gradient at the center is clearly not zero"

    def test_a_grid_gives_a_mask_of_its_shape_and_the_units_do_not_move_the_region(self) -> None:
        """A temperature in degC and a pressure in pascals, 1e5 from zero: the region is the coded one, mapped."""
        runs = _composite_runs().assign(y=lambda d: _surface(d.to_numpy(), _SADDLE) + _NOISE)
        actual = runs.assign(x1=150 + 10 * runs["x1"], x2=1e5 + 500 * runs["x2"])
        grid = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 11))
        coded = stationary_point_region(runs, "y", ["x1", "x2"])
        mask = coded["contains"]({"x1": grid[0], "x2": grid[1]})
        assert mask.shape == (11, 21)
        assert 0 < mask.sum() < mask.size
        uncoded = stationary_point_region(actual, "y", ["x1", "x2"])
        assert uncoded["contains"]({"x1": 150 + 10 * grid[0], "x2": 1e5 + 500 * grid[1]}).tolist() == mask.tolist()
        assert uncoded["stationary_point"] == pytest.approx(
            {"x1": 150 + 10 * coded["stationary_point"]["x1"], "x2": 1e5 + 500 * coded["stationary_point"]["x2"]}
        )
        assert uncoded["std_error"] == pytest.approx(
            {"x1": 10 * coded["std_error"]["x1"], "x2": 500 * coded["std_error"]["x2"]}
        )
        assert coded["classification"] == uncoded["classification"] == "saddle_point"

    def test_blocks_are_fitted_and_cost_a_degree_of_freedom(self) -> None:
        """BHH's composite design blocks orthogonally at sqrt(2): the point does not move, the residual loses a df."""
        runs = _COMPOSITE.replace({1.4: math.sqrt(2), -1.4: -math.sqrt(2)})
        blocked = stationary_point_region(runs, "y", _FACTORS)
        plain = stationary_point_region(runs.drop(columns="Block"), "y", _FACTORS)
        assert blocked["stationary_point"] == pytest.approx(plain["stationary_point"])
        assert (blocked["sigma_df"], plain["sigma_df"]) == (5, 6)

    def test_a_given_sigma_reads_the_chi_square_and_needs_no_residual(self) -> None:
        """Six runs fit the six terms exactly: there is no residual, but a prior sigma still gives the region."""
        runs = pd.DataFrame(
            [(-1, -1, 5.0), (1, -1, 7.0), (-1, 1, 6.0), (1, 1, 6.5), (0, 0, 9.0), (1, 0, 8.0)],
            columns=["x1", "x2", "y"],
        )
        with pytest.raises(ValueError, match="no residual"):
            stationary_point_region(runs, "y", ["x1", "x2"])
        region = stationary_point_region(runs, "y", ["x1", "x2"], sigma=0.5, significance_level=0.1)
        assert region["critical_value"] == pytest.approx(stats.chi2.ppf(0.9, 2) / 2)
        assert (region["sigma"], region["sigma_df"], region["confidence_level"]) == (0.5, None, 0.9)

    @pytest.mark.parametrize(
        ("runs", "options", "message"),
        [
            (_FIRST, {"factor_cols": []}, "at least one factor"),
            (_FIRST, {}, "cannot estimate every term"),
            (_FIRST.assign(y=[*_FIRST["y"][:-1], None]), {}, "missing value"),
            (_COMPOSITE.assign(y=5.0), {}, "response does not vary"),
            (_COMPOSITE, {"sigma": -1.0}, "sigma must be a positive number"),
            (_COMPOSITE, {"significance_level": 1.0}, "between 0 and 1"),
        ],
    )
    def test_what_cannot_give_a_region_is_refused(self, runs: pd.DataFrame, options: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            stationary_point_region(runs, "y", **{"factor_cols": _FACTORS, **options})

    def test_a_setting_must_hold_every_factor(self) -> None:
        region = stationary_point_region(_COMPOSITE, "y", _FACTORS)
        with pytest.raises(ValueError, match="2 values in the last axis"):
            region["contains"]([0.0, 0.0, 0.0])


#: A three-factor composite design: the cube, the axial runs at 1.682 and three centre runs.
_CCD3 = pd.DataFrame(
    [
        *itertools.product((-1.0, 1.0), repeat=3),
        *(tuple(sign * 1.682 * (j == i) for j in range(3)) for i in range(3) for sign in (-1, 1)),
        *[(0.0, 0.0, 0.0)] * 3,
    ],
    columns=["x1", "x2", "x3"],
)
_CURVED = np.array([1.0, 2.0, 2.0]) / 3  # a unit vector; its two largest entries are equal and of one sign
_ACROSS = np.array([-4.0, 1.0, 1.0]) / 18**0.5  # a unit vector perpendicular to _CURVED
_SLOPED = np.array([2.0, -1.0, 0.0]) / 5**0.5  # another unit vector perpendicular to _CURVED

#: Box and Draper (2007), Table 11.4 (Example 11.4): the small reactor's composite design in four blocks, the
#: axial runs at plus or minus the root of 2, and the concentration of the product.
_A = 2**0.5
_REACTOR = pd.DataFrame(
    [
        (1, -1, -1, 1, 40.0), (1, 1, -1, -1, 18.6), (1, -1, 1, -1, 53.8), (1, 1, 1, 1, 64.2), (1, 0, 0, 0, 53.5),
        (1, 0, 0, 0, 52.7), (2, -1, -1, -1, 39.5), (2, 1, -1, 1, 59.7), (2, -1, 1, 1, 42.2), (2, 1, 1, -1, 33.6),
        (2, 0, 0, 0, 54.1), (2, 0, 0, 0, 51.0), (3, -_A, 0, 0, 43.0), (3, _A, 0, 0, 43.9), (3, 0, -_A, 0, 47.0),
        (3, 0, _A, 0, 62.8), (3, 0, 0, -_A, 25.6), (3, 0, 0, _A, 49.7), (4, -_A, 0, 0, 39.2), (4, _A, 0, 0, 46.3),
        (4, 0, -_A, 0, 44.9), (4, 0, _A, 0, 58.1), (4, 0, 0, -_A, 27.0), (4, 0, 0, _A, 50.7),
    ],
    columns=["Block", "x1", "x2", "x3", "y"],
)  # fmt: skip
_XYZ = ["x1", "x2", "x3"]


def _on(direction: np.ndarray) -> np.ndarray:
    """Return each run of the three-factor composite design projected on a direction."""
    return _CCD3.to_numpy() @ direction


def _coefficients(axis: dict[str, float]) -> list[float]:
    return [axis["coefficients"][name] for name in _XYZ]


class TestFitCanonicalForm:
    """Box and Draper's canonical form of a ridge, fitted to the runs directly (#971 K4)."""

    def test_a_stationary_ridge_is_recovered_exactly(self) -> None:
        runs = _CCD3.assign(y=60 - 3 * (_on(_CURVED) - 0.4) ** 2)
        fit = fit_canonical_form(runs, "y", _XYZ)
        assert fit["stationary_response"] == pytest.approx(60)
        assert fit["eigenvalues"] == pytest.approx([-3])
        assert _coefficients(fit["axes"][0]) == pytest.approx(_CURVED)
        assert fit["axes"][0]["constant"] == pytest.approx(-0.4)
        assert fit["slope"] is None
        assert fit["slope_direction"] is None
        assert fit["n_parameters"] == 5  # y_S, lambda, two for the axis's direction and its constant
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(0, abs=1e-12)
        assert [fit["anova"][row]["df"] for row in ("canonical_form", "remainder", "residual")] == [4, 5, 12]

    def test_a_rising_ridge_takes_its_slope_perpendicular_to_the_curved_axis(self) -> None:
        # A linear term along the curved axis is not a slope: it moves the axis's centre, 1.6 / (2 * 4) = 0.2.
        runs = _CCD3.assign(y=50 + 4 * _on(_CURVED) ** 2 + 1.6 * _on(_CURVED) + 2 * _on(_SLOPED))
        fit = fit_canonical_form(runs, "y", _XYZ, rising=True)
        assert fit["eigenvalues"] == pytest.approx([4])
        assert fit["axes"][0]["constant"] == pytest.approx(0.2)
        assert fit["stationary_response"] == pytest.approx(50 - 4 * 0.2**2)
        assert fit["slope"] == pytest.approx(2)
        assert [fit["slope_direction"][name] for name in _XYZ] == pytest.approx(_SLOPED)
        assert fit["n_parameters"] == 7
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(0, abs=1e-12)

    def test_two_curved_axes_come_largest_first_each_signed_by_its_largest_entry(self) -> None:
        runs = _CCD3.assign(y=70 - 5 * (_on(_CURVED) - 0.2) ** 2 + 2 * (_on(_ACROSS) + 0.5) ** 2)
        fit = fit_canonical_form(runs, "y", _XYZ, 2)
        assert fit["eigenvalues"] == pytest.approx([-5, 2])
        assert _coefficients(fit["axes"][0]) == pytest.approx(_CURVED)
        assert _coefficients(fit["axes"][1]) == pytest.approx(-_ACROSS)  # -4 is its largest entry: signed positive
        assert [axis["constant"] for axis in fit["axes"]] == pytest.approx([-0.2, -0.5])
        assert fit["stationary_response"] == pytest.approx(70)
        assert fit["n_parameters"] == 1 + 3 + 2 + 2  # y_S, the curved part, the linear terms, the plane

    def test_with_every_axis_curved_the_form_is_the_second_order_fit(self) -> None:
        fit = fit_canonical_form(_REACTOR.drop(columns="Block"), "y", _XYZ, 3)
        x = _REACTOR[_XYZ].to_numpy()
        pairs = [(i, j) for i in range(3) for j in range(i, 3)]
        model = np.column_stack([np.ones(len(x)), x, *(x[:, i] * x[:, j] for i, j in pairs)])
        theta = np.linalg.lstsq(model, _REACTOR["y"].to_numpy(), rcond=None)[0]
        quadratic = np.zeros((3, 3))
        for value, (i, j) in zip(theta[4:], pairs, strict=True):
            quadratic[i, j] = quadratic[j, i] = value if i == j else value / 2
        assert sorted(fit["eigenvalues"]) == pytest.approx(sorted(np.linalg.eigvalsh(quadratic)))
        remainder = fit["anova"]["remainder"]
        assert remainder["df"] == 0
        assert remainder["sum_sq"] == pytest.approx(0, abs=1e-9)
        assert remainder["mean_sq"] is remainder["f"] is remainder["p_value"] is None
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(fit["anova"]["second_order_residual"]["sum_sq"])

    def test_each_block_takes_a_level_of_its_own(self) -> None:
        block = np.where(np.arange(len(_CCD3)) < 8, 1, 2)  # the cube in one block, the axial and centre runs in another
        runs = _CCD3.assign(Block=block, y=60 - 3 * (_on(_CURVED) - 0.4) ** 2 + 1.5 * (block == 2))
        fit = fit_canonical_form(runs, "y", _XYZ)
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(0, abs=1e-12)
        assert fit["anova"]["residual"]["df"] == len(runs) - 5 - 1
        assert fit["stationary_response"] == pytest.approx(60 + 1.5 * 9 / 17)  # the runs' average block
        unblocked = fit_canonical_form(runs.drop(columns="Block"), "y", _XYZ)
        assert unblocked["anova"]["residual"]["sum_sq"] > 1

    def test_box_and_draper_example_11_4(self) -> None:
        """The small reactor's rising ridge (Eqs. 11.4.14 and 11.4.15, Table 11.6, pp. 358-359)."""
        fit = fit_canonical_form(_REACTOR, "y", _XYZ, rising=True)
        assert fit["eigenvalues"][0] == pytest.approx(-10.812, abs=5e-4)
        assert _coefficients(fit["axes"][0]) == pytest.approx([-0.612, 0.104, 0.784], abs=5e-4)
        canonical, remainder = fit["anova"]["canonical_form"], fit["anova"]["remainder"]
        assert (canonical["sum_sq"], canonical["df"]) == (pytest.approx(2965.47, abs=5e-3), 6)
        assert (remainder["df"], fit["anova"]["second_order_residual"]["df"]) == (3, 11)
        assert remainder["f"] == pytest.approx(3.64, abs=5e-3)  # 12.93 / 3.55
        assert remainder["p_value"] == pytest.approx(stats.f.sf(remainder["f"], 3, 11))
        # The book holds alpha_10 at -0.301 and gets 54.07; the slope perpendicular to the axis moves it.
        assert fit["axes"][0]["constant"] == pytest.approx(-0.2925, abs=5e-5)
        assert fit["stationary_response"] == pytest.approx(54.013, abs=5e-4)
        assert fit["slope"] == pytest.approx(6.921, abs=5e-4)

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"factor_cols": []}, "at least one factor"),
            ({"curved_axes": 0}, "curved_axes must be a whole number from 1 to 3"),
            ({"curved_axes": 4}, "from 1 to 3"),
            ({"curved_axes": True}, "from 1 to 3"),
            ({"curved_axes": 1.0}, "from 1 to 3"),
            ({"curved_axes": 3, "rising": True}, "not curved"),
        ],
    )
    def test_refuses_what_it_cannot_fit(self, change: dict, message: str) -> None:
        arguments = {"design": _REACTOR, "response_col": "y", "factor_cols": _XYZ, **change}
        with pytest.raises(ValueError, match=message):
            fit_canonical_form(**arguments)

    @pytest.mark.parametrize(
        ("runs", "message"),
        [
            (_REACTOR.assign(y=[np.nan, *_REACTOR["y"].iloc[1:]]), "missing value"),
            (_REACTOR.assign(Block=[None, *_REACTOR["Block"].iloc[1:]]), "missing value"),
            (_REACTOR.assign(y=5.0), "does not vary"),
            (_REACTOR.iloc[:12], "cannot estimate every term"),  # the cube and centre runs: two levels only
            (_REACTOR.assign(y=_REACTOR["x1"] + 2 * _REACTOR["x2"]), "no curvature"),
        ],
    )
    def test_refuses_runs_it_cannot_fit(self, runs: pd.DataFrame, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            fit_canonical_form(runs, "y", _XYZ)

    def test_refuses_a_form_that_leaves_no_residual(self) -> None:
        runs = _REACTOR.iloc[[0, 1, 2, 3, *range(12, 18)]].drop(columns="Block")  # a half cube and the axial runs
        with pytest.raises(ValueError, match="leaves no residual"):
            fit_canonical_form(runs, "y", _XYZ, 3)

    def test_refuses_a_curved_axis_the_fit_finds_flat(self) -> None:
        runs = _CCD3.assign(y=60 - 3 * (_on(_CURVED) - 0.4) ** 2)  # one curved axis, and two flat
        with pytest.raises(ValueError, match="flat along a curved axis"):
            fit_canonical_form(runs, "y", _XYZ, 2)

    def test_reports_a_search_that_does_not_converge(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Stopped:
            status, message = 0, "the limit on evaluations was reached"

        monkeypatch.setattr(surface_checks.optimize, "least_squares", lambda *_args, **_kwargs: Stopped())
        with pytest.raises(ValueError, match="did not converge from any start"):
            fit_canonical_form(_REACTOR, "y", _XYZ)

    def test_a_rising_ridge_without_a_slope_has_no_direction(self) -> None:
        # the fit c + lambda z^2 + g'x on the plane of x1, with no linear term at all
        form = surface_checks._canonical_parameters(
            np.eye(3)[:, :1], np.array([5.0, -2.0, 0.0, 0.0, 0.0]), [(0, 0)], 2.0, rising=True
        )
        assert form["slope"] == 0
        assert form["slope_direction"] is None

    def test_a_response_without_noise_has_no_f_test_and_no_negative_sum_of_squares(self) -> None:
        grid = pd.DataFrame(list(itertools.product((-1.0, 0.0, 1.0), repeat=2)), columns=["x1", "x2"])
        for y in (10 + 2 * grid.x1**2, 10 - 2 * (grid.x1 + grid.x2) ** 2):
            fit = fit_canonical_form(grid.assign(y=y), "y", ["x1", "x2"])
            assert all(row["sum_sq"] >= 0 for row in fit["anova"].values())
            assert fit["anova"]["canonical_form"]["f"] is None  # tested against no error at all
            assert fit["anova"]["remainder"]["f"] is None

    def test_a_flat_valley_still_converges(self) -> None:
        # scipy's default budget ran out here with the fit already at its minimum
        y = [56.0366, 41.8773, 50.2562, 46.3543, 44.877, 43.9828, 35.5569, 44.918, 54.7727, 44.1888, 52.1874]
        y += [48.1123, 39.6081, 35.5693, 50.0008, 50.0095, 50.0123]
        fit = fit_canonical_form(_CCD3.assign(y=y), "y", _XYZ, curved_axes=2, rising=True)
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(1.7008138, rel=1e-6)

    def test_the_search_starts_from_each_axis_of_the_second_order_fit(self) -> None:
        # From the largest eigenvalue's axis, x1, the search starts where the residual is largest, and stays.
        ccd = pd.DataFrame(
            [(-1, -1), (1, -1), (-1, 1), (1, 1), (-_A, 0), (_A, 0), (0, -_A), (0, _A), (0, 0), (0, 0), (0, 0)],
            columns=["x1", "x2"],
        )
        fit = fit_canonical_form(ccd.assign(y=-3 * ccd.x1**2 - 2.9 * ccd.x2**2 + 5 * ccd.x2), "y", ["x1", "x2"])
        assert fit["axes"][0]["coefficients"] == pytest.approx({"x1": 0.0, "x2": 1.0}, abs=1e-6)
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(50.82, abs=0.01)

    def test_two_starts_that_end_at_one_minimum_give_it_once(self) -> None:
        # The second start, the plane that fits best as it stands, ends where the first does: the first is kept.
        y = 50 - 3 * (_CCD3.x1 - 0.2) ** 2 - 2.8 * _CCD3.x2**2 + np.random.default_rng(8).normal(0, 1, len(_CCD3))
        fit = fit_canonical_form(_CCD3.assign(y=y), "y", _XYZ)
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(136.58212, abs=1e-5)

    @pytest.mark.dataset
    def test_example_11_3_moves_the_plane_off_the_second_order_fits_axis(self) -> None:
        # Box and Draper's Example 11.3: from the second-order fit's axis the residual would be 48.73
        entry = next(
            e for _, e, _, _ in reference_catalogue._each_check("box-draper-2007") if "planar-ridge" in e["name"]
        )
        settings, responses = reference_catalogue._coded_runs(entry, None)
        runs = settings.assign(y=responses.iloc[:, 0].to_numpy(dtype=float))
        fit = fit_canonical_form(runs, "y", list(settings.columns))
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(44.820, abs=1e-3)
        assert fit["eigenvalues"] == pytest.approx([-3.7593], abs=1e-4)

    def test_the_units_of_the_response_do_not_decide_whether_it_curves(self) -> None:
        y = 50 - 3 * (_CCD3.x1 - 0.2) ** 2 + 0.01 * np.random.default_rng(3).normal(size=len(_CCD3))
        fits = [fit_canonical_form(_CCD3.assign(y=y * scale), "y", _XYZ) for scale in (1.0, 1e-9)]
        assert fits[1]["eigenvalues"][0] == pytest.approx(fits[0]["eigenvalues"][0] * 1e-9)

    def test_curved_axes_may_be_a_numpy_integer(self) -> None:
        runs = _CCD3.assign(y=60 - 3 * (_on(_CURVED) - 0.4) ** 2)
        assert fit_canonical_form(runs, "y", _XYZ, np.int64(1))["n_parameters"] == 5

    def test_an_axis_whose_two_largest_entries_tie_takes_the_first_as_positive(self) -> None:
        across = (_CCD3.x2 - _CCD3.x1) / 2**0.5
        for nudge in (0.0, 1e-13):
            fit = fit_canonical_form(_CCD3.assign(y=50 - 2 * (across - 0.2) ** 2 + nudge * _CCD3.x1**2), "y", _XYZ)
            assert _coefficients(fit["axes"][0]) == pytest.approx([0.5**0.5, -(0.5**0.5), 0.0], abs=1e-9)
            assert fit["axes"][0]["constant"] == pytest.approx(0.2)  # x1 - x2 = -(x2 - x1)

    def test_a_block_category_without_runs_changes_nothing(self) -> None:
        unused = _REACTOR.assign(Block=pd.Categorical(_REACTOR.Block, categories=[1, 2, 3, 4, 5]))
        fit, plain = (fit_canonical_form(t, "y", _XYZ, rising=True) for t in (unused, _REACTOR))
        assert fit["anova"]["residual"]["sum_sq"] == pytest.approx(plain["anova"]["residual"]["sum_sq"])

    def test_a_factor_named_twice_is_refused(self) -> None:
        with pytest.raises(ValueError, match="named twice"):
            fit_canonical_form(_REACTOR, "y", ["x1", "x1", "x2"])


def test_the_examples_in_the_docstrings_print_what_they_show() -> None:
    """No CI step runs doctests, so an example whose output drifted would go unnoticed."""
    result = doctest.testmod(importlib.import_module("process_improve.experiments.surface_checks"), report=False)
    assert result.attempted > 0
    assert result.failed == 0
