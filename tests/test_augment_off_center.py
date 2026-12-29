"""A design whose levels are not centered on 0 is refused where the new runs are placed about 0."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import augment_design

ABOUT_ZERO = ["add_axial_points", "add_center_points", "foldover", "semifold", "upgrade_to_rsm"]


def _square(low: float, high: float) -> pd.DataFrame:
    """Return the four runs of a 2^2 at these two levels."""
    return pd.DataFrame(list(itertools.product((low, high), repeat=2)), columns=["A", "B"])


class TestLevelsNotCenteredOnZero:
    """EX7B-07: a design coded 0/1 got "center" runs at its low corner, and a fold-over that repeated its runs."""

    @pytest.mark.parametrize("kind", ABOUT_ZERO)
    @pytest.mark.parametrize("levels", [(0, 1), (0.2, 0.8), (-1, 0), (10, 30), (-1.0, 0.5)])
    def test_two_levels_off_center_are_refused_by_name(self, kind: str, levels: tuple[float, float]) -> None:
        design = _square(*levels).assign(B=[-1, 1, -1, 1])
        with pytest.raises(ValueError, match="not centered on 0") as refused:
            augment_design(design, kind, factor_names=["A", "B"])
        text = str(refused.value)
        assert repr(kind) in text
        assert f"'A ({levels[0]:g}, {levels[1]:g})'" in text
        assert "B (" not in text  # the factor that is coded is not named
        assert "(value - middle of its range) / (half its range)" in text

    def test_center_runs_at_a_half_do_not_hide_the_coding(self) -> None:
        """Three levels, 0, 0.5 and 1: the run at (0, 0) is a corner, and was taken for a center run."""
        design = pd.concat([_square(0, 1), pd.DataFrame({"A": [0.5], "B": [0.5]})], ignore_index=True)
        with pytest.raises(ValueError, match=r"A \(0, 0\.5, 1\)', 'B \(0, 0\.5, 1\)"):
            augment_design(design, "upgrade_to_rsm")

    def test_many_levels_are_cut_short_in_the_message(self) -> None:
        design = pd.DataFrame({"A": np.arange(7) / 7, "B": [-1, 1, -1, 1, -1, 1, 0]})
        with pytest.raises(ValueError, match=r"'A \(0, 0\.142857, 0\.285714, 0\.428571, 0\.571429, \.\.\.\)'"):
            augment_design(design, "add_center_points")


class TestWhatIsStillTaken:
    @pytest.mark.parametrize("kind", ABOUT_ZERO)
    def test_recoded_as_the_message_says_the_new_runs_are_about_the_middle(self, kind: str) -> None:
        """A 2^2 at 0 and 1, recoded by the message's formula: its new runs average the middle, 0.5, in its units."""
        coded = (_square(0, 1) - 0.5) / 0.5
        new = pd.DataFrame(augment_design(coded, kind)["new_runs"])[["A", "B"]] * 0.5 + 0.5
        if kind != "semifold":  # half of a fold-over: the low half of A, made at its high level
            assert new.mean().tolist() == pytest.approx([0.5, 0.5])
        else:
            assert new["A"].tolist() == [1, 1]
            assert new["B"].tolist() == [0, 1]

    def test_settings_a_little_off_their_plan_are_taken(self) -> None:
        design = _square(-1, 1).assign(A=[-0.97, -0.97, 1.0, 1.0])
        assert augment_design(design, "add_center_points", n_additional_runs=2)["n_runs_after"] == 6

    def test_a_region_says_that_the_columns_are_coded(self) -> None:
        """The runs reach the low end and the middle only; the region's ranges say so, so 0 is the center."""
        region = {"factors": [{"name": n, "low": 10, "high": 30} for n in "AB"]}
        added = augment_design(_square(-1, 0), "add_center_points", n_additional_runs=1, region=region)
        assert added["new_runs"] == [{"A": 0.0, "B": 0.0}]

    @pytest.mark.parametrize("kind", ["replicate", "add_center_points", "add_axial_points"])
    def test_proportions_of_a_blend_are_no_coded_factors(self, kind: str) -> None:
        assert augment_design(pd.DataFrame(np.eye(3), columns=list("ABC")), kind)["n_runs_after"] >= 6

    def test_a_factor_held_at_one_level_and_labels_are_not_judged(self) -> None:
        design = _square(-1, 1).assign(C=1.0, D=["low", "high", "high", "low"])
        assert augment_design(design, "foldover")["n_runs_after"] == 8

    @pytest.mark.parametrize("kind", ["foldover", "semifold"])
    def test_a_fold_on_a_named_factor_judges_that_factor_alone(self, kind: str) -> None:
        """A factor that is not folded keeps its levels, whatever they are: C is absent or present, 0 or 1."""
        design = _square(-1, 1).assign(C=[1.0, 0.0, 0.0, 1.0])
        new = pd.DataFrame(augment_design(design, kind, fold_on="A")["new_runs"])
        switched = {(-a, b, c) for a, b, c in design.to_numpy().tolist()}
        assert {tuple(run) for run in new[["A", "B", "C"]].to_numpy().tolist()} <= switched
        assert len(new) == (4 if kind == "foldover" else 2)
        with pytest.raises(ValueError, match=r"not centered on 0: \['C \(0, 1\)'\]"):
            augment_design(design, kind, fold_on="C")
        with pytest.raises(ValueError, match=r"not centered on 0: \['C \(0, 1\)'\]"):
            augment_design(design, "foldover")

    def test_copies_are_right_in_any_units(self) -> None:
        design = _square(0, 1)
        assert augment_design(design, "replicate")["new_runs"] == design.to_dict(orient="records")


class TestRunsChosenBetweenMinusOneAndOne:
    """A design at 0 and 1 got runs at -1, outside its own ranges, and nothing said so."""

    CHOOSE = ("add_runs_optimal", "add_runs_space_filling")

    @pytest.mark.parametrize("kind", CHOOSE)
    @pytest.mark.parametrize("levels", [(0, 1), (0.2, 0.8), (10, 30)])
    def test_a_design_with_no_level_below_zero_is_refused(self, kind: str, levels: tuple[float, float]) -> None:
        with pytest.raises(ValueError, match="chooses runs from -1 to \\+1") as refused:
            augment_design(_square(*levels), kind, n_additional_runs=2, factor_names=["A", "B"])
        assert f"'A ({levels[0]:g}, {levels[1]:g})', 'B (" in str(refused.value)

    @pytest.mark.parametrize("kind", CHOOSE)
    def test_recoded_or_with_the_ranges_the_runs_stay_inside(self, kind: str) -> None:
        coded = (_square(0, 1) - 0.5) / 0.5
        ranges = {"factors": [{"name": n, "low": 0, "high": 1} for n in "AB"]}
        for design, options in ((coded, {}), (_square(0, 1), {"region": ranges})):
            new = pd.DataFrame(augment_design(design, kind, n_additional_runs=2, **options)["new_runs"])
            assert new.abs().to_numpy().max() <= 1 + 1e-9

    @pytest.mark.parametrize("kind", CHOOSE)
    @pytest.mark.parametrize("columns", [{"A": [0, 1, 0, 1]}, {"A": [-1, 0, -1, 0], "B": [-1, -1, 0, 0]}])
    def test_runs_that_fill_part_of_the_range_are_taken(self, kind: str, columns: dict[str, list[int]]) -> None:
        """New runs go where the existing ones have not been, so a factor may lie on one side of 0."""
        design = _square(-1, 1).assign(**columns)
        assert augment_design(design, kind, n_additional_runs=2)["n_runs_after"] == 6

    @pytest.mark.parametrize("kind", CHOOSE)
    def test_a_factor_held_at_one_level_does_not_count(self, kind: str) -> None:
        design = _square(0, 1).assign(B=1)
        with pytest.raises(ValueError, match=r"not centered on 0: \['A \(0, 1\)'\]"):
            augment_design(design, kind, n_additional_runs=2, target_model="main_effects")


class TestASemifoldAtOtherLevelsThanOne:
    """A 2^2 at -2 and +2 got no runs: only a run at exactly -1 was at the low level."""

    @pytest.mark.parametrize("half", [0.5, 1, 2])
    def test_the_low_half_is_repeated_at_the_high_level(self, half: float) -> None:
        result = augment_design(_square(-half, half), "semifold", fold_on="A")
        assert result["new_runs"] == [{"A": half, "B": -half}, {"A": half, "B": half}]
        assert result["n_runs_after"] == 6

    def test_a_run_at_minus_one_keeps_the_axial_and_center_runs_out(self) -> None:
        design = pd.concat([_square(-1.0, 1.0), pd.DataFrame({"A": [-1.4, 0.0], "B": [0.0, 0.0]})], ignore_index=True)
        assert augment_design(design, "semifold", fold_on="A")["new_runs"] == [{"A": 1, "B": -1}, {"A": 1, "B": 1}]
