"""Tests for the panel diagnostics that decide whether an attribute is modellable.

Also pins the A5 empty-panel guard: ``mixed_assessor_model`` used to return
column-less frames, so an over-filtered panel surfaced as a ``KeyError`` in the
caller rather than as a diagnosable error at the source.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from scipy.stats import f_oneway

from process_improve.multivariate import SpecificationWarning
from process_improve.sensory import (
    assessor_variance_equality,
    boundary_occupancy,
    detection_rate,
    mixed_assessor_model,
)
from tests._rates import assert_rate

PANEL_COLUMNS = ["panelist_id", "session", "product", "attribute", "replicate", "score"]


def _panel(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["session"] = frame.get("session", 1)
    frame["replicate"] = frame.get("replicate", 1)
    return frame[PANEL_COLUMNS]


class TestEmptyPanelGuard:
    """A5: an empty panel must not become a KeyError somewhere downstream."""

    def test_empty_panel_raises_value_error(self) -> None:
        empty = pd.DataFrame(columns=PANEL_COLUMNS)
        with pytest.raises(ValueError, match="no rows"):
            mixed_assessor_model(empty)

    def test_error_names_the_condition_and_the_likely_cause(self) -> None:
        empty = pd.DataFrame(columns=PANEL_COLUMNS)
        with pytest.raises(ValueError, match="no rows") as excinfo:
            mixed_assessor_model(empty)
        message = str(excinfo.value)
        assert "mixed_assessor_model" in message
        assert "filter" in message

    def test_missing_columns_raise_before_the_key_error(self) -> None:
        frame = pd.DataFrame({"panelist_id": ["a"], "product": ["p"], "score": [1.0]})
        with pytest.raises(ValueError, match="attribute"):
            mixed_assessor_model(frame)

    def test_panel_with_rows_still_works(self) -> None:
        rng = np.random.default_rng(0)
        rows = [
            {
                "panelist_id": f"p{pid}",
                "product": product,
                "attribute": "sweetness",
                "score": 5.0 + offset + rng.normal(scale=0.4),
            }
            for pid in range(6)
            for product, offset in (("A", 0.0), ("B", 2.0), ("C", -1.5))
        ]
        result = mixed_assessor_model(_panel(rows))
        assert "f_product_mam" in result.ftests.columns
        assert len(result.ftests) == 1


class TestBoundaryOccupancy:
    def test_floor_ceiling_and_exact_zero_are_counted_separately(self) -> None:
        rows = [
            # 'pinned' sits hard against the floor, half of it as exact zeros.
            {"panelist_id": "p1", "product": "A", "attribute": "pinned", "score": 0.0},
            {"panelist_id": "p2", "product": "A", "attribute": "pinned", "score": 0.0},
            {"panelist_id": "p3", "product": "A", "attribute": "pinned", "score": 0.4},
            {"panelist_id": "p4", "product": "A", "attribute": "pinned", "score": 0.5},
            # 'mid' uses the middle of the scale and touches neither bound.
            {"panelist_id": "p1", "product": "A", "attribute": "mid", "score": 4.0},
            {"panelist_id": "p2", "product": "A", "attribute": "mid", "score": 5.0},
            {"panelist_id": "p3", "product": "A", "attribute": "mid", "score": 6.0},
            {"panelist_id": "p4", "product": "A", "attribute": "mid", "score": 7.0},
            # 'saturated' is pinned at the top.
            {"panelist_id": "p1", "product": "A", "attribute": "saturated", "score": 10.0},
            {"panelist_id": "p2", "product": "A", "attribute": "saturated", "score": 9.6},
            {"panelist_id": "p3", "product": "A", "attribute": "saturated", "score": 9.8},
            {"panelist_id": "p4", "product": "A", "attribute": "saturated", "score": 5.0},
        ]
        table = boundary_occupancy(_panel(rows)).set_index("attribute")

        assert table.loc["pinned", "n"] == 4
        assert table.loc["pinned", "at_floor"] == 4
        assert table.loc["pinned", "exact_zero"] == 2
        assert table.loc["pinned", "at_ceiling"] == 0

        assert table.loc["mid", "at_floor"] == 0
        assert table.loc["mid", "at_ceiling"] == 0
        assert table.loc["mid", "exact_zero"] == 0

        assert table.loc["saturated", "at_ceiling"] == 3
        assert table.loc["saturated", "at_floor"] == 0

    def test_not_perceived_recorded_as_small_positive_is_not_an_exact_zero(self) -> None:
        """A panel that records 'not perceived' as 0.2 looks floor-pinned but is not zero."""
        rows = [{"panelist_id": f"p{i}", "product": "A", "attribute": "trace", "score": 0.2} for i in range(5)]
        table = boundary_occupancy(_panel(rows)).set_index("attribute")
        assert table.loc["trace", "at_floor"] == 5
        assert table.loc["trace", "exact_zero"] == 0

    def test_fractions_are_reported_alongside_the_counts(self) -> None:
        rows = [
            {"panelist_id": "p1", "product": "A", "attribute": "x", "score": 0.0},
            {"panelist_id": "p2", "product": "A", "attribute": "x", "score": 5.0},
            {"panelist_id": "p3", "product": "A", "attribute": "x", "score": 5.0},
            {"panelist_id": "p4", "product": "A", "attribute": "x", "score": 5.0},
        ]
        table = boundary_occupancy(_panel(rows)).set_index("attribute")
        assert table.loc["x", "frac_floor"] == pytest.approx(0.25)
        assert table.loc["x", "frac_exact_zero"] == pytest.approx(0.25)

    def test_custom_scale_bounds(self) -> None:
        rows = [
            {"panelist_id": "p1", "product": "A", "attribute": "x", "score": 100.0},
            {"panelist_id": "p2", "product": "A", "attribute": "x", "score": 50.0},
        ]
        table = boundary_occupancy(_panel(rows), lo=0.0, hi=100.0).set_index("attribute")
        assert table.loc["x", "at_ceiling"] == 1

    def test_missing_scores_are_excluded_from_n(self) -> None:
        rows = [
            {"panelist_id": "p1", "product": "A", "attribute": "x", "score": 0.0},
            {"panelist_id": "p2", "product": "A", "attribute": "x", "score": np.nan},
        ]
        table = boundary_occupancy(_panel(rows)).set_index("attribute")
        assert table.loc["x", "n"] == 1
        assert table.loc["x", "frac_floor"] == pytest.approx(1.0)

    def test_empty_panel_raises(self) -> None:
        with pytest.raises(ValueError, match="no rows"):
            boundary_occupancy(pd.DataFrame(columns=PANEL_COLUMNS))

    def test_band_must_be_a_fraction_of_the_scale(self) -> None:
        rows = [{"panelist_id": "p1", "product": "A", "attribute": "x", "score": 1.0}]
        with pytest.raises(ValueError, match="band"):
            boundary_occupancy(_panel(rows), band=0.9)

    def test_lo_must_be_below_hi(self) -> None:
        rows = [{"panelist_id": "p1", "product": "A", "attribute": "x", "score": 1.0}]
        with pytest.raises(ValueError, match="lo"):
            boundary_occupancy(_panel(rows), lo=10.0, hi=0.0)


class TestDetectionRate:
    def test_product_by_attribute_probabilities(self) -> None:
        rows = [
            # Product A: everyone detects 'note'.
            *[{"panelist_id": f"p{i}", "product": "A", "attribute": "note", "score": 4.0} for i in range(4)],
            # Product B: nobody does.
            *[{"panelist_id": f"p{i}", "product": "B", "attribute": "note", "score": 0.0} for i in range(4)],
            # Product C: half do.
            *[{"panelist_id": f"p{i}", "product": "C", "attribute": "note", "score": 4.0} for i in range(2)],
            *[{"panelist_id": f"p{i}", "product": "C", "attribute": "note", "score": 0.0} for i in range(2, 4)],
        ]
        table = detection_rate(_panel(rows))
        assert table.loc["A", "note"] == pytest.approx(1.0)
        assert table.loc["B", "note"] == pytest.approx(0.0)
        assert table.loc["C", "note"] == pytest.approx(0.5)

    def test_scores_inside_the_floor_band_do_not_count_as_detected(self) -> None:
        rows = [
            {"panelist_id": "p1", "product": "A", "attribute": "note", "score": 0.5},
            {"panelist_id": "p2", "product": "A", "attribute": "note", "score": 1.5},
        ]
        table = detection_rate(_panel(rows))
        assert table.loc["A", "note"] == pytest.approx(0.5)

    def test_products_and_attributes_form_the_full_grid(self) -> None:
        rows = [
            {"panelist_id": "p1", "product": "A", "attribute": "one", "score": 5.0},
            {"panelist_id": "p1", "product": "B", "attribute": "two", "score": 5.0},
        ]
        table = detection_rate(_panel(rows))
        assert list(table.index) == ["A", "B"]
        assert list(table.columns) == ["one", "two"]
        # A cell nobody assessed is missing, not zero: "never detected" and
        # "never asked" are different answers.
        assert np.isnan(table.loc["A", "two"])

    def test_empty_panel_raises(self) -> None:
        with pytest.raises(ValueError, match="no rows"):
            detection_rate(pd.DataFrame(columns=PANEL_COLUMNS))


class TestScaleOfTheScores:
    """The ends of the scale are an assumption, 0 and 10 unless given, and scores that break it are pointed at."""

    @staticmethod
    def _zero_to_hundred() -> pd.DataFrame:
        scores = [20.0, 35.0, 50.0, 65.0, 80.0]
        return _panel(
            [{"panelist_id": f"p{i}", "product": "A", "attribute": "x", "score": s} for i, s in enumerate(scores)]
        )

    @pytest.mark.parametrize("function", [boundary_occupancy, detection_rate])
    def test_scores_outside_the_scale_warn(self, function: Callable) -> None:
        """On a 0 to 100 scale the default puts every score at the ceiling, and every product is detected."""
        message = rf"{function.__name__}: 5 of 5 scores lie outside the scale from lo=0 to hi=10 .*from 20 to 80"
        with pytest.warns(SpecificationWarning, match=message):
            function(self._zero_to_hundred())

    @pytest.mark.parametrize("function", [boundary_occupancy, detection_rate])
    def test_scores_on_the_stated_scale_are_quiet(self, function: Callable) -> None:
        panel = self._zero_to_hundred()
        panel.loc[0, "score"], panel.loc[4, "score"] = 0.0, 100.0  # the ends belong to the scale
        panel.loc[1, "score"] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            function(panel, lo=0, hi=100)


class TestAssessorVarianceEquality:
    @staticmethod
    def _panel_with_one_noisy_assessor(seed: int = 0) -> pd.DataFrame:
        """Two attributes with identical product effects; one has a noisy assessor."""
        rng = np.random.default_rng(seed)
        product_effect = {"A": 0.0, "B": 2.0, "C": -1.0, "D": 1.0}
        rows = []
        for attribute, noisy_spreads in (("equal", {}), ("unequal", {"p0": 6.0})):
            for pid in range(6):
                name = f"p{pid}"
                spread = noisy_spreads.get(name, 0.5)
                rows.extend(
                    {
                        "panelist_id": name,
                        "product": product,
                        "attribute": attribute,
                        "replicate": replicate,
                        "score": 5.0 + effect + rng.normal(scale=spread),
                    }
                    for product, effect in product_effect.items()
                    for replicate in range(4)
                )
        frame = pd.DataFrame(rows)
        frame["session"] = 1
        return frame[PANEL_COLUMNS]

    def test_fires_for_the_unequal_attribute_and_stays_quiet_for_the_equal_one(self) -> None:
        table = assessor_variance_equality(self._panel_with_one_noisy_assessor()).set_index("attribute")
        assert table.loc["unequal", "p_equal_variance"] < 0.01
        assert table.loc["equal", "p_equal_variance"] > 0.05

    def test_spread_ratio_tracks_the_planted_inequality(self) -> None:
        table = assessor_variance_equality(self._panel_with_one_noisy_assessor()).set_index("attribute")
        assert table.loc["unequal", "spread_ratio_max_min"] > 4.0
        assert table.loc["equal", "spread_ratio_max_min"] < 4.0

    def test_reports_the_assessor_count(self) -> None:
        table = assessor_variance_equality(self._panel_with_one_noisy_assessor()).set_index("attribute")
        assert (table["n_assessors"] == 6).all()

    def test_columns_are_as_documented(self) -> None:
        table = assessor_variance_equality(self._panel_with_one_noisy_assessor())
        assert list(table.columns) == [
            "attribute",
            "levene_stat",
            "p_equal_variance",
            "spread_ratio_max_min",
            "n_assessors",
            "note",
        ]
        assert (table["note"] == "").all()

    @staticmethod
    def _draw(rng: np.random.Generator, *, slopes: object = 1.0, noise: object = 0.3) -> pd.DataFrame:
        """Ten assessors at unlike levels score 8 products twice, each with a slope and a noise of their own."""
        product = rng.normal(0.0, 1.5, 8)
        level, slope, spread = rng.normal(0.0, 1.0, 10), np.broadcast_to(slopes, 10), np.broadcast_to(noise, 10)
        grid = pd.MultiIndex.from_product([range(10), range(8), (1, 2)], names=["panelist_id", "product", "replicate"])
        frame = grid.to_frame(index=False)
        pid = frame["panelist_id"].to_numpy()
        mean = 5.0 + level[pid] + slope[pid] * product[frame["product"].to_numpy()]
        frame["score"] = mean + spread[pid] * rng.normal(size=len(frame))
        return frame.assign(attribute="x")

    @pytest.mark.slow
    def test_assessors_who_differ_in_level_and_scaling_only_are_rejected_at_the_stated_rate(self) -> None:
        """The noise is equal, so 5% is right; the residuals about the product means rejected 81%."""
        slopes = np.linspace(0.5, 1.5, 10)
        assert_rate(
            lambda rng: assessor_variance_equality(self._draw(rng, slopes=slopes)).loc[0, "p_equal_variance"] < 0.05,
            0.05,
            draws=500,  # enough to fail at a true rate of 0.15 nearly every time
        )

    @pytest.mark.slow
    def test_a_real_difference_in_noise_is_found_whatever_the_scaling(self) -> None:
        rng = np.random.default_rng(0)
        slopes, noise = np.linspace(1.5, 0.5, 10), np.linspace(0.25, 1.0, 10)
        found = [
            assessor_variance_equality(self._draw(rng, slopes=slopes, noise=noise)).loc[0, "p_equal_variance"] < 0.05
            for _ in range(400)
        ]
        assert np.mean(found) > 0.75

    def test_the_statistic_is_the_f_test_of_the_replicate_differences(self) -> None:
        """With two replicates the spread of a cell is the size of their difference, to a constant that F ignores."""
        panel = self._draw(np.random.default_rng(1), noise=np.linspace(0.2, 0.6, 10))
        wide = panel.pivot_table(index=["panelist_id", "product"], columns="replicate", values="score")
        difference = (wide[1] - wide[2]).abs()
        reference = f_oneway(*[values for _, values in difference.groupby("panelist_id")])
        row = assessor_variance_equality(panel).loc[0]
        assert row["levene_stat"] == pytest.approx(reference.statistic)
        assert row["p_equal_variance"] == pytest.approx(reference.pvalue)
        pooled = np.sqrt((difference**2).groupby("panelist_id").mean())
        assert row["spread_ratio_max_min"] == pytest.approx(pooled.max() / pooled.min())

    def test_a_panel_without_replicates_has_no_test(self) -> None:
        """One score for each product holds noise, scaling and disagreement together, so the row says so."""
        panel = self._draw(np.random.default_rng(1))
        row = assessor_variance_equality(panel[panel["replicate"] == 1]).loc[0]
        assert np.isnan([row["levene_stat"], row["p_equal_variance"], row["spread_ratio_max_min"]]).all()
        assert row["n_assessors"] == 10
        assert "without replicates" in row["note"]

    def test_an_assessor_who_repeats_every_score_exactly_differs_from_the_others(self) -> None:
        """Each assessor's spread is the same for every product, so any difference between them is beyond chance."""
        rows = [
            {"panelist_id": pid, "product": product, "attribute": "x", "score": level + sign * spread}
            for pid, spread in {"p0": 0.0, "p1": 0.5, "p2": 0.5}.items()
            for product, level in {"A": 2.0, "B": 6.0}.items()
            for sign in (-1, 1)
        ]
        row = assessor_variance_equality(pd.DataFrame(rows)).loc[0]
        assert row["p_equal_variance"] == 0.0
        assert row["spread_ratio_max_min"] == np.inf

    def test_product_effects_are_removed_before_testing(self) -> None:
        """Assessors who agree perfectly must not be flagged by a large product effect."""
        rows = [
            {
                "panelist_id": f"p{pid}",
                "product": product,
                "attribute": "x",
                "replicate": replicate,
                "score": effect + (0.1 if replicate else -0.1),
            }
            for pid in range(5)
            for product, effect in (("A", 0.0), ("B", 9.0), ("C", 4.0))
            for replicate in range(2)
        ]
        frame = pd.DataFrame(rows)
        frame["session"] = 1
        table = assessor_variance_equality(frame[PANEL_COLUMNS]).set_index("attribute")
        assert table.loc["x", "spread_ratio_max_min"] == pytest.approx(1.0)

    def test_single_assessor_gives_nan_rather_than_an_error(self) -> None:
        rows = [
            {"panelist_id": "p0", "product": product, "attribute": "x", "replicate": r, "score": float(r)}
            for product in ("A", "B")
            for r in range(3)
        ]
        frame = pd.DataFrame(rows)
        frame["session"] = 1
        table = assessor_variance_equality(frame[PANEL_COLUMNS]).set_index("attribute")
        assert np.isnan(table.loc["x", "p_equal_variance"])
        assert table.loc["x", "n_assessors"] == 1

    def test_empty_panel_raises(self) -> None:
        with pytest.raises(ValueError, match="no rows"):
            assessor_variance_equality(pd.DataFrame(columns=PANEL_COLUMNS))


class TestPanelValidation:
    """The schema guard the three diagnostics share, pinned once per function."""

    @pytest.mark.parametrize(
        "function",
        [boundary_occupancy, detection_rate, assessor_variance_equality],
    )
    def test_missing_columns_name_the_caller_and_the_gap(self, function: Callable) -> None:
        frame = pd.DataFrame({"panelist_id": ["a"], "product": ["p"], "score": [1.0]})
        with pytest.raises(ValueError, match="long-format panel columns"):
            function(frame)
