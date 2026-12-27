"""Tukey's test for nonadditivity and the estimates of missing runs (#800), against the printed sources."""

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import estimate_missing, tukey_nonadditivity

#: Box, Hunter and Hunter (1978), Table 7.11: survival times of four animals for each poison and treatment.
TOXIC = {
    "I": [[0.31, 0.45, 0.46, 0.43], [0.82, 1.10, 0.88, 0.72], [0.43, 0.45, 0.63, 0.76], [0.45, 0.71, 0.66, 0.62]],
    "II": [[0.36, 0.29, 0.40, 0.23], [0.92, 0.61, 0.49, 1.24], [0.44, 0.35, 0.31, 0.40], [0.56, 1.02, 0.71, 0.38]],
    "III": [[0.22, 0.21, 0.18, 0.23], [0.30, 0.37, 0.38, 0.29], [0.23, 0.25, 0.24, 0.22], [0.30, 0.36, 0.31, 0.33]],
}


def _two_way(table: list[list[float]], rows: str = "row", columns: str = "column") -> pd.DataFrame:
    """Return a two-way table, one list per row, as one run per cell, the rows and columns labeled 1, 2, ..."""
    return pd.DataFrame(
        [(str(i + 1), str(j + 1), value) for i, row in enumerate(table) for j, value in enumerate(row)],
        columns=[rows, columns, "y"],
    )


def _toxic() -> pd.DataFrame:
    cells = [(p, t, y) for p, rows in TOXIC.items() for t, ys in zip("ABCD", rows, strict=True) for y in ys]
    return pd.DataFrame(cells, columns=["poison", "treatment", "y"])


class TestTukeyNonadditivity:
    def test_montgomery_impurity_one_run_per_cell(self):
        """Montgomery (2013), Example 5.10: SSN 0.0985 tested against 1.9015 on 7 df."""
        impurity = pd.DataFrame(
            {
                "temperature": [100] * 5 + [125] * 5 + [150] * 5,
                "pressure": [25, 30, 35, 40, 45] * 3,
                "y": [5, 4, 6, 3, 5, 3, 1, 4, 2, 3, 1, 1, 3, 1, 2],
            }
        )
        found = tukey_nonadditivity(impurity, "y ~ C(temperature) + C(pressure)")
        assert (found["df"], found["df_error"], found["remainder_df"]) == (1, 7.0, 7.0)
        assert found["ss"] == pytest.approx(0.0985, abs=5e-5)
        assert found["ss_error"] == pytest.approx(1.9015, abs=5e-5)
        assert found["ms_error"] == pytest.approx(0.2716, abs=5e-5)
        assert found["f"] == pytest.approx(0.36, abs=0.005)
        assert found["p_value"] == pytest.approx(0.5660, abs=5e-5), "the book's 0.5674 is that of the rounded F"

    def test_bhh_penicillin_blocks(self):
        """Box, Hunter and Hunter, Section 7.2: SNA = 2.00, theta = 0.023, remainder 224 on 11 df, F = 0.10."""
        yields = [[89, 88, 97, 94], [84, 77, 92, 79], [81, 87, 87, 85], [87, 92, 89, 84], [79, 81, 80, 88]]
        found = tukey_nonadditivity(_two_way(yields, "blend", "treatment"), "y ~ C(blend) + C(treatment)")
        assert found["ss"] == pytest.approx(2.00, abs=0.005)
        assert found["coefficient"] == pytest.approx(0.023, abs=5e-4)
        assert (found["remainder_ss"], found["remainder_df"]) == (pytest.approx(224, abs=0.5), 11.0)
        assert found["f"] == pytest.approx(0.10, abs=0.005)

    @pytest.mark.parametrize(
        ("scale", "ss", "remainder_ms"),
        [
            pytest.param(lambda y: y, 0.1537, 0.0964 / 5, id="survival time: SNA 153.7, remainder 96.4 (thousandths)"),
            pytest.param(lambda y: 1 / y, 0.454, 0.223, id="rate: 45.4, remainder mean square 22.3 (hundredths)"),
        ],
    )
    def test_bhh_toxic_agents_against_the_pure_error(self, scale, ss, remainder_ms):
        """Box, Hunter and Hunter, Section 7.8: four animals a cell, so the test is against the error within cells."""
        runs = _toxic()
        found = tukey_nonadditivity(runs.assign(y=scale(runs["y"])), "y ~ C(poison) + C(treatment)", error="pure")
        assert (found["df_error"], found["remainder_df"]) == (36.0, 5.0)
        assert found["ss"] == pytest.approx(ss, abs=5e-4)
        assert found["remainder_ss"] / found["remainder_df"] == pytest.approx(remainder_ms, abs=5e-4)

    def test_the_toxic_agents_on_their_own_scale_fail_the_test(self):
        """Against the error within cells, F = 6.9 on the survival times: the effects do not add there."""
        found = tukey_nonadditivity(_toxic(), "y ~ C(poison) + C(treatment)", error="pure")
        assert found["f"] == pytest.approx(6.9, abs=0.05)
        assert found["p_value"] < 0.05

    @pytest.mark.parametrize("power", [-1.0, -0.5, 0.0, 0.5, 2.0])
    def test_the_power_that_makes_the_effects_add(self, power):
        """Effects that add exactly on the scale ``y**power`` (the log for 0) give that power back."""
        rows, columns = np.linspace(-0.15, 0.15, 5), np.linspace(-0.15, 0.15, 6)
        additive = 1.0 + rows[:, None] + columns[None, :]
        table = np.exp(additive) if power == 0 else additive ** (1 / power)
        found = tukey_nonadditivity(_two_way(table.tolist()), "y ~ C(row) + C(column)")
        assert found["power"] == pytest.approx(power, abs=0.02)

    def test_refusals(self):
        runs = _two_way([[1.0, 2.0, 3.0], [2.0, 4.0, 7.0], [3.0, 5.0, 8.0]])
        with pytest.raises(ValueError, match="error must be one of"):
            tukey_nonadditivity(runs, "y ~ C(row) + C(column)", error="within")
        with pytest.raises(ValueError, match="no pure error"):
            tukey_nonadditivity(runs, "y ~ C(row) + C(column)", error="pure")
        with pytest.raises(ValueError, match="must name the response"):
            tukey_nonadditivity(runs, "C(row) + C(column)")
        with pytest.raises(ValueError, match="no residual degrees of freedom"):
            tukey_nonadditivity(_two_way([[1.0, 2.0], [3.0, 5.0]]), "y ~ C(row) + C(column)")


class TestEstimateMissing:
    def test_davies_two_way_table_with_five_missing(self):
        """Davies (1956), Appendix 6B: five values estimated together, and the approximate analysis of the table.

        The book completes the table with the estimates as it prints them, to one decimal; from
        those, the rows' sum of squares is 103.07 and the columns' 51.17.
        """
        nan = np.nan
        table = [
            [13.4, 15.0, 13.3, nan, 17.4, 14.8],
            [11.0, nan, 9.7, nan, 14.6, 10.2],
            [9.8, 12.5, 12.2, 15.2, 14.1, 12.9],
            [nan, 18.1, 13.1, nan, 18.8, 14.2],
            [11.9, 12.0, 11.3, 10.2, 12.5, 8.8],
        ]
        found = estimate_missing(_two_way(table), "y ~ C(row) + C(column)", decimals=1)
        cells = {(row["row"], row["column"]): row["y"] for row in found["estimates"]}
        assert cells == {("1", "4"): 15.7, ("2", "2"): 12.4, ("2", "4"): 12.5, ("4", "1"): 14.8, ("4", "4"): 16.7}
        approximate = {row["term"]: row for row in found["approximate_anova"]}
        assert approximate["C(row)"]["sum_sq"] == pytest.approx(103.07, abs=0.005)
        assert approximate["C(column)"]["sum_sq"] == pytest.approx(51.17, abs=0.005)
        assert approximate["Residual"]["df"] == 15.0, "20 for the complete table, less one for each estimate"
        assert found["completed"]["y"].notna().all()

    def test_davies_blends_two_missing_in_different_blocks(self):
        """Davies (1956), Example 5-1, with batches 1 and 15 taken as missing: 17.34 and 17.28."""
        losses = {
            "I": {"B": 18.2, "A": 16.9, "C": 17.0, "E": 18.3, "D": 15.1},
            "II": {"A": 16.5, "E": 18.3, "B": 19.2, "C": 18.1, "D": 16.0},
            "III": {"B": 17.1, "D": 17.8, "C": 17.3, "E": 19.8, "A": 17.5},
        }
        runs = pd.DataFrame(
            [(b, blend, y) for b, row in losses.items() for blend, y in row.items()], columns=["block", "blend", "loss"]
        )
        runs.loc[[0, 14], "loss"] = np.nan
        found = estimate_missing(runs, "loss ~ C(block) + C(blend)")
        assert [row["index"] for row in found["estimates"]] == [0, 14]
        assert [row["loss"] for row in found["estimates"]] == pytest.approx([17.34, 17.28], abs=0.005)

    def test_the_estimates_leave_their_runs_no_residual(self):
        """Filled in, each estimate is where the model fitted to the completed table puts it."""
        runs = _two_way([[10.0, 12.0, 15.0, 9.0], [11.0, np.nan, 16.0, 8.5], [9.5, 12.5, np.nan, 7.0]])
        found = estimate_missing(runs, "y ~ C(row) + C(column)")
        completed = found["completed"]
        refit = estimate_missing(completed.assign(y=completed["y"].where(runs["y"].notna())), "y ~ C(row) + C(column)")
        assert [row["y"] for row in refit["estimates"]] == pytest.approx([row["y"] for row in found["estimates"]])
        residuals = (
            completed["y"]
            - completed.groupby("row")["y"].transform("mean")
            - completed.groupby("column")["y"].transform("mean")
            + completed["y"].mean()
        )
        assert residuals[runs["y"].isna()].to_numpy() == pytest.approx(0.0, abs=1e-9)

    def test_estimates_that_use_up_the_error_come_without_a_test(self):
        """EX2-07: 6 runs in 2 blocks leave (2 - 1)(3 - 1) = 2 for error, and 2 estimates take them: F was 0.0."""
        two, one = [[10.0, np.nan, 15.0], [11.0, 13.5, np.nan]], [[10.0, np.nan, 15.0], [11.0, 13.5, 16.0]]
        with pytest.warns(RuntimeWarning, match="2 residual degrees of freedom and its estimates take 2, one each"):
            found = estimate_missing(_two_way(two), "y ~ C(row) + C(column)")
        assert found["approximate_anova"] is None
        assert [row["y"] for row in found["estimates"]] == pytest.approx([10 + 13.5 - 11, 15 + 11 - 10])
        table = estimate_missing(_two_way(one), "y ~ C(row) + C(column)")["approximate_anova"]
        assert table[-1]["df"] == 1.0
        assert all(0 < row["f"] < np.inf and 0 < row["p_value"] < 1 for row in table[:-1])

    def test_a_level_with_no_observed_run_is_named(self):
        """EX2-07: column 2 has no result at all, and patsy said that it could not convert data to categorical."""
        runs = _two_way([[1.0, np.nan, 3.0, 5.0], [2.0, np.nan, 5.0, 4.0], [4.0, np.nan, 7.0, 9.0]])
        runs = runs.assign(note=[f"n{i}" for i in range(12)]).set_index(pd.Index(range(101, 113)))
        with pytest.raises(ValueError, match=r"of the runs \[102, 106, 110\]: no run with column = 2 was observed\."):
            estimate_missing(runs, "y ~ C(row) + C(column)")

    @pytest.mark.filterwarnings("ignore:The design matrix is rank-deficient")  # statsmodels 0.15 says so, 0.14 does not
    def test_a_combination_with_no_observed_run_is_refused_in_a_model_with_the_interaction(self):
        """Each level was run, but not the pair: 1.0 was the mean there, and the estimate was 3.0."""
        cells = [(p, q) for p in "ab" for q in "cd" for _ in range(3)]
        runs = pd.DataFrame(cells, columns=["p", "q"]).assign(y=np.arange(12.0))
        runs.loc[:2, "y"] = np.nan
        with pytest.raises(ValueError, match=r"of the runs \[0, 1, 2\]: too few runs like them were observed\."):
            estimate_missing(runs, "y ~ C(p) * C(q)")
        with pytest.raises(ValueError, match=r"of the runs \[0, 1, 2\]: too few runs like them were observed\."):
            estimate_missing(runs.assign(x=np.arange(12.0) ** 2), "y ~ C(p) * C(q) + x")
        found = estimate_missing(runs, "y ~ C(p) + C(q)")["estimates"]
        assert [row["y"] for row in found] == pytest.approx([4 + 7 - 10] * 3), "without it, the parallel lines' value"

    def test_a_missing_run_with_no_setting_is_refused(self):
        runs = _two_way([[10.0, 12.0, np.nan], [11.0, 13.5, 16.0], [9.0, 10.0, 12.0]]).astype({"row": object})
        runs.loc[2, "row"] = None
        with pytest.raises(ValueError, match=r"The runs \[2\] lack a factor setting as well as the response"):
            estimate_missing(runs, "y ~ C(row) + C(column)")

    @pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
    def test_a_numeric_term_is_estimated_past_the_runs_in_any_units(self, scale):
        """A line through (0, 1), (1, 3), (2, 5) and one run off it by 0.4, read at x = 9, whatever x is measured in."""
        x, y = np.array([0.0, 1.0, 2.0, 3.0, 9.0]), np.array([1.0, 3.0, 5.0, 7.4, np.nan])
        slope, intercept = np.polyfit(x[:4], y[:4], 1)
        found = estimate_missing(pd.DataFrame({"x": x * scale, "y": y}), "y ~ x")
        assert found["estimates"][0]["y"] == pytest.approx(intercept + 9 * slope)

    def test_refusals(self):
        runs = _two_way([[1.0, 2.0], [3.0, 5.0]])
        with pytest.raises(ValueError, match="No run is missing"):
            estimate_missing(runs, "y ~ C(row) + C(column)")
        with pytest.raises(ValueError, match="is not a column"):
            estimate_missing(runs, "z ~ C(row) + C(column)")
