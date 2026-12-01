"""``evaluate_design`` against designs printed in full in commercial design software's documentation.

Each design below is printed run by run in that documentation, with the numbers its software reports
for it; the tests pin those numbers. They fix the conventions the documentation states: orthogonal
coding of a categorical factor with three or more levels for the design's properties, effect coding
for power, G-efficiency without a square root, and the estimation efficiency of each coefficient.
"""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from process_improve.experiments import evaluate_design

# A 40-run design of ten categorical factors, two of them with 4 and 5 levels; orthogonal in its main effects.
WINE = """3 Dijon 4 No Cultured High Hard New Air Yes
1 Bernard 3 No Wild High Hard New Air Yes
3 Dijon 2 Yes Cultured Low Hard 2Years Air No
3 Dijon 3 Yes Cultured High Hard 2Years Kiln Yes
2 Dijon 2 Yes Cultured Low Hard 2Years Air Yes
3 Dijon 3 No Cultured Low Soft 2Years Kiln No
4 Dijon 3 No Cultured Low Soft New Air Yes
5 Bernard 2 No Cultured High Hard New Air No
3 Bernard 1 Yes Wild High Soft 2Years Air No
1 Bernard 3 Yes Cultured Low Soft 2Years Air No
2 Bernard 4 Yes Cultured High Soft 2Years Air Yes
1 Bernard 2 No Cultured Low Soft 2Years Kiln No
4 Bernard 4 No Wild Low Hard 2Years Kiln No
3 Bernard 4 Yes Wild Low Soft New Kiln Yes
1 Dijon 1 Yes Wild High Soft 2Years Air No
2 Bernard 1 Yes Cultured Low Hard New Kiln No
4 Bernard 1 No Cultured Low Soft New Air Yes
4 Dijon 4 Yes Cultured High Soft New Kiln No
4 Dijon 3 Yes Wild High Soft New Air No
5 Dijon 4 No Wild Low Soft 2Years Kiln No
5 Bernard 4 Yes Wild Low Soft 2Years Air Yes
3 Bernard 2 No Wild Low Soft New Air Yes
4 Dijon 2 Yes Wild High Hard 2Years Kiln Yes
4 Bernard 1 Yes Cultured Low Hard 2Years Kiln Yes
1 Dijon 2 Yes Wild High Soft New Kiln Yes
2 Dijon 2 No Wild Low Soft New Kiln Yes
3 Bernard 1 No Wild High Hard New Kiln No
2 Bernard 3 No Wild High Soft 2Years Kiln Yes
5 Dijon 1 No Cultured High Soft 2Years Air Yes
2 Dijon 1 No Cultured High Soft New Kiln No
1 Bernard 4 Yes Cultured High Hard New Kiln Yes
5 Dijon 3 Yes Wild Low Hard New Kiln No
5 Dijon 1 Yes Wild Low Hard New Air Yes
1 Dijon 4 No Cultured Low Hard New Air No
4 Bernard 2 No Wild High Hard 2Years Air No
2 Bernard 3 Yes Wild Low Hard New Air No
5 Bernard 2 Yes Cultured High Soft New Kiln No
1 Dijon 1 No Wild Low Hard 2Years Kiln Yes
5 Bernard 3 No Cultured High Hard 2Years Kiln Yes
2 Dijon 4 No Wild High Hard 2Years Air No"""
WINE_LEVELS = {
    "Rater": ["1", "2", "3", "4", "5"],
    "Variety": ["Bernard", "Dijon"],
    "Field": ["1", "2", "3", "4"],
    "DeStem": ["No", "Yes"],
    "Yeast": ["Cultured", "Wild"],
    "Temperature": ["High", "Low"],
    "Press": ["Hard", "Soft"],
    "BarrelAge": ["New", "2Years"],
    "BarrelSeasoning": ["Air", "Kiln"],
    "Filtering": ["No", "Yes"],
}
WINE_MODEL = " + ".join([*list(WINE_LEVELS)[1:], "Rater"])

# 12 runs: a two-level categorical factor, three continuous factors (coded), and a three-level factor.
COFFEE = """Medium 1 1 1 1
Coarse -1 -1 -1 1
Medium 1 -1 -1 1
Coarse -1 1 1 1
Coarse 1 1 -1 2
Medium -1 1 1 2
Medium -1 -1 -1 2
Coarse 1 -1 1 2
Coarse 1 1 -1 3
Coarse -1 -1 1 3
Medium -1 1 -1 3
Medium 1 -1 1 3"""
COFFEE_MODEL = "Grind + Temperature + Time + Charge + Station"


def _wine() -> pd.DataFrame:
    design = pd.DataFrame([row.split() for row in WINE.splitlines()], columns=list(WINE_LEVELS))
    return design.astype({name: pd.CategoricalDtype(levels) for name, levels in WINE_LEVELS.items()})


def _coffee() -> pd.DataFrame:
    design = pd.DataFrame(
        [row.split() for row in COFFEE.splitlines()], columns=["Grind", "Temperature", "Time", "Charge", "Station"]
    )
    design[["Temperature", "Time", "Charge"]] = design[["Temperature", "Time", "Charge"]].astype(float)
    return design.astype(
        {"Grind": pd.CategoricalDtype(["Coarse", "Medium"]), "Station": pd.CategoricalDtype(["1", "2", "3"])}
    )


def _box_behnken() -> pd.DataFrame:
    """Return the three-factor Box-Behnken design: the 12 edge midpoints and 3 center runs."""
    runs = []
    for i, j in itertools.combinations(range(3), 2):
        for a, b in itertools.product((-1, 1), repeat=2):
            run = [0, 0, 0]
            run[i], run[j] = a, b
            runs.append(run)
    return pd.DataFrame(runs + [[0, 0, 0]] * 3, columns=["A", "B", "C"])


QUADRATIC = "A + B + C + A:B + A:C + B:C + I(A**2) + I(B**2) + I(C**2)"


def test_orthogonal_design_with_multilevel_categorical_factors_scores_100() -> None:
    """An orthogonal design scores 100 by default: its 4- and 5-level factors are coded orthogonally."""
    result = evaluate_design(
        _wine(),
        model=WINE_MODEL,
        metric=["d_efficiency", "a_optimality", "g_efficiency", "average_prediction_variance"],
    )
    assert result["d_efficiency"] == pytest.approx(100.0)
    assert result["a_efficiency"] == pytest.approx(100.0)
    assert result["g_efficiency"] == pytest.approx(100.0)
    assert result["average_prediction_variance"] == pytest.approx(0.4, abs=2e-3)


def test_explicit_effect_coding_keeps_its_numbers() -> None:
    """``categorical_coding="effect"`` codes every metric as before, so the same design scores lower."""
    result = evaluate_design(
        _wine(), model=WINE_MODEL, metric=["d_efficiency", "a_optimality"], categorical_coding="effect"
    )
    assert result["d_efficiency"] == pytest.approx(62.1850, abs=1e-4)
    assert result["a_efficiency"] == pytest.approx(47.0588, abs=1e-4)


def test_alias_matrix_of_multilevel_factors_matches_the_printed_one() -> None:
    """The alias matrix codes the 4- and 5-level factors orthogonally, as the printed matrix does."""
    alias = evaluate_design(_wine(), model=WINE_MODEL, metric="alias_matrix")["alias_matrix"]
    matrix = pd.DataFrame(alias["matrix"], index=alias["model_terms"], columns=alias["alias_terms"])
    two = "Variety[S.Dijon]"
    printed = {  # magnitudes only: a two-level factor's first level is -1 here and +1 there, which flips signs
        "Field[O.2]": {
            f"{two}:DeStem[S.Yes]": 0.408,
            f"{two}:Yeast[S.Wild]": 0.082,
            f"{two}:Temperature[S.Low]": 0.163,
        },
        "Rater[O.3]": {f"{two}:Field[O.3]": 0.37, f"{two}:Yeast[S.Wild]": 0.52, f"{two}:Press[S.Soft]": 0.19},
        "Filtering[S.Yes]": {f"{two}:Field[O.1]": 0.283, f"{two}:Field[O.2]": 0.327},
    }
    for row, entries in printed.items():
        for column, value in entries.items():
            assert abs(matrix.loc[row, column]) == pytest.approx(value, abs=6e-3), (row, column)


def test_power_keeps_effect_coding_and_tests_a_whole_categorical_factor() -> None:
    """Power is per column in effect coding (0.291, 0.507) and, for a 3-level factor, also whole (0.888)."""
    small = evaluate_design(_coffee(), model=COFFEE_MODEL, metric="power", effect_size=0.05, sigma=0.1)
    assert small["power"]["Temperature"] == pytest.approx(0.291, abs=5e-4)
    assert small["power"]["Grind[S.Medium]"] == pytest.approx(0.291, abs=5e-4)
    large = evaluate_design(_coffee(), model=COFFEE_MODEL, metric="power", effect_size=0.1, sigma=0.1)
    assert large["power"]["Station[S.1]"] == pytest.approx(0.507, abs=5e-4)
    assert large["effect_power"]["Station"] == pytest.approx(0.888, abs=5e-4)
    curves = evaluate_design(_coffee(), model=COFFEE_MODEL, metric="power", sigma=0.1)
    assert set(curves["effect_power_curves"]) == {"Station"}


def test_coffee_alias_matrix_codes_the_three_level_factor_orthogonally() -> None:
    """The three-level factor's rows of the alias matrix are the printed ones (Grind's sign flipped)."""
    alias = evaluate_design(_coffee(), model=COFFEE_MODEL, metric="alias_matrix")["alias_matrix"]
    matrix = pd.DataFrame(alias["matrix"], index=alias["model_terms"], columns=alias["alias_terms"])
    assert matrix.loc["Station[O.1]", "Grind[S.Medium]:Temperature"] == pytest.approx(0.408, abs=1e-3)
    assert matrix.loc["Station[O.1]", "Time:Charge"] == pytest.approx(0.816, abs=1e-3)
    assert matrix.loc["Station[O.2]", "Grind[S.Medium]:Temperature"] == pytest.approx(-0.707, abs=1e-3)
    assert matrix.loc["Station[O.2]", "Time:Charge"] == pytest.approx(0.0, abs=1e-9)


def test_box_behnken_efficiencies_and_estimation_efficiency() -> None:
    """D, G (no square root), A, the I-criterion and each coefficient's estimation efficiency, as printed."""
    result = evaluate_design(
        _box_behnken(),
        model=QUADRATIC,
        metric=["d_efficiency", "g_efficiency", "a_optimality", "average_prediction_variance", "estimation_efficiency"],
        integration="exact",
        max_search="optimize",
    )
    assert result["d_efficiency"] == pytest.approx(36.6429, abs=1e-4)
    assert result["g_efficiency"] == pytest.approx(47.76119, abs=1e-5)
    assert result["a_efficiency"] == pytest.approx(29.3578, abs=1e-4)
    assert result["average_prediction_variance"] == pytest.approx(0.384722, abs=1e-6)
    printed = {"Intercept": (0.577, 1.236), "A": (0.354, 0.369), "A:B": (0.5, 0.936), "I(A ** 2)": (0.52, 1.016)}
    for term, (relative_se, increase) in printed.items():
        row = result["estimation_efficiency"][term]
        assert row["relative_standard_error"] == pytest.approx(relative_se, abs=5e-4)
        assert row["ci_length_increase"] == pytest.approx(increase, abs=5e-4)


def test_prediction_variance_is_reported_at_the_points_given_as_the_region() -> None:
    """Points passed as ``region`` are where ``prediction_variance`` is reported, not the design's runs."""
    centre = pd.DataFrame({"A": [0.0], "B": [0.0], "C": [0.0]})
    result = evaluate_design(_box_behnken(), model=QUADRATIC, metric="prediction_variance", region=centre)
    assert result["prediction_variance"] == pytest.approx([1 / 3])


def test_run_order_named_in_the_formula_is_a_linear_trend() -> None:
    """``RunOrder`` named in the formula stays, coded onto [-1, 1]: the printed estimation efficiency."""
    runs = [
        (7, -1, -1, 1, 1, -1, 1, 1), (1, -1, 1, -1, -1, 1, 1, -1), (4, 1, 1, 1, -1, -1, -1, 1),
        (12, 1, 1, -1, 1, -1, 1, -1), (15, -1, 1, -1, -1, -1, -1, 1), (8, 1, -1, 1, -1, 1, 1, 1),
        (11, -1, 1, 1, -1, -1, 1, -1), (3, 1, -1, 1, -1, -1, -1, -1), (5, -1, -1, -1, 1, -1, 1, 1),
        (13, -1, -1, 1, 1, 1, -1, -1), (16, 1, 1, 1, 1, 1, 1, 1), (14, -1, -1, -1, -1, 1, -1, 1),
        (10, 1, -1, -1, 1, -1, -1, -1), (9, 1, -1, -1, -1, 1, 1, -1), (2, 1, 1, -1, 1, 1, -1, 1),
        (6, -1, 1, 1, 1, 1, -1, -1),
    ]  # fmt: skip
    factors = [f"X{i}" for i in range(2, 9)]
    design = pd.DataFrame(runs, columns=["RunOrder", *factors])
    result = evaluate_design(design, model=" + ".join(["RunOrder", *factors]), metric="estimation_efficiency")
    efficiency = result["estimation_efficiency"]
    assert efficiency["RunOrder"]["relative_standard_error"] == pytest.approx(0.412, abs=5e-4)
    assert efficiency["RunOrder"]["ci_length_increase"] == pytest.approx(0.65, abs=5e-3)
    assert efficiency["X2"]["relative_standard_error"] == pytest.approx(0.252, abs=5e-4)
    without = evaluate_design(design, model=" + ".join(factors), metric="d_efficiency")
    assert without["d_efficiency"] == pytest.approx(100.0)  # not named: the run order is left out, as before
