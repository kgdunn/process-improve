"""Effects judged from the estimates alone: Lenth's method, a normal plot's line and an aberrant run (#803 H3).

The book's numbers are Box and Draper (2007), Exercises 4.2, 4.3 and 4.17 and Appendix 4B.
"""

from __future__ import annotations

import doctest
import importlib
import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import aberrant_run, analyze_experiment, lenth, normal_plot_line, yates_table

EXERCISE_4_2 = {"1": 18, "2": 21, "12": 3, "3": 6, "13": 0, "23": 4, "123": -1, "4": 24}
EXERCISE_4_2 |= {"14": -8, "24": 11, "124": -9, "34": 3, "134": 1, "234": 1, "1234": -2}
EXERCISE_4_3 = {"A": 0.4, "B": -7.6, "C": 14.1, "D": 66.7, "AB": 16.7, "AC": 3.1, "AD": 5.2, "BC": 8.3}
EXERCISE_4_3 |= {"BD": -3.6, "CD": 14.3, "ABC": -0.1, "ABD": -4.7, "ACD": 7.7, "BCD": -2.3, "ABCD": 3.9}
EXERCISE_4_17 = {"E": -224, "C": -153, "ABCDE": -77, "ACE": -58, "AD": -54, "BC": -53, "ABD": -34, "ACD": -33}
EXERCISE_4_17 |= {"BDE": -28, "ABE": -22, "BCD": -18, "ABDE": -14, "D": -9, "B": -6, "CD": -4, "ABC": 0, "AE": 2}
EXERCISE_4_17 |= {"BD": 7, "CDE": 12, "BCDE": 16, "ADE": 21, "BE": 29, "DE": 30, "ABCE": 31, "BCE": 39, "ACDE": 47}
EXERCISE_4_17 |= {"AC": 53, "ABCD": 58, "AB": 64, "CE": 83, "A": 190}
TABLE_4B_2 = {"2": -4.22, "13": -2.49, "234": -1.58, "24": -1.18, "1": -0.80, "23": -0.80, "14": -0.58}
TABLE_4B_2 |= {"134": 0.40, "124": 0.72, "12": 0.91, "4": 1.01, "123": 1.20, "34": 1.49, "1234": 1.52, "3": 3.71}
SAMPLE_4B_1 = [5.66, 6.03, 6.04, 6.38, 6.38, 6.46, 6.59, 6.64, 6.88, 6.91]
SAMPLE_4B_1 += [6.97, 7.04, 7.08, 7.10, 7.24, 7.33, 7.39, 7.51, 7.94, 8.08]


@pytest.mark.parametrize(
    ("effects", "pse", "me", "active", "slope"),
    [
        (EXERCISE_4_2, 4.5, 11.6, ["4", "2", "1"], 5.45),
        (EXERCISE_4_3, 7.43, 19.1, ["D"], 7.50),
        (EXERCISE_4_17, 44.25, 98.2, ["E", "A", "C"], 40.2),  # the book lists E, C, A; largest first is E, A, C
    ],
)
def test_lenth_and_the_line_through_the_rest_give_the_books_answers(
    effects: dict[str, float], pse: float, me: float, active: list[str], slope: float
) -> None:
    """Lenth's PSE and ME flag the book's active effects; the rest's line has the catalogue's least-squares slope.

    The book reads 5.25, 8 and "roughly 40" off lines drawn by eye.
    """
    result = lenth(effects)
    assert result["pseudo_standard_error"] == pytest.approx(pse, abs=0.005)
    assert result["margin_of_error"] == pytest.approx(me, abs=0.05)
    assert result["active"] == active
    rest = {name: value for name, value in effects.items() if name not in active}
    assert float(f"{normal_plot_line(rest)['slope']:.3g}") == slope  # to the 3 figures the catalogue gives


def test_lenth_reports_each_effect_on_the_normal_plot() -> None:
    """Each effect keeps its order, with its plotting position, normal score, t-ratio and p-values."""
    result = lenth(pd.Series(EXERCISE_4_2))
    table = result["effects"]
    assert list(table.index) == list(EXERCISE_4_2)
    assert table.loc["124", "plotting_position"] == pytest.approx(0.5 / 15)  # the smallest
    assert table.loc["4", "plotting_position"] == pytest.approx(14.5 / 15)  # the largest
    assert table.loc["4", "t_ratio"] == pytest.approx(24 / 4.5)
    assert table["p_value"].between(0, 1).all()
    assert (table["p_value_simultaneous"] >= table["p_value"]).all()
    assert list(table.index[table["beyond_simultaneous_margin"]]) == ["4"]
    assert result["simultaneous_margin_of_error"] == pytest.approx(5.22 * 4.5, abs=0.01)  # Lenth: t(gamma; 5) = 5.22
    assert lenth(EXERCISE_4_2, alpha=0.2)["margin_of_error"] < result["margin_of_error"]


def test_lenth_agrees_with_the_analysis_of_the_runs() -> None:
    """The estimates of a fitted 2^4, given alone, get the margins and p-values ``analyze_experiment`` gives them."""
    runs = pd.DataFrame(list(itertools.product((-1, 1), repeat=4)), columns=list("ABCD"))
    runs["y"] = 3 * runs["A"] - 2 * runs["C"] + np.random.default_rng(7).normal(size=16)
    model = "y ~ A * B * C * D"
    fitted = analyze_experiment(runs, response_column="y", model=model, analysis_type="lenth_method")["lenth_method"]
    alone = lenth({entry["term"]: entry["effect"] for entry in fitted["effects"]})
    assert alone["pseudo_standard_error"] == pytest.approx(fitted["PSE"])
    assert alone["margin_of_error"] == pytest.approx(fitted["ME"])
    assert alone["simultaneous_margin_of_error"] == pytest.approx(fitted["SME"])
    for entry in fitted["effects"]:
        row = alone["effects"].loc[entry["term"]]
        assert row["t_ratio"] == pytest.approx(entry["t_ratio"])
        assert row["p_value"] == pytest.approx(entry["p_value"])
        assert row["p_value_simultaneous"] == pytest.approx(entry["p_value_simultaneous"])
        assert row["beyond_margin"] == entry["active_ME"]
        assert row["beyond_simultaneous_margin"] == entry["active_SME"]
    assert (alone["effects"]["t_ratio"] < 0).any()  # the sign is kept


def test_the_line_of_a_sample_estimates_its_mean_and_standard_deviation() -> None:
    """Table 4B.1: positions (i - 1/2)/20; the line's intercept 6.883 and slope 0.624 (eye-fitted: 6.88, 0.64)."""
    line = normal_plot_line(SAMPLE_4B_1)
    assert line["intercept"] == pytest.approx(6.883, abs=0.0005)
    assert line["slope"] == pytest.approx(0.624, abs=0.0005)
    np.testing.assert_allclose(line["points"]["plotting_position"], (np.arange(1, 21) - 0.5) / 20)
    assert line["points"]["value"].is_monotonic_increasing
    assert line["points"].loc[line["points"]["normal_score"].abs().idxmin(), "plotting_position"] in {0.475, 0.525}


def test_an_aberrant_observation_shows_in_the_signs_of_the_effects() -> None:
    """Table 4B.3: with 2 and 3 set aside, run 13 matches 12 of 13 signs, no other run more than 8 or 9 opposite."""
    check = aberrant_run(TABLE_4B_2, active=["2", "3"])
    runs = check["runs"]
    assert check["suspected_run"] == 13
    assert check["inlying"] == 13
    assert runs.loc[13, ["1", "2", "3", "4"]].tolist() == [-1, -1, 1, 1]
    assert runs.loc[13, "matches"] == 12
    assert runs["matches"].drop(13).max() == 8
    assert runs["opposite"].max() == 9
    assert check["error"] > 0  # too large
    assert (runs["matches"] + runs["opposite"] == 13).all()


def test_an_observation_too_small_is_found_with_its_size() -> None:
    """Without noise, a run 6 too small turns every inlying sign against its row, and the error is -6."""
    levels = pd.DataFrame([[a, b, c] for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)], columns=list("ABC"))
    y = 10.0 * levels["A"].to_numpy()
    y[4] -= 6.0  # run 5 in standard order
    effects = {}
    for size in (1, 2, 3):
        for term in itertools.combinations("ABC", size):
            effects[":".join(term)] = float(levels[list(term)].prod(axis=1).to_numpy() @ y / 4)
    check = aberrant_run(effects, active=["A"])
    assert check["suspected_run"] == 5
    assert check["runs"].loc[5, "opposite"] == 6
    assert check["error"] == pytest.approx(-6.0)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: lenth({"A": 1.0}), "at least two"),
        (lambda: lenth(pd.Series([1.0, 2.0], index=["A", "A"])), "repeat a name"),
        (lambda: lenth({"A": 1.0, "B": float("nan")}), "finite"),
        (lambda: lenth({"A": 1.0, "B": 2.0}, alpha=1.0), "alpha"),
        (lambda: lenth({"A": 0.0, "B": 0.0, "C": 5.0}), "pseudo standard error is 0"),
        (lambda: lenth(dict(zip("ABCDEFGHIJKLMNO", [0.0] * 7 + [1.0] * 6 + [10.0] * 2, strict=True))), "is 0"),
        (lambda: normal_plot_line([1.0]), "at least two"),
        (lambda: aberrant_run(TABLE_4B_2, active=["5"]), "not among the effects"),
        (lambda: aberrant_run({"1": 1.0, "2": 2.0}), "full factorial"),
        (lambda: aberrant_run({"1": 1.0, "2": 2.0, "21": 3.0, "12": 4.0}), "full factorial"),
        (lambda: aberrant_run({"1": 1.0, "2": 2.0, "11": 3.0}), "full factorial"),
        (lambda: aberrant_run({"A": 1.0, "B": 2.0, "AB": 3.0}, active=["A", "B", "AB"]), "none is left"),
        (lambda: aberrant_run({"a": 1.0, "b": 2.0, "ab": 3.0}), "with colons"),
        (lambda: aberrant_run({"A": 1.0, "B": 2.0, "AB": 3.0}, factors=["A"]), "each of the factors"),
        (lambda: lenth(pd.Series([1.0, 2.0, 3.0, 4.0], index=[1, 1, "a", "a"])), "repeat a name"),
    ],
)
def test_what_cannot_be_judged_is_refused(call: object, message: str) -> None:
    """Too few effects, a repeated or missing one, or names that are not a full factorial's."""
    with pytest.raises(ValueError, match=message):
        call()  # type: ignore[operator]


def test_effect_names_with_colons_name_the_same_effects() -> None:
    """``A:B`` and ``AB`` name one effect; a factor named in full is one factor."""
    letters = {"A": 1.0, "B": -2.0, "AB": 0.5}
    named = {"Temp": 1.0, "Time": -2.0, "Temp:Time": 0.5}
    assert aberrant_run(letters)["runs"]["matches"].tolist() == aberrant_run(named)["runs"]["matches"].tolist()
    assert list(aberrant_run(named)["runs"].columns[:2]) == ["Temp", "Time"]


def test_the_examples_in_the_docstrings_run() -> None:
    """No CI step runs doctests, so an example whose output drifted would go unnoticed."""
    result = doctest.testmod(importlib.import_module("process_improve.experiments.effect_estimates"), report=False)
    assert result.attempted > 0
    assert result.failed == 0


def test_named_factors_keep_the_order_of_the_design() -> None:
    """Run 2 of a design in Time, Temperature and pH (Time fastest), too large by 6, through yates_table."""
    design = pd.DataFrame(
        [[a, b, c] for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)], columns=["Time", "Temperature", "pH"]
    )
    design["y"] = 10.0 * design["Temperature"]
    design.loc[1, "y"] += 6
    table = yates_table(design, "y").set_index("effect")["estimate"].drop("mean")
    check = aberrant_run(table, active="Temperature")  # one name, not its letters
    assert check["inlying"] == 6
    assert list(check["runs"].columns[:3]) == ["Time", "Temperature", "pH"]
    assert (check["suspected_run"], check["error"]) == (2, pytest.approx(6.0))
    reordered = aberrant_run(table, active=["Temperature"], factors=["pH", "Temperature", "Time"])
    assert reordered["suspected_run"] == 5  # Time high, the others low, in the order given


def test_no_run_is_named_when_two_share_the_lead_and_a_zero_effect_counts_for_neither() -> None:
    effects = {"A": 1.0, "B": 1.0, "AB": 1.0, "C": 5.0, "AC": 5.0, "BC": 5.0, "ABC": 5.0}
    tied = aberrant_run(effects, active=["C", "AC", "BC", "ABC"])  # runs 4 and 8 both match A, B and AB
    assert tied["suspected_run"] is None
    assert tied["error"] is None
    with_zero = aberrant_run({"A": 1.0, "B": -2.0, "AB": 0.0})
    assert (with_zero["runs"]["matches"] + with_zero["runs"]["opposite"] == 2).all()
