"""Lenth's method: each effect's t-ratio, and its individual and simultaneous p-values from the simulated null."""

from __future__ import annotations

import itertools
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from patsy import dmatrix

from process_improve.experiments import analyze_experiment
from process_improve.experiments._analyses import lenth as lenth_module
from process_improve.experiments._analyses.lenth import beyond
from process_improve.experiments.effect_estimates import lenth
from process_improve.experiments.visualization import visualize_doe

FACTORS = list("ABCD")


def _two_to_the_four() -> pd.DataFrame:
    """Return an unreplicated 2^4 factorial: 15 orthogonal contrasts."""
    return pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4)), columns=FACTORS)


def _three_squared() -> pd.DataFrame:
    """Return a 3^2 factorial: a full quadratic model has five orthogonal terms, of three different lengths."""
    return pd.DataFrame(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)), columns=["A", "B"])


def _lenth(runs: pd.DataFrame, y: np.ndarray, model: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_experiment(runs.assign(y=y), response_column="y", model=model, analysis_type="lenth_method")


@pytest.fixture(scope="module")
def factorial() -> dict:
    """Return Lenth's analysis of a 2^4 with A and B:C active."""
    runs = _two_to_the_four()
    y = 10 + 4 * runs["A"] - 3 * runs["B"] * runs["C"] + np.random.default_rng(4).normal(0, 1, 16)
    return _lenth(runs, y.to_numpy(), "A*B*C*D")


def test_the_t_ratio_is_the_effect_over_the_pseudo_standard_error(factorial: dict) -> None:
    """In a two-level design every effect has one variance, so the t-ratio is the effect over the PSE."""
    lenth = factorial["lenth_method"]
    for entry in lenth["effects"]:
        assert entry["t_ratio"] == pytest.approx(entry["effect"] / lenth["PSE"])
    assert "lenth_note" not in factorial


def test_the_simulated_margins_are_the_published_critical_values(factorial: dict) -> None:
    """Fifteen contrasts at 0.05: 2.156 for one contrast and 4.24 for an analysis (Ye and Hamada 2000).

    Lenth's own t quantiles on 15 / 3 degrees of freedom are 2.571 and 5.219: too wide.
    """
    margins = factorial["lenth_method"]["t_ratio_margins"]
    assert margins["individual"] == pytest.approx(2.156, abs=0.03)
    assert margins["simultaneous"] == pytest.approx(4.24, abs=0.06)
    assert margins["draws"] == 20_000
    lenth = factorial["lenth_method"]
    assert lenth["ME"] / lenth["PSE"] == pytest.approx(2.571, abs=1e-3)  # as published, and as before
    assert lenth["SME"] / lenth["PSE"] == pytest.approx(5.219, abs=1e-3)


def test_the_p_values_follow_the_t_ratios(factorial: dict) -> None:
    """A larger ratio has smaller p-values; the simultaneous one is never below the individual one."""
    effects = sorted(factorial["lenth_method"]["effects"], key=lambda entry: abs(entry["t_ratio"]))
    individual = [entry["p_value"] for entry in effects]
    simultaneous = [entry["p_value_simultaneous"] for entry in effects]
    assert individual == sorted(individual, reverse=True)
    assert simultaneous == sorted(simultaneous, reverse=True)
    assert all(s >= p for s, p in zip(simultaneous, individual, strict=True))
    active = {entry["term"] for entry in effects if entry["p_value_simultaneous"] < 0.05}
    assert active == {"A", "B:C"}
    margins = factorial["lenth_method"]["t_ratio_margins"]
    for entry in effects:  # a p-value below the level is a ratio beyond the margin
        assert (entry["p_value"] < 0.05) == (abs(entry["t_ratio"]) > margins["individual"])


def test_one_design_always_has_the_same_p_values() -> None:
    """The null is a fixed table for the number of contrasts: no seed to give, no change between calls."""
    runs = _two_to_the_four()
    y = np.random.default_rng(8).normal(size=16)
    assert _lenth(runs, y, "A*B*C*D")["lenth_method"] == _lenth(runs, y, "A*B*C*D")["lenth_method"]


def test_a_design_with_squares_is_judged_on_contrasts_of_one_variance() -> None:
    """A 3^2: the t-ratio is the coefficient times the length of its column, over the PSE of those."""
    runs = _three_squared()
    y = 5 + 2 * runs["A"].to_numpy() + np.random.default_rng(6).normal(0, 1, 9)
    out = _lenth(runs, y, "quadratic")
    centred = y - y.mean()
    columns = {
        "A": runs["A"],
        "B": runs["B"],
        "A:B": runs["A"] * runs["B"],
        "I(A ** 2)": runs["A"] ** 2 - 2 / 3,
        "I(B ** 2)": runs["B"] ** 2 - 2 / 3,
    }
    contrasts = {term: float(column @ centred / np.linalg.norm(column)) for term, column in columns.items()}
    pse = float(lenth_module._pseudo_standard_error(np.abs(list(contrasts.values()))[None, :])[0])
    for entry in out["lenth_method"]["effects"]:
        assert entry["t_ratio"] == pytest.approx(contrasts[entry["term"]] / pse)
    assert "do not have one variance" in out["lenth_note"]
    ratios = {e["term"]: e["t_ratio"] / e["effect"] for e in out["lenth_method"]["effects"]}
    assert ratios["A:B"] != pytest.approx(ratios["I(A ** 2)"])  # so the t-ratio is not the effect over one PSE


def test_a_rotated_analysis_judges_by_the_null_of_its_own_order_of_entry() -> None:
    """Eighteen factors in 12 runs: ME and SME are the t-ratio margins times the PSE, and agree with the p-values."""
    rows = [
        "--++-+++++-----+-+", "-+--++-++-+-++++--", "+++----+-+--++--++", "+-+-+++-----+-+--+",
        "-++++----+-+--++--", "++++++++++++++++++", "-----++--++--++-+-", "+--++--++++-----+-",
        "+------+--++--++-+", "--++--+-+-++++----", "-+-+++-----+-+--++", "++----+-+--++--++-",
    ]  # fmt: skip
    names = [f"X{i}" for i in range(1, 19)]
    runs = pd.DataFrame([[1.0 if sign == "+" else -1.0 for sign in row] for row in rows], columns=names)
    noise = np.array([0.2, -0.1, 0.3, -0.3, 0.1, 0.0, -0.2, 0.25, -0.15, 0.05, -0.05, 0.1])
    y = (20 + 5 * runs["X1"] - 3 * runs["X10"] + 2 * runs["X15"]).to_numpy() + noise
    lenth = _lenth(runs, y, "main_effects")["lenth_method"]
    assert lenth["margins"] == "simulated"
    assert lenth["ME"] == pytest.approx(lenth["t_ratio_margins"]["individual"] * lenth["PSE"])
    assert lenth["SME"] == pytest.approx(lenth["t_ratio_margins"]["simultaneous"] * lenth["PSE"])
    for entry in lenth["effects"]:
        assert entry["active_ME"] == (entry["p_value"] < 0.05)
        assert entry["active_SME"] == (entry["p_value_simultaneous"] < 0.05)
    assert lenth["t_ratio_margins"]["individual"] > lenth_module._independent_samples(11)[0][int(0.95 * 220_000)]


def _rates(runs: pd.DataFrame, formula: str, analyses: int, seed: int) -> dict[str, np.ndarray]:
    """Analyse responses of pure noise; return each term's fraction of p-values below 0.05, and the analyses' fraction.

    The fits are made on the design's model matrix, built once, and handed to the routine
    that ``analyze_experiment`` calls: the same analysis, five times as fast.
    """
    matrix = dmatrix(formula, runs, return_type="dataframe")
    rng = np.random.default_rng(seed)
    below, by_margin, any_simultaneous = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(analyses):
            fit = sm.OLS(rng.normal(size=len(runs)), matrix).fit()
            effects = lenth_module._run_lenth_method(fit)["lenth_method"]["effects"]
            below.append([entry["p_value"] < 0.05 for entry in effects])
            by_margin.append([entry["active_ME"] for entry in effects])
            any_simultaneous.append(min(entry["p_value_simultaneous"] for entry in effects) < 0.05)
    return {
        "individual": np.mean(below, axis=0),
        "lenth_margin": np.mean(by_margin, axis=0),
        "simultaneous": np.array([np.mean(any_simultaneous)]),
    }


@pytest.mark.slow
def test_the_p_values_hold_their_level_in_a_two_level_design() -> None:
    """Nothing active in a 2^4: 5% of the p-values, and 5% of the analyses, fall below 0.05.

    Lenth's own margin of error is passed far less often, which is why the p-values are simulated.
    """
    rates = _rates(_two_to_the_four(), "A*B*C*D", analyses=2000, seed=31)
    assert rates["individual"].mean() == pytest.approx(0.05, abs=0.006)
    assert rates["simultaneous"][0] == pytest.approx(0.05, abs=0.015)
    assert rates["lenth_margin"].mean() < 0.035


@pytest.mark.slow
def test_the_p_values_hold_their_level_for_every_term_of_a_design_with_squares() -> None:
    """Nothing active in a 3^2: each of the five terms is flagged 5% of the time by its p-value.

    One margin for the five effects flags the interaction, whose effect has the largest
    variance, about three times as often as a square.
    """
    rates = _rates(_three_squared(), "A + B + A:B + I(A ** 2) + I(B ** 2)", analyses=3000, seed=32)
    assert rates["individual"] == pytest.approx(0.05, abs=0.013)  # A, B, A:B, A^2, B^2 alike
    by_margin = rates["lenth_margin"]
    assert by_margin[2] > 2 * by_margin[3:].mean()  # A:B against the squares


# --------------------------------------------------------------------------- a noise of zero, and few effects (EX5-13)
@pytest.mark.parametrize("size", [1e-6, 1.0, 3.0, 1e6])
@pytest.mark.parametrize("start", [0.0, 1000.0])
def test_a_response_that_one_factor_alone_moves_sets_no_margin(size, start):
    """The pseudo standard error was 1e-15, rounding, and every effect of that size was judged against it."""
    runs = _two_to_the_four()
    runs["y"] = size * (start + 5 * runs["A"])
    found = analyze_experiment(runs, response_column="y", model="y ~ (A + B + C + D)**4", analysis_type="lenth_method")
    lenth_method = found["lenth_method"]
    assert (lenth_method["PSE"], lenth_method["ME"], lenth_method["SME"]) == (0.0, None, None)
    assert lenth_method["effects"][0]["effect"] == pytest.approx(10 * size)
    judged = ("active_ME", "active_SME", "t_ratio", "p_value", "p_value_simultaneous")
    assert {row[key] for row in lenth_method["effects"] for key in judged} == {None}
    # The effects given without their runs are refused by the same rule, in the same words.
    with pytest.raises(ValueError, match=re.escape(found["lenth_note"])):
        lenth({row["term"]: row["effect"] for row in lenth_method["effects"]})


def test_a_small_real_noise_still_sets_the_margins():
    runs = _two_to_the_four()
    runs["y"] = 10 + 5 * runs["A"] + np.random.default_rng(0).normal(0, 1e-5, 16)
    found = analyze_experiment(runs, response_column="y", model="y ~ (A + B + C + D)**4", analysis_type="lenth_method")
    sizes = np.sort(np.abs([row["effect"] for row in found["lenth_method"]["effects"]]))
    s0 = 1.5 * np.median(sizes)
    assert found["lenth_method"]["PSE"] == pytest.approx(1.5 * np.median(sizes[sizes < 2.5 * s0]))
    assert [row["term"] for row in found["lenth_method"]["effects"] if row["active_SME"]] == ["A"]
    assert "lenth_note" not in found


def test_the_plots_draw_effects_that_have_no_margins():
    runs = _two_to_the_four()
    runs["y"] = 10 + 5 * runs["A"]
    analyses = ["effects", "lenth_method"]
    found = analyze_experiment(runs, response_column="y", model="y ~ (A + B + C + D)**4", analysis_type=analyses)
    for plot in ("pareto", "half_normal", "daniel"):
        for level in (0.95, 0.9):
            drawn = visualize_doe(plot_type=plot, analysis_results=found, confidence_level=level, backend="plotly")
            assert "ME" not in str(drawn["plotly"]["layout"].get("annotations", "")), (plot, level)


def test_a_simulated_p_value_counts_the_effect_among_the_draws():
    """By hand: 2 of 4 draws at or beyond 3 is (2 + 1) / 5, and none beyond 9 is 1 / 5, not 0."""
    assert beyond(np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 9.0, 0.5])).tolist() == [0.6, 0.2, 1.0]


def test_no_p_value_is_zero_however_large_the_effect():
    effects = dict(zip("abcdefghijklmno", [1e6, 1, 2, 3, -1, 2, 1, 4, 2, 1, 2, 3, 1, 2, 1], strict=True))
    first = lenth(effects)["effects"].iloc[0]
    assert first["p_value_simultaneous"] == pytest.approx(1 / 20_001)
    assert first["p_value"] == pytest.approx(1 / (15 * 20_000 + 1))


@pytest.mark.parametrize(("model", "named"), [("y ~ A", "one effect"), ("y ~ A + B", "two"), ("A + B + C", "three")])
def test_with_three_effects_or_fewer_the_note_says_what_cannot_be_told(model, named):
    """A is twelve standard errors from zero by the residual, and was "not active" without a word."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)) * 2, columns=list("ABC"))
    runs["y"] = 10 + 3 * runs["A"] + np.random.default_rng(0).normal(size=16)
    note = analyze_experiment(runs, response_column="y", model=model, analysis_type="lenth_method")["lenth_note"]
    assert f"only {named}" in note
    spare = 16 - 1 - len(re.findall("[ABC]", model))
    assert f"leaves {spare} residual degrees of freedom, which this method does not use" in note
    saturated = runs.iloc[:4][["B", "C", "y"]]
    without = analyze_experiment(saturated, response_column="y", model="interactions", analysis_type="lenth_method")
    assert "only three effects" in without["lenth_note"]
    assert "degrees of freedom" not in without["lenth_note"]


def test_effects_given_alone_carry_the_note_too():
    assert "only two effects" in lenth({"A": 5.0, "B": 1.0})["note"]
    assert "note" not in lenth({"A": 5.0, "B": 1.0, "C": 0.5, "D": -1.0})
