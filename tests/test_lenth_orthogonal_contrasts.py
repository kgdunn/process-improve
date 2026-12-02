"""Lenth's method on a design whose model columns are not orthogonal: the rotation to orthogonal contrasts.

The effects Lenth's method judges must be separate estimates of one variance. A Plackett-Burman
design fitted with interactions, a supersaturated design and a factorial that lost a run do not
give that from their coefficients, so the columns are rotated first. An orthogonal design keeps
its coefficients.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment, visualize_doe
from process_improve.experiments.reference_catalogue import reference_experiments

FACTORS = ["feed", "catalyst", "agitation", "temperature", "concentration"]

#: Twelve of the 32 runs of Box, Hunter and Hunter's reactor experiment: a 12-run Plackett-Burman design.
PLACKETT_BURMAN = [
    "+++++",
    "+---+",
    "+-+++",
    "-+++-",
    "++---",
    "---+-",
    "-+-++",
    "+++--",
    "--+-+",
    "--+--",
    "-+--+",
    "+--+-",
]

#: A 12-run supersaturated design in 18 factors, one string per run.
SUPERSATURATED = [
    "--++-+++++-----+-+",
    "-+--++-++-+-++++--",
    "+++----+-+--++--++",
    "+-+-+++-----+-+--+",
    "-++++----+-+--++--",
    "++++++++++++++++++",
    "-----++--++--++-+-",
    "+--++--++++-----+-",
    "+------+--++--++-+",
    "--++--+-+-++++----",
    "-+-+++-----+-+--++",
    "++----+-+--++--++-",
]


def _signs(runs: list[str], names: list[str]) -> pd.DataFrame:
    return pd.DataFrame([[1.0 if sign == "+" else -1.0 for sign in run] for run in runs], columns=names)


@pytest.fixture(scope="module")
def reactor() -> pd.DataFrame:
    """Return the full 2^5 reactor experiment, coded, with its response ``y``."""
    entry = next(e for e in reference_experiments("box-hunter-hunter-1978") if e["name"] == "bhh-reactor-2-5")
    return pd.DataFrame(entry["runs"]["rows"], columns=entry["runs"]["columns"])[[*FACTORS, "y"]]


@pytest.fixture(scope="module")
def plackett_burman(reactor: pd.DataFrame) -> dict:
    """Return Lenth's method on the 12 Plackett-Burman runs, fitted with every two-factor interaction."""
    runs = _signs(PLACKETT_BURMAN, FACTORS).merge(reactor, on=FACTORS, how="left")
    assert runs["y"].notna().all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 16 terms on 12 runs: the fit itself warns of its rank
        return analyze_experiment(
            runs, response_column="y", model="interactions", analysis_type=["lenth_method", "effects"]
        )


def test_plackett_burman_with_interactions_gives_eleven_orthogonal_contrasts(plackett_burman: dict) -> None:
    """Twelve runs give 11 contrasts: the main effects, then the interactions of the largest ones."""
    lenth = plackett_burman["lenth_method"]
    assert lenth["contrasts"] == "orthogonal"
    contrasts = {entry["term"]: entry["effect"] / 2 for entry in lenth["effects"]}
    expected = {
        "catalyst": 8.33333,
        "temperature": 5.0,
        "feed": -4.5,
        "agitation": -0.83333,
        "concentration": -0.5,
        "catalyst:temperature": 5.44331,
        "feed:catalyst": -0.27217,
        "feed:temperature": -0.38490,
        "catalyst:agitation": 5.06842,
        "agitation:temperature": 1.92450,
        "feed:agitation": -1.93793,
    }
    assert list(contrasts) == list(expected)  # the order of entry
    for term, value in expected.items():
        assert contrasts[term] == pytest.approx(value, abs=5e-6), term
    assert lenth["PSE"] / 2 == pytest.approx(2.89682, abs=5e-6)


def test_main_effects_stand_and_interactions_are_marked_as_adjusted(plackett_burman: dict) -> None:
    """The main effects are orthogonal to each other, so only the interactions change beside earlier terms."""
    adjusted = {e["term"]: e["adjusted_for_earlier_terms"] for e in plackett_burman["lenth_method"]["effects"]}
    assert not any(adjusted[factor] for factor in FACTORS)
    assert all(flag for term, flag in adjusted.items() if ":" in term)


def test_terms_beyond_the_runs_are_left_out_and_named(plackett_burman: dict) -> None:
    """Fifteen terms cannot come from 12 runs: the four entered last add nothing, and the note says so."""
    lenth = plackett_burman["lenth_method"]
    assert len(lenth["left_out"]) == 4
    assert all("concentration" in term for term in lenth["left_out"])  # the smallest main effect's interactions
    assert "rotated to orthogonal contrasts" in plackett_burman["lenth_note"]
    assert lenth["left_out"][0] in plackett_burman["lenth_note"]


def test_the_contrasts_share_out_the_whole_sum_of_squares(reactor: pd.DataFrame) -> None:
    """N - 1 orthogonal contrasts hold all the variation: N/4 times the sum of the squared effects."""
    runs = _signs(PLACKETT_BURMAN, FACTORS).merge(reactor, on=FACTORS, how="left")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lenth = analyze_experiment(runs, response_column="y", model="interactions", analysis_type="lenth_method")
    held = len(runs) / 4 * sum(entry["effect"] ** 2 for entry in lenth["lenth_method"]["effects"])
    assert held == pytest.approx(float(((runs["y"] - runs["y"].mean()) ** 2).sum()))


def test_supersaturated_design_finds_its_active_factors() -> None:
    """Eighteen factors in 12 runs: 11 contrasts, the three active factors among the largest, with their signs."""
    names = [f"X{i}" for i in range(1, 19)]
    runs = _signs(SUPERSATURATED, names)
    noise = np.array([0.2, -0.1, 0.3, -0.3, 0.1, 0.0, -0.2, 0.25, -0.15, 0.05, -0.05, 0.1])
    runs["y"] = 20 + 5 * runs["X1"] - 3 * runs["X10"] + 2 * runs["X15"] + noise
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lenth = analyze_experiment(runs, response_column="y", model="main_effects", analysis_type="lenth_method")
    lenth = lenth["lenth_method"]
    assert len(lenth["effects"]) == 11
    assert len(lenth["left_out"]) == 7
    found = {entry["term"]: entry for entry in lenth["effects"]}
    assert found["X1"]["effect"] / 2 == pytest.approx(5.0, abs=0.1)
    assert found["X10"]["effect"] < 0 < found["X15"]["effect"]
    assert all(found[name]["active_ME"] for name in ("X1", "X10", "X15"))
    assert lenth["effects"][0]["term"] == "X1"  # the largest marginal contrast enters first


def test_a_factorial_that_lost_a_run_is_rotated() -> None:
    """Seven of the eight runs of a 2^3: the columns are no longer orthogonal, and six contrasts are made."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
    noise = np.array([0.1, -0.1, 0.05, 0.0, -0.05, 0.1, -0.1, 0.02])
    runs["y"] = 10 + 3 * runs["A"] - 2 * runs["B"] + runs["A"] * runs["B"] + noise
    lenth = analyze_experiment(runs.iloc[:-1], response_column="y", model="(A+B+C)**2", analysis_type="lenth_method")[
        "lenth_method"
    ]
    assert lenth["contrasts"] == "orthogonal"
    assert lenth["effects"][0]["term"] == "A"
    assert len(lenth["effects"]) == 6
    assert lenth["left_out"] == []


def test_an_orthogonal_design_keeps_its_coefficients(reactor: pd.DataFrame) -> None:
    """The full 2^5 is orthogonal: no rotation, no note, and each effect is twice its coefficient."""
    out = analyze_experiment(
        reactor, response_column="y", model="interactions", analysis_type=["lenth_method", "coefficients"]
    )
    lenth = out["lenth_method"]
    assert "contrasts" not in lenth
    assert "lenth_note" not in out
    coefficients = {row["term"]: row["coefficient"] for row in out["coefficients"]}
    for entry in lenth["effects"]:
        assert entry["effect"] == pytest.approx(2 * coefficients[entry["term"]])
        assert "adjusted_for_earlier_terms" not in entry


def test_a_three_level_factorial_with_squares_is_not_rotated() -> None:
    """The squares of a 3^2 are orthogonal to its other terms once centered, so its coefficients stand."""
    x = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)))
    runs = pd.DataFrame(x, columns=["A", "B"])
    runs["y"] = 10 + 2 * x[:, 0] + 0.5 * x[:, 1] + 3 * x[:, 0] ** 2 + np.linspace(-0.05, 0.05, 9)
    lenth = analyze_experiment(runs, response_column="y", model="quadratic", analysis_type="lenth_method")
    assert "contrasts" not in lenth["lenth_method"]


def test_the_half_normal_plot_draws_the_rotated_contrasts(plackett_burman: dict) -> None:
    """The plot's margins judge the contrasts, so it draws them, not the 15 coefficients of the fit."""
    spec = visualize_doe(plot_type="half_normal", analysis_results=plackett_burman)
    points = next(layer for layer in spec["data"]["panels"][0]["layers"] if layer["name"] == "Effects")["data"]
    assert len(points) == 11
    largest = max(points, key=lambda point: point["abs_effect"])
    assert largest["name"] == "catalyst"
    assert largest["abs_effect"] == pytest.approx(2 * 8.33333, abs=1e-4)
