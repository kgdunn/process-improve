"""Lenth's method on a design whose model columns are not orthogonal: the rotation to orthogonal contrasts.

The effects Lenth's method judges must be separate estimates of one variance. A Plackett-Burman
design fitted with interactions, a supersaturated design and a factorial that lost a run do not
give that from their coefficients, so the columns are rotated first. An orthogonal design keeps
its coefficients.
"""

from __future__ import annotations

import itertools
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import analyze_experiment, visualize_doe
from process_improve.experiments._analyses import lenth as lenth_module
from process_improve.experiments.reference_catalogue import reference_experiments
from process_improve.experiments.visualization.plots.significance import _lenth_margins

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


def _supersaturated_runs() -> pd.DataFrame:
    """Return the supersaturated design with three active factors: X1 (+5), X10 (-3) and X15 (+2)."""
    names = [f"X{i}" for i in range(1, 19)]
    runs = _signs(SUPERSATURATED, names)
    noise = np.array([0.2, -0.1, 0.3, -0.3, 0.1, 0.0, -0.2, 0.25, -0.15, 0.05, -0.05, 0.1])
    return runs.assign(y=20 + 5 * runs["X1"] - 3 * runs["X10"] + 2 * runs["X15"] + noise)


def _rotation_of(columns: np.ndarray, names: list[str]) -> lenth_module._Rotation:
    """Return the rotation of a model matrix (without its intercept), as the analysis builds it from a fit."""
    exog = np.column_stack([np.ones(len(columns)), columns])
    fit = SimpleNamespace(model=SimpleNamespace(exog=exog, exog_names=["Intercept", *names]))
    rotation = lenth_module._rotation(fit, ())
    assert rotation is not None
    return rotation


def test_supersaturated_design_finds_exactly_its_active_factors() -> None:
    """Eighteen factors in 12 runs: 11 contrasts, and the three active factors are the three flagged."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = analyze_experiment(
            _supersaturated_runs(), response_column="y", model="main_effects", analysis_type="lenth_method"
        )
    lenth = out["lenth_method"]
    assert len(lenth["effects"]) == 11
    assert len(lenth["left_out"]) == 7
    assert [entry["term"] for entry in lenth["effects"][:3]] == ["X1", "X10", "X15"]  # the order of entry
    found = {entry["term"]: entry["effect"] / 2 for entry in lenth["effects"]}
    assert found["X1"] == pytest.approx(5.0, abs=0.1)
    assert found["X10"] == pytest.approx(-3.0, abs=0.2)
    assert found["X15"] == pytest.approx(2.0, abs=0.2)
    assert {entry["term"] for entry in lenth["effects"] if entry["active_ME"]} == {"X1", "X10", "X15"}
    assert {entry["term"] for entry in lenth["effects"] if entry["active_SME"]} == {"X1", "X10", "X15"}


def test_non_orthogonal_main_effects_enter_by_forward_selection() -> None:
    """The second factor to enter is the one with the largest contrast beside the first, worked out by hand."""
    runs = _supersaturated_runs()
    names = [f"X{i}" for i in range(1, 19)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lenth = analyze_experiment(runs, response_column="y", model="main_effects", analysis_type="lenth_method")
    first, second = (entry["term"] for entry in lenth["lenth_method"]["effects"][:2])
    y = runs["y"].to_numpy() - runs["y"].mean()
    x = runs[names].to_numpy() - runs[names].to_numpy().mean(axis=0)
    marginal = np.abs(x.T @ y) / np.linalg.norm(x, axis=0)
    assert names[int(marginal.argmax())] == first
    q = x[:, names.index(first)] / np.linalg.norm(x[:, names.index(first)])
    beside = x - np.outer(q, q @ x)
    lengths = np.linalg.norm(beside, axis=0)
    size = np.where(lengths > 1e-8, np.abs(beside.T @ y) / np.where(lengths > 1e-8, lengths, 1.0), -1.0)
    assert names[int(size.argmax())] == second


def test_margins_are_simulated_when_the_order_of_main_effects_is_chosen_from_the_data() -> None:
    """Forward selection makes the largest contrasts larger than chance: the note says how the margins allow for it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = analyze_experiment(
            _supersaturated_runs(), response_column="y", model="main_effects", analysis_type="lenth_method"
        )
    lenth = out["lenth_method"]
    assert lenth["margins"] == "simulated"
    assert "pure noise" in out["lenth_note"]
    m = len(lenth["effects"])
    assert lenth["ME"] > stats.t.ppf(0.975, m / 3) * lenth["PSE"]  # wider than Lenth's own margin
    # A plot at another confidence level cannot rebuild a simulated margin from a t quantile: it keeps the analysis's.
    me, sme, _, recomputed = _lenth_margins(lenth, confidence_level=0.99)
    assert (me, sme, recomputed) == (lenth["ME"], lenth["SME"], False)


def test_margins_are_lenths_own_when_the_main_effects_are_orthogonal(plackett_burman: dict) -> None:
    """Orthogonal main effects keep their contrasts in any order, so Lenth's t quantiles stand."""
    lenth = plackett_burman["lenth_method"]
    assert lenth["margins"] == "lenth"
    assert lenth["ME"] == pytest.approx(stats.t.ppf(0.975, 11 / 3) * lenth["PSE"])
    assert lenth["SME"] == pytest.approx(stats.t.ppf((1 + 0.95 ** (1 / 11)) / 2, 11 / 3) * lenth["PSE"])
    assert "pure noise" not in plackett_burman["lenth_note"]


def _false_alarm_rates(rotation: lenth_module._Rotation, draws: int, seed: int) -> tuple[float, float]:
    """Return the fraction of contrasts beyond ME, and of analyses with a contrast beyond SME, in pure noise."""
    one, largest = lenth_module._sorted_samples(lenth_module._selected_null(rotation))
    ratio, ratio_simultaneous = np.quantile(one, 0.95), np.quantile(largest, 0.95)
    noise = np.random.default_rng(seed).standard_normal((draws, rotation.alone.shape[0]))
    sizes = np.abs(lenth_module._contrasts(rotation, noise)[1])
    ratios = sizes / lenth_module._pseudo_standard_error(sizes)[:, None]
    return float(np.mean(ratios > ratio)), float(np.mean(ratios.max(axis=1) > ratio_simultaneous))


def test_the_contrasts_are_a_rotation_of_the_response() -> None:
    """With 11 contrasts in 12 runs, their squares add up to the response's corrected sum of squares."""
    names = [f"X{i}" for i in range(1, 19)]
    rotation = _rotation_of(_signs(SUPERSATURATED, names).to_numpy(), names)
    responses = np.random.default_rng(15).standard_normal((200, 12))
    entered, effects, _ = lenth_module._contrasts(rotation, responses)
    unit = effects * np.sqrt(np.mean(rotation.lengths**2)) / 2  # back from the effect scale to q'y
    corrected = ((responses - responses.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    assert (unit**2).sum(axis=1) == pytest.approx(corrected)
    assert all(len(set(terms)) == 11 for terms in entered)  # no term enters twice


def test_simulated_margins_hold_their_false_alarm_rates_for_a_factorial_that_lost_runs() -> None:
    """On fresh noise the margins are passed 5% of the time, by one contrast and by any contrast of an analysis."""
    runs = np.array(list(itertools.product([-1.0, 1.0], repeat=4)))[:-2]  # a 2^4 less two runs
    pairs = list(itertools.combinations(range(4), 2))
    columns = np.column_stack([runs, *(runs[:, i] * runs[:, j] for i, j in pairs)])
    names = [*"ABCD", *(f"{'ABCD'[i]}:{'ABCD'[j]}" for i, j in pairs)]
    individual, experimentwise = _false_alarm_rates(_rotation_of(columns, names), draws=20_000, seed=11)
    assert individual == pytest.approx(0.05, abs=0.006)
    assert experimentwise == pytest.approx(0.05, abs=0.006)


@pytest.mark.slow
def test_simulated_margins_hold_their_false_alarm_rates_for_a_supersaturated_design() -> None:
    """The same for forward selection among 18 factors in 12 runs, where Lenth's own margins give 8% and 10%."""
    names = [f"X{i}" for i in range(1, 19)]
    rotation = _rotation_of(_signs(SUPERSATURATED, names).to_numpy(), names)
    individual, experimentwise = _false_alarm_rates(rotation, draws=20_000, seed=12)
    assert individual == pytest.approx(0.05, abs=0.006)
    assert experimentwise == pytest.approx(0.05, abs=0.006)
    # Lenth's own margins on the same analysis: too many false alarms, which is why they are not used here.
    noise = np.random.default_rng(13).standard_normal((20_000, 12))
    sizes = np.abs(lenth_module._contrasts(rotation, noise)[1])
    ratios = sizes / lenth_module._pseudo_standard_error(sizes)[:, None]
    m = sizes.shape[1]
    assert np.mean(ratios.max(axis=1) > stats.t.ppf((1 + 0.95 ** (1 / m)) / 2, m / 3)) > 0.08


def test_orthogonal_main_effects_give_independent_contrasts_in_pure_noise() -> None:
    """With orthogonal main effects the order chosen from the data costs nothing: the rates are Lenth's own."""
    runs = _signs(PLACKETT_BURMAN, FACTORS).to_numpy()
    pairs = list(itertools.combinations(range(5), 2))
    columns = np.column_stack([runs, *(runs[:, i] * runs[:, j] for i, j in pairs)])
    names = [*FACTORS, *(f"{FACTORS[i]}:{FACTORS[j]}" for i, j in pairs)]
    rotation = _rotation_of(columns, names)
    assert rotation.mains_orthogonal
    rng = np.random.default_rng(14)
    rotated = np.abs(lenth_module._contrasts(rotation, rng.standard_normal((20_000, 12)))[1])
    independent = np.abs(rng.standard_normal((20_000, 11)))
    margin = stats.t.ppf(0.975, 11 / 3)
    rates = [
        float(np.mean(sizes / lenth_module._pseudo_standard_error(sizes)[:, None] > margin))
        for sizes in (rotated, independent)
    ]
    assert rates[0] == pytest.approx(rates[1], abs=0.004)
    assert rotated.std() == pytest.approx(independent.std() * 2 / np.sqrt(12), rel=0.02)  # variance 4 sigma^2 / N


def test_center_runs_leave_an_unchanged_term_its_usual_effect(reactor: pd.DataFrame) -> None:
    """With center runs a main effect is still the mean at its high level less the mean at its low level."""
    factorial = _signs(PLACKETT_BURMAN, FACTORS).merge(reactor, on=FACTORS, how="left")
    centers = pd.DataFrame({**dict.fromkeys(FACTORS, 0.0), "y": [60.0, 62.0, 61.0]})
    runs = pd.concat([factorial, centers], ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lenth = analyze_experiment(runs, response_column="y", model="interactions", analysis_type="lenth_method")
    effects = {entry["term"]: entry["effect"] for entry in lenth["lenth_method"]["effects"]}
    for factor in FACTORS:
        high, low = (factorial.loc[factorial[factor] == level, "y"].mean() for level in (1.0, -1.0))
        assert effects[factor] == pytest.approx(high - low)


def test_a_factorial_that_lost_a_run_is_rotated() -> None:
    """Seven of the eight runs of a 2^3: the columns are no longer orthogonal, and six contrasts are made."""
    runs = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
    noise = np.array([0.1, -0.1, 0.05, 0.0, -0.05, 0.1, -0.1, 0.02])
    runs["y"] = 10 + 3 * runs["A"] - 2 * runs["B"] + runs["A"] * runs["B"] + noise
    lenth = analyze_experiment(runs.iloc[:-1], response_column="y", model="(A+B+C)**2", analysis_type="lenth_method")[
        "lenth_method"
    ]
    assert lenth["contrasts"] == "orthogonal"
    assert lenth["margins"] == "simulated"  # its main effects are no longer orthogonal to each other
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
