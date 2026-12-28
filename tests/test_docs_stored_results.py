"""Hold the user-guide numbers that come from a long simulation to the stored result of that simulation.

Two pages quote runs that are too long for a docs build. A script in ``scripts/`` makes each run and stores its
result under ``docs/user_guide/data/``. Two kinds of test hold the page to it:

- each sentence and table row that quotes the run is written out again from the stored file, and must be on the
  page. When a run is stored anew, a failure names the sentence that no longer holds;
- a reduced run, in the slow tier, holds what the page concludes to what the package gives today.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "docs" / "user_guide"
WORDS = {1: "one", 2: "two", 5: "five", 6: "six", 8: "eight", 9: "nine", 31: "thirty-one", 40: "forty"}


def load_script(name: str) -> ModuleType:
    """Import a file of ``scripts/`` from its path."""
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stored(name: str, index: str | list[str]) -> pd.DataFrame:
    """Read a stored result."""
    return pd.read_csv(GUIDE / "data" / name, comment="#", index_col=index, encoding="utf-8")


def assert_on_page(page: str, sentences: list[str]) -> None:
    """Every sentence is on the page, whatever its line breaks."""
    text = " ".join((GUIDE / page).read_text(encoding="utf-8").split())
    missing = [sentence for sentence in sentences if " ".join(sentence.split()) not in text]
    assert not missing, f"{page} does not say what the stored run gives:\n" + "\n".join(missing)


# --- cross_validation.rst ---------------------------------------------------------------


@pytest.fixture(scope="module")
def criteria() -> pd.DataFrame:
    """Return the stored run of ``cv_criteria_recovery.py``, a column for each study."""
    return stored("cv_criteria_recovery.csv", "quantity")


def test_cross_validation_page_quotes_the_stored_run(criteria: pd.DataFrame) -> None:
    model, refitted = (criteria.loc[f"alarm rate of the {limit} limit"] for limit in ("model", "refitted"))
    complete, small = "S1: 2 LVs drive y", "S7: S1 with N = 30"
    gaps_15, gaps_30 = "S6: S1, 15% cells missing", "S6: S1, 30% cells missing"
    low, high = sorted([refitted[complete], refitted[small]])
    band = criteria["slope band"]
    orthogonal = criteria["S3: 1 LV drives y, stronger LV Y-orthogonal"]
    assert_on_page(
        "cross_validation.rst",
        [
            (
                f"flagged {model[small]:.0%} of fresh rows with 30 training rows and {model[complete]:.0%} with 60, "
                f"while the pseudo-validation limit flagged {low:.0%} to {high:.0%}."
            ),
            (
                f"the model's own limit flagged {model[gaps_15]:.0%} or {model[gaps_30]:.0%} of fresh complete rows "
                f"at a nominal 5%, and the refitted limit {refitted[gaps_15]:.1%} or {refitted[gaps_30]:.1%}."
            ),
            (
                f"{band['of those with 0 < s < 1/2, p < 0.05']:.0f} of {band['components with 0 < s < 1/2']:.0f} "
                "components in this band reached :math:`p < 0.05`"
            ),
            f"tilted by a median of {orthogonal['median tilt of the first weight vector (deg)']:.0f} degrees",
            f"in {orthogonal['data sets where 2 components beat 1']:.0f} of {orthogonal['data sets']:.0f} data sets",
            f"every scenario quoted above, {orthogonal['data sets']:.0f} data sets each",
        ],
    )


def test_what_the_cross_validation_page_concludes_in_words(criteria: pd.DataFrame) -> None:
    """The noise Y alarms "about three times as often as its nominal 5%", and the rules "mostly" choose two."""
    rate = criteria.loc["alarm rate at a nominal 5%", "normal approximation with a noise y"]
    times = {2: "two", 3: "three", 4: "four"}[round(rate / 0.05)]
    assert_on_page("cross_validation.rst", [f"about {times} times as often as its nominal 5% under a null Y"])
    orthogonal = criteria["S3: 1 LV drives y, stronger LV Y-orthogonal"]
    for rule in ("q2_max", "q2_1se", "van_der_voet", "covariance_permutation"):
        assert orthogonal[f"fraction with 2 components from {rule}"] > 0.5, rule


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore")  # NIPALS convergence notes on noise components
def test_a_reduced_run_of_the_criteria_reaches_the_same_conclusions() -> None:
    script = load_script("cv_criteria_recovery.py")
    complete, small, gaps_15, gaps_30, orthogonal = (
        script.recovery(name, 5)
        for name in (
            "S1: 2 LVs drive y",
            "S7: S1 with N = 30",
            "S6: S1, 15% cells missing",
            "S6: S1, 30% cells missing",
            "S3: 1 LV drives y, stronger LV Y-orthogonal",
        )
    )
    model, refitted = "alarm rate of the model limit", "alarm rate of the refitted limit"
    for run in (complete, small, gaps_15, gaps_30):
        assert run[model] > 0.07 > run[refitted]
    assert complete[model] < small[model]
    assert complete[model] < gaps_15[model] < gaps_30[model]
    assert orthogonal["data sets where 2 components beat 1"] > 2.5
    assert orthogonal["median tilt of the first weight vector (deg)"] > 5

    noise = script.normal_approximation_study(60)
    assert noise["alarm rate at a nominal 5%"] > 0.08

    band = script.slope_band_study(5)
    assert band["of those with 0 < s < 1/2, p < 0.05"] < 0.25 * band["components with 0 < s < 1/2"]


# --- batch_control.rst ------------------------------------------------------------------


@pytest.fixture(scope="module")
def batches() -> pd.DataFrame:
    """Return the stored comparison of ``batch_control_comparison.py``, a row for each test batch."""
    return stored("batch_control_batches.csv", "batch_id")


@pytest.fixture(scope="module")
def sweep() -> pd.DataFrame:
    """Return the stored sweep of ``batch_control_comparison.py``, a row for each decision point."""
    return stored("batch_control_sweep.csv", ["model", "sample"])


def policy_titers(batches: pd.DataFrame) -> dict[str, pd.Series]:
    """Return the titer of every batch under each policy: the oracle's row keeps the batches left alone."""
    return {
        "replay": batches["replay"],
        "midcourse": batches["midcourse"],
        "oracle-from-k": batches["oracle_from_k"].fillna(batches["midcourse"]),
        "adapted": batches["adapted"],
    }


def test_batch_control_page_quotes_the_stored_comparison(batches: pd.DataFrame, sweep: pd.DataFrame) -> None:
    titers = policy_titers(batches)
    replay, midcourse = titers["replay"], titers["midcourse"]
    corrected = batches[batches["corrected"]]
    gain = (midcourse - replay)[batches["corrected"]]
    classes = corrected["class_true"].value_counts()
    reasons = batches["reason"].value_counts()
    rise = midcourse.mean() - replay.mean()
    of_oracle = rise / (titers["oracle-from-k"].mean() - replay.mean())
    assert_on_page(
        "batch_control.rst",
        [
            *(f"{name:<17}{t.mean():<8.3f}{t.std():<8.3f}{t.min():<8.3f}{t.max():.3f}" for name, t in titers.items()),
            (
                f"{WORDS[len(corrected)].capitalize()} of the {WORDS[len(batches)]} batches were corrected, "
                f"{WORDS[classes['C']]} in the poorest feed class and {WORDS[classes['B']]} in the middle one; "
                f"{WORDS[reasons['dead_band']]} were left alone by the dead band and {WORDS[reasons['spe_gate']]} was "
                "stopped by the SPE validity gate."
            ),
            (
                f"gained between {gain.min():+.2f} and {gain.max():+.2f} g/L, mean {gain.mean():+.2f} g/L, and none "
                f"was harmed. The worst batch in the campaign rose from {replay.min():.2f} to "
                f"{midcourse[replay.idxmin()]:.2f} g/L."
            ),
            (
                f"standard deviation fell from {replay.std():.2f} to {midcourse.std():.2f} g/L, a "
                f"{1 - midcourse.std() / replay.std():.0%} reduction, with the mean up {rise:.2f} g/L"
            ),
            f"captured {of_oracle:.0%} of the oracle's mean improvement",
            (
                f"its minimum ({titers['adapted'].min():.2f} g/L) is *worse* than the corrected policy's "
                f"({midcourse.min():.2f} g/L)"
            ),
            (
                f"corrects {WORDS[int(sweep.loc[('global', 8), 'corrected'])]} batches for about a third of the "
                "per-class models' mean gain"
            ),
            (
                f"for each of the {WORDS[len(corrected)]} corrected batches the predicted gain was smaller than the "
                "executed one"
            ),
        ],
    )
    assigned = (batches["class_assigned"] == batches["class_true"]).mean()
    assert_on_page("batch_control.rst", [f"right about {assigned:.0%} of the time"])
    assert (gain > 0).all()
    assert (corrected["y_hat_predicted"] - corrected["y_hat_no_change"] < gain).all()
    assert sweep.loc[("global", 8), "executed_gain"] / gain.mean() == pytest.approx(1 / 3, abs=0.05)


def test_batch_control_page_quotes_the_stored_sweep(sweep: pd.DataFrame) -> None:
    rows = sweep.loc["per class"]
    assert rows.loc[8, "harmed"] == 0
    assert round(rows.loc[6, "executed_gain"], 1) == round(rows.loc[8, "executed_gain"], 1)
    assert_on_page(
        "batch_control.rst",
        [
            f"{k:<11}{k / 2:<6.1f}{f'{row.corrected:.0f} ({row.harmed:.0f} harmed)':<16}{row.predicted_gain:<+17.2f}"
            f"{row.executed_gain:<+16.2f}{row.oracle_gain:+.2f}"
            for k, row in rows.iterrows()
        ]
        + [
            (
                f"at day 2 the dead band admits {WORDS[int(rows.loc[4, 'corrected'])]} batches, "
                f"{WORDS[int(rows.loc[4, 'harmed'])]} of them are harmed"
            ),
            f"the oracle gains {rows.loc[14, 'oracle_gain']:.1f} g/L on the same batches even from day 7",
            f"Days 3 and 4 give the same mean gain, about {rows.loc[8, 'executed_gain']:+.1f} g/L",
            f"day 3 harms {WORDS[int(rows.loc[6, 'harmed'])]} batch where day 4 harms none",
        ],
    )


@pytest.mark.slow
def test_a_reduced_run_of_the_comparison_reaches_the_same_conclusions(batches: pd.DataFrame) -> None:
    """The two policies that run without a search on the simulator, on the 40 batches of the stored run."""
    pytest.importorskip("osqp")
    script = load_script("batch_control_comparison.py")
    middle, late = (script.compare(k, include_adapted=False, oracle="none") for k in (8, 14))
    titers = ["replay", "midcourse"]
    moved = (middle.batches[titers] - batches[titers]).abs().max()
    assert (moved < 0.02).all(), "the stored run is out of date: run scripts/batch_control_comparison.py again"
    assert middle.summary.loc["midcourse", "sd"] < 0.8 * middle.summary.loc["replay", "sd"]
    assert middle.summary.loc["midcourse", "mean"] > middle.summary.loc["replay", "mean"]
    assert middle.n_harmed == 0
    assert late.n_harmed > late.n_corrected / 2
