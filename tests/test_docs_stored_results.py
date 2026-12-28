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
    assert round(rate / 0.05) == 3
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
