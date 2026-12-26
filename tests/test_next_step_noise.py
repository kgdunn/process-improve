"""The noise and the confirmation interval that ``recommend_next_step`` quotes, against a process with a known sigma."""

from __future__ import annotations

import itertools
import math
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import Factor, generate_design, next_step, recommend_next_step
from process_improve.experiments.next_step import _design, _judge_terms, _Study


def _two_level(k: int, resolution: int | None = None, *, times: int = 1, centers: int = 0) -> pd.DataFrame:
    """Return a two-level design in coded units: the full factorial, or a fraction; made ``times`` times over."""
    names = list("ABCDEFGHJK"[:k])
    kind = {"design_type": "full_factorial"} if resolution is None else {"design_type": "fractional_factorial"}
    design = generate_design(_coded(names), n_center_points=centers, resolution=resolution, random_state=1, **kind)
    return pd.concat([design.design_actual[names].astype(float)] * times, ignore_index=True)


def _coded(names: list[str]) -> list[Factor]:
    return [Factor(name=n, low=-1, high=1) for n in names]


def _median_noise(design: pd.DataFrame, active: str, slope: float, sigma: float, studies: int) -> tuple[float, str]:
    """Return the median noise that judging gives over simulated studies, in units of the true sigma, and the method."""
    inner = design.set_axis([f"x{i}" for i in range(design.shape[1])], axis=1)
    study = _Study(_coded(list(design.columns)), inner.assign(y=0.0), "y")
    layout = _design(study)
    mean = 50 + slope * sigma * design[list(active)].sum(axis=1).to_numpy()
    rng = np.random.default_rng(20261226)
    found, method = [], ""
    for _ in range(studies):
        study.data["y"] = mean + rng.normal(0, sigma, len(design))
        judged = _judge_terms(study, layout, 0.05)
        found.append(judged["noise_sd"] / sigma)
        method = judged["method"]
    return float(np.median(found)), method


@pytest.mark.slow
class TestTheNoiseIsThatOfOneRun:
    """EX7B-01: Lenth's method gave the standard error of a coefficient, sigma / sqrt(n), as the noise of a run."""

    @pytest.mark.parametrize(
        ("k", "resolution", "active"),
        [(3, None, "AB"), (5, 5, "ABC"), (10, 4, "ABC")],
        ids=["8 runs", "16 runs", "32 runs"],
    )
    def test_an_unreplicated_design_gives_the_sigma_of_the_process(
        self, k: int, resolution: int | None, active: str
    ) -> None:
        """Lenth's method: the median over sigma was 0.36, 0.25 and 0.18 (8, 16, 32 runs); now 1.03, 1.01 and 1.00."""
        median, method = _median_noise(_two_level(k, resolution), active, 5.0, 4.0, 2000)
        assert method.startswith("Lenth's method")
        assert median == pytest.approx(1.0, abs=0.10)

    @pytest.mark.parametrize(("k", "error_df"), [(2, 4), (3, 9), (4, 21)], ids=["8 runs", "16 runs", "32 runs"])
    def test_a_replicated_design_of_the_same_size_gives_the_same(
        self, k: int, error_df: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A residual standard deviation has the median sigma sqrt(chi2(df) median / df): 0.92, 0.96 and 0.98 of sigma.

        The simulated test of whether anything stands out is not part of the noise, and is most of the time: it is off.
        """
        monkeypatch.setattr(next_step, "_signal", lambda *_: True)
        median, method = _median_noise(_two_level(k, times=2), "AB", 5.0, 4.0, 2000)
        expected = float(np.sqrt(stats.chi2.median(error_df) / error_df))
        assert method.startswith("t-tests")
        assert expected == pytest.approx(1.0, abs=0.10)
        assert median == pytest.approx(expected, abs=0.04)


def _lenth_by_hand(design: pd.DataFrame, y: pd.Series) -> float:
    """Return Lenth's pseudo standard error of the coefficients of a saturated 2^(5-1), and so of its 15 contrasts."""
    columns = [design[list(term)].prod(axis=1) for r in (1, 2) for term in itertools.combinations(design.columns, r)]
    sizes = np.abs([float((c * y).mean()) for c in columns])
    start = 1.5 * np.median(sizes)
    return 1.5 * float(np.median(sizes[sizes < 2.5 * start]))


class TestTheStepReadsTheNoiseOfOneRun:
    def test_the_noise_reported_is_the_pseudo_standard_error_times_the_root_of_the_runs(self) -> None:
        design = _two_level(5, 5)
        y = 50 + 20 * design["A"] + np.random.default_rng(3).normal(0, 4, 16)
        step = recommend_next_step(_coded(list("ABCDE")), design.assign(y=y), "y")
        noise = 4 * _lenth_by_hand(design, y)
        assert step["evidence"]["noise_sd"] == pytest.approx(noise)
        assert step["action"] == "move_region"
        assert f"the noise's standard deviation is {noise:.4g})" in step["reasons"][0]

    @pytest.mark.slow
    @pytest.mark.parametrize(("k", "resolution", "studies"), [(3, None, 60), (5, 5, 30)], ids=["8 runs", "16 runs"])
    def test_effects_of_five_sigma_move_the_region_with_or_without_replicates(
        self, k: int, resolution: int | None, studies: int
    ) -> None:
        once, twice = self._moves(_two_level(k, resolution), "AB", 5.0, studies)
        assert np.mean(once == twice) >= 0.90

    @pytest.mark.slow
    def test_a_slope_below_twice_the_noise_moves_as_seldom_as_with_replicates(self) -> None:
        """One effect of 1.25 sigma, 100 studies: 59 moved with the runs made once and 23 with them made twice.

        The region is now moved in 31 of the 100 with the runs made once, and still in 23 with them made twice.
        The limit is two standard errors of a difference of two such fractions from the 8 in 100 that is left.
        """
        once, twice = self._moves(_two_level(5, 5), "A", 1.25, 100)
        assert abs(once.mean() - twice.mean()) <= 0.20

    @staticmethod
    def _moves(design: pd.DataFrame, active: str, slope: float, studies: int) -> tuple[np.ndarray, np.ndarray]:
        """Say for each simulated study whether the next step moves the region: the runs made once, and made twice."""
        factors, moved = _coded(list(design.columns)), []
        for seed in range(studies):
            rng = np.random.default_rng(seed)
            for runs in (design, pd.concat([design, design], ignore_index=True)):
                y = 50 + 4 * slope * runs[list(active)].sum(axis=1) + rng.normal(0, 4, len(runs))
                moved.append(recommend_next_step(factors, runs.assign(y=y), "y")["action"] == "move_region")
        return np.array(moved[::2]), np.array(moved[1::2])


def _study_to_confirm(kind: str) -> tuple[list[Factor], pd.DataFrame]:
    """Return a study whose next step, with ranges that cannot move, is to confirm; and its runs."""
    design = {
        "Lenth's method": lambda: _two_level(3),
        "replicates": lambda: _two_level(3, times=2),
        "center runs": lambda: _two_level(3, centers=3),
        "log of the response": lambda: _two_level(4, centers=3),
    }[kind]()
    noise = np.random.default_rng(5).normal(0, 2, len(design))
    y = 60 + 12 * design["A"] + 8 * design["B"] + noise
    if kind.startswith("log"):  # effects that multiply, judged on the scale they add on, as the browser app does
        response = 50 * 1.22 ** design["A"] * 1.14 ** design["B"] * np.exp(noise / 60)
        y = np.log(response)
    return _coded(list(design.columns)), design.assign(y=y)


class TestTheIntervalAnnouncedIsTheOneTheRunsAreJudgedAgainst:
    """EX7B-02: the announced interval used the judging method's degrees of freedom, and the verdict the fit's."""

    @pytest.mark.parametrize("n_runs", [1, 3, 5])
    @pytest.mark.parametrize("kind", ["Lenth's method", "replicates", "center runs", "log of the response"])
    def test_the_verdict_follows_the_announced_ends(self, kind: str, n_runs: int) -> None:
        factors, runs = _study_to_confirm(kind)
        choices = {"ranges_can_move": False, "n_confirmation_runs": n_runs}
        step = recommend_next_step(factors, runs, "y", **choices)
        optimum = step["evidence"]["optimum"]
        low, high = optimum["interval_for_mean"]
        assert step["action"] == "confirm"
        assert step["model"]["judged_by"].startswith("Lenth") is (kind == "Lenth's method")
        width = high - low
        spread = np.linspace(-width, width, n_runs) if n_runs > 1 else np.zeros(1)  # the runs differ, their mean counts
        for mean, inside in (
            (low + 0.001 * width, True),
            (high - 0.001 * width, True),
            (low - 0.001 * width, False),
            (high + 0.001 * width, False),
        ):
            made = pd.DataFrame([optimum["settings"]] * n_runs).assign(y=mean + spread)
            judged = recommend_next_step(factors, runs, "y", confirmation_runs=made, **choices)
            verdict = judged["evidence"]["confirmation"][0]
            assert (verdict["pi_low"], verdict["pi_high"]) == pytest.approx((low, high))
            assert verdict["within_PI"] is inside
            assert (judged["action"] == "stop") is inside

    def test_the_words_quote_the_interval_of_the_prediction_model(self) -> None:
        """Worked by hand for a saturated 2^3 in which A and B are active: a mean of 3 runs at the corner (1, 1)."""
        factors, runs = _study_to_confirm("Lenth's method")
        x = np.column_stack([np.ones(8), runs["A"], runs["B"]])
        coefficients, rss, *_ = np.linalg.lstsq(x, runs["y"], rcond=None)
        half = stats.t.ppf(0.975, 8 - 3) * np.sqrt(rss[0] / (8 - 3) * (3 / 8 + 1 / 3))
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["evidence"]["active_terms"] == ["A", "B"]
        assert step["evidence"]["optimum"]["interval_for_mean"] == pytest.approx(
            [coefficients.sum() - half, coefficients.sum() + half]
        )
        assert step["action"] == "confirm"
        assert f"between {coefficients.sum() - half:.4g} and {coefficients.sum() + half:.4g}," in step["after"]

    @pytest.mark.slow
    def test_the_interval_holds_a_new_mean_less_often_than_it_states_and_the_step_says_so(self) -> None:
        """A 2^3 with effects of 1.5 and 1.2 sigma, 600 studies: the terms are chosen on the runs that fit them.

        Of the 204 studies that reach ``confirm``, the 95% interval holds the mean of three runs from the same process
        in 80 of 100; an independent check of 957 such studies gave 81 of 100. The limits are over three standard
        errors from that.
        """
        design, held = _two_level(3), []
        for seed in range(600):
            rng = np.random.default_rng([seed, 8, 15])
            y = 50 + 1.5 * design["A"] + 1.2 * design["B"] + rng.normal(0, 1, 8)
            step = recommend_next_step(_coded(list("ABC")), design.assign(y=y), "y", ranges_can_move=False)
            if step["action"] != "confirm":
                continue
            assert (
                "chosen on these same runs, so the interval holds such a mean somewhat less often" in step["reasons"][1]
            )
            at, (low, high) = step["evidence"]["optimum"]["coded"], step["evidence"]["optimum"]["interval_for_mean"]
            held.append(low < 50 + 1.5 * at["A"] + 1.2 * at["B"] + rng.normal(0, 1, 3).mean() < high)
        assert len(held) > 150
        assert 0.70 < np.mean(held) < 0.92

    def test_the_words_keep_the_ends_apart_where_the_response_is_large(self) -> None:
        """A response near 20000 with a noise of 2: both ends were written 2.002e+04, and so was the runs' mean."""
        factors, runs = _study_to_confirm("center runs")
        runs["y"] += 20_000
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        low, high = step["evidence"]["optimum"]["interval_for_mean"]
        pattern = r"between ([\d.]+) and ([\d.]+)"
        for text in (step["reasons"][1], step["after"]):
            said = [float(v) for v in re.search(pattern, text).groups()]
            assert said == pytest.approx([low, high], abs=0.01 * (high - low))
        predicted = float(re.search(r"The model predicts ([\d.]+) at", step["reasons"][0]).group(1))
        assert predicted == pytest.approx(step["evidence"]["optimum"]["predicted"], abs=0.01 * (high - low))
        assert low < predicted < high, "the prediction read 2.002e+04 beside ends of 20016.4 and 20023.5"
        for mean, action in (((low + high) / 2, "stop"), (high + 1, "augment_to_rsm")):
            made = pd.DataFrame([step["evidence"]["optimum"]["settings"]] * 3).assign(y=mean)
            judged = recommend_next_step(factors, runs, "y", ranges_can_move=False, confirmation_runs=made)
            assert judged["action"] == action
            said = [float(v) for v in re.findall(r"\b20\d{3}\.?\d*", judged["reasons"][0])]
            assert said == pytest.approx([mean, low, high], abs=0.01 * (high - low))

    def test_an_interval_with_no_width_is_written_as_before(self) -> None:
        assert next_step._beside(math.nan, math.nan) == ["nan", "nan"]
        assert next_step._beside(61.8512, 75.9234, 62.9149) == ["61.85", "75.92", "62.91"]
