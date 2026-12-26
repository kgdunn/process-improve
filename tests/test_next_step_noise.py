"""The noise and the confirmation interval that ``recommend_next_step`` quotes, against a process with a known sigma."""

from __future__ import annotations

import itertools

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
        """
        once, twice = self._moves(_two_level(5, 5), "A", 1.25, 60)
        assert abs(once.mean() - twice.mean()) <= 0.15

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
