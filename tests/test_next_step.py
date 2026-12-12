"""Tests for recommend_next_step: the next round of a designed experiment from its results."""

from __future__ import annotations

import itertools
import json
import warnings
from types import SimpleNamespace
from typing import get_args

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, TrueProcess, generate_design, next_step, omars, recommend_next_step
from process_improve.experiments._tools.recommend_next_step import Action
from process_improve.experiments.next_step import (
    _CURVATURE,
    ACTIONS,
    _against_pure_error,
    _code,
    _design,
    _lenth_null,
    _omars,
    _select,
    _stands_out,
    _Study,
    _t_tests,
    _with_blocks,
)
from process_improve.tool_spec import execute_tool_call

ADHESION = TrueProcess({"Intercept": 100, "A": 10, "C": 7, "G": -6, "A:C": 8}, sigma=3)
CURVED = TrueProcess({"Intercept": 60, "A": 2, "B": -1.5, "I(A ** 2)": -6, "I(B ** 2)": -4, "A:B": 1}, sigma=0.7)


def _factors(names: str) -> list[Factor]:
    return [Factor(name=n, low=-1, high=1) for n in names]


def _runs(factors: list[Factor], truth: TrueProcess, seed: int, **design: object) -> pd.DataFrame:
    """Return a generated design's runs in actual units, with the truth's response as ``y``."""
    names = [f.name for f in factors]
    runs = generate_design(factors, **design).design_actual[names].astype(float)  # type: ignore[arg-type]
    return runs.assign(y=truth.simulate(runs, random_state=seed).to_numpy())


def _signal(factors: list[Factor], runs: pd.DataFrame) -> bool:
    """Say whether anything stands out in the runs, as recommend_next_step judges them, without deciding the step."""
    study = _Study(factors, _with_blocks(_code(factors, runs, "y")), "y")
    design = _design(study)
    study.data[_CURVATURE] = design.center.astype(float)
    return _select(study, design, None, 0.05).signal


def _made(step: dict, truth: TrueProcess, seed: int) -> pd.DataFrame:
    """Return the runs a step asks for, made on the truth."""
    runs = pd.DataFrame(step["runs"]).astype(float)
    return runs.assign(y=truth.simulate(runs, random_state=seed).to_numpy())


@pytest.fixture(scope="module")
def dsd_study() -> tuple[list[Factor], pd.DataFrame]:
    """Return an 8-factor definitive screening design with five center runs, on the adhesion process."""
    factors = _factors("ABCDEFGH")
    return factors, _runs(factors, ADHESION, 1, design_type="dsd", n_center_points=5)


@pytest.fixture(scope="module")
def drifted() -> tuple[list[Factor], pd.DataFrame]:
    """Return a 2^3 with center runs, then the axial runs it calls for, made after the process rose by 8."""
    factors = _factors("ABC")
    first = _runs(factors, CURVED, 2, design_type="full_factorial", n_center_points=3).assign(Round=1)
    step = recommend_next_step(factors, first, "y", block="Round")
    assert step["action"] == "augment_to_rsm"
    second = _made(step, CURVED, 3).assign(Round=2)
    second["y"] += 8.0
    return factors, pd.concat([first, second], ignore_index=True)


class TestScreeningResults:
    """What follows a screening design, by what its results show."""

    def test_dsd_finds_the_process_and_confirms_inside_fixed_ranges(self, dsd_study: tuple) -> None:
        factors, runs = dsd_study
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["action"] == "confirm"
        assert step["evidence"]["active_terms"] == ["A", "C", "G", "A:C"]
        assert step["model"]["judged_by"].startswith("the staged analysis of a definitive screening design")
        assert step["n_runs"] == 3
        assert {k: step["runs"][0][k] for k in "ACG"} == {"A": 1.0, "C": 1.0, "G": -1.0}
        low, high = step["evidence"]["optimum"]["interval_for_mean"]
        assert low < step["evidence"]["optimum"]["predicted"] < high

    def test_dsd_moves_past_the_ranges_when_they_may_move(self, dsd_study: tuple) -> None:
        """The best settings sit on three edges, and the slope there is many times the noise."""
        factors, runs = dsd_study
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "move_region"
        assert step["n_runs"] == 4
        path = pd.DataFrame(step["runs"])
        assert (path["A"].diff().dropna() > 0).all()  # each run further out than the one before
        assert (path["G"].diff().dropna() < 0).all()
        assert len(step["path_predictions"]) == 4
        # The reason says it in plain words first, and keeps the numbers a statistician checks in brackets.
        assert step["reasons"][0].startswith(
            "The best settings in the ranges sit at their edge, and the model still rises there, by more than 2 times "
            "the noise ("
        )
        assert " per coded unit; the noise's standard deviation is " in step["reasons"][0]

    def test_plackett_burman_with_centre_runs_tests_the_interaction_it_cannot_alias_away(self) -> None:
        """Main effects alone would leave A:C in the error, where it hides the effects."""
        factors = _factors("ABCDEFGH")
        runs = _runs(factors, ADHESION, 7, design_type="plackett_burman", n_center_points=3)
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["action"] == "confirm"
        assert step["evidence"]["active_terms"] == ["A", "C", "G", "A:C"]
        assert "stepwise search (AICc)" in step["model"]["judged_by"]

    def test_proposed_interactions_that_would_make_the_tests_singular_are_left_out(self) -> None:
        """Beside every main effect, A:C, B:C and C:G are not separable in this 12-run design; t-tests needed pinv."""
        factors = _factors("ABCDEFGH")
        runs = _runs(factors, ADHESION, 143, design_type="plackett_burman", n_center_points=3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # statsmodels' SingularMatrixWarning
            step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert "A:C" in step["evidence"]["active_terms"]

    def test_resolution_iii_fraction_folds_over_an_active_effect_aliased_with_an_interaction(self) -> None:
        """In 2^(7-4) with D = AB, the D the analysis sees may be A:B: A and B are active, so A:B is plausible."""
        factors = _factors("ABCDEFG")
        truth = TrueProcess({"Intercept": 50, "A": 6, "B": 5, "A:B": 4}, sigma=0.8)
        runs = _runs(factors, truth, 4, design_type="fractional_factorial", resolution=3, n_center_points=0)
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "de_alias"
        assert step["model"]["judged_by"].startswith("Lenth's method on the 7 contrasts")
        assert {"term": "D", "aliased_with": "A:B"} in [
            {k: a[k] for k in ("term", "aliased_with")} for a in step["evidence"]["aliasing"]
        ]
        switched = pd.DataFrame(step["runs"])
        assert len(switched) == 8
        assert set(map(tuple, switched.to_numpy())) == set(map(tuple, -runs[[f.name for f in factors]].to_numpy()))

    def test_curvature_at_the_centre_adds_axial_runs_in_every_factor(self) -> None:
        """Near an optimum a factor's linear effect vanishes but its square does not: the curvature could be C's."""
        factors = _factors("ABC")
        runs = _runs(factors, CURVED, 2, design_type="full_factorial", n_center_points=3)
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "augment_to_rsm"
        assert step["evidence"]["curvature"]["source"] == "center_runs"
        assert step["evidence"]["curvature"]["significant"]
        added = pd.DataFrame(step["runs"])
        axial = added[(added != 0).sum(axis=1) == 1]
        assert sorted(axial.abs().idxmax(axis=1).unique()) == ["A", "B", "C"]
        assert ((added.abs() <= 1).all()).all()  # face-centered: no run leaves the ranges

    def test_response_surface_confirms_an_interior_optimum(self) -> None:
        factors = _factors("ABC")
        runs = _runs(factors, CURVED, 3, design_type="ccd", alpha="face_centered", n_center_points=4)
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "confirm"
        optimum = step["evidence"]["optimum"]["coded"]
        assert abs(optimum["A"]) < 0.5  # inside the ranges, near the true 0.15, -0.17
        assert abs(optimum["B"]) < 0.5
        assert step["evidence"]["optimum"]["edges"] == []


class TestSquaresAliasedWithEachOther:
    """Center runs give every factor's square one column: curvature in many factors is not yet anyone's."""

    CURVED_8 = TrueProcess({"Intercept": 100, "A": 2, "I(A ** 2)": -6, "I(C ** 2)": -4}, sigma=1)

    def test_runs_that_tell_every_square_apart_come_before_the_optimum(self) -> None:
        """With axial runs in A alone, B's square stood for C's, and studies chased B."""
        factors = _factors("ABCDEFGH")
        runs = _runs(factors, self.CURVED_8, 0, design_type="fractional_factorial", resolution=4, n_center_points=3)
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["action"] == "augment_to_rsm"
        assert "tell the squares of B, C, D, E, F, G, H apart" in step["headline"]
        added = pd.DataFrame(step["runs"])
        assert (added[list("BCDEFGH")] != 0).any().all()  # every suspect varies
        after = recommend_next_step(
            factors, pd.concat([runs, _made(step, self.CURVED_8, 1)]), "y", ranges_can_move=False
        )
        assert {"A", "I(A ** 2)", "I(C ** 2)"} <= set(after["evidence"]["active_terms"])
        assert after["action"] == "confirm"


class TestTheStagedAnalysis:
    """The staged analysis of a definitive screening design judges only runs with the structure it needs."""

    def test_it_judges_a_definitive_screening_design(self, dsd_study: tuple) -> None:
        factors, runs = dsd_study
        judged = _omars(runs, [f.name for f in factors], 0.05)
        assert judged is not None
        assert "analyze_omars" in judged["method"]

    def test_other_three_level_runs_never_reach_its_search(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The structure is checked first: after a D-optimal round on 10 factors, its search ran for hours."""

        def refuse(*_args: object, **_kwargs: object) -> None:
            msg = "analyze_omars ran on runs without the OMARS structure"
            raise AssertionError(msg)

        monkeypatch.setattr(omars, "analyze_omars", refuse)
        grid = np.array(list(itertools.product([-1, 0, 1], repeat=3)), dtype=float)
        x = grid[~((grid[:, 0] == -1) & (grid[:, 1] != 0))]  # runs missing: A no longer balanced
        data = pd.DataFrame(x, columns=list("ABC")).assign(y=5 + 4 * x[:, 0] ** 2)
        assert _omars(data, list("ABC"), 0.05) is None


class TestLackOfFit:
    """A model that does not fit the repeats: its terms are judged against them, and factors with some evidence join."""

    @staticmethod
    def _study(three_factor: float, n_center: int = 5) -> _Study:
        """Return a 2^3 factorial with center runs: A large, B small, and A:B:C, which no model judged holds."""
        factors = _factors("ABC")
        runs = generate_design(factors, design_type="full_factorial", n_center_points=n_center).design_actual
        x = runs[list("ABC")].astype(float).to_numpy()
        y = 50 + 5 * x[:, 0] + 0.8 * x[:, 1] + three_factor * x[:, 0] * x[:, 1] * x[:, 2]
        y = y + np.random.default_rng(0).normal(0, 0.3, len(x))
        return _Study(factors, _with_blocks(_code(factors, runs[list("ABC")].assign(y=y), "y")), "y")

    def test_a_model_that_misses_is_judged_against_the_repeats(self) -> None:
        """A:B:C goes into the residual and hides B; the center runs' own spread shows it."""
        study = self._study(three_factor=4)
        judged = _t_tests(study.data, study.names, [], "t-tests of the main effects", 0.05)
        again = _against_pure_error(study, judged, 0.05)
        centre = study.data.loc[(study.data[study.names] == 0).all(axis=1), "y"]
        assert judged["judged"]["x1"] > 0.2
        assert again["judged"]["x1"] < 0.01
        assert again["noise_df"] == 4
        assert again["noise_sd"] == pytest.approx(centre.std())
        assert "against the variation of the repeated runs" in again["method"]

    def test_a_model_that_fits_is_judged_as_before(self) -> None:
        study = self._study(three_factor=0)
        judged = _t_tests(study.data, study.names, [], "t-tests of the main effects", 0.05)
        assert _against_pure_error(study, judged, 0.05) is judged

    def test_too_few_repeats_leave_the_judging_alone(self) -> None:
        """Three center runs: a lack of fit against two degrees of freedom is as often a close agreement by chance."""
        study = self._study(three_factor=4, n_center=3)
        judged = _t_tests(study.data, study.names, [], "t-tests of the main effects", 0.05)
        assert _against_pure_error(study, judged, 0.05) is judged

    @staticmethod
    def _context(significant: bool, judged: dict[str, float]) -> SimpleNamespace:
        return SimpleNamespace(
            lack_of_fit={"tested": True, "significant": significant, "p_value": 0.004},
            model=SimpleNamespace(judged=judged, misses={}),
            study=SimpleNamespace(names=["x0", "x1", "x2"], numeric=[True, True, True]),
            active=["x0"],
            active_factors=[0],
            name="ABC".__getitem__,
        )

    def test_a_factor_with_some_evidence_joins_the_runs_for_the_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: list[list[int]] = []

        def quadratic_runs(ctx: object, factors: list[int], suspects: list[int]) -> object:
            asked.append(factors)
            return next_step._Step("augment_to_rsm", "Add runs.", ["The runs fit A only."], np.zeros((1, 3)), "")

        monkeypatch.setattr(next_step, "_quadratic_runs", quadratic_runs)
        ctx = self._context(significant=True, judged={"x0": 0.001, "x1": 0.15, "x2": 0.6, "x1:x2": 0.3})
        step = next_step._lack_of_fit_step(ctx)
        assert asked == [[0, 1]]  # B (p = 0.15) joins A; C and B:C show nothing
        assert step.action == "add_runs_for_model"
        assert "B shows some evidence of an effect" in step.reasons[0]

    @staticmethod
    def _interacting() -> tuple[_Study, dict]:
        """Return a 2^4 factorial with center runs, A large and A:D, judged in the main effects model, which misses."""
        factors = _factors("ABCD")
        runs = generate_design(factors, design_type="full_factorial", n_center_points=5).design_actual
        x = runs[list("ABCD")].astype(float).to_numpy()
        y = 50 + 5 * x[:, 0] + 3 * x[:, 0] * x[:, 3] + np.random.default_rng(1).normal(0, 0.3, len(x))
        study = _Study(factors, _with_blocks(_code(factors, runs[list("ABCD")].assign(y=y), "y")), "y")
        judged = _t_tests(study.data, study.names, [], "t-tests of the main effects", 0.05)
        judged["considered"] = set(study.names)
        return study, judged

    def test_a_model_that_misses_tests_the_interactions_of_its_active_factors_with_the_others(self) -> None:
        """A:D averages out of D's main effect; the second look finds it once the model is seen to miss."""
        study, judged = self._interacting()
        judged = _against_pure_error(study, judged, 0.05)
        assert judged["misses"]["significant"]
        active = ["x0"]
        next_step._second_look(study, judged, active, [], 0.05)
        assert active == ["x0", "x0:x3"]
        assert judged["judged"]["x0:x1"] > 0.05  # Holm's method across A:B, A:C and A:D
        assert "Holm" in judged["method"]
        assert "misses" not in judged  # the model now holds a term the judging model lacked

    def test_a_model_that_fits_keeps_strong_heredity(self) -> None:
        """Without a lack of fit, only interactions of two active factors are looked at: none here."""
        study, judged = self._interacting()
        active = ["x0"]
        next_step._second_look(study, judged, active, [], 0.05)
        assert active == ["x0"]
        assert "x0:x3" not in judged["judged"]

    @staticmethod
    def _fraction_context(misses: dict) -> SimpleNamespace:
        """Return a 2^(4-1) fraction with center runs, A and B active: A:C shares its column with B:D, A:D with B:C."""
        factors = _factors("ABCD")
        runs = generate_design(factors, design_type="fractional_factorial", resolution=4, n_center_points=3)
        runs = runs.design_actual[list("ABCD")].astype(float)
        study = _Study(factors, _with_blocks(_code(factors, runs.assign(y=0.0), "y")), "y")
        return SimpleNamespace(
            study=study,
            active=["x0", "x1"],
            active_factors=[0, 1],
            model=SimpleNamespace(
                judged={"x0": 0.0, "x1": 0.0, "x2": 0.5, "x3": 0.5}, misses=misses, terms=["x0", "x1"]
            ),
            lack_of_fit={"tested": True, "significant": True, "p_value": 0.01},
            seed=0,
            name="ABCD".__getitem__,
        )

    def test_runs_are_added_for_the_interactions_the_runs_cannot_test(self) -> None:
        """The runs chosen let every interaction of A or B with another factor be estimated beside the main effects."""
        ctx = self._fraction_context(misses={"tested": True, "significant": True, "p_value": 0.01})
        rhs = "x0 + x1 + x2 + x3 + x0:x1 + x0:x2 + x0:x3 + x1:x2 + x1:x3"
        before = ctx.study.data[ctx.study.names]
        assert np.linalg.matrix_rank(np.asarray(next_step.dmatrix(rhs, before))) < 10
        step = next_step._interaction_runs(ctx)
        assert step.action == "add_runs_for_model"
        assert "interactions of A, B with the other factors" in step.headline
        assert np.abs(step.runs).max() <= 1
        after = pd.concat([before, pd.DataFrame(step.runs, columns=ctx.study.names)], ignore_index=True)
        assert np.linalg.matrix_rank(np.asarray(next_step.dmatrix(rhs, after))) == 10

    def test_no_interaction_runs_when_the_judging_model_fits(self) -> None:
        assert next_step._interaction_runs(self._fraction_context(misses={})) is None

    def test_the_judging_models_lack_of_fit_holds_for_the_smaller_model(self) -> None:
        """A model of some of the judged terms misses the repeats when the judging model does, whatever its own test."""
        study = self._study(three_factor=0)
        fit = next_step._ols(study.data, ["x0", "x1"])
        model = SimpleNamespace(fit=fit, error_df=4, misses={})
        own = next_step._lack_of_fit(study, model, 0.05)
        assert own["tested"]
        assert not own["significant"]
        model.misses = {"tested": True, "significant": True, "p_value": 0.03}
        assert next_step._lack_of_fit(study, model, 0.05) == model.misses

    @pytest.mark.parametrize(
        ("significant", "judged"),
        [(False, {"x0": 0.001, "x1": 0.15}), (True, {"x0": 0.001, "x1": 0.5, "x2": 0.9})],
    )
    def test_no_runs_when_the_model_fits_or_no_factor_shows_evidence(
        self, monkeypatch: pytest.MonkeyPatch, significant: bool, judged: dict[str, float]
    ) -> None:
        monkeypatch.setattr(next_step, "_quadratic_runs", lambda *_args: pytest.fail("no runs were to be asked for"))
        assert next_step._lack_of_fit_step(self._context(significant, judged)) is None


def _not_quadratic(runs: pd.DataFrame, seed: int) -> np.ndarray:
    """Return a response with cubic terms in A and B, which no quadratic in them fits, and noise of 0.5."""
    a, b = runs["A"].to_numpy(dtype=float), runs["B"].to_numpy(dtype=float)
    noise = np.random.default_rng(seed).normal(0, 0.5, len(a))
    return 50 + 3 * a - 8 * a**2 + 6 * a**2 * b - 5 * b**2 + 6 * a * b**2 + noise


class TestNoPolynomialFits:
    """A lack of fit that the full quadratic model leaves: runs where a Gaussian process expects the most to gain."""

    @staticmethod
    def _face_centred() -> pd.DataFrame:
        factors = _factors("AB")
        return (
            generate_design(factors, design_type="ccd", alpha="face_centered", n_center_points=5)
            .design_actual[["A", "B"]]
            .astype(float)
        )

    def test_runs_by_expected_improvement_when_the_full_quadratic_misses(self) -> None:
        runs = self._face_centred()
        step = recommend_next_step(_factors("AB"), runs.assign(y=_not_quadratic(runs, 0)), "y", ranges_can_move=False)
        assert step["action"] == "add_runs_by_expected_improvement"
        assert step["action"] in ACTIONS
        assert step["n_runs"] == 3
        assert step["evidence"]["lack_of_fit"]["p_value"] < 0.001
        assert {"I(A ** 2)", "I(B ** 2)"} <= set(step["model"]["terms"])
        assert "no polynomial model describes the response" in step["reasons"][0]
        assert "Gaussian process" in step["reasons"][1]
        made = pd.DataFrame(step["runs"])
        assert list(made.columns) == ["A", "B"]
        assert made.abs().to_numpy().max() <= 1
        assert [a["action"] for a in step["alternatives"]] == ["confirm"]

    @pytest.mark.parametrize(("history", "offered"), [(["confirm"], False), (["confirm", "confirm"], True)])
    def test_a_second_miss_offers_runs_from_a_gaussian_process(self, history: list[str], offered: bool) -> None:
        """After a repeat, rule 8's runs are offered beside the step, not chosen: a shift would miss as well."""
        factors, runs = _factors("AB"), self._face_centred()
        runs = runs.assign(y=_not_quadratic(runs, 0))
        optimum = recommend_next_step(factors, runs, "y", ranges_can_move=False)["evidence"]["optimum"]
        made = pd.DataFrame([optimum["settings"]] * 3)
        made["y"] = _not_quadratic(made, 10)
        made["y"] += optimum["interval_for_mean"][1] + 1.0 - made["y"].mean()  # just past the interval
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False, confirmation_runs=made, history=history)
        assert step["action"] == "confirm"
        assert step["reasons"][0].startswith("The confirmation runs' mean")
        actions = [a["action"] for a in step["alternatives"]]
        assert ("add_runs_by_expected_improvement" in actions) is offered
        assert ("Gaussian process" in step["reasons"][-1]) is offered
        if offered:
            assert step["alternatives"][0]["n_runs"] == 3

    def test_little_more_to_gain_stops_at_the_best_run(self) -> None:
        """The cubic of the face-centred design is best at a corner already run: nothing much is left to find."""
        runs = self._face_centred()
        a, b = runs["A"], runs["B"]
        y = 50 + 10 * a + 8 * b - 6 * a**2 + 8 * a**2 * b + 8 * a * b**2
        y += np.random.default_rng(1).normal(0, 0.5, len(runs))
        step = recommend_next_step(_factors("AB"), runs.assign(y=y), "y", ranges_can_move=False)
        assert step["action"] == "stop"
        assert step["n_runs"] == 0
        assert "no polynomial model describes the response" in step["reasons"][0]
        assert step["reasons"][1].startswith("A Gaussian process of every run expects at most 0.1921 more, 0.28%")
        assert "the run at A = 1, B = 1" in step["reasons"][1]
        assert step["after"].startswith("Use the settings of the best run so far: A = 1, B = 1.")

    def test_a_constant_added_to_the_response_changes_nothing(self) -> None:
        """How much is left to gain is judged against the range of the results, which no offset moves."""
        runs = self._face_centred()
        y = _not_quadratic(runs, 0)
        actions = {
            recommend_next_step(_factors("AB"), runs.assign(y=y + offset), "y", ranges_can_move=False)["action"]
            for offset in (-1000.0, 0.0, 1000.0)
        }
        assert actions == {"add_runs_by_expected_improvement"}

    def test_a_target_with_another_goal_is_not_aimed_at(self) -> None:
        runs = self._face_centred()
        step = recommend_next_step(
            _factors("AB"), runs.assign(y=_not_quadratic(runs, 0)), "y", ranges_can_move=False, target=1e6
        )
        assert step["action"] == "add_runs_by_expected_improvement"
        assert "improve on the best so far" in step["reasons"][1]

    def test_a_quadratic_truth_is_not_handed_to_the_gaussian_process(self) -> None:
        """A first-order model the user chose misses a quadratic's repeats; the full quadratic does not."""
        runs = self._face_centred()
        truth = TrueProcess({"Intercept": 50, "A": 3, "B": 2, "I(A ** 2)": -8, "I(B ** 2)": -5}, sigma=0.5)
        y = truth.simulate(runs, random_state=0)
        step = recommend_next_step(_factors("AB"), runs.assign(y=y), "y", ranges_can_move=False, model_terms=["A", "B"])
        assert step["action"] != "add_runs_by_expected_improvement"

    def test_the_results_of_earlier_blocks_are_shifted_to_the_latest(self) -> None:
        """A first round 20 units high would otherwise hold the best so far."""
        runs = self._face_centred()
        both = pd.concat([runs.assign(Round=1), runs.assign(Round=2)], ignore_index=True)
        y = _not_quadratic(both, 0) + 20.0 * (both["Round"] == 1)
        step = recommend_next_step(_factors("AB"), both.assign(y=y), "y", ranges_can_move=False, block="Round")
        assert step["action"] == "add_runs_by_expected_improvement"
        best = float(step["reasons"][1].split("best so far (")[1].split(")")[0])
        assert best < y[both["Round"] == 2].max() + 1

    def test_a_categorical_factor_is_set_at_one_of_its_levels(self) -> None:
        """Nine runs at the old level and four at the new: the runs proposed name a level, never a coded value."""
        runs = self._face_centred()
        factors = [*_factors("AB"), Factor(name="C", type="categorical", levels=["old", "new"])]
        both = pd.concat([runs.assign(C="old"), runs.iloc[:4].assign(C="new")], ignore_index=True)
        y = _not_quadratic(both, 0) - 2.0 * (both["C"] == "new")
        step = recommend_next_step(factors, both.assign(y=y), "y", ranges_can_move=False)
        assert step["action"] == "add_runs_by_expected_improvement"
        assert {r["C"] for r in step["runs"]} == {"old", "new"}

    def test_a_process_that_cannot_be_modelled_falls_back_to_the_optimum(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(*_args: object, **_kwargs: object) -> None:
            raise ValueError("Every input must vary over the runs; ['C'] do not.")

        monkeypatch.setattr(next_step, "suggest_next_runs", refuse)
        runs = self._face_centred()
        step = recommend_next_step(_factors("AB"), runs.assign(y=_not_quadratic(runs, 0)), "y", ranges_can_move=False)
        assert step["action"] == "confirm"
        assert step["reasons"][-1] == (
            "A Gaussian process of every run was not used: Every input must vary over the runs; ['C'] do not."
        )

    def test_a_model_that_fits_proposes_nothing(self) -> None:
        assert next_step._expected_improvement_step(SimpleNamespace(lack_of_fit={"significant": False})) == (None, "")

    def test_categorical_factors_alone_have_no_quadratic_to_miss(self) -> None:
        study = SimpleNamespace(names=["Supplier"], numeric=[False])
        ctx = SimpleNamespace(study=study, model=SimpleNamespace(judged={}), active_factors={0})
        assert next_step._quadratic_misses(ctx) is False

    def test_a_budget_too_small_for_the_runs_stops(self) -> None:
        runs = self._face_centred()
        y = _not_quadratic(runs, 0)
        step = recommend_next_step(_factors("AB"), runs.assign(y=y), "y", ranges_can_move=False, budget=2)
        assert step["action"] == "stop"


class TestNothingStandsOut:
    """The gate on whether anything stands out from the noise, and what follows when nothing does."""

    def test_noise_widens_the_ranges_once_then_stops(self) -> None:
        factors = _factors("ABCD")
        runs = _runs(
            factors,
            TrueProcess({"Intercept": 20, "A": 0.1}, sigma=2),
            5,
            design_type="full_factorial",
            n_center_points=0,
        )
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "widen_ranges"
        assert step["evidence"]["active_terms"] == []
        assert step["new_ranges"] == {name: [-1.5, 1.5] for name in "ABCD"}
        again = recommend_next_step(factors, runs, "y", history=["widen_ranges"])
        assert again["action"] == "stop"
        assert again["headline"] == "Stop: no factor moves the response by more than the noise."

    def test_fixed_ranges_replicate_instead_of_widening(self) -> None:
        factors = _factors("ABCD")
        runs = _runs(
            factors, TrueProcess({"Intercept": 20}, sigma=2), 5, design_type="full_factorial", n_center_points=0
        )
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["action"] == "replicate"
        assert step["n_runs"] == 16
        assert recommend_next_step(factors, runs, "y", ranges_can_move=False, history=["replicate"])["action"] == "stop"

    def test_an_unreplicated_two_by_two_gets_centre_runs(self) -> None:
        factors = _factors("AB")
        runs = _runs(
            factors,
            TrueProcess({"Intercept": 5, "A": 2, "B": 1}, sigma=0.5),
            6,
            design_type="full_factorial",
            n_center_points=0,
        )
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "add_center_points"
        assert step["runs"] == [{"A": 0.0, "B": 0.0}] * 3

    def test_too_few_error_degrees_of_freedom_add_runs_before_doubting_the_ranges(self) -> None:
        """A Plackett-Burman design of eight factors leaves its interactions too few runs to show a signal."""
        factors = _factors("ABCDEFGH")
        runs = _runs(
            factors,
            TrueProcess({"Intercept": 100, "A": 3, "C": 2}, sigma=3),
            3,
            design_type="plackett_burman",
            n_center_points=0,
        )
        step = recommend_next_step(factors, runs, "y")
        assert step["evidence"]["active_terms"] == []  # a seed in which A and C, at one noise sd, do not show
        assert step["evidence"]["error_df"] == 3
        assert step["action"] == "add_center_points"
        assert "degree(s) of freedom" in step["reasons"][0]

    @pytest.mark.slow
    @pytest.mark.parametrize(
        ("design", "n_draws"),
        [
            ({"design_type": "full_factorial", "n_center_points": 0}, 400),
            ({"design_type": "plackett_burman", "n_center_points": 3}, 400),
        ],
    )
    def test_the_false_alarm_rate_on_pure_noise_is_alpha(self, design: dict, n_draws: int) -> None:
        """The combined Bonferroni and F-test gate has its critical value simulated for the design."""
        names = "ABCD" if design["design_type"] == "full_factorial" else "ABCDEFGH"
        runs = generate_design(_factors(names), **design).design[list(names)].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(runs)), runs])
        rng = np.random.default_rng(0)
        alarms = sum(
            _stands_out(x, rng.standard_normal(len(runs)), list(range(1, x.shape[1])), 0.05) for _ in range(n_draws)
        )
        assert 0.02 < alarms / n_draws < 0.08


class TestLenth:
    """Lenth's method, with critical values simulated rather than read off a t distribution."""

    @pytest.mark.parametrize(("m", "published"), [(7, 2.30), (15, 2.16)])
    def test_individual_critical_values_match_ye_and_hamada(self, m: int, published: float) -> None:
        """Ye and Hamada (2000), Table 1: the individual error rate's critical values at 0.05."""
        one, *_ = _lenth_null(m)
        assert np.quantile(one, 0.95) == pytest.approx(published, abs=0.04)

    def test_an_8_run_factorial_finds_two_clear_effects(self) -> None:
        """Lenth's own simultaneous margin with seven contrasts (9.0 PSE) misses both; the pair of ratios does not."""
        factors = _factors("ABC")
        truth = TrueProcess({"Intercept": 50, "A": 2, "B": -1.5}, sigma=0.4)
        runs = _runs(factors, truth, 3, design_type="full_factorial", n_center_points=0)
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["model"]["judged_by"].startswith("Lenth's method on the 7 contrasts")
        assert step["model"]["signal"]
        assert {"A", "B"} <= set(step["evidence"]["active_terms"])

    def test_a_fraction_with_three_centre_runs_is_judged_on_its_two_level_runs(self) -> None:
        """t-tests in the interactions model had 2 error df: nothing stood out in a quarter of adhesion studies."""
        factors = _factors("ABCDEFGH")
        design = {"design_type": "fractional_factorial", "resolution": 4, "n_center_points": 3}
        runs = _runs(factors, ADHESION, 1, **design)
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["model"]["judged_by"].startswith("Lenth's method on the 15 contrasts of the two-level runs")
        assert {"A", "C", "G"} <= set(step["evidence"]["active_terms"])
        assert step["evidence"]["curvature"]["source"] == "center_runs"
        five = _runs(factors, ADHESION, 1, **(design | {"n_center_points": 5}))  # 4 error df: t-tests see enough
        assert recommend_next_step(factors, five, "y")["model"]["judged_by"].startswith("t-tests")

    @pytest.mark.slow
    @pytest.mark.parametrize(
        ("truth", "low", "high"),
        [
            (TrueProcess({"Intercept": 100}, sigma=3), 0.02, 0.09),  # the false alarm rate: alpha
            (TrueProcess({"Intercept": 100, "I(A ** 2)": -6, "I(C ** 2)": -4}, sigma=1), 0.95, 1.0),
        ],
    )
    def test_the_curvature_of_the_centre_runs_counts_toward_the_signal(
        self, truth: TrueProcess, low: float, high: float
    ) -> None:
        """No term of the two-level runs moves here, so only the center runs can show the squares."""
        factors = _factors("ABCDEFGH")
        design = generate_design(factors, design_type="fractional_factorial", resolution=4, n_center_points=3)
        coded = design.design[[f.name for f in factors]]
        signals = [_signal(factors, coded.assign(y=truth.simulate(coded, random_state=seed))) for seed in range(300)]
        assert low <= np.mean(signals) <= high


class TestConfirmation:
    """Confirmation runs, judged by their mean against the interval for a mean of that many runs."""

    @pytest.fixture
    def confirm_step(self, dsd_study: tuple) -> dict:
        factors, runs = dsd_study
        return recommend_next_step(factors, runs, "y", ranges_can_move=False)

    def test_runs_that_agree_stop_the_study(self, dsd_study: tuple, confirm_step: dict) -> None:
        factors, runs = dsd_study
        made = _made(confirm_step, ADHESION, 11)
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False, confirmation_runs=made)
        assert step["action"] == "stop"
        verdict = step["evidence"]["confirmation"][0]
        assert verdict["within_PI"]
        assert verdict["at_optimum"]
        assert verdict["n_runs"] == 3

    def test_runs_that_agree_still_move_on_when_the_ranges_may_move(self, dsd_study: tuple, confirm_step: dict) -> None:
        factors, runs = dsd_study
        made = _made(confirm_step, ADHESION, 11)
        assert recommend_next_step(factors, runs, "y", confirmation_runs=made)["action"] == "move_region"

    def test_a_small_miss_is_confirmed_again_and_judged_on_its_own(self, dsd_study: tuple, confirm_step: dict) -> None:
        factors, runs = dsd_study
        _, high = confirm_step["evidence"]["optimum"]["interval_for_mean"]
        made = _made(confirm_step, ADHESION, 11)
        made["y"] += high - made["y"].mean() + 1.0  # just past the interval
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False, confirmation_runs=made)
        assert step["action"] == "confirm"
        assert step["headline"].startswith("Repeat the confirmation")
        assert "with only these new runs as the confirmation runs" in step["after"]

    def test_a_second_miss_calls_for_a_look_at_the_process(self, dsd_study: tuple, confirm_step: dict) -> None:
        factors, runs = dsd_study
        _, high = confirm_step["evidence"]["optimum"]["interval_for_mean"]
        made = _made(confirm_step, ADHESION, 11)
        made["y"] += high - made["y"].mean() + 1.0
        step = recommend_next_step(
            factors, runs, "y", ranges_can_move=False, confirmation_runs=made, history=["confirm", "confirm"]
        )
        assert step["action"] == "investigate"

    def test_a_gross_miss_calls_for_a_look_at_the_process(self, dsd_study: tuple, confirm_step: dict) -> None:
        factors, runs = dsd_study
        made = _made(confirm_step, ADHESION, 11).assign(y=lambda d: d["y"] - 25)
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False, confirmation_runs=made)
        assert step["action"] == "investigate"
        assert step["n_runs"] == 0

    def test_a_miss_on_a_two_level_design_adds_what_the_design_could_not_show(self) -> None:
        """Axial runs first: the corners and center cannot say which factor curves."""
        factors = _factors("ABC")
        truth = TrueProcess({"Intercept": 50, "A": 5, "B": 3}, sigma=0.5)
        runs = _runs(factors, truth, 8, design_type="full_factorial", n_center_points=3)
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["action"] == "confirm"
        made = _made(step, truth, 1).assign(y=lambda d: d["y"] - 3)
        after = recommend_next_step(factors, runs, "y", ranges_can_move=False, confirmation_runs=made)
        assert after["action"] == "augment_to_rsm"
        assert after["reasons"][0].startswith("The confirmation runs' mean")


class TestHardLimits:
    """A range that is a limit of the process is never moved or widened."""

    def test_the_path_moves_only_the_factors_without_hard_limits(self, dsd_study: tuple) -> None:
        """G would improve past its low end, as A and C past their high ends."""
        _, runs = dsd_study
        factors = [Factor(name=n, low=-1, high=1, hard_limits=n == "G") for n in "ABCDEFGH"]
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "move_region"
        assert set(step["direction"]) == {"A", "C"}
        assert (pd.DataFrame(step["runs"])["G"] == -1).all()
        assert {"factor": "G", "end": "low", "improves_beyond": True, "hard_limit": True} in step["evidence"][
            "optimum"
        ]["edges"]
        assert "past the end of G, but its range is a hard limit: it stays at that end." in step["reasons"][-1]

    def test_with_every_edge_at_a_hard_limit_the_optimum_is_confirmed(self, dsd_study: tuple) -> None:
        _, runs = dsd_study
        factors = [Factor(name=n, low=-1, high=1, hard_limits=n in "ACG") for n in "ABCDEFGH"]
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "confirm"
        assert step["reasons"][-1].startswith("The response would improve past the ends of A, C, G")

    def test_noise_widens_only_the_ranges_without_hard_limits(self) -> None:
        factors = [Factor(name=n, low=-1, high=1, hard_limits=n == "B") for n in "ABCD"]
        noise = TrueProcess({"Intercept": 20, "A": 0.1}, sigma=2)
        runs = _runs(factors, noise, 5, design_type="full_factorial", n_center_points=0)
        step = recommend_next_step(factors, runs, "y")
        assert step["action"] == "widen_ranges"
        assert step["new_ranges"] == {name: [-1.5, 1.5] for name in "ACD"}
        assert pd.DataFrame(step["runs"]).abs().max().to_dict() == {"A": 1.5, "B": 1.0, "C": 1.5, "D": 1.5}
        assert "The range of B is a hard limit, and stays as it is." in step["reasons"]
        held = [Factor(name=n, low=-1, high=1, hard_limits=True) for n in "ABCD"]
        assert recommend_next_step(held, runs, "y")["action"] == "replicate"

    def test_the_tool_takes_hard_limits_in_the_factors(self, dsd_study: tuple) -> None:
        _, runs = dsd_study
        factors = [{"name": n, "low": -1, "high": 1, "hard_limits": n == "G"} for n in "ABCDEFGH"]
        reply = execute_tool_call(
            "recommend_next_step",
            {"factors": factors, "runs": runs.to_dict(orient="records"), "response_column": "y"},
        )
        assert set(reply["direction"]) == {"A", "C"}


class TestOtherGoals:
    def test_a_target_is_met_nearest_the_middle_of_the_ranges(self) -> None:
        factors = _factors("ABC")
        truth = TrueProcess({"Intercept": 50, "A": 5, "B": 3}, sigma=0.5)
        runs = _runs(factors, truth, 8, design_type="full_factorial", n_center_points=3)
        step = recommend_next_step(factors, runs, "y", goal="target", target=52)
        assert step["action"] == "confirm"
        assert step["evidence"]["optimum"]["predicted"] == pytest.approx(52, abs=1e-3)
        coded = step["evidence"]["optimum"]["coded"]
        assert np.hypot(coded["A"], coded["B"]) < 0.5  # the line A, B meeting 52 passes 0.34 from the middle

    def test_minimize_takes_the_other_ends(self, dsd_study: tuple) -> None:
        factors, runs = dsd_study
        step = recommend_next_step(factors, runs, "y", goal="minimize", ranges_can_move=False)
        coded = step["evidence"]["optimum"]["coded"]
        assert coded["G"] == 1.0
        assert coded["A"] * coded["C"] < 0  # A:C pulls A and C to opposite ends


class TestRunsInTheFactorsOwnUnits:
    def test_runs_are_in_real_units_and_inside_fixed_ranges(self) -> None:
        factors = [Factor(name="T", low=150, high=180, units="degC"), Factor(name="t", low=30, high=90, units="min")]
        coded = generate_design(_factors("AB"), design_type="full_factorial", n_center_points=3).design[["A", "B"]]
        runs = pd.DataFrame({"T": 165 + 15 * coded["A"], "t": 60 + 30 * coded["B"]})
        runs["y"] = (
            TrueProcess({"Intercept": 60, "A": 2, "I(A ** 2)": -5, "I(B ** 2)": -3}, sigma=0.4)
            .simulate(coded, random_state=1)
            .to_numpy()
        )
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert step["action"] == "augment_to_rsm"
        added = pd.DataFrame(step["runs"])
        assert added["T"].between(150, 180).all()
        assert added["t"].between(30, 90).all()
        assert {150.0, 165.0, 180.0} <= set(added["T"])

    def test_a_categorical_factor_is_set_at_a_level(self) -> None:
        factors = [Factor(name="Supplier", type="categorical", levels=["a", "b"]), *_factors("BC")]
        design = generate_design(factors, design_type="full_factorial", n_center_points=0, n_replicates=2)
        runs = design.design_actual[["Supplier", "B", "C"]]
        coded = runs.assign(Supplier=runs["Supplier"].map({"a": -1, "b": 1}))
        y = TrueProcess({"Intercept": 10, "Supplier": 2, "B": 3}, sigma=0.5).simulate(coded, random_state=3)
        step = recommend_next_step(factors, runs.assign(y=y.to_numpy()), "y", ranges_can_move=False)
        assert step["action"] == "confirm"
        assert step["runs"][0]["Supplier"] == "b"
        assert step["evidence"]["optimum"]["settings"]["Supplier"] == "b"


class TestBudget:
    def test_a_step_that_needs_more_runs_falls_back_to_confirming(self) -> None:
        factors = _factors("ABCDEFG")
        truth = TrueProcess({"Intercept": 50, "A": 6, "B": 5, "A:B": 4}, sigma=0.8)
        runs = _runs(factors, truth, 4, design_type="fractional_factorial", resolution=3, n_center_points=0)
        step = recommend_next_step(factors, runs, "y", budget=3)
        assert step["action"] == "confirm"
        assert step["reasons"][0].startswith("Fold the design over")

    def test_too_few_runs_left_to_confirm_stops(self, dsd_study: tuple) -> None:
        factors, runs = dsd_study
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False, budget=2)
        assert step["action"] == "stop"
        assert step["headline"] == "Stop: 2 run(s) are left, fewer than the next step needs."


class TestAlternatives:
    @pytest.mark.slow  # the D-optimal search it compares against
    def test_the_alternatives_count_runs_as_the_search_would_choose_them(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The alternatives skip the D-optimal search, most of a screening study's time, and count the same runs."""
        truth = TrueProcess({"Intercept": 50, "A": 5, "C": -4, "F": 3}, sigma=1)
        factors = _factors("ABCDEFG")
        runs = _runs(factors, truth, 3, design_type="plackett_burman", n_center_points=3)
        counted = recommend_next_step(factors, runs, "y")["alternatives"]
        search = next_step._d_optimal_runs
        monkeypatch.setattr(next_step, "_d_optimal_runs", lambda *args: search(*args[:-1], True))
        searched = recommend_next_step(factors, runs, "y")["alternatives"]
        assert counted == searched
        assert ("augment_to_rsm", 15) in [(a["action"], a["n_runs"]) for a in counted]


class TestBlocks:
    """A process that drifts between rounds: each round a block, its shift fitted and kept out of the effects."""

    def test_the_shift_between_rounds_is_fitted_as_a_block(self, drifted: tuple) -> None:
        factors, runs = drifted
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False, block="Round")
        assert step["evidence"]["n_blocks"] == 2
        assert step["evidence"]["active_terms"] == ["A", "B", "I(A ** 2)", "I(B ** 2)"]
        coded = step["evidence"]["optimum"]["coded"]
        assert coded["A"] == pytest.approx(0.15, abs=0.15)  # the true optimum is at A = 0.15, B = -0.17
        assert coded["B"] == pytest.approx(-0.17, abs=0.15)
        assert all(not c["term"].startswith("blk") for c in step["model"]["coefficients"])

    def test_without_the_blocks_the_shift_hides_the_effects(self, drifted: tuple) -> None:
        factors, runs = drifted
        blocked = recommend_next_step(factors, runs, "y", ranges_can_move=False, block="Round")
        ignored = recommend_next_step(factors, runs, "y", ranges_can_move=False)
        assert ignored["evidence"]["noise_sd"] > 3 * blocked["evidence"]["noise_sd"]

    def test_the_next_runs_are_predicted_at_the_latest_block(self, drifted: tuple) -> None:
        """The confirmation runs, made with the drift still there, agree: they are judged as the process is now."""
        factors, runs = drifted
        step = recommend_next_step(factors, runs, "y", ranges_can_move=False, block="Round")
        assert step["evidence"]["optimum"]["predicted"] == pytest.approx(60.27 + 8.0, abs=1.0)
        made = _made(step, CURVED, 4).assign(y=lambda d: d["y"] + 8.0)
        done = recommend_next_step(factors, runs, "y", ranges_can_move=False, block="Round", confirmation_runs=made)
        assert done["action"] == "stop"

    @pytest.mark.parametrize(
        "design",
        [
            {"design_type": "full_factorial"},  # judged by t-tests in the interactions model
            {"design_type": "fractional_factorial", "resolution": 5},  # by Lenth's method on the two-level runs
        ],
    )
    def test_centre_runs_in_a_block_of_their_own_do_not_show_the_shift_as_curvature(self, design: dict) -> None:
        """Corners in round 1, center runs in round 2: the shift between the rounds is not curvature (#998)."""
        factors = _factors("ABC" if design["design_type"] == "full_factorial" else "ABCDE")
        truth = TrueProcess({"Intercept": 50, "A": 5, "B": 3}, sigma=0.5)  # linear: no curvature at all
        corners = _runs(factors, truth, 1, n_center_points=0, **design).assign(Round=1)
        centre = pd.DataFrame(0.0, index=range(3), columns=[f.name for f in factors])
        centre = centre.assign(y=truth.simulate(centre, random_state=2).to_numpy(), Round=2)
        runs = pd.concat([corners, centre], ignore_index=True)

        # The center runs' column is a combination of the intercept and the blocks: no fit can tell the two apart
        blocks = np.column_stack([np.ones(len(runs)), runs["Round"].eq(2)])
        at_centre = (runs[[f.name for f in factors]] == 0).all(axis=1).to_numpy(dtype=float)
        assert np.linalg.matrix_rank(np.column_stack([blocks, at_centre])) == np.linalg.matrix_rank(blocks)

        shifted = [runs.assign(y=runs["y"] + shift * runs["Round"].eq(2)) for shift in (0.0, 8.0)]  # a new batch, say
        steps = [recommend_next_step(factors, r, "y", ranges_can_move=False, block="Round") for r in shifted]
        for step in steps:
            assert step["evidence"]["curvature"] == {"source": None, "significant": False, "terms": []}
            assert step["action"] == "confirm"
            assert any("share no block with a corner run" in reason for reason in step["reasons"])
        # A block's shift is a constant within the block, which its contrast absorbs: nothing the decision reads moves
        pd.testing.assert_frame_equal(pd.DataFrame(steps[1]["runs"]), pd.DataFrame(steps[0]["runs"]))
        assert steps[1]["model"]["judged"] == pytest.approx(steps[0]["model"]["judged"], nan_ok=True)

    def test_a_missing_block_column_is_refused(self, drifted: tuple) -> None:
        factors, runs = drifted
        with pytest.raises(ValueError, match="no block column"):
            recommend_next_step(factors, runs, "y", block="Lot")


class TestModelGiven:
    def test_the_given_model_is_used(self) -> None:
        factors = _factors("ABC")
        runs = _runs(factors, CURVED, 3, design_type="ccd", alpha="face_centered", n_center_points=4)
        step = recommend_next_step(factors, runs, "y", model_terms=["A", "B", "I(A ** 2)", "I(B ** 2)", "A:B"])
        assert step["model"]["judged_by"] == "t-tests in the model given"
        assert set(step["model"]["judged"]) == {"A", "B", "I(A ** 2)", "I(B ** 2)", "A:B"}


class TestInputs:
    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"goal": "target"}, "needs its target"),
            ({"goal": "target", "target": float("nan")}, "must be a finite number"),
            ({"goal": "best"}, "goal must be"),
            ({"n_confirmation_runs": 0}, "at least 1"),
            ({"history": ["fold"]}, "not actions"),
        ],
    )
    def test_bad_choices_are_refused(self, dsd_study: tuple, change: dict, message: str) -> None:
        factors, runs = dsd_study
        with pytest.raises(ValueError, match=message):
            recommend_next_step(factors, runs, "y", **change)

    def test_bad_factors_and_runs_are_refused(self, dsd_study: tuple) -> None:
        factors, runs = dsd_study
        with pytest.raises(ValueError, match="no column for the factor"):
            recommend_next_step(factors, runs.drop(columns="B"), "y")
        with pytest.raises(ValueError, match="no response column"):
            recommend_next_step(factors, runs, "z")
        with pytest.raises(ValueError, match="no response column None"):
            recommend_next_step(factors, runs, None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="At least two runs"):
            recommend_next_step(factors, runs.head(1), "y")
        with pytest.raises(ValueError, match="mixture component"):
            recommend_next_step([Factor(name="M", type="mixture", low=0, high=1)], runs, "y")
        three = Factor(name="S", type="categorical", levels=["a", "b", "c"])
        with pytest.raises(ValueError, match="at two levels"):
            recommend_next_step([three], runs.assign(S="a"), "y")
        with pytest.raises(ValueError, match="not among"):
            recommend_next_step([Factor(name="S", type="categorical", levels=["a", "b"])], runs.assign(S="c"), "y")

    def test_every_action_returned_is_one_of_the_actions(self, dsd_study: tuple) -> None:
        factors, runs = dsd_study
        assert recommend_next_step(factors, runs, "y")["action"] in ACTIONS


class TestThroughTheTool:
    def test_the_tool_returns_json_and_no_library_warnings(self, dsd_study: tuple) -> None:
        factors, runs = dsd_study
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = execute_tool_call(
                "recommend_next_step",
                {
                    "factors": [{"name": f.name, "low": f.low, "high": f.high} for f in factors],
                    "runs": runs.to_dict(orient="records"),
                    "response_column": "y",
                    "ranges_can_move": False,
                },
            )
        assert result["action"] == "confirm"
        assert "library_warnings" not in result
        json.dumps(result, allow_nan=False)

    def test_the_tool_reports_an_error(self, dsd_study: tuple) -> None:
        _, runs = dsd_study
        result = execute_tool_call(
            "recommend_next_step",
            {
                "factors": [{"name": "A", "low": -1, "high": 1}],
                "runs": runs.to_dict(orient="records"),
                "response_column": "nope",
            },
        )
        assert "no response column" in result["error"]

    def test_the_tool_takes_every_action_and_no_other(self, dsd_study: tuple) -> None:
        assert get_args(Action) == ACTIONS
        factors, runs = dsd_study
        result = execute_tool_call(
            "recommend_next_step",
            {
                "factors": [{"name": f.name, "low": f.low, "high": f.high} for f in factors],
                "runs": runs.to_dict(orient="records"),
                "response_column": "y",
                "history": ["add_runs_by_expected_improvement"],
            },
        )
        assert "error" not in result


def _follow(truth: TrueProcess, factors: list[Factor], runs: pd.DataFrame, *, seed: int, moves: bool) -> tuple:
    """Follow the recommendations round by round, as a user would; return the actions and the final settings."""
    history: list[str] = []
    confirmation = None
    rng = np.random.default_rng(seed + 1000)  # not the first runs' seed: a fold-over would repeat their noise
    names = [f.name for f in factors]
    for _ in range(10):
        step = recommend_next_step(
            factors, runs, "y", confirmation_runs=confirmation, ranges_can_move=moves, history=history
        )
        history.append(step["action"])
        if step["action"] in ("stop", "investigate"):
            break
        new = pd.DataFrame(step["runs"])[names].astype(float)
        new["y"] = truth.simulate(new, random_state=rng).to_numpy()
        if confirmation is not None:
            runs, confirmation = pd.concat([runs, confirmation], ignore_index=True), None
        if step["action"] == "confirm":
            confirmation = new
        elif step["action"] == "move_region":
            ys = new["y"].to_numpy()
            best = new.iloc[int(np.argmax(ys[: next((i for i in range(1, 4) if ys[i] < ys[i - 1]), 4)]))]
            factors = [Factor(name=n, low=best[n] - 1, high=best[n] + 1) for n in names]
            runs = _runs(factors, truth, int(rng.integers(1000)), design_type="full_factorial", n_center_points=3)
        else:
            runs = pd.concat([runs, new], ignore_index=True)
    settings = pd.DataFrame([step["evidence"]["optimum"]["settings"]])[names].astype(float)
    return history, float(truth.mean(settings)[0])


@pytest.mark.slow
class TestRoundByRound:
    """Following the recommendations from the first design to the last round reaches the optimum."""

    @pytest.mark.parametrize("seed", range(4))
    def test_an_interior_optimum_is_reached_through_a_response_surface(self, seed: int) -> None:
        factors = _factors("ABC")
        runs = _runs(factors, CURVED, seed, design_type="full_factorial", n_center_points=3)
        history, value = _follow(CURVED, factors, runs, seed=seed, moves=True)
        assert history[0] == "augment_to_rsm"
        assert history[-1] == "stop"
        assert value > 60.27 - 0.1 * CURVED.sigma  # the true maximum is 60.27, at A = 0.15, B = -0.17

    @pytest.mark.parametrize("seed", range(3))
    def test_an_optimum_outside_the_ranges_is_reached_by_moving(self, seed: int) -> None:
        truth = TrueProcess({"Intercept": 80, "A": 12, "B": -9, "I(A ** 2)": -3, "I(B ** 2)": -3}, sigma=1.0)
        factors = _factors("ABC")
        runs = _runs(factors, truth, seed, design_type="full_factorial", n_center_points=3)
        history, value = _follow(truth, factors, runs, seed=seed, moves=True)
        assert "move_region" in history
        assert history[-1] == "stop"
        assert value > 98.75 - 0.5 * truth.sigma  # the true maximum is 98.75, at A = 2, B = -1.5

    @pytest.mark.parametrize("seed", range(3))
    def test_curvature_in_one_of_eight_factors_is_found_and_confirmed(self, seed: int) -> None:
        truth = TestSquaresAliasedWithEachOther.CURVED_8
        factors = _factors("ABCDEFGH")
        runs = _runs(factors, truth, seed, design_type="fractional_factorial", resolution=4, n_center_points=3)
        history, value = _follow(truth, factors, runs, seed=seed, moves=False)
        assert history[-1] == "stop"
        assert value > 100.17 - 0.1 * truth.sigma  # the true maximum is 100.17, at A = 1/6, C = 0

    @pytest.mark.parametrize("seed", range(3))
    def test_an_aliased_interaction_is_resolved_before_the_optimum_is_confirmed(self, seed: int) -> None:
        truth = TrueProcess({"Intercept": 50, "A": 6, "B": 5, "A:B": 4}, sigma=0.8)
        factors = _factors("ABCDEFG")
        runs = _runs(factors, truth, seed, design_type="fractional_factorial", resolution=3, n_center_points=0)
        history, value = _follow(truth, factors, runs, seed=seed, moves=False)
        assert history == ["de_alias", "confirm", "stop"]
        assert value == pytest.approx(65.0)
