"""suggest_next_runs: the next runs from a Gaussian process of every run so far, by expected improvement (#1374).

The test surface is Branin's function, whose minimum is 0.398 at three places, inside the limit x1 + x2 <= 18. It is
not a quadratic, which is the case this method is for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import Factor, fit_gaussian_process, suggest_next_runs
from process_improve.experiments import expected_improvement as ei
from process_improve.experiments.region import DesignRegion
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call

FACTORS = [Factor(name="x1", low=-5.0, high=10.0), Factor(name="x2", low=0.0, high=15.0)]
REGION = DesignRegion(FACTORS, ["x1 + x2 <= 18"])


def branin(x1: pd.Series, x2: pd.Series) -> pd.Series:
    """Return Branin's function: three equal minima of 0.398."""
    return (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


def first_runs(n: int, seed: int) -> pd.DataFrame:
    """Return ``n`` runs drawn from the region, with Branin's output."""
    coded = REGION.sample(n, np.random.default_rng(seed))
    runs = pd.DataFrame({f.name: f.low + (coded[:, j] + 1) / 2 * (f.high - f.low) for j, f in enumerate(FACTORS)})
    return runs.assign(y=branin(runs["x1"], runs["x2"]))


def inside(runs: pd.DataFrame) -> bool:
    """Say whether every run keeps the limit and the factors' ranges."""
    ranged = all(runs[f.name].between(f.low - 1e-9, f.high + 1e-9).all() for f in FACTORS)
    return ranged and bool((runs["x1"] + runs["x2"] <= 18 + 1e-9).all())


@pytest.mark.slow
def test_fifteen_runs_one_at_a_time_find_the_minimum_inside_the_limit():
    runs = first_runs(10, seed=1)
    for i in range(15):
        found = suggest_next_runs(FACTORS, runs, "y", goal="minimize", region=REGION, noise=False, random_state=i)
        pick = found.runs[["x1", "x2"]]
        runs = pd.concat([runs, pick.assign(y=branin(pick["x1"], pick["x2"]))], ignore_index=True)
    assert runs["y"].min() == pytest.approx(0.398, abs=0.05)
    assert inside(runs)


def test_a_batch_s_runs_differ_from_each_other_and_from_the_runs_made_and_keep_the_limit():
    runs = first_runs(12, seed=5)
    found = suggest_next_runs(FACTORS, runs, "y", goal="minimize", region=REGION, n_runs=4, noise=False)
    batch = found.runs
    assert list(batch.columns) == ["x1", "x2", "predicted", "std_error", "expected_improvement"]
    assert len(batch) == 4
    assert inside(batch)
    every = pd.concat([runs[["x1", "x2"]], batch[["x1", "x2"]]]).to_numpy()
    gaps = np.linalg.norm(every[:, None, :] - every[None, :, :], axis=2) + np.eye(len(every)) * 1e9
    assert gaps[len(runs) :].min() > 0.05, "no run of the batch is on top of another run"
    assert (batch["expected_improvement"] >= 0).all()


def test_the_same_seed_gives_the_same_runs():
    runs = first_runs(12, seed=2)
    one, two = (suggest_next_runs(FACTORS, runs, "y", n_runs=2, random_state=7) for _ in range(2))
    pd.testing.assert_frame_equal(one.runs, two.runs)


def test_the_best_so_far_with_noise_is_the_best_predicted_mean_at_the_runs_made():
    runs = first_runs(12, seed=3)
    lucky = runs.assign(y=runs["y"] + np.random.default_rng(3).normal(0.0, 5.0, len(runs)))
    found = suggest_next_runs(FACTORS, pd.concat([lucky, lucky.iloc[:4]]), "y", goal="minimize", random_state=1)
    means = found.fit.predict(lucky[["x1", "x2"]])["predicted"]
    assert found.best == pytest.approx(means.min())
    results = pd.concat([lucky, lucky.iloc[:4]])["y"]
    spread = results.max() - results.min()
    assert found.improvement_ratio == pytest.approx(found.runs["expected_improvement"].iloc[0] / spread)


#: The same results with a constant added, and in other units.
_ORIGINS_AND_UNITS = [(0.0, 1.0), (1000.0, 1.0), (-7.0, 1.0), (0.0, 1000.0), (0.0, 7.0), (0.0, 0.1), (1000.0, 3.0)]


@pytest.mark.parametrize("noise", [True, False])
@pytest.mark.parametrize(
    ("goal", "target", "little"), [("minimize", None, True), ("maximize", None, False), ("target", 0.1, False)]
)
def test_a_constant_added_or_other_units_leave_the_ratio_and_the_verdict(goal, target, little, noise):
    """EX3-04: ten runs of a bowl, whose lowest is nearly found and whose highest is not, wherever its zero is.

    Over the size of the best, the ratio for the lowest was 0.98 as given and 0.0000025 with 1,000 added.
    """
    factors = [Factor(name=n, low=0.0, high=1.0) for n in "ab"]
    runs = pd.DataFrame(np.random.default_rng(3).uniform(size=(10, 2)), columns=["a", "b"])
    y = (runs["a"] - 0.3) ** 2 + (runs["b"] - 0.6) ** 2
    ratios = []
    for add, times in _ORIGINS_AND_UNITS:
        sought = None if target is None else times * target + add
        found = suggest_next_runs(
            factors, runs.assign(y=times * y + add), "y", goal=goal, target=sought, noise=noise, random_state=42
        )
        ratios.append(found.improvement_ratio)
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-4)
    assert [ratio < 0.01 for ratio in ratios] == [little] * len(ratios)


@pytest.mark.parametrize(("add", "times"), _ORIGINS_AND_UNITS)
def test_with_the_best_on_the_target_to_rounding_the_ratio_is_over_the_range(add, times):
    """The run at 0.3 is on the target; in other units it misses it by rounding error, which is no distance."""
    runs = pd.DataFrame({"x": [0.0, 0.3, 0.6, 1.0]}).assign(y=lambda d: times * d["x"] + add)
    target = add + 0.3 * times * (1 + 1e-13)
    found = suggest_next_runs(
        [Factor(name="x", low=0.0, high=1.0)], runs, "y", goal="target", target=target, noise=False
    )
    assert found.improvement_ratio == pytest.approx(found.runs["expected_improvement"].iloc[0] / times)
    assert found.improvement_ratio < 0.01


def test_a_maximum_is_sought_by_default():
    factors = [Factor(name="x", low=0.0, high=1.0)]
    runs = pd.DataFrame({"x": [0.0, 0.3, 0.6, 1.0]}).assign(y=lambda d: np.sin(3 * d["x"]))
    up = suggest_next_runs(factors, runs, "y", noise=False).runs["x"].iloc[0]
    down = suggest_next_runs(factors, runs, "y", goal="minimize", noise=False).runs["x"].iloc[0]
    assert 0.3 < up < 0.7, "sin(3x) is largest at 0.52"
    assert down < 0.2, "and smallest at the foot of the range, sin(0) = 0"


def test_a_believed_run_joins_the_model_with_its_parameters_kept():
    runs = first_runs(10, seed=4)
    fit = fit_gaussian_process(runs, "y", ["x1", "x2"])
    point = pd.DataFrame({"x1": [2.0], "x2": [3.0]})
    grown = fit.with_runs(point, np.array([1.5]))
    np.testing.assert_array_equal(grown.theta, fit.theta)
    assert len(grown.runs) == len(runs) + 1
    assert grown.predict(point)["predicted"].iloc[0] == pytest.approx(1.5, abs=1e-6), "it passes through the run"
    np.testing.assert_allclose(grown.predict(runs[["x1", "x2"]])["predicted"], runs["y"], atol=1e-6)


def test_where_the_region_allows_no_setting_near_the_best_the_first_draw_s_best_stands(monkeypatch):
    """Each round searches near the best among the settings the region allows; where it allows none, nothing moves."""
    runs = first_runs(10, seed=5)
    fit = fit_gaussian_process(runs, "y", ["x1", "x2"])
    region = DesignRegion(FACTORS, ["x1 + x2 <= 18"])
    drawn = region.sample_frame(64, np.random.default_rng(0))
    monkeypatch.setattr(region, "sample_frame", lambda n, rng: drawn)  # noqa: ARG005 - the region's own signature
    monkeypatch.setattr(region, "feasible", lambda coded: np.zeros(len(coded), dtype=bool))
    score = ei._Score(fit, ei._Limits({}, {}), float(runs["y"].min()), ei._Aim("minimize"))
    setting, gain = ei._best_setting(score, FACTORS, region, np.random.default_rng(1), None)
    gains = score(ei._actual(drawn, FACTORS))
    assert gain == pytest.approx(gains.max())
    best = drawn.iloc[[int(np.argmax(gains))]].reset_index(drop=True)
    pd.testing.assert_frame_equal(setting, ei._actual(best, FACTORS))


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"factors": []}, "takes one or more factors"),
        ({"goal": "middle"}, "goal='middle' is not one of"),
        ({"goal": "target"}, "goal='target' with target=None: give a finite target"),
        ({"goal": "maximize", "target": 5.0}, "goal='maximize' with target=5.0"),
        ({"goal": "target", "target": float("inf")}, "goal='target' with target=inf"),
        ({"response": "z"}, "The runs have no column 'z'"),
        ({"n_runs": 0}, "propose 1 to 50 runs"),
        ({"factors": [Factor(name="predicted", low=0.0, high=1.0)]}, "may not be named 'predicted'"),
        ({"setting_step": [1.0]}, "setting_step maps a numeric factor"),
        ({"setting_step": {"x3": 1.0}}, "'x3' is not a numeric factor"),
        ({"setting_step": {"x1": 0.0}}, "give a positive number up to the factor's range"),
        ({"setting_step": {"x1": 15.5}}, "give a positive number up to the factor's range"),
        ({"setting_step": {"x1": float("nan")}}, "give a positive number up to the factor's range"),
        ({"setting_step": {"x1": True}}, "give a positive number up to the factor's range"),
    ],
)
def test_what_it_cannot_work_with_is_refused_in_a_sentence(change, refusal):
    asked = {"factors": FACTORS, "runs": first_runs(8, seed=1), "response": "y", **change}
    with pytest.raises(ValueError, match=refusal):
        suggest_next_runs(**asked)


@pytest.mark.parametrize(("mean", "spread", "least", "target"), [(4.0, 1.5, 2.0, 5.0), (9.0, 0.5, 1.0, 5.0)])
def test_the_expected_improvement_towards_a_target_is_the_average_of_the_closer_draws(mean, spread, least, target):
    """E[max(d - |Y - t|, 0)], worked over the band, is what a million normal draws average to (#1374)."""
    worked = ei._Aim("target", target).improvement(np.array([mean]), np.array([spread]), least)[0]
    draws = np.random.default_rng(0).normal(mean, spread, 1_000_000)
    assert worked == pytest.approx(np.maximum(least - np.abs(draws - target), 0.0).mean(), abs=2e-3)


def test_a_target_is_sought_between_runs_that_miss_it_on_either_side():
    """Runs of y = x at 0, 2, 8 and 10 miss a target of 5: the next run goes between them, near x = 5 (#1374)."""
    factors = [Factor(name="x", low=0.0, high=10.0)]
    runs = pd.DataFrame({"x": [0.0, 2.0, 8.0, 10.0]}).assign(y=lambda d: d["x"])
    found = suggest_next_runs(factors, runs, "y", goal="target", target=5.0, noise=False)
    assert 3.0 < found.runs["x"].iloc[0] < 7.0
    assert found.best == pytest.approx(2.0), "the first output closest to the target, 3 away (8 is as close)"
    assert found.improvement_ratio == pytest.approx(found.runs["expected_improvement"].iloc[0] / 3.0)


# --------------------------------------------------------------------------- other responses held inside limits
X_ONLY = [Factor(name="x", low=0.0, high=1.0)]


def costed(xs: list[float]) -> pd.DataFrame:
    """Return runs of y = sin(3x), largest at x = 0.52, and a second response, cost = x."""
    return pd.DataFrame({"x": xs}).assign(y=lambda d: np.sin(3 * d["x"]), cost=lambda d: d["x"])


def test_a_limit_on_another_response_keeps_the_next_run_where_it_is_likely_met():
    """sin(3x) is largest at 0.52, but cost <= 0.4 holds the run below it; the best so far is the run at 0.4 (#1374)."""
    runs = costed([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    free = suggest_next_runs(X_ONLY, runs, "y", noise=False).runs
    held = suggest_next_runs(X_ONLY, runs, "y", noise=False, response_limits={"cost": (None, 0.4)})
    assert free["x"].iloc[0] > 0.45
    assert held.runs["x"].iloc[0] < 0.43
    assert held.best == pytest.approx(np.sin(1.2)), "the run at 0.6 has the larger output, and breaks the limit"
    assert list(held.runs.columns) == ["x", "predicted", "std_error", "expected_improvement", "cost", "within_limits"]
    assert held.runs["cost"].iloc[0] == pytest.approx(held.runs["x"].iloc[0], abs=1e-3)
    assert 0.0 < held.runs["within_limits"].iloc[0] <= 1.0


def test_until_a_run_meets_the_limits_the_next_is_where_meeting_them_is_most_likely():
    """No run reaches cost >= 0.7: there is no best to improve on, and the run goes past the runs made (#1374)."""
    found = suggest_next_runs(X_ONLY, costed([0.0, 0.2, 0.4]), "y", noise=False, response_limits={"cost": (0.7, None)})
    limited = fit_gaussian_process(costed([0.0, 0.2, 0.4])[["x", "cost"]], "cost", ["x"])
    grid = limited.predict(pd.DataFrame({"x": np.linspace(0, 1, 201)}))
    likeliest = stats.norm.sf((0.7 - grid["predicted"]) / grid["std_error"]).max()
    assert found.runs["x"].iloc[0] > 0.6
    assert found.runs["within_limits"].iloc[0] == pytest.approx(likeliest, abs=0.01)
    assert np.isnan(found.best)
    assert np.isnan(found.improvement_ratio)
    assert np.isnan(found.runs["expected_improvement"].iloc[0])


def test_in_a_batch_a_believed_run_inside_the_limits_becomes_the_best_to_improve_on():
    """The first run of the batch is where the limit is likely met; the runs after it are judged by improvement too."""
    found = suggest_next_runs(
        X_ONLY, costed([0.0, 0.2, 0.4]), "y", noise=False, n_runs=3, response_limits={"cost": (0.7, None)}
    )
    assert np.isnan(found.runs["expected_improvement"].iloc[0])
    assert found.runs["expected_improvement"].iloc[1:].notna().all()
    assert (found.runs["within_limits"] > 0.5).all()


@pytest.mark.parametrize("beyond", [1.01, 1.05])
def test_a_limit_far_beyond_the_runs_is_sought_the_same_from_either_side(beyond):
    """The limits x >= beyond and -x <= -beyond are one: both send the run to the top of the range."""
    runs = costed([0.0, 0.1, 0.2, 0.3, 0.4]).assign(down=lambda d: -d["x"])
    up = suggest_next_runs(X_ONLY, runs, "y", noise=False, response_limits={"cost": (beyond, None)}).runs
    down = suggest_next_runs(X_ONLY, runs, "y", noise=False, response_limits={"down": (None, -beyond)}).runs
    assert up["x"].iloc[0] == pytest.approx(1.0, abs=1e-3)
    assert down["x"].iloc[0] == pytest.approx(up["x"].iloc[0])
    assert up["within_limits"].iloc[0] == pytest.approx(down["within_limits"].iloc[0])
    assert 0.0 < up["within_limits"].iloc[0] < 1e-10


def test_with_a_noise_term_a_run_meets_the_limits_by_its_predicted_means():
    runs = pd.concat([costed([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])] * 2, ignore_index=True)
    found = suggest_next_runs(X_ONLY, runs, "y", response_limits={"cost": (None, 0.5)})
    met = runs["x"] <= 0.5  # cost = x is fitted closely, so its predicted means sit on the same side of 0.5
    assert found.best == pytest.approx(found.fit.predict(runs.loc[met, ["x"]])["predicted"].max())


@pytest.mark.parametrize(
    ("limits", "refusal"),
    [
        ({"y": (0.0, None)}, "response_limits names 'y': name another response"),
        ({"x": (0.0, None)}, "response_limits names 'x'"),
        ({"purity": (0.0, None)}, "response_limits names 'purity'"),
        ({"predicted": (0.0, None)}, "response_limits names 'predicted'"),
        ({"cost": (None, None)}, r"response_limits\['cost'\] = \(None, None\): give \(low, high\)"),
        ({"cost": (0.6, 0.2)}, r"response_limits\['cost'\] = \(0.6, 0.2\)"),
        ({"cost": (float("inf"), None)}, "finite numbers with low below high"),
        ({"cost": ("low", 1.0)}, "finite numbers with low below high"),
        ({"cost": (True, 1.0)}, "finite numbers with low below high"),
        ({"cost": 0.4}, r"response_limits\['cost'\] = 0.4"),
        ({"cost": (0.0, 0.5, 1.0)}, "finite numbers with low below high"),
        ({"cost": (10**400, None)}, "finite numbers with low below high"),
        ({1: (0.0, None)}, "response_limits names 1"),
        ([("cost", (0.0, None))], "response_limits maps each limited response"),
        ({"flat": (0.0, None)}, r"response_limits\['flat'\]: its column needs a number at every run, and must vary"),
        ({"gap": (0.0, None)}, r"response_limits\['gap'\]: its column needs a number at every run"),
    ],
)
def test_response_limits_it_cannot_work_with_are_refused_in_a_sentence(limits, refusal):
    runs = costed([0.0, 0.5, 1.0]).assign(predicted=0.0, flat=99.0, gap=[1.0, np.nan, 2.0])
    runs[1] = runs["x"]
    with pytest.raises(ValueError, match=refusal):
        suggest_next_runs(X_ONLY, runs, "y", response_limits=limits)


# --------------------------------------------------------------------------- the tool an agent calls
def _tool_input(**change: object) -> dict:
    """Return the tool's input for twelve of Branin's runs, the factors as an agent gives them."""
    runs = first_runs(12, seed=6).round(4)
    factors = [{"name": f.name, "low": f.low, "high": f.high} for f in FACTORS]
    return {"factors": factors, "runs": runs.to_dict("records"), "response_column": "y", "goal": "minimize", **change}


def test_the_tool_proposes_a_batch_inside_the_limit_with_why_each_run_is_there():
    found = execute_tool_call("suggest_next_runs", _tool_input(n_runs=3, constraints=["x1 + x2 <= 18"]))
    assert inside(pd.DataFrame(found["runs"]))
    assert len(found["runs"]) == 3
    assert set(found["runs"][0]) == {"x1", "x2", "predicted", "std_error", "expected_improvement"}
    assert set(found["theta"]) == {"x1", "x2"}
    assert found["little_to_gain"] is (found["improvement_ratio"] < 0.01)


@pytest.mark.parametrize("add", [0.0, 1000.0])
def test_the_tool_says_when_little_is_left_to_gain(add):
    """A bowl with a run at its foot: confirmation runs at the best settings are the next step, wherever its zero is."""
    bowl = pd.DataFrame([*_tool_input()["runs"], {"x1": 2.5, "x2": 7.5}])
    bowl["y"] = add + ((bowl["x1"] - 2.5) ** 2 + (bowl["x2"] - 7.5) ** 2) / 100
    found = execute_tool_call("suggest_next_runs", _tool_input(runs=bowl.to_dict("records"), noise=False))
    assert found["improvement_ratio"] < 0.01
    assert found["little_to_gain"] is True


@pytest.mark.parametrize("add", [0.0, 1000.0])
def test_the_tool_goes_on_while_a_tenth_of_the_range_is_left_to_gain(add):
    """The largest of a slope lies past the runs. With 1,000 added the tool said to stop (EX3-04)."""
    slope = pd.DataFrame({"x1": [-5.0, -2.0, 1.0, 4.0], "x2": [3.0, 9.0, 0.0, 12.0]})
    slope["y"] = add + 0.01 * slope["x1"]
    asked = _tool_input(runs=slope.to_dict("records"), noise=False, goal="maximize")
    found = execute_tool_call("suggest_next_runs", asked)
    assert found["improvement_ratio"] > 0.1
    assert found["little_to_gain"] is False


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"runs": [{"x1": 0.0, "x2": 0.0, "y": float(i)} for i in range(201)]}, "the model takes at most 200"),
        ({"constraints": ["x1 + x2 <= -100"]}, "the constraints may leave no feasible settings"),
    ],
    ids=["too-many-runs", "no-room"],
)
def test_the_tool_answers_what_it_cannot_do_in_a_sentence(change, refusal):
    assert refusal in execute_tool_call("suggest_next_runs", _tool_input(**change))["error"]


def test_the_tool_holds_another_response_inside_its_limits():
    """response_limits reaches the function; while no run meets them the best and the ratio are null (#1374)."""
    runs = _tool_input()["runs"]
    found = execute_tool_call(
        "suggest_next_runs",
        _tool_input(runs=[{**r, "cost": r["x1"]} for r in runs], response_limits={"cost": [None, 0]}),
    )
    assert found["runs"][0]["cost"] <= 1.0
    assert 0.0 < found["runs"][0]["within_limits"] <= 1.0
    never = execute_tool_call(
        "suggest_next_runs",
        _tool_input(runs=[{**r, "cost": 1.0 + r["x1"] ** 2} for r in runs], response_limits={"cost": [None, 0]}),
    )
    assert never["best"] is None
    assert never["improvement_ratio"] is None
    assert never["little_to_gain"] is False


def test_the_tool_takes_a_limit_as_a_list_of_two_and_three_limits_at_most():
    """A pair is a list of two (no tuple schema), and a fourth limit is refused before any model is fitted."""
    from process_improve.experiments._tools.suggest_next_runs import SuggestNextRunsInput

    assert "prefixItems" not in str(SuggestNextRunsInput.model_json_schema())
    limits = {name: [None, 0] for name in ("a", "b", "c", "d")}
    with pytest.raises(ToolInputInvalidError, match="at most 3 items"):
        execute_tool_call("suggest_next_runs", _tool_input(response_limits=limits))


def test_the_tool_seeks_a_target_and_refuses_one_without_its_value():
    """goal='target' takes its value as `target`; without one the tool answers with the refusal (#1374)."""
    found = execute_tool_call("suggest_next_runs", _tool_input(goal="target", target=20.0))
    assert inside(pd.DataFrame(found["runs"]))
    refused = execute_tool_call("suggest_next_runs", _tool_input(goal="target"))
    assert refused["error"].startswith("goal='target' with target=None")


# ---------------------------------------------------------------------------
# Categorical factors and blends (#1374 N5)
# ---------------------------------------------------------------------------

_CATALYST = [Factor(name="x", low=0, high=1), Factor(name="catalyst", type="categorical", levels=["a", "b", "c"])]


def _catalyst_runs() -> pd.DataFrame:
    """Twelve runs of (x - 0.3)^2 plus each catalyst's offset; catalyst b, the lowest, is best."""
    x = np.random.default_rng(0).uniform(0, 1, 12)
    level = np.array(["a", "b", "c"] * 4)
    return pd.DataFrame({"x": x, "catalyst": level}).assign(
        y=(x - 0.3) ** 2 + np.array([{"a": 0.5, "b": 0.0, "c": 0.4}[v] for v in level])
    )


def test_a_categorical_factor_s_best_level_is_proposed():
    found = suggest_next_runs(_CATALYST, _catalyst_runs(), "y", goal="minimize", n_runs=2, random_state=1)
    assert found.runs["catalyst"].tolist() == ["b", "b"]
    assert found.runs["x"].iloc[0] == pytest.approx(0.3, abs=0.03)
    assert found.fit.levels == {"catalyst": ("a", "b", "c")}


def test_levels_that_are_numbers_are_categorical():
    numbered = [_CATALYST[0], Factor(name="catalyst", type="categorical", levels=[1, 2, 3])]
    runs = _catalyst_runs().replace({"catalyst": {"a": 1, "b": 2, "c": 3}})
    found = suggest_next_runs(numbered, runs, "y", goal="minimize", random_state=1)
    assert found.runs["catalyst"].iloc[0] == 2
    assert found.fit.levels == {"catalyst": (1, 2, 3)}


def test_a_run_s_level_is_matched_to_the_factor_s_levels_as_text():
    """Runs that hold 1, 2, 3 for the levels "1", "2", "3" are at those levels, not at three others (#1728)."""
    written = [_CATALYST[0], Factor(name="catalyst", type="categorical", levels=["1", "2", "3"])]
    runs = _catalyst_runs().replace({"catalyst": {"a": "1", "b": "2", "c": "3"}})
    found = suggest_next_runs(written, runs.assign(catalyst=runs["catalyst"].astype(int)), "y", random_state=1)
    same = suggest_next_runs(written, runs, "y", random_state=1)
    assert found.fit.levels == same.fit.levels == {"catalyst": ("1", "2", "3")}
    pd.testing.assert_frame_equal(found.runs, same.runs)
    with pytest.raises(ValueError, match=r"\['4'\] for 'catalyst', which are not among its levels"):
        suggest_next_runs(written, runs.assign(catalyst=["4", *runs["catalyst"][1:]]), "y")


def test_a_level_s_limits_hold_while_the_settings_move():
    """Catalyst b is allowed only from x = 0.6, so the best run is b at 0.6, inside its limit."""
    region = DesignRegion(_CATALYST, ["not (catalyst == 'b' and x < 0.6)"])
    runs = _catalyst_runs().loc[lambda d: ~((d["catalyst"] == "b") & (d["x"] < 0.6))].reset_index(drop=True)
    found = suggest_next_runs(_CATALYST, runs, "y", goal="minimize", region=region, random_state=1)
    assert found.runs["catalyst"].iloc[0] == "b"
    assert 0.6 <= found.runs["x"].iloc[0] < 0.65


def test_a_blend_is_proposed_as_proportions_that_sum_to_one():
    components = [Factor(name=name, type="mixture", low=0, high=1) for name in "ABC"]
    best = np.array([0.5, 0.3, 0.2])
    blends = np.random.default_rng(0).dirichlet(np.ones(3), 12)
    runs = pd.DataFrame(blends, columns=list("ABC")).assign(y=-((blends - best) ** 2).sum(axis=1))
    found = suggest_next_runs(components, runs, "y", n_runs=2, random_state=1)
    proposed = found.runs[list("ABC")].to_numpy()
    assert proposed.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-12)
    assert (proposed >= 0).all()
    assert proposed[0] == pytest.approx(best, abs=0.02)


_BATCH = [
    Factor(name="A", type="categorical", levels=["a1", "a2"]),
    Factor(name="B", type="categorical", levels=["b1", "b2", "b3"]),
]
_SETTINGS = [("a1", "b1"), ("a1", "b2"), ("a1", "b3"), ("a2", "b1"), ("a2", "b2"), ("a2", "b3")]


def _made(n: int) -> pd.DataFrame:
    """Return the first ``n`` of the six settings of A and B, with an output for each."""
    return pd.DataFrame(_SETTINGS[:n], columns=["A", "B"]).assign(y=[3.0, 5.0, 4.0, 6.0, 2.0, 7.5][:n])


def test_without_noise_a_batch_stops_before_it_repeats_a_run():
    """Two of the six settings are left: a third run would repeat one whose output is known (#1374)."""
    found = suggest_next_runs(_BATCH, _made(4), "y", n_runs=3, noise=False)
    proposed = list(found.runs[["A", "B"]].itertuples(index=False, name=None))
    assert sorted(proposed) == [("a2", "b2"), ("a2", "b3")]
    assert (found.runs["expected_improvement"] > 0.01).all()


def test_without_noise_no_run_is_proposed_once_every_setting_is_run():
    with pytest.raises(ValueError, match="no run is left to propose"):
        suggest_next_runs(_BATCH, _made(6), "y", noise=False)
    found = execute_tool_call(
        "suggest_next_runs",
        {
            "factors": [f.model_dump() for f in _BATCH],
            "runs": _made(6).to_dict("records"),
            "response_column": "y",
            "noise": False,
        },
    )
    assert "no run is left to propose" in found["error"]


def test_without_noise_the_last_setting_left_is_proposed_however_little_it_gains():
    """One setting is left, of an expected improvement near 0: a repeat of the best run scores more, and is not run."""
    runs = _made(5).assign(y=[10.0, 9.0, 0.0, 9.5, 8.5])
    found = suggest_next_runs(_BATCH, runs, "y", n_runs=2, noise=False)
    assert list(found.runs[["A", "B"]].itertuples(index=False, name=None)) == [("a2", "b3")]


def test_without_noise_a_best_run_on_a_bound_is_not_run_again():
    """The best run is at the upper bound: the run proposed is new, with little to gain, not an error."""
    runs = pd.DataFrame({"x": np.linspace(0, 1, 5)}).assign(y=lambda d: d["x"])
    found = suggest_next_runs([Factor(name="x", low=0, high=1)], runs, "y", noise=False)
    assert not np.isclose(found.runs["x"], runs["x"]).any()
    assert found.improvement_ratio < 0.01


def test_with_noise_a_batch_may_repeat_a_run():
    """With a noise term a repeat is a replicate, which narrows the mean there."""
    assert len(suggest_next_runs(_BATCH, _made(4), "y", n_runs=3).runs) == 3


def test_the_tool_takes_a_categorical_factor():
    runs = _catalyst_runs().round(4)
    factors = [
        {"name": "x", "low": 0, "high": 1},
        {"name": "catalyst", "type": "categorical", "levels": ["a", "b", "c"]},
    ]
    found = execute_tool_call(
        "suggest_next_runs",
        {"factors": factors, "runs": runs.to_dict("records"), "response_column": "y", "goal": "minimize"},
    )
    assert found["runs"][0]["catalyst"] == "b"
    assert set(found["theta"]) == {"x", "catalyst"}


def _apart(points: pd.DataFrame, others: pd.DataFrame, step: dict[str, float]) -> bool:
    """Say whether every point differs from every other row by a step or more in some factor."""
    gaps = np.stack([np.abs(points[n].to_numpy()[:, None] - others[n].to_numpy()[None, :]) for n in step], axis=2)
    apart = (gaps >= np.array(list(step.values()))).any(axis=2)
    if points is others:
        apart |= np.eye(len(points), dtype=bool)
    return bool(apart.all())


STEP = {"x1": 1.5, "x2": 1.5}


def test_with_a_plant_s_steps_no_two_runs_of_a_batch_are_one_setting():
    """A batch believed at its predictions packs its runs close together; each step keeps them apart (#1374)."""
    runs = first_runs(12, seed=5)
    packed = suggest_next_runs(FACTORS, runs, "y", goal="minimize", region=REGION, n_runs=6).runs
    assert not _apart(packed, packed, STEP), "without steps, two runs of the batch are within a step"
    found = suggest_next_runs(FACTORS, runs, "y", goal="minimize", region=REGION, n_runs=6, setting_step=STEP)
    assert len(found.runs) == 6
    assert _apart(found.runs, found.runs, STEP)
    assert inside(found.runs)
    assert found.runs.iloc[0].equals(packed.iloc[0]), "the first run is the same: it has no run of the batch to be near"


def test_without_noise_a_step_keeps_a_run_off_the_runs_made():
    """The best setting is 0.024 from a run made: a step of 0.1 says the plant cannot set the two apart."""
    runs = pd.DataFrame({"x": [0.0, 0.3, 0.5, 0.56, 0.7, 1.0]}).assign(y=lambda d: np.sin(3 * d["x"]))
    factors = [Factor(name="x", low=0, high=1)]
    near = suggest_next_runs(factors, runs, "y", noise=False).runs
    assert not _apart(near, runs, {"x": 0.1})
    assert _apart(suggest_next_runs(factors, runs, "y", noise=False, setting_step={"x": 0.1}).runs, runs, {"x": 0.1})


def test_no_steps_given_is_no_step():
    """An empty mapping, as an agent may send, keeps every result: with noise, a batch may still repeat a run."""
    assert suggest_next_runs(_BATCH, _made(4), "y", n_runs=3, setting_step={}).runs.equals(
        suggest_next_runs(_BATCH, _made(4), "y", n_runs=3).runs
    )


def test_a_step_is_held_to_the_range_of_a_factor_whose_high_is_zero():
    factors = [Factor(name="x", low=-1, high=0)]
    runs = pd.DataFrame({"x": [-1.0, -0.5, 0.0]}).assign(y=[1.0, 2.0, 1.5])
    with pytest.raises(ValueError, match="up to the factor's range"):
        suggest_next_runs(factors, runs, "y", setting_step={"x": 1.5})


def test_a_batch_stops_short_once_no_setting_is_a_step_from_every_run_of_it():
    """Steps of half the range leave room for three runs at most: 0, 0.5 and 1."""
    runs = pd.DataFrame({"x": [0.1, 0.4, 0.6, 0.9]}).assign(y=lambda d: np.sin(3 * d["x"]))
    found = suggest_next_runs([Factor(name="x", low=0, high=1)], runs, "y", n_runs=5, setting_step={"x": 0.5})
    assert 1 <= len(found.runs) <= 3
    assert _apart(found.runs, found.runs, {"x": 0.5})


def test_the_tool_takes_the_plant_s_steps():
    asked = _tool_input(n_runs=6, setting_step=STEP, constraints=["x1 + x2 <= 18"])
    proposed = pd.DataFrame(execute_tool_call("suggest_next_runs", asked)["runs"])
    runs = pd.DataFrame(asked["runs"])
    stepped = suggest_next_runs(FACTORS, runs, "y", goal="minimize", region=REGION, n_runs=6, setting_step=STEP)
    packed = suggest_next_runs(FACTORS, runs, "y", goal="minimize", region=REGION, n_runs=6)
    assert np.allclose(proposed[["x1", "x2"]], stepped.runs[["x1", "x2"]]), "the steps reach the function"
    assert not _apart(packed.runs, packed.runs, STEP)
    refused = execute_tool_call("suggest_next_runs", _tool_input(setting_step={"x9": 1.0}))
    assert "'x9' is not a numeric factor" in refused["error"]
