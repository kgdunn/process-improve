"""The power of a test in a split-plot design is that of a test against its own error, on its own degrees of freedom.

It was worked out on the residual degrees of freedom of the runs, as if every factor were set anew for each run: for a
whole-plot factor that gave about twice the power the experiment has.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import analyze_experiment, compare_designs, evaluate_design
from process_improve.experiments._analyses.split_plot import fit_crossed_reml, fit_reml
from process_improve.experiments._planned_error import PlannedError, SharedRuns, combined_df
from process_improve.experiments.visualization.plots.registry import create_plot


def _split_plot(plots: int = 4) -> pd.DataFrame:
    """Return whole plots at W = -1 and +1 in turn, with a 2^2 in A and B inside each."""
    rows = [(plot, (-1) ** (plot + 1), a, b) for plot in range(plots) for a, b in product((-1, 1), repeat=2)]
    return pd.DataFrame(rows, columns=["WholePlot", "W", "A", "B"])


def _power(coefficient: float, variance: float, df: float, alpha: float = 0.05) -> float:
    """Return the power of a t-test squared, from scipy's noncentral F."""
    return float(stats.ncf.sf(stats.f.ppf(1 - alpha, 1, df), 1, df, coefficient**2 / variance))


def _matrix(runs: pd.DataFrame, *columns: str) -> np.ndarray:
    return np.column_stack([np.ones(len(runs)), runs[list(columns)].to_numpy(dtype=float)])


def _planned(matrix: np.ndarray, groups: dict, own: np.ndarray | None = None) -> PlannedError:
    return PlannedError(SharedRuns(len(matrix), groups), matrix, own)


# --------------------------------------------------------------------------- a balanced split-plot design
def test_each_factor_is_tested_on_the_degrees_of_freedom_of_its_own_stratum() -> None:
    """Four whole plots leave 2 for W, and the 16 runs 10 for A and B; it was 12 for all three."""
    asked = {"metric": "power", "effect_size": 1.0, "random_effects": {"WholePlot": 1.0}}
    found = evaluate_design(_split_plot(), model="main_effects", **asked)["power"]
    assert found["W"] == pytest.approx(_power(1, 1 / 4 + 1 / 16, 2))
    assert found["W"] == pytest.approx(0.187, abs=5e-4)
    assert [found["A"], found["B"]] == pytest.approx([_power(1, 1 / 16, 10)] * 2)


def test_the_power_of_the_whole_plot_factor_is_how_often_the_f_test_between_whole_plots_finds_it() -> None:
    """In 20,000 experiments, with the mean of each whole plot: 19% of them, where 38% was stated."""
    rng, draws = np.random.default_rng(6), 20_000
    means = np.array([-1, 1, -1, 1]) + rng.normal(scale=np.sqrt(1 + 1 / 4), size=(draws, 4))
    low, high = means[:, [0, 2]], means[:, [1, 3]]
    between = (high.mean(axis=1) - low.mean(axis=1)) ** 2
    within = (low.var(axis=1, ddof=1) + high.var(axis=1, ddof=1)) / 2
    found = int(np.sum(between / within > stats.f.ppf(0.95, 1, 2)))
    asked = {"metric": "power", "effect_size": 1.0, "random_effects": {"WholePlot": 1.0}}
    stated = evaluate_design(_split_plot(), model="main_effects", **asked)["power"]["W"]
    assert stats.binomtest(found, draws, stated).pvalue > 1e-3


@pytest.mark.slow
def test_the_reml_analysis_finds_it_somewhat_less_often_with_four_whole_plots() -> None:
    """The documentation says 15 of 100: its fit often puts the whole-plot variance at zero."""
    runs, rng, draws = _split_plot(), np.random.default_rng(6), 300
    found = 0
    for _ in range(draws):
        plots = rng.normal(size=4)
        y = runs["W"] + plots[runs["WholePlot"]] + rng.normal(size=16)
        result = analyze_experiment(
            runs.assign(y=y), response_column="y", model="W + A + B", analysis_type="split_plot", whole_plot="WholePlot"
        )
        [row] = [c for c in result["split_plot"]["coefficients"] if c["term"] == "W"]
        found += row["p_value"] < 0.05
    assert stats.binomtest(found, draws, 0.15).pvalue > 1e-3
    assert stats.binomtest(found, draws, 0.377).pvalue < 1e-6


def test_a_comparison_of_designs_has_the_same_power() -> None:
    runs = _split_plot()
    runs.attrs["whole_plot_variance_ratio"] = 1.0
    values = compare_designs({"runs": runs}, model="main_effects").values["runs [n=16]"]
    assert values["power_main"] == pytest.approx(_power(1, 1 / 4 + 1 / 16, 2)), "that of W, the least of the three"
    assert values["residual_df"] == 12, "of the runs"


def test_a_factor_that_uses_up_the_whole_plots_has_no_power_and_a_note() -> None:
    """Two whole plots, one at each setting of W: nothing shows how much whole plots differ by themselves."""
    asked = {"metric": "power", "random_effects": {"WholePlot": 1.0}}
    found = evaluate_design(_split_plot(2), model="main_effects", effect_size=1.0, **asked)
    assert found["power"]["W"] is None
    assert found["power"]["A"] == pytest.approx(_power(1, 1 / 8, 4))
    assert "W: no power, as the model leaves no degrees of freedom for the error" in str(found["notes"])
    curves = evaluate_design(_split_plot(2), model="main_effects", **asked)["power_curves"]
    assert {point["power"] for point in curves["W"]} == {None}
    runs = _split_plot(2)
    runs.attrs["whole_plot_variance_ratio"] = 1.0
    compared = compare_designs({"runs": runs}, model="main_effects")
    assert compared.values["runs [n=8]"]["power_main"] is None
    assert any("W: no power" in note for note in compared.notes["runs [n=8]"])


def test_a_known_sigma_needs_no_degrees_of_freedom() -> None:
    asked = {"metric": "power", "effect_size": 1.0, "random_effects": {"WholePlot": 1.0}, "sigma_known": True}
    found = evaluate_design(_split_plot(2), model="main_effects", **asked)["power"]
    assert found["W"] == pytest.approx(stats.ncx2.sf(stats.chi2.ppf(0.95, 1), 1, 1 / (1 / 2 + 1 / 8)))


def test_the_power_curve_names_the_term_it_cannot_draw() -> None:
    rows = _split_plot(2).to_dict("records")
    asked = {"design_data": rows, "model": "main_effects", "random_effects": {"WholePlot": 1.0}}
    spec = create_plot("power_curve", **asked).to_spec()
    assert [layer.name for layer in spec.panels[0].layers] == ["A, B"]
    assert spec.metadata["note"].startswith("W: no power")
    known = create_plot("power_curve", sigma_known=True, **asked).to_spec()
    assert [layer.name for layer in known.panels[0].layers] == ["W", "A, B"]


def test_the_screening_study_counts_a_test_with_no_error_as_not_estimable() -> None:
    asked = {"metric": "screening_power", "effect_size": 1.0, "random_effects": {"WholePlot": 1.0}}
    few, more = (evaluate_design(_split_plot(n), model="main_effects", **asked)["screening_power"] for n in (2, 6))
    linear = [found["hypotheses"][0] for found in (few, more)]
    assert [each["n_not_estimable"] for each in linear] == [1, 0]
    assert linear[1]["min_power"] == pytest.approx([_power(1, 1 / 6 + 1 / 24, 4)])
    # The interaction of two factors that are both set once for each of four whole plots, beside those inside them
    runs = pd.DataFrame(list(product((-1, 1), repeat=3)), columns=["W", "V", "A"])
    runs["WholePlot"] = 2 * runs["W"] + runs["V"]
    interaction = evaluate_design(runs, model="main_effects", **asked)["screening_power"]["hypotheses"][2]
    assert (interaction["n_tests"], interaction["n_not_estimable"], interaction["status"]) == (3, 1, "estimable")


def test_a_test_of_terms_from_two_strata_is_on_the_fewer_degrees_of_freedom() -> None:
    """One direction on 2 and one on 10: the mean of an F distribution does not exist on 2, and the two are combined."""
    runs = _split_plot()
    planned = _planned(_matrix(runs, "W", "A", "B"), {"WholePlot": (runs["WholePlot"].to_numpy(), 1.0)})
    assert planned.df(np.eye(4)[[1, 2]]) == pytest.approx([2.0])
    assert planned.df(np.eye(4)[[2, 3]]) == pytest.approx([10.0])
    assert combined_df(np.array([1.5, 10.0])) == 2.0
    # The F distribution with the mean of the average of t squared on 6 and on 12: (6 / 4 + 12 / 10) / 2 = m / (m - 2)
    assert combined_df(np.array([6.0, 12.0])) == pytest.approx(2 * 1.35 / 0.35)


def test_a_screening_study_needs_no_fit_of_the_model_asked_for() -> None:
    """Its models are its own. In a fraction whose model is singular it stopped with a LinAlgError."""
    cube = pd.DataFrame(list(product((-1, 1), repeat=3)), columns=list("ABC"))
    runs = cube.assign(
        D=cube["A"] * cube["B"], E=cube["A"] * cube["C"], WholePlot=(cube["A"] + 1) + (cube["B"] + 1) // 2
    )
    for metric in ("screening_power", "all"):
        found = evaluate_design(runs, metric=metric, effect_size=2.0, random_effects={"WholePlot": 1.0})
        assert found["screening_power"]["hypotheses"][0]["status"] == "aliased"


def _saturated() -> pd.DataFrame:
    """Return 6 runs of 5 factors in 3 whole plots: nothing is left for the error of one copy."""
    rows = [
        [1, 1, 1, 1, -1],
        [1, 1, -1, -1, -1],
        [1, 1, 1, 1, 1],
        [-1, 1, 1, -1, 1],
        [1, -1, -1, 1, 1],
        [-1, 1, -1, -1, 1],
    ]
    return pd.DataFrame(rows, columns=list("ABCDE")).assign(WholePlot=[0, 0, 1, 1, 2, 2])


def test_a_saturated_model_has_no_error_and_needs_more_than_one_copy() -> None:
    """Rounding error passed for 1e-15 degrees of freedom, at which the power of any test is 1."""
    runs, groups = _saturated(), {"WholePlot": (np.repeat([0, 1, 2], 2), 1.0)}
    x = _matrix(runs, *"ABCDE")
    copies = np.array([1, 2])
    for unit in np.eye(6):
        one, two = _planned(x, groups).df(unit[None], copies)
        assert one == 0
        assert 2 < two < 6 + 1e-9  # two copies leave 12 runs less 6 coefficients; macOS gives 6.000000000000002
    asked = {"metric": "replicates_for_power", "effect_size": 0.5, "random_effects": {"WholePlot": 1.0}}
    found = evaluate_design(runs, model="main_effects", **asked)["replicates_for_power"]["coefficients"]
    assert all(each["replicates"] > 20 and 0.8 <= each["power"] < 0.82 for each in found.values())


@pytest.mark.parametrize(("sigma_known", "title"), [(False, "own error df"), (True, "sigma known")])
def test_the_title_of_a_power_curve_names_no_residual_of_the_runs(sigma_known: bool, title: str) -> None:
    asked = {"design_data": _split_plot().to_dict("records"), "model": "main_effects", "sigma_known": sigma_known}
    spec = create_plot("power_curve", random_effects={"WholePlot": 1.0}, **asked).to_spec()
    assert spec.panels[0].title == f"Power Curve (n=16, {title})"
    independent = create_plot("power_curve", random_effects={"WholePlot": 0.0}, **asked | {"sigma_known": False})
    assert independent.to_spec().panels[0].title == "Power Curve (n=16, residual df=12)"


# --------------------------------------------------------------------------- any design: as the analysis works them out
def _unbalanced() -> pd.DataFrame:
    """Return 7 whole plots of 2 to 5 runs, with a covariate that differs between and within them."""
    rng = np.random.default_rng(12)
    plot = np.repeat(np.arange(7), [2, 5, 3, 4, 2, 5, 3])
    runs = pd.DataFrame({"plot": plot, "W": np.array([-1, 1, -1, 1, 1, -1, 1])[plot]})
    runs["A"], runs["x"] = rng.choice([-1, 1], len(plot)), rng.normal(size=len(plot)) + 0.5 * runs["W"]
    return runs.assign(y=2 * rng.normal(size=7)[plot] + rng.normal(size=len(plot)))


def test_an_unbalanced_design_has_the_degrees_of_freedom_of_the_analysis() -> None:
    """Satterthwaite's, which are then no whole numbers, and those of a test of two coefficients together."""
    runs = _unbalanced()
    x = _matrix(runs, "W", "A", "x")
    fit = fit_reml(runs["y"].to_numpy(), x, runs["plot"].to_numpy())
    assert fit.sigma2_wp > 0
    planned = _planned(x, {"plot": (runs["plot"].to_numpy(), fit.sigma2_wp / fit.sigma2)})
    unit = np.eye(4)
    by_analysis = [fit.satterthwaite_df(row) for row in unit]
    assert [planned.df(row[None])[0] for row in unit] == pytest.approx(by_analysis)
    assert min(by_analysis) < 6
    assert max(by_analysis) > 12
    assert planned.df(unit[[1, 3]])[0] == pytest.approx(fit.wald_test(unit[[1, 3]])[1])


def test_a_strip_plot_design_has_the_degrees_of_freedom_of_the_analysis() -> None:
    """Rows and columns crossed: a factor on the rows, one on the columns, and their interaction."""
    rng = np.random.default_rng(3)
    runs = pd.DataFrame(list(product(range(6), range(5))), columns=["Row", "Column"])
    runs["R"], runs["C"] = (-1) ** runs["Row"], np.array([-1, 0, 1, 1, -1])[runs["Column"]]
    runs["RC"] = runs["R"] * runs["C"]
    runs["y"] = 2 * rng.normal(size=6)[runs["Row"]] + 2 * rng.normal(size=5)[runs["Column"]] + rng.normal(size=30)
    x, labels = _matrix(runs, "R", "C", "RC"), [runs["Row"].to_numpy(), runs["Column"].to_numpy()]
    fit = fit_crossed_reml(runs["y"].to_numpy(), x, labels)
    assert (fit.variances > 0).all()
    ratios = fit.variances / fit.sigma2
    planned = _planned(x, {name: (each, r) for name, each, r in zip("rc", labels, ratios, strict=True)})
    unit = np.eye(4)
    assert [planned.df(row[None])[0] for row in unit] == pytest.approx([fit.satterthwaite_df(row) for row in unit])


# --------------------------------------------------------------------------- copies of a design
@pytest.mark.parametrize("blocked", [False, True])
def test_copies_of_a_design_have_the_degrees_of_freedom_of_the_runs_written_out(blocked: bool) -> None:
    """Each copy in whole plots of its own and, when it has blocks, in blocks of its own."""
    runs = _unbalanced()
    shared, block = _matrix(runs, "A", "x"), (runs["plot"] > 3).to_numpy(dtype=float)
    once = np.column_stack([shared, block]) if blocked else shared
    own = np.column_stack([np.ones(len(runs)), block]) if blocked else None
    planned = _planned(once, {"plot": (runs["plot"].to_numpy(), 1.5)}, own)
    contrast = np.eye(once.shape[1])[[2]]
    for copies in (1, 2, 5):
        labels = np.concatenate([runs["plot"] + 100 * copy for copy in range(copies)])
        written = np.vstack([shared] * copies)
        if blocked:  # a block contrast for every block but the first
            level = np.concatenate([2 * copy + block for copy in range(copies)])
            written = np.column_stack([written, *(level == each for each in range(1, 2 * copies))]).astype(float)
        out = _planned(written, {"plot": (labels, 1.5)}).df(np.eye(written.shape[1])[[2]])
        assert planned.df(contrast, np.array([copies])) == pytest.approx(out)


def test_copies_of_a_blend_in_blocks_have_a_mean_each_though_the_model_names_none() -> None:
    """The parts of a blend add up to one, so the model has no intercept, and each copy still has its own level."""
    rng = np.random.default_rng(2)
    blends = rng.dirichlet([1, 1, 1], 12)
    runs = pd.DataFrame(blends, columns=["x1", "x2", "x3"]).assign(
        Block=np.repeat([1, 2], 6), WholePlot=np.repeat(range(6), 2)
    )
    ratio, level = 1.0, (runs["Block"] == 2).to_numpy(dtype=float)
    once = np.column_stack([blends, blends[:, 0] * blends[:, 1], level])
    own = np.column_stack([np.ones(12), level])
    written = np.column_stack([np.vstack([once[:, :4]] * 2), *(np.concatenate(pair) for pair in _levels(level))])
    labels = np.concatenate([runs["WholePlot"], runs["WholePlot"] + 10])
    out = _planned(written, {"WholePlot": (labels, ratio)}).df(np.eye(written.shape[1])[[3]])
    planned = _planned(once, {"WholePlot": (runs["WholePlot"].to_numpy(), ratio)}, own)
    assert planned.df(np.eye(5)[[3]], np.array([2])) == pytest.approx(out)
    asked = {"effect_size": 9.0, "random_effects": {"WholePlot": ratio}, "metric": "replicates_for_power"}
    model = "0 + x1 + x2 + x3 + x1:x2 + C(Block)"
    found = evaluate_design(runs, model=model, **asked)["replicates_for_power"]["coefficients"]["x1:x2"]
    nus = planned.df(np.eye(5)[[3]], np.arange(1, 200))
    weight = np.linalg.inv(np.eye(12) + ratio * np.kron(np.eye(6), np.ones((2, 2))))
    variance = np.linalg.inv(once.T @ weight @ once)[3, 3]
    powers = [_power(9, variance / m, nu) for m, nu in enumerate(nus, 1)]
    assert powers[1] < 0.8 < powers[-1]
    assert found["replicates"] == 1 + next(at for at, power in enumerate(powers) if power >= 0.8)
    assert found["power"] == pytest.approx(powers[found["replicates"] - 1])


def _levels(level: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a column for each block but the first, over two copies of a design in two blocks."""
    none = np.zeros_like(level)
    return [(level, none), (none, 1 - level), (none, level)]


def test_the_copies_that_give_a_whole_plot_factor_its_power_are_enough_whole_plots() -> None:
    """The least number of copies at which the test on ``4 m - 2`` degrees of freedom reaches 80%."""
    asked = {"metric": "replicates_for_power", "effect_size": 1.0, "random_effects": {"WholePlot": 1.0}}
    found = evaluate_design(_split_plot(), model="main_effects", **asked)["replicates_for_power"]["coefficients"]["W"]
    powers = [_power(1, (1 / 4 + 1 / 16) / m, 4 * m - 2) for m in range(1, 10)]
    assert found["replicates"] == 1 + next(m for m, power in enumerate(powers) if power >= 0.8)
    assert found["power"] == pytest.approx(powers[found["replicates"] - 1])


def test_runs_that_share_nothing_are_tested_on_the_residual() -> None:
    """A ratio of 0 leaves the runs independent, as does no random effect at all."""
    runs = _split_plot()
    asked = {"metric": ["power", "replicates_for_power", "screening_power"], "effect_size": 1.0}
    without = evaluate_design(runs[["W", "A", "B"]], model="main_effects", **asked)
    zero = evaluate_design(runs, model="main_effects", random_effects={"WholePlot": 0.0}, **asked)
    for name in asked["metric"]:
        assert zero[name] == without[name]
    assert without["power"]["W"] == pytest.approx(_power(1, 1 / 16, 12))
