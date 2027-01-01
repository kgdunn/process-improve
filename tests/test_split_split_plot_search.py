"""Split-split-plot designs, and the two kinds of plot in ``generate_design`` (#1571).

The whole plots and the subplots inside them are nested random effects, so the runs have the
covariance V = I + eta_w Z_w Z_w' + eta_s Z_s Z_s' in units of the run-to-run variance. What is
checked, and against what:

- **A known optimum.** In a balanced layout (r runs in each subplot, s subplots in each whole
  plot) V^-1 has three eigenvalues: 1 / (1 + r eta_s + r s eta_w) on what is constant over a whole
  plot, 1 / (1 + r eta_s) on what is constant over a subplot and adds to zero over its whole plot,
  and 1 on what adds to zero over a subplot. A column with settings from -1 to +1 has a squared
  length of at most n, so by Hadamard's inequality log|M| for the main effects is at most the sum
  of log(n * eigenvalue) over the intercept and the factors. A design with orthogonal columns,
  each balanced in the plots above its own, reaches that sum. The search must reach it too.
- **Every design of a small layout.** |M| is a convex quadratic in one setting when the others are
  held, so the best design has every setting at -1 or +1, and all 2^16 of them are worked out.
- **X'V^-1 X built out in full**, for the criterion the search reports, and for what
  ``evaluate_design`` and ``compare_designs`` then say about the design.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, compare_designs, designs_split_plot, evaluate_design, generate_design
from process_improve.experiments.designs_split_plot import (
    SplitSplitPlotLayout,
    SplitSplitPlotOptions,
    _fixed_runs_first,
    split_split_plot_design,
)

CODED = [Factor(name=n, low=-1, high=1) for n in ("x1", "x2", "x3")]
RATIOS = [(1.0, 1.0), (0.5, 2.0), (0.1, 10.0), (10.0, 0.1), (0.0, 2.0), (2.0, 0.0), (0.0, 0.0)]
#: Sixteen runs: four whole plots of two subplots, each of two runs.
BALANCED = tuple((w, s) for w in range(4) for s in range(2) for _ in range(2))
#: Eight runs: three whole plots of two, two and one subplots, of one or two runs each.
UNEVEN = ((0, 0), (0, 0), (0, 1), (1, 0), (1, 1), (1, 1), (2, 0), (2, 0))


def groups_of(plots: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return each run's whole plot, and its subplot numbered over the whole design."""
    whole_plot = np.array([w for w, _ in plots])
    numbers = {pair: i for i, pair in enumerate(dict.fromkeys(plots))}
    return whole_plot, np.array([numbers[pair] for pair in plots])


def covariance(plots: tuple[tuple[int, int], ...], ratios: tuple[float, float]) -> np.ndarray:
    """Return V = I + eta_w Z_w Z_w' + eta_s Z_s Z_s', from the indicator matrices."""
    whole_plot, subplot = groups_of(plots)
    z_w, z_s = np.eye(whole_plot.max() + 1)[whole_plot], np.eye(subplot.max() + 1)[subplot]
    return np.eye(len(plots)) + ratios[0] * z_w @ z_w.T + ratios[1] * z_s @ z_s.T


def information(design: np.ndarray, plots: tuple[tuple[int, int], ...], ratios: tuple[float, float]) -> np.ndarray:
    """Return X'V^-1 X of the main-effects model."""
    x = np.column_stack([np.ones(len(design)), np.asarray(design, dtype=float)])
    return x.T @ np.linalg.solve(covariance(plots, ratios), x)


def search(plots, ratios=(1.0, 1.0), seed=1, **options) -> tuple[np.ndarray, dict]:
    layout = SplitSplitPlotLayout(("x1",), ("x2",), plots)
    chosen = SplitSplitPlotOptions(whole_plot_variance_ratio=ratios[0], subplot_variance_ratio=ratios[1], **options)
    return split_split_plot_design(CODED, layout, chosen, random_state=seed)


# --------------------------------------------------------------------------- the optimum
def most_information(ratios: tuple[float, float], n=16, runs=2, subplots=2) -> float:
    """Return the largest log|M| of the main effects of x1 (whole plot), x2 (subplot) and x3 (run)."""
    by_whole_plot = n / (1 + runs * ratios[1] + runs * subplots * ratios[0])
    by_subplot = n / (1 + runs * ratios[1])
    return 2 * math.log(by_whole_plot) + math.log(by_subplot) + math.log(n)


@pytest.mark.parametrize("ratios", RATIOS)
def test_the_search_reaches_the_largest_information_a_balanced_layout_allows(ratios):
    design, meta = search(BALANCED, ratios)
    assert meta["log_det_information"] == pytest.approx(most_information(ratios), abs=1e-9)
    assert np.linalg.slogdet(information(design, BALANCED, ratios))[1] == pytest.approx(meta["log_det_information"])


@pytest.mark.parametrize("ratios", RATIOS[:4])
def test_no_design_of_the_balanced_layout_has_more_information_than_the_bound(ratios):
    """Random designs of the same structure, with settings anywhere from -1 to +1."""
    rng = np.random.default_rng(0)
    whole_plot, subplot = groups_of(BALANCED)
    for _ in range(300):
        design = np.column_stack(
            [rng.uniform(-1, 1, 4)[whole_plot], rng.uniform(-1, 1, 8)[subplot], rng.uniform(-1, 1, 16)]
        )
        assert np.linalg.slogdet(information(design, BALANCED, ratios))[1] <= most_information(ratios) + 1e-9


def test_the_values_of_the_bound():
    """Worked by hand for ratios of 1: 2 log(16/7) + log(16/3) + log(16) = 6.0999."""
    assert most_information((1.0, 1.0)) == pytest.approx(2 * math.log(16 / 7) + math.log(16 / 3) + math.log(16))
    assert round(most_information((1.0, 1.0)), 4) == 6.0999
    assert most_information((0.0, 0.0)) == pytest.approx(4 * math.log(16)), "independent runs: |X'X| = 16^4"


def best_by_enumeration(plots: tuple[tuple[int, int], ...], ratios: tuple[float, float]) -> float:
    """Return the largest log|M| over every design with its settings at -1 or +1."""
    whole_plot, subplot = groups_of(plots)
    n_w, n_s, n = whole_plot.max() + 1, subplot.max() + 1, len(plots)
    bits = np.array(list(itertools.product((-1.0, 1.0), repeat=n_w + n_s + n)))
    settings = np.stack([bits[:, :n_w][:, whole_plot], bits[:, n_w : n_w + n_s][:, subplot], bits[:, n_w + n_s :]], -1)
    x = np.concatenate([np.ones((len(bits), n, 1)), settings], axis=-1)
    weight = np.linalg.inv(covariance(plots, ratios))
    return float(np.linalg.slogdet(np.einsum("lri,rs,lsj->lij", x, weight, x))[1].max())


@pytest.mark.parametrize("ratios", [(1.0, 1.0), (0.1, 10.0), (10.0, 0.1), (0.0, 2.0)])
def test_the_search_reaches_the_best_of_every_design_of_an_uneven_layout(ratios):
    _, meta = search(UNEVEN, ratios)
    assert meta["log_det_information"] == pytest.approx(best_by_enumeration(UNEVEN, ratios), abs=1e-9)


def test_a_larger_plot_variance_leaves_less_information():
    found = [search(BALANCED, ratios)[1]["log_det_information"] for ratios in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]
    assert found[0] > found[1] > found[2]


# --------------------------------------------------------------------------- what the search returns
def test_whole_plot_and_subplot_factors_are_constant_within_their_plots():
    factors = [*CODED, Factor(name="x4", low=-1, high=1)]
    plots = tuple((w, s) for w in range(4) for s in range(3) for _ in range(2))
    layout = SplitSplitPlotLayout(("x1",), ("x2", "x3"), plots)
    design, meta = split_split_plot_design(
        factors, layout, SplitSplitPlotOptions(model_type="interactions"), random_state=2
    )
    frame = pd.DataFrame(design, columns=["x1", "x2", "x3", "x4"]).assign(w=meta["whole_plot"], s=meta["subplot"])
    assert frame.groupby("w")["x1"].nunique().max() == 1
    assert frame.groupby("s")[["x2", "x3"]].nunique().max().max() == 1
    assert frame.groupby("s")["x4"].nunique().max() > 1, "a run factor is set for each run"
    assert frame.groupby("w")["x2"].nunique().max() > 1, "a subplot factor changes inside a whole plot"
    assert meta["backend"] == "split_split_plot_exchange"
    assert (meta["whole_plot_factors"], meta["subplot_factors"]) == (["x1"], ["x2", "x3"])
    assert (meta["whole_plot_variance_ratio"], meta["subplot_variance_ratio"], meta["n_starts"]) == (1.0, 1.0, 10)


def test_subplots_numbered_from_0_in_each_whole_plot_are_different_subplots():
    _, meta = search(BALANCED)
    assert meta["whole_plot"] == [w for w, _ in BALANCED]
    assert meta["subplot"] == [2 * w + s for w, s in BALANCED]
    assert len(set(meta["subplot"])) == 8


def moments(model_columns: int) -> np.ndarray:
    """Return the averages over the cube of the products of the terms 1, x1, x2, x3 and the three interactions."""
    return np.diag([1.0, *[1 / 3] * 3, *[1 / 9] * 3][:model_columns])


@pytest.mark.parametrize("criterion", ["a_optimal", "i_optimal"])
def test_the_a_and_i_criteria_are_the_traces_on_x_v_inverse_x(criterion):
    design, meta = search(BALANCED, (0.5, 2.0), criterion=criterion, model_type="interactions", n_starts=3)
    runs = np.asarray(design, dtype=float)
    pairs = [runs[:, i] * runs[:, j] for i, j in itertools.combinations(range(3), 2)]
    x = np.column_stack([np.ones(16), runs, *pairs])
    inverse = np.linalg.inv(x.T @ np.linalg.solve(covariance(BALANCED, (0.5, 2.0)), x))
    expected = np.trace(inverse) if criterion == "a_optimal" else np.trace(inverse @ moments(7))
    assert meta["optimality_criterion"] == criterion
    assert meta["trace_criterion"] == pytest.approx(expected)


def test_categorical_factors_take_their_labels():
    factors = [Factor(name="gas", type="categorical", levels=["A", "B", "C"]), *CODED[:2]]
    plots = tuple((w, s) for w in range(6) for s in range(2) for _ in range(2))
    design, _ = split_split_plot_design(
        factors, SplitSplitPlotLayout(("gas",), ("x1",), plots), SplitSplitPlotOptions(), random_state=0
    )
    assert set(design[:, 0]) == {"A", "B", "C"}
    assert all(len(set(design[4 * w : 4 * w + 4, 0])) == 1 for w in range(6))


def test_the_same_seed_gives_the_same_design():
    first, _ = search(BALANCED, seed=7, n_starts=3)
    second, _ = search(BALANCED, seed=7, n_starts=3)
    np.testing.assert_array_equal(first, second)


# --------------------------------------------------------------------------- what the search refuses
@pytest.mark.parametrize(
    ("layout", "options", "message"),
    [
        (SplitSplitPlotLayout(("x1",), ("x2",), BALANCED), {"criterion": "e_optimal"}, "searched for on"),
        (SplitSplitPlotLayout(("x1",), ("x2",), BALANCED), {"whole_plot_variance_ratio": -1.0}, "finite number"),
        (SplitSplitPlotLayout(("x1",), ("x2",), BALANCED), {"subplot_variance_ratio": math.nan}, "finite number"),
        (SplitSplitPlotLayout(("x1",), ("x2",), BALANCED), {"n_starts": 0}, "at least one start"),
        (SplitSplitPlotLayout(("x9",), ("x2",), BALANCED), {}, "must be different factors"),
        (SplitSplitPlotLayout(("x1",), ("x1",), BALANCED), {}, "must be different factors"),
        (SplitSplitPlotLayout(("x1",), ("x2",), ((0, -1), (1, 0))), {}, "whole numbers from 0"),
        (SplitSplitPlotLayout(("x1",), ("x2",), ((0, 0.5), (1, 0))), {}, "whole numbers from 0"),
        (SplitSplitPlotLayout(("x1",), ("x2",), ()), {}, "whole numbers from 0"),
        (SplitSplitPlotLayout(("x1",), ("x2",), ((0, 0), (1, 1))), {}, "cannot estimate"),
    ],
)
def test_layouts_and_options_the_search_cannot_use_are_refused(layout, options, message):
    with pytest.raises(ValueError, match=message):
        split_split_plot_design(CODED, layout, SplitSplitPlotOptions(**options))


def test_one_whole_plot_cannot_estimate_a_whole_plot_factor():
    plots = ((0, 0), (0, 0), (0, 1), (0, 1), (0, 2))
    with pytest.raises(ValueError, match=r"5 runs \(whole plots: 1; subplots: 3\) estimates the main_effects model"):
        split_split_plot_design(CODED, SplitSplitPlotLayout(("x1",), ("x2",), plots), SplitSplitPlotOptions())


# --------------------------------------------------------------------------- generate_design, nested
FOUR = [Factor(name=n, low=-1, high=1) for n in ("oven", "mix", "time", "speed")]
PLOTS = {"hard_to_change": ["mix"], "very_hard_to_change": ["oven"]}


def nested(budget=16, model_type="main_effects", factors=FOUR, **kwargs):
    return generate_design(factors, budget=budget, model_type=model_type, random_state=0, **{**PLOTS, **kwargs})


def test_generate_design_builds_a_split_split_plot_design():
    result = nested()
    design, meta = result.design, result.metadata
    assert list(design.columns) == ["RunOrder", "oven", "mix", "time", "speed", "WholePlot", "SubPlot"]
    assert result.design_type == "d_optimal"
    assert design["RunOrder"].tolist() == list(range(1, 17)), "the run order is the plots' order"
    assert design.groupby("WholePlot")["oven"].nunique().max() == 1
    assert design.groupby("SubPlot")["mix"].nunique().max() == 1
    assert design.groupby("SubPlot")["WholePlot"].nunique().max() == 1, "a subplot is in one whole plot"
    assert (meta["n_whole_plots"], meta["n_subplots"]) == (3, 5)
    assert (meta["hard_to_change"], meta["very_hard_to_change"]) == (["mix"], ["oven"])
    assert (meta["whole_plot_variance_ratio"], meta["subplot_variance_ratio"]) == (0.5, 0.5)
    assert meta["whole_plot"] == (design["WholePlot"] - 1).tolist()
    assert meta["subplot"] == (design["SubPlot"] - 1).tolist()
    assert list(result.design_actual.columns) == list(design.columns)


def test_the_design_of_generate_design_is_evaluated_and_compared_on_both_plots():
    result = nested()
    plots = tuple(zip(result.metadata["whole_plot"], result.metadata["subplot"], strict=True))
    m = information(result.design[["oven", "mix", "time", "speed"]].to_numpy(), plots, (0.5, 0.5))
    assert result.metadata["log_det_information"] == pytest.approx(np.linalg.slogdet(m)[1])
    found = evaluate_design(
        result, model="main_effects", metric="d_efficiency", random_effects={"WholePlot": 0.5, "SubPlot": 0.5}
    )
    assert found["d_efficiency"] == pytest.approx(100 * np.linalg.det(m) ** (1 / 5) / 16)
    compared = compare_designs({"nested": result}, model="main_effects")
    values = compared.values["nested [n=16]"]
    assert values["d"] == pytest.approx(np.linalg.det(m) ** (1 / 5))
    assert values["a"] == pytest.approx(np.trace(np.linalg.inv(m)) / 5)
    [note] = [n for n in compared.notes["nested [n=16]"] if "whole plots" in n]
    assert note.startswith(
        "Its runs share 3 whole plots and 5 subplots, with variances 0.5 and 0.5 times the run variance, as the "
        "design records them"
    )


@pytest.mark.parametrize(
    ("budget", "model_type", "very_hard", "hard"),
    [
        (12, "main_effects", ["oven"], ["mix"]),
        (16, "main_effects", ["oven"], ["mix"]),
        (24, "main_effects", ["oven"], ["mix", "time"]),
        (24, "interactions", ["oven", "mix"], ["time"]),
        (30, "quadratic", ["oven"], ["mix"]),
        (48, "main_effects", ["oven"], ["mix"]),
    ],
)
def test_each_kind_of_plot_keeps_a_degree_of_freedom_for_its_variance(budget, model_type, very_hard, hard):
    """More whole plots than whole-plot terms, and more subplots than the whole plots plus the subplot terms."""
    result = nested(budget, model_type, hard_to_change=hard, very_hard_to_change=very_hard)
    design, meta = result.design, result.metadata
    terms = {"main_effects": lambda k: 1 + k, "interactions": lambda k: 1 + k + k * (k - 1) // 2}
    terms["quadratic"] = lambda k: 1 + 2 * k + k * (k - 1) // 2
    whole_plot_terms = terms[model_type](len(very_hard))
    subplot_terms = terms[model_type](len(very_hard) + len(hard)) - whole_plot_terms
    assert meta["n_whole_plots"] > whole_plot_terms
    assert meta["n_subplots"] > meta["n_whole_plots"] + subplot_terms
    assert budget > meta["n_subplots"]
    for column, inside in (("SubPlot", "RunOrder"), ("WholePlot", "SubPlot")):
        sizes = design.groupby(column)[inside].nunique()
        assert sizes.max() - sizes.min() <= 1, f"the {column} sizes are even"
    assert design.groupby("WholePlot")[very_hard].nunique().max().max() == 1
    assert design.groupby("SubPlot")[hard].nunique().max().max() == 1


def test_a_small_budget_gets_as_many_plots_as_it_has_runs():
    """Five runs for five terms: no degree of freedom is left, and the design is still built."""
    result = nested(5)
    assert (result.metadata["n_whole_plots"], result.metadata["n_subplots"]) == (3, 5)


def test_a_replicate_has_new_plots():
    result = nested(32, n_replicates=2)
    design = result.design
    assert len(design) == 32
    assert (result.metadata["n_whole_plots"], result.metadata["n_subplots"]) == (6, 10)
    first, second = design.iloc[:16], design.iloc[16:]
    assert not set(first["WholePlot"]) & set(second["WholePlot"])
    assert not set(first["SubPlot"]) & set(second["SubPlot"])
    assert design.groupby("SubPlot")["WholePlot"].nunique().max() == 1


def test_the_design_type_is_chosen_when_it_is_not_given():
    assert nested().design_type == "d_optimal"
    assert nested(design_type="i_optimal").metadata["optimality_criterion"] == "i_optimal"
    assert "trace_criterion" in nested(design_type="a_optimal").metadata


def test_categorical_factors_in_a_split_split_plot_design_keep_their_labels():
    factors = [Factor(name="gas", type="categorical", levels=["A", "B", "C"]), *FOUR[1:]]
    result = nested(24, factors=factors, very_hard_to_change=["gas"])
    assert set(result.design["gas"]) == {"A", "B", "C"}
    assert result.design.groupby("WholePlot")["gas"].nunique().max() == 1


# --------------------------------------------------------------------------- generate_design, crossed
def test_generate_design_builds_a_strip_plot_design():
    result = nested(crossed=True)
    design, meta = result.design, result.metadata
    assert list(design.columns) == ["RunOrder", "oven", "mix", "time", "speed", "Row", "Column"]
    assert (meta["n_rows"], meta["n_columns"], meta["backend"]) == (4, 4, "strip_plot_exchange")
    assert design["RunOrder"].tolist() == list(range(1, 17))
    assert len(design.groupby(["Row", "Column"])) == 16, "each row meets each column in one run"
    assert design.groupby("Row")["oven"].nunique().max() == 1
    assert design.groupby("Column")["mix"].nunique().max() == 1
    assert (meta["row_variance_ratio"], meta["column_variance_ratio"]) == (0.5, 0.5)
    assert (meta["hard_to_change"], meta["very_hard_to_change"]) == (["mix"], ["oven"])


def test_a_strip_plot_design_is_evaluated_and_compared_on_its_rows_and_columns():
    result = nested(crossed=True)
    design = result.design
    x = np.column_stack([np.ones(16), design[["oven", "mix", "time", "speed"]].to_numpy(dtype=float)])
    z_r, z_c = (pd.get_dummies(design[c]).to_numpy(dtype=float) for c in ("Row", "Column"))
    m = x.T @ np.linalg.solve(np.eye(16) + 0.5 * z_r @ z_r.T + 0.5 * z_c @ z_c.T, x)
    assert result.metadata["log_det_information"] == pytest.approx(np.linalg.slogdet(m)[1])
    found = evaluate_design(
        result, model="main_effects", metric="d_efficiency", random_effects={"Row": 0.5, "Column": 0.5}
    )
    assert found["d_efficiency"] == pytest.approx(100 * np.linalg.det(m) ** (1 / 5) / 16)
    compared = compare_designs({"crossed": result}, model="main_effects")
    assert compared.values["crossed [n=16]"]["d"] == pytest.approx(np.linalg.det(m) ** (1 / 5))
    [note] = [n for n in compared.notes["crossed [n=16]"] if "rows" in n]
    assert note.startswith("Its runs share 4 rows and 4 columns, with variances 0.5 and 0.5 times the run variance")


@pytest.mark.parametrize(
    ("budget", "very_hard", "hard", "grid"),
    [
        (9, ["oven"], ["mix"], (3, 3)),
        (12, ["oven"], ["mix"], (3, 4)),
        (16, ["oven"], ["mix"], (4, 4)),
        (20, ["oven"], ["mix"], (4, 5)),
        (15, ["oven", "mix", "time"], ["speed"], (5, 3)),
        (15, ["oven"], ["mix", "time", "speed"], (3, 5)),
        (40, ["oven", "mix", "time"], ["speed"], (5, 8)),
    ],
)
def test_the_grid_is_the_most_even_one_with_enough_rows_and_columns(budget, very_hard, hard, grid):
    """More rows than the row factors' terms, more columns than the column factors', and the two counts nearest."""
    result = nested(budget, hard_to_change=hard, very_hard_to_change=very_hard, crossed=True)
    assert (result.metadata["n_rows"], result.metadata["n_columns"]) == grid
    assert len(result.design) == budget


def test_the_replicate_of_a_strip_plot_design_has_new_rows_and_columns():
    result = nested(24, crossed=True, n_replicates=2)
    design = result.design
    assert (result.metadata["n_rows"], result.metadata["n_columns"]) == (6, 8)
    assert set(design.iloc[:12]["Row"]) == {1, 2, 3}
    assert set(design.iloc[12:]["Column"]) == {5, 6, 7, 8}


@pytest.mark.parametrize(
    ("budget", "nearest"),
    [
        (7, "the smallest that fits is 9"),
        (8, "the smallest that fits is 9"),
        (10, "the nearest are 9 and 12"),
        (11, "the nearest are 9 and 12"),
        (13, "the nearest are 12 and 15"),
    ],
)
def test_a_budget_that_is_not_a_grid_is_refused(budget, nearest):
    with pytest.raises(ValueError, match=rf"budget={budget} is not such a product; {nearest}\."):
        nested(budget, crossed=True)


def test_a_grid_too_small_for_the_model_is_not_named():
    """Interactions of four factors have 11 coefficients, so the grid of 9 below 11 runs is not offered."""
    with pytest.raises(ValueError, match=r"budget=11 is not such a product; the smallest that fits is 12\."):
        nested(11, crossed=True, model_type="interactions")


def test_the_warning_names_the_runs_of_the_grid(caplog):
    """The model needs 11 runs, more than 2k + 1 = 9; the grid then takes 12, and the warning says 12."""
    with caplog.at_level("WARNING", logger="process_improve.experiments.designs_optimal"):
        result = nested(None, crossed=True, model_type="interactions")
    assert len(result.design) == 12
    assert "which has 11 coefficients; using 12 runs." in caplog.text


@pytest.mark.parametrize(
    ("factors", "model_type", "grid"),
    [(FOUR[:3], "main_effects", (3, 3)), (FOUR, "interactions", (3, 4)), (FOUR, "main_effects", (3, 3))],
    ids=["7 runs by default", "11 runs by default", "9 runs by default"],
)
def test_without_a_budget_a_strip_plot_design_rounds_up_to_a_grid(factors, model_type, grid):
    """The default budget is raised to the next rows times columns, not refused (#1571)."""
    result = nested(None, crossed=True, factors=factors, model_type=model_type)
    assert (result.metadata["n_rows"], result.metadata["n_columns"]) == grid
    assert len(result.design) == grid[0] * grid[1]


def test_without_a_budget_a_strip_plot_design_after_fixed_runs_rounds_up_to_a_grid():
    """One fixed run of three factors needs 7 runs by default; the grid holds 9, and the run comes first."""
    names = [f.name for f in FOUR[:3]]
    first = nested(9, crossed=True, factors=FOUR[:3]).design[names].iloc[:1]
    result = nested(None, crossed=True, factors=FOUR[:3], fixed_runs=first)
    assert len(result.design) == 9
    assert result.design[names].iloc[0].tolist() == first.iloc[0].tolist()


@pytest.mark.parametrize(("crossed", "groups"), [(True, ("Row", "Column")), (False, ("WholePlot", "SubPlot"))])
def test_a_design_with_two_kinds_of_plot_grows_from_its_own_runs(crossed, groups):
    """The 16 runs of a design are fixed runs of a larger one: each goes where its groups keep one setting (#1571)."""
    names = [f.name for f in FOUR]
    first = nested(16, crossed=crossed).design[names]
    grown = nested(20 if crossed else 24, crossed=crossed, fixed_runs=first).design
    assert grown[names].iloc[:16].to_numpy().tolist() == first.to_numpy().tolist()
    assert grown.groupby(groups[0])["oven"].nunique().max() == 1
    assert grown.groupby(groups[1])["mix"].nunique().max() == 1


def test_a_nested_design_grows_by_one_run_when_the_fixed_runs_fill_its_subplots_another_way():
    """The 12 runs of a design take 13 runs' subplots, three of a setting where the first fit put two (#1571)."""
    names = [f.name for f in FOUR]
    first = nested(12).design[names]
    grown = nested(13, fixed_runs=first).design
    assert grown[names].iloc[:12].to_numpy().tolist() == first.to_numpy().tolist()
    assert grown.groupby("SubPlot")["mix"].nunique().max() == 1


def test_fixed_runs_that_no_layout_holds_are_refused_with_what_to_change():
    """Four settings of the very-hard-to-change factor cannot share the three rows of a 3 by 3 grid."""
    runs = pd.DataFrame({"oven": [-1, 0, 0.5, 1], "mix": [1, 1, -1, -1], "time": [1, -1, -1, 1], "speed": [1] * 4})
    message = r"The 4 fixed runs find no place in the 9 runs of 3 rows and 3 columns .* Choose another budget"
    with pytest.raises(ValueError, match=message):
        nested(9, crossed=True, fixed_runs=runs.astype(float))
    with pytest.raises(TypeError, match="fixed_runs must be a pandas DataFrame"):
        nested(9, crossed=True, fixed_runs=runs.to_numpy())


GRID = ((0, 0), (0, 1), (1, 0), (1, 1))
STAGED = (["oven"], ["mix"])


def test_fixed_runs_first_takes_a_free_cell_whose_row_or_column_already_has_the_setting():
    runs = pd.DataFrame({"oven": [1.0, -1.0], "mix": [1.0, 1.0]})
    assert _fixed_runs_first(GRID, runs, STAGED, crossed=True) == ((0, 0), (1, 0), (0, 1), (1, 1))


def test_fixed_runs_first_goes_back_when_a_later_run_finds_no_cell():
    """The first fit puts the second run in row 0; the third then needs row 0's column 0 too, so it goes back."""
    runs = pd.DataFrame({"oven": [1.0, 1.0, 1.0], "mix": [1.0, 1.0, -1.0]})
    assert _fixed_runs_first(GRID, runs, STAGED, crossed=True) == ((0, 0), (1, 0), (0, 1), (1, 1))


@pytest.mark.parametrize(
    "runs",
    [
        None,
        pd.DataFrame({"oven": [1.0], "time": [1.0]}),
        pd.DataFrame({"oven": [1.0] * 5, "mix": [1.0] * 5}),
        {"oven": [1.0], "mix": [1.0]},
    ],
    ids=["no fixed runs", "a factor missing", "more fixed runs than cells", "not a data frame"],
)
def test_fixed_runs_first_leaves_the_cells_for_the_search_to_refuse(runs):
    cells = ((0, 0), (0, 0), (1, 1), (1, 1))
    assert _fixed_runs_first(cells, runs, STAGED, crossed=False) == cells


def test_fixed_runs_first_gives_up_after_its_steps(monkeypatch):
    monkeypatch.setattr(designs_split_plot, "_PLACEMENT_STEPS", 1)
    runs = pd.DataFrame({"oven": [1.0, -1.0], "mix": [1.0, 1.0]})
    with pytest.raises(ValueError, match="The 2 fixed runs find no place"):
        _fixed_runs_first(GRID, runs, STAGED, crossed=True)


def test_fixed_runs_first_refuses_runs_no_cells_hold():
    runs = pd.DataFrame({"oven": [1.0, -1.0, 1.0], "mix": [1.0, 1.0, -1.0]})
    with pytest.raises(ValueError, match=r"in the 4 runs of 2 whole plots and 2 subplots .* split_split_plot_design"):
        _fixed_runs_first(((0, 0), (0, 0), (1, 1), (1, 1)), runs, STAGED, crossed=False)


# --------------------------------------------------------------------------- what generate_design refuses
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"hard_to_change": None}, "need both hard_to_change and very_hard_to_change"),
        ({"very_hard_to_change": None, "crossed": True}, "need both hard_to_change and very_hard_to_change"),
        ({"hard_to_change": None, "very_hard_to_change": None, "crossed": True}, "need both hard_to_change and"),
        ({"very_hard_to_change": ["mix"]}, r"\['mix'\] are in hard_to_change and in very_hard_to_change"),
        ({"very_hard_to_change": ["kiln"]}, r"very_hard_to_change names \['kiln'\] are not factors"),
        ({"hard_to_change": ["kiln"]}, r"hard_to_change names \['kiln'\] are not factors"),
        ({"n_blocks": 2}, "A split-split-plot design does not take n_blocks yet"),
        ({"crossed": True, "n_blocks": 2}, "A strip-plot design does not take n_blocks yet"),
        ({"design_type": "e_optimal"}, "A split-split-plot design is D-, I- or A-optimal; got design_type='e_optimal'"),
        ({"design_type": "g_optimal", "crossed": True}, "A strip-plot design is D-, I- or A-optimal"),
        ({"design_type": "full_factorial"}, r"hard_to_change=\['mix'\], very_hard_to_change=\['oven'\] asks for a"),
        (
            {"design_type": "full_factorial", "hard_to_change": None, "very_hard_to_change": None, "crossed": True},
            "crossed=True asks for a split-plot design",
        ),
        ({"design_type": "box_behnken", "hard_to_change": None}, r"very_hard_to_change=\['oven'\] asks for a"),
    ],
)
def test_requests_that_two_kinds_of_plot_cannot_meet_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        nested(**arguments)


def test_candidates_are_refused():
    runs = pd.DataFrame({"oven": [1.0], "mix": [1.0], "time": [1.0], "speed": [1.0]})
    with pytest.raises(ValueError, match="A strip-plot design does not take candidates yet"):
        nested(candidates=pd.concat([runs, -runs]), crossed=True)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_the_other_backend_is_refused():
    with pytest.raises(ValueError, match="A split-split-plot design does not take backend='pyoptex' yet"):
        nested(backend="pyoptex")


@pytest.mark.parametrize(
    ("name", "crossed", "added"),
    [("SubPlot", False, r"\['SubPlot'\]"), ("Row", True, r"\['Row', 'Column'\]"), ("Column", True, r"\['Row', 'Col")],
)
def test_a_factor_with_the_name_of_an_added_column_is_refused(name, crossed, added):
    factors = [*FOUR[:3], Factor(name=name, low=-1, high=1)]
    with pytest.raises(ValueError, match=rf"adds the column\(s\) {added}.*rename the factor\(s\) \['{name}'\]"):
        nested(factors=factors, crossed=crossed)


def test_the_added_names_stay_free_for_factors_of_other_designs():
    """Row and Column are factors in a split-split-plot design, and SubPlot in a strip-plot design."""
    rows = [*FOUR[:2], Factor(name="Row", low=-1, high=1), Factor(name="Column", low=-1, high=1)]
    result = nested(factors=rows)
    assert list(result.design.columns) == ["RunOrder", "oven", "mix", "Row", "Column", "WholePlot", "SubPlot"]
    compared = compare_designs({"nested": result}, model="main_effects")
    assert any("3 whole plots and 5 subplots" in note for note in compared.notes["nested [n=16]"])
    strip = nested(factors=[*FOUR[:3], Factor(name="SubPlot", low=-1, high=1)], crossed=True)
    assert "SubPlot" in strip.factor_names
    factorial = generate_design(rows, design_type="full_factorial", n_center_points=0)
    assert compare_designs({"factorial": factorial}, model="main_effects").values["factorial [n=16]"][
        "d"
    ] == pytest.approx(16.0)


# --------------------------------------------------------------------------- compare_designs reads the record
def test_a_subplot_column_in_a_dataframe_is_a_factor():
    """Only WholePlot is a reserved name in a DataFrame, so its other columns are factors."""
    frame = nested().design.drop(columns=["RunOrder"])
    frame.attrs.update(whole_plot_variance_ratio=0.5, subplot_variance_ratio=0.5)
    compared = compare_designs({"frame": frame}, model="main_effects")
    [note] = [n for n in compared.notes["frame [n=16]"] if n.startswith("Its runs share")]
    assert note.startswith("Its runs share 3 whole plots, with a whole-plot variance 0.5 times the run variance")
    assert "subplots" not in note


@pytest.mark.parametrize("ratio", [-1.0, math.inf, "1", None])
def test_a_recorded_subplot_ratio_that_is_not_a_variance_ratio_is_refused(ratio):
    result = nested()
    result.metadata["subplot_variance_ratio"] = ratio
    with pytest.raises(ValueError, match="The subplot variance ratio must be a finite number of at least 0"):
        compare_designs({"nested": result}, model="main_effects")


def test_a_split_split_plot_design_with_no_recorded_whole_plot_ratio_is_noted():
    result = nested()
    del result.metadata["whole_plot_variance_ratio"]
    compared = compare_designs({"nested": result}, model="main_effects")
    assert any("records no whole-plot variance ratio" in note for note in compared.notes["nested [n=16]"])
