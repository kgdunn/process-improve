"""Group-orthogonal supersaturated designs (GO-SSDs) and their two-stage analysis (Jones et al. 2020)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import hadamard

from process_improve.experiments import Factor, analyze_go_ssd, designs_supersaturated, generate_design, go_ssd
from process_improve.experiments.designs_supersaturated import dispatch_go_ssd, go_ssd_size
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call

#: The H and T of Jones et al. (2020), p. 404: X = H (x) T is their Table 1, a 12 x 16 GO-SSD.
PAPER_H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
PAPER_T = PAPER_H[:3]

#: Jones et al. (2020), Table 3: (runs, columns, groups, columns in T, rows in T) of each GO-SSD it lists.
TABLE_3 = [
    (6, 8, 2, 4, 3),
    (10, 16, 2, 8, 5),
    (12, 16, 2, 8, 6),
    (14, 16, 2, 8, 7),
    *((2 * w, 32, 2, 16, w) for w in range(9, 16)),
    (12, 16, 4, 4, 3),
    (20, 32, 4, 8, 5),
    (24, 32, 4, 8, 6),
    (28, 32, 4, 8, 7),
    *((4 * w, 64, 4, 16, w) for w in range(9, 16)),
    (24, 32, 8, 4, 3),
    (40, 64, 8, 8, 5),
    (48, 64, 8, 8, 6),
    (56, 64, 8, 8, 7),
    *((8 * w, 128, 8, 16, w) for w in range(9, 16)),
]


def _factors(k: int) -> list[Factor]:
    return [Factor(name=f"X{i + 1}", low=-1, high=1) for i in range(k)]


def test_table_1_is_h_kronecker_t_and_its_factor_columns_are_the_design():
    """The 12 factors take the columns of groups 2 to 4 in order, A to L, as Table 1 prints them."""
    design, meta = dispatch_go_ssd(_factors(12))
    np.testing.assert_array_equal(design, np.kron(PAPER_H, PAPER_T)[:, 4:])
    assert (meta["n_groups"], meta["group_size"], meta["group_rank"], meta["n_columns"]) == (4, 4, 3, 16)
    assert meta["factor_groups"] == [[f"X{i}" for i in range(g, g + 4)] for g in (1, 5, 9)]
    assert meta["fake_factors"] == 3
    assert meta["error_df"] == 2  # the fake factors' columns, less the intercept: Rank(T) - 1


def test_groups_are_orthogonal_balanced_and_correlated_within():
    """X'X is block diagonal (p. 404, eq. 2); within a group of Table 1 the correlations are +-1/3 (Table 2)."""
    design, meta = dispatch_go_ssd(_factors(12))
    np.testing.assert_array_equal(design.sum(axis=0), 0)
    cross = design.T @ design
    group = np.repeat(np.arange(3), 4)
    np.testing.assert_array_equal(cross[group[:, None] != group[None, :]], 0)
    within = cross[(group[:, None] == group[None, :]) & ~np.eye(12, dtype=bool)]
    np.testing.assert_array_equal(np.abs(within), 12 / 3)
    for g in range(3):
        assert np.linalg.matrix_rank(design[:, group == g]) == meta["group_rank"]


@pytest.mark.parametrize(("n_runs", "n_columns", "n_groups", "group_size", "group_rank"), TABLE_3)
def test_each_design_of_table_3_is_made_and_attains_the_ue_s2_bound(
    n_runs: int, n_columns: int, n_groups: int, group_size: int, group_rank: int
):
    """Every factor column used; UE(s^2) is n (p - n) / (p - 1) for p columns (Proposition 1)."""
    k = (n_groups - 1) * group_size
    assert go_ssd_size(k, n_runs, n_groups) == (n_groups, group_size, group_rank)
    design, meta = dispatch_go_ssd(_factors(k), budget=n_runs, n_groups=n_groups)
    assert design.shape == (n_runs, k)
    assert meta["n_columns"] == n_columns
    assert meta["ue_s2"] == pytest.approx(n_runs * (n_columns - n_runs) / (n_columns - 1))
    assert meta["error_df"] == group_rank - 1
    np.testing.assert_array_equal(design.sum(axis=0), 0)
    s = np.abs(design.T @ design)
    assert s[np.triu_indices(k, 1)].max() < n_runs, "no two columns are the same or opposite"


def test_fewest_runs_most_groups_then_smallest_groups():
    """Without a budget, the fewest runs; at a given run count, the most groups, then the smallest."""
    assert [go_ssd_size(k, n) for k, n in [(4, 6), (8, 10), (12, 12), (13, 18), (24, 20), (28, 24)]] == [
        (2, 4, 3),
        (2, 8, 5),
        (4, 4, 3),
        (2, 16, 9),
        (4, 8, 5),
        (8, 4, 3),
    ]
    assert dispatch_go_ssd(_factors(13))[0].shape == (18, 13)
    assert go_ssd_size(20, 24) == (8, 4, 3)
    assert go_ssd_size(20, 24, n_groups=4) == (4, 8, 6)
    assert go_ssd_size(8, 14) == (2, 8, 7), "a group of 8 holds the factors: not one of 12"


def test_the_smallest_design_holds_two_factors_in_six_runs():
    design, meta = dispatch_go_ssd(_factors(2))
    assert design.shape == (6, 2)
    assert (meta["n_groups"], meta["group_size"], meta["group_rank"]) == (2, 4, 3)
    assert meta["error_df"] == 3  # two from the fake factors, one the group leaves unused


def test_fewer_factors_than_columns_are_spread_over_the_groups():
    """Seven factors in the 12-run design: three, two and two, so each group keeps columns for error."""
    design, meta = dispatch_go_ssd(_factors(7), budget=12)
    assert design.shape == (12, 7)
    assert [len(group) for group in meta["factor_groups"]] == [3, 2, 2]
    assert meta["error_df"] == 12 - 1 - 7


@pytest.mark.parametrize(
    ("k", "options", "message"),
    [
        (1, {}, "at least 2 factors"),
        (12, {"budget": 16, "n_groups": 4}, r"No group-orthogonal .* 16 runs for 12 factors in 4 groups.* \[12, "),
        (12, {"budget": 13}, r"the nearest run counts that have one are \[12, 14, 16, 18, 20\]\.$"),
        (12, {"budget": 601}, r"nearest run counts that have one are \[588, 592, 596, 600, 604, 608, 612, 616\]\.$"),
        (12, {"budget": 10**9}, r"for 12 factors has at most 2388 runs here, .* order up to 200; got budget="),
        (12, {"budget": 12_001, "n_groups": 4}, r"12 factors in 4 groups has at most 796 runs here"),
        (2, {"budget": 4, "n_groups": 4}, r"4 runs for 2 factors in 4 groups"),
        (12, {"budget": 12.5}, "whole number of runs"),
        (12, {"n_groups": 3}, "n_groups=3 is not the order of a Hadamard matrix"),
        (12, {"n_groups": 236}, r"n_groups=236: a GO-SSD is built here from Hadamard matrices of order up to 200\.$"),
        (12, {"n_groups": 32768}, "n_groups=32768: a GO-SSD is built here from Hadamard matrices of order up to 200"),
        (40_000, {}, "No group-orthogonal supersaturated design holds 40000 factors: .* order 200, the largest"),
        (12, {"n_groups": 1}, "n_groups=1"),
        (12, {"n_groups": True}, "n_groups=True"),
    ],
)
def test_impossible_sizes_are_refused_naming_what_is_possible(k: int, options: dict, message: str):
    """Sixteen runs in four groups would be w = q, an orthogonal design; four runs in four groups, w = 1.

    Sixteen runs do hold 12 factors in two groups of 12 columns, each group of rank 8.
    """
    with pytest.raises(ValueError, match=message):
        dispatch_go_ssd(_factors(k), **options)


def test_an_order_of_200_or_less_with_no_hadamard_matrix_is_named(monkeypatch: pytest.MonkeyPatch):
    """Every multiple of 4 up to 200 has one here; were one missing, the refusal would not ask for a multiple of 4."""
    monkeypatch.setattr(designs_supersaturated, "_has_hadamard", lambda order: order != 12)
    with pytest.raises(ValueError, match=r"^n_groups=12: the library has no Hadamard matrix of order 12\.$"):
        dispatch_go_ssd(_factors(12), n_groups=12)


def test_the_run_counts_offered_are_those_that_have_a_design():
    """The run counts a refusal offers, and the fewest and most runs, are exactly those go_ssd_size builds."""
    for k, n_groups in [(2, None), (7, None), (12, None), (30, None), (2, 4), (12, 8), (40, 2)]:
        offered = designs_supersaturated._go_ssd_run_counts(k, n_groups)
        assert [n for n in offered if n <= 600] == [n for n in range(601) if go_ssd_size(k, n, n_groups) is not None]
        assert go_ssd_size(k, offered[-1], n_groups) is not None
        assert go_ssd_size(k, offered[-1] + 1, n_groups) is None or offered[-1] + 1 in offered


def test_the_largest_design_is_built_without_its_full_matrix():
    """200 groups of 200 columns: X would be 39,800 x 40,000; the two factors' columns and UE(s^2) come from T."""
    design, meta = dispatch_go_ssd(_factors(2), budget=39_800, n_groups=200)
    assert design.shape == (39_800, 2)
    assert (meta["n_groups"], meta["group_size"], meta["group_rank"], meta["n_columns"]) == (200, 200, 199, 40_000)
    assert meta["ue_s2"] == pytest.approx(39_800 * (40_000 - 39_800) / (40_000 - 1))


def test_the_tool_refuses_more_than_200_groups():
    factors = [{"name": f"X{i}", "low": -1, "high": 1} for i in range(12)]
    with pytest.raises(ToolInputInvalidError, match="less than or equal to 200"):
        execute_tool_call("generate_design", {"factors": factors, "design_type": "go_ssd", "n_groups": 204})


@pytest.mark.parametrize(
    ("k", "options", "factor_groups"),
    [
        (2, {"budget": 12}, [["X1", "X2"]]),  # four groups would leave one empty: two groups of 8 columns instead
        (2, {"budget": 12, "n_groups": 4}, [["X1"], ["X2"]]),  # the third group, asked for, holds no factor
        (3, {"budget": 12}, [["X1"], ["X2"], ["X3"]]),
        (12, {"budget": 1000}, [*([f"X{i}", f"X{i + 1}"] for i in range(1, 11, 2)), ["X11"], ["X12"]]),  # not 199
    ],
)
def test_the_factor_groups_hold_a_factor_each_and_go_back_into_the_analysis(
    k: int, options: dict, factor_groups: list[list[str]]
):
    """No more groups than the factors fill, unless asked for; a group with no factor is not listed."""
    design, meta = dispatch_go_ssd(_factors(k), **options)
    assert meta["factor_groups"] == factor_groups
    assert meta["note"].startswith(f"{k} factors in {'one group' if len(factor_groups) == 1 else len(factor_groups)}")
    runs = pd.DataFrame(design, columns=[f"X{i}" for i in range(1, k + 1)])
    y = 3 + 2 * runs["X1"] + np.random.default_rng(0).normal(scale=0.1, size=len(runs))
    result = analyze_go_ssd(runs, y, groups=meta["factor_groups"])
    assert result.success
    assert list(result.groups.values()) == factor_groups
    assert "X1" in result.active_main_effects


def test_generate_design_makes_it_and_refuses_n_groups_elsewhere():
    result = generate_design(_factors(12), design_type="go_ssd", n_groups=4)
    assert result.design_type == "go_ssd"
    assert result.n_runs == 12
    assert result.metadata["factor_groups"][0] == ["X1", "X2", "X3", "X4"]
    runs = result.design[result.factor_names].to_numpy()
    in_order = np.empty_like(runs)
    in_order[np.asarray(result.run_order) - 1] = runs  # back to the order the construction gives
    np.testing.assert_array_equal(in_order, np.kron(PAPER_H, PAPER_T)[:, 4:])
    with pytest.raises(ValueError, match=r"n_groups=4 is the number of groups .* Use design_type='go_ssd'"):
        generate_design(_factors(12), design_type="plackett_burman", n_groups=4)
    with pytest.raises(ValueError, match="22 runs for 12 factors in 4 groups"):
        generate_design(_factors(12), design_type="go_ssd", budget=22, n_groups=4)


# --- The two-stage analysis (Section 4.1) -----------------------------------------------------------------------------

#: The effects of Jones et al. (2020), Table 8, on Table 1's columns in Table 5's factor order: A, B, E, I, J.
PAPER_EFFECTS = {"X1": 0.642, "X2": 0.346, "X5": 1.238, "X9": 0.687, "X10": 0.348}


def _table_1(effects: dict[str, float], noise: float, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the 12-run GO-SSD of Table 1 and a response with these effects plus normal noise."""
    design, _ = dispatch_go_ssd(_factors(12))
    frame = pd.DataFrame(design, columns=[f"X{i + 1}" for i in range(12)])
    beta = np.array([effects.get(name, 0.0) for name in frame.columns])
    return frame, 3.0 + design @ beta + np.random.default_rng(seed).normal(scale=noise, size=12)


def test_error_and_group_tests_are_the_projections_of_equations_3_and_4():
    """s_e^2 is the response's projection on the fake factors' columns, over their rank less one; F_i is SS_i / 3."""
    frame, y = _table_1(PAPER_EFFECTS, noise=0.3, seed=3)
    full = np.kron(PAPER_H, PAPER_T).astype(float)

    def projected_sum_sq(columns: np.ndarray) -> float:
        fitted = columns @ np.linalg.lstsq(columns, y, rcond=None)[0]
        return float(fitted @ fitted)

    error_mean_sq = (projected_sum_sq(full[:, :4]) - 12 * y.mean() ** 2) / 2
    result = analyze_go_ssd(frame, y)
    assert result.initial_error_df == 2
    assert result.initial_rmse == pytest.approx(np.sqrt(error_mean_sq))
    for g, test in enumerate(result.group_tests, start=1):
        assert test["df"] == 3
        assert test["sum_sq"] == pytest.approx(projected_sum_sq(full[:, 4 * g : 4 * g + 4]))
        assert test["f_value"] == pytest.approx(test["sum_sq"] / 3 / error_mean_sq)


def test_the_effects_of_section_6_are_found_in_every_group_with_six_error_df():
    """Every group active; the combined model leaves 12 - 6 = 6 df, and SE(A) / SE(E) = sqrt(9/8), as in Table 8.

    Table 8 prints 0.071 and 0.067: A shares group 2 with B (correlation 1/3); E is alone in group 3.
    """
    frame, y = _table_1(PAPER_EFFECTS, noise=0.1, seed=1)
    result = analyze_go_ssd(frame, y, groups=dispatch_go_ssd(_factors(12))[1]["factor_groups"])
    assert result.success
    assert result.active_groups == ["group 2", "group 3", "group 4"]
    assert result.active_main_effects == ["X1", "X2", "X5", "X9", "X10"]
    assert result.unresolved_groups == []
    assert result.updated_error_df == 6
    terms = {row["term"]: row for row in result.coefficients}
    assert list(terms) == ["Intercept", "X1", "X2", "X5", "X9", "X10"]
    assert terms["X1"]["std_error"] / terms["X5"]["std_error"] == pytest.approx(np.sqrt(9 / 8))
    assert terms["X5"]["std_error"] == pytest.approx(result.updated_rmse / np.sqrt(12))
    for name, effect in PAPER_EFFECTS.items():
        assert terms[name]["coefficient"] == pytest.approx(effect, abs=0.1)


def test_no_active_group_pools_every_group_into_the_error():
    frame, y = _table_1({}, noise=1.0, seed=2)
    result = analyze_go_ssd(frame, y)
    assert result.success
    assert result.active_groups == []
    assert result.active_main_effects == []
    assert [entry["source"] for entry in result.details["pooled"]] == ["group 3", "group 4", "group 2"]
    assert result.updated_error_df == 2 + 3 * 3
    assert [row["term"] for row in result.coefficients] == ["Intercept"]
    assert result.coefficients[0]["coefficient"] == pytest.approx(y.mean())


def test_three_active_factors_in_a_group_of_rank_three_leave_it_unresolved():
    """X1 + X4 = X2 + X3 in group 2, so no two of its factors fit 2 X1 + 1.5 X2 - X3: follow-up runs are needed."""
    frame, y = _table_1({"X1": 2.0, "X2": 1.5, "X3": -1.0}, noise=0.1, seed=1)
    result = analyze_go_ssd(frame, y)
    assert result.active_groups == ["group 2"]
    assert result.unresolved_groups == ["group 2"]
    steps = result.details["selection"]["group 2"]
    assert [step["size"] for step in steps] == [1, 2]
    assert all(step["p_value"] < 0.05 for step in steps)
    assert len(result.active_main_effects) == 2, "the best model of w - 1 = 2 factors is kept"
    assert result.updated_error_df == 2 + 3 + 3, "the unresolved group's residual is not pooled"


def test_a_group_with_as_many_factors_as_its_rank_resolves_them_all():
    """Seven factors in 12 runs: group 2 holds three factors of rank 3, so all three can be active."""
    design, meta = dispatch_go_ssd(_factors(7), budget=12)
    frame = pd.DataFrame(design, columns=[f"X{i + 1}" for i in range(7)])
    y = design @ np.array([1.0, -0.8, 0.6, 0, 0, 0.7, 0]) + np.random.default_rng(1).normal(scale=0.1, size=12)
    result = analyze_go_ssd(frame, y)
    assert list(result.groups.values()) == meta["factor_groups"], "the groups are found from the design"
    assert result.initial_error_df == meta["error_df"] == 4
    assert result.active_main_effects == ["X1", "X2", "X3", "X6"]
    assert result.unresolved_groups == []
    assert result.updated_error_df == 4 + 2 + 1


def test_the_analysis_says_why_it_cannot_estimate_the_error():
    frame, _ = _table_1({}, noise=0, seed=0)
    exact = analyze_go_ssd(frame, frame.to_numpy() @ np.arange(12.0))
    assert not exact.success
    assert "fit the response exactly" in exact.details["reason"]
    saturated = pd.DataFrame(hadamard(8)[:, 1:], columns=[f"X{i}" for i in range(1, 8)])
    none_left = analyze_go_ssd(saturated, np.arange(8.0))
    assert not none_left.success
    assert "no degrees of freedom for error" in none_left.details["reason"]
    assert none_left.coefficients == []


def test_groups_that_are_not_orthogonal_are_warned_about():
    frame, y = _table_1(PAPER_EFFECTS, noise=0.1, seed=1)
    mixed = [["X1", "X5", "X6", "X7"], ["X2", "X3", "X4", "X8"], [f"X{i}" for i in range(9, 13)]]
    with pytest.warns(RuntimeWarning, match="not orthogonal"):
        result = analyze_go_ssd(frame, y, groups=mixed)
    assert result.details["design_structure"] == {"groups_orthogonal": False}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"alpha": 0}, "alpha must lie strictly between 0 and 1"),
        ({"alpha": 1.0}, "alpha must lie strictly between 0 and 1"),
        ({"response": np.arange(11.0)}, "12 rows but response has 11 values"),
        ({"response": np.r_[np.nan, np.arange(11.0)]}, "missing or infinite"),
        ({"response": ["a"] * 12}, r"^The response must be numbers\.$"),
        ({"groups": [["X1"], [f"X{i}" for i in range(2, 12)]]}, "each factor of design_matrix once"),
        ({"groups": [["X1", "X1"], [f"X{i}" for i in range(2, 13)]]}, "each factor of design_matrix once"),
        ({"groups": [[], [f"X{i}" for i in range(1, 13)]]}, "non-empty groups"),
    ],
)
def test_inputs_that_cannot_be_analysed_are_refused(change: dict, message: str):
    frame, y = _table_1({}, noise=1.0, seed=0)
    arguments = {"response": y, **change}
    with pytest.raises(ValueError, match=message):
        analyze_go_ssd(frame, **arguments)


def test_repeated_and_text_factors_are_refused_by_name():
    """Section 6 runs No/Yes and D/A factors: which level is +1 is the analyst's to say, not the alphabet's."""
    frame, y = _table_1({}, noise=1.0, seed=0)
    with pytest.raises(ValueError, match=r"design_matrix; \['X1'\] appear more than once\.$"):
        analyze_go_ssd(frame[["X1", "X1", *frame.columns[1:]]], y)
    text = frame.assign(X2=np.where(frame["X2"] > 0, "Yes", "No"), X5=np.where(frame["X5"] > 0, "A", "D"))
    with pytest.raises(ValueError, match=r"must be numbers; \['X2', 'X5'\] hold text\. Code each as -1 and \+1"):
        analyze_go_ssd(text, y)


def test_a_large_group_is_searched_in_full_up_to_its_fit_cap_then_forward():
    """A group of 20 factors in 30 runs: sizes 1 to 3 take 1,350 fits, size 4 would pass 5,000; the search is quick."""
    design, meta = dispatch_go_ssd(_factors(20), budget=30)
    assert meta["factor_groups"] == [[f"X{i}" for i in range(1, 21)]]
    frame = pd.DataFrame(design, columns=[f"X{i}" for i in range(1, 21)])
    beta = np.zeros(20)
    beta[[0, 3, 6, 9, 12, 15]] = [4, -3.5, 3, -2.5, 2, 1.5]
    y = 5 + design @ beta + np.random.default_rng(2).normal(scale=0.2, size=30)
    result = analyze_go_ssd(frame, y)
    steps = result.details["selection"]["group 2"]
    assert [step["exhaustive"] for step in steps] == [True, True, True, False, False, False]
    assert result.active_main_effects == ["X1", "X4", "X7", "X10", "X13", "X16"]


def test_a_forward_step_adds_the_column_that_lowers_the_residual_most():
    """The one-solve step agrees with fitting each extension of the subset in turn."""
    rng = np.random.default_rng(5)
    columns, target = rng.normal(size=(15, 9)), rng.normal(size=15)
    for previous in [(), (4,), (1, 7)]:
        step = go_ssd._best_subset(columns, target, len(previous) + 1, previous, exhaustive=False)
        extensions = [tuple(sorted((*previous, j))) for j in range(9) if j not in previous]
        assert step == min(extensions, key=lambda subset: go_ssd._residual_sum_sq(columns[:, list(subset)], target))


def test_a_factor_at_other_than_two_levels_is_refused():
    frame, y = _table_1({}, noise=1.0, seed=0)
    frame.loc[0, "X3"] = 0
    with pytest.raises(ValueError, match=r"two levels; these have another number: \{'X3': 3\}"):
        analyze_go_ssd(frame, y)


def test_the_tool_analyses_the_runs_generate_design_gives():
    design = generate_design(_factors(12), design_type="go_ssd")
    runs = design.design.drop(columns="RunOrder")
    noise = np.random.default_rng(4).normal(scale=0.1, size=12)
    rows = runs.assign(y=3 + 1.2 * runs["X1"] - 0.9 * runs["X7"] + noise).to_dict("records")
    result = execute_tool_call(
        "analyze_go_ssd", {"design_matrix": rows, "response_column": "y", "groups": design.metadata["factor_groups"]}
    )
    assert result["success"]
    assert result["factor_names"] == [f"X{i}" for i in range(1, 13)]
    assert result["active_main_effects"] == ["X1", "X7"]
    assert execute_tool_call("analyze_go_ssd", {"design_matrix": rows, "response_column": "z"}) == {
        "error": "response_column 'z' is not a column of design_matrix."
    }
    unknown = {"design_matrix": rows, "response_column": "y", "factor_names": ["Q"]}
    assert execute_tool_call("analyze_go_ssd", unknown) == {
        "error": "factor_names ['Q'] are not columns of design_matrix."
    }
    repeated = {"design_matrix": rows, "response_column": "y", "factor_names": ["X1", "X1", "X2", "X3"]}
    assert execute_tool_call("analyze_go_ssd", repeated) == {
        "error": "Each factor is one column of design_matrix; ['X1'] appear more than once."
    }
    text = [{**row, "X2": "Yes" if row["X2"] > 0 else "No"} for row in rows]
    assert (
        "['X2'] hold text"
        in execute_tool_call("analyze_go_ssd", {"design_matrix": text, "response_column": "y"})["error"]
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"factor_names": []}, "at least 1 item"),
        ({"design_matrix": [{"X1": 1, "y": 1.0}] * 501}, "at most 500 items"),
        ({"design_matrix": [{f"X{i}": 1 for i in range(1001)}] * 3}, "at most 1000 items"),
    ],
)
def test_the_tool_refuses_what_its_contract_does_not_allow(change: dict, message: str):
    """No factor names is not every column; the runs and the columns of a run are bounded."""
    arguments = {"design_matrix": [{"X1": 1, "y": 1.0}] * 3, "response_column": "y", **change}
    with pytest.raises(ToolInputInvalidError, match=message):
        execute_tool_call("analyze_go_ssd", arguments)


def test_the_documented_example_finds_its_two_active_factors():
    """The example of analyze_go_ssd's docstring and of the user guide prints what they say it prints."""
    design = generate_design(_factors(12), design_type="go_ssd")
    runs = design.design[design.factor_names]
    y = 3 + 1.2 * runs["X1"] + 0.7 * runs["X5"] + np.random.default_rng(1).normal(scale=0.1, size=12)
    result = analyze_go_ssd(runs, y, groups=design.metadata["factor_groups"])
    assert (design.n_runs, design.metadata["n_groups"], design.metadata["group_rank"]) == (12, 4, 3)
    assert result.active_groups == ["group 2", "group 3"]
    assert result.active_main_effects == ["X1", "X5"]
    assert result.unresolved_groups == []
