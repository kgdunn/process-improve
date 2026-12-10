"""Group-orthogonal supersaturated designs (GO-SSDs) and their two-stage analysis (Jones et al. 2020)."""

from __future__ import annotations

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments.designs_supersaturated import dispatch_go_ssd, go_ssd_size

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
        (12, {"budget": 13}, r"the run counts that have one, up to 26, are \[12, 14, 16, 18, 20, 22, 24, 26\]"),
        (2, {"budget": 4, "n_groups": 4}, r"4 runs for 2 factors in 4 groups"),
        (12, {"budget": 12.5}, "whole number of runs"),
        (12, {"n_groups": 3}, "n_groups=3 is not the order of a Hadamard matrix"),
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
