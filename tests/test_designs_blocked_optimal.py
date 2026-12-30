"""Tests for optimal designs whose blocks enter the exchange as fixed effects (#631).

A blocked design is analyzed with the blocks as fixed effects, so what it estimates is
the factor information adjusted for the blocks: ``S = F'F - F'Z (Z'Z)^-1 Z'F`` for model
rows ``F`` and sum-coded block columns ``Z``. These tests compute ``S`` independently of
the exchange and compare the joint design with the old way, an unblocked optimum split
into blocks afterwards.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, analyze_experiment, generate_design
from process_improve.experiments import designs_constrained as search
from process_improve.experiments._blocking import exchange_blocks
from process_improve.experiments.designs_constrained import (
    Criterion,
    _interchange_blocks,
    _spread_over_blocks,
    block_columns,
)


def _factors(k: int) -> list[Factor]:
    return [Factor(name=f"X{i}", low=-1, high=1) for i in range(k)]


def _quadratic_rows(x: np.ndarray) -> np.ndarray:
    """Return the full quadratic model rows: intercept, main effects, interactions, squares."""
    k = x.shape[1]
    columns = [np.ones(len(x)), *x.T]
    columns += [x[:, i] * x[:, j] for i, j in itertools.combinations(range(k), 2)]
    columns += [x[:, i] ** 2 for i in range(k)]
    return np.column_stack(columns)


def _adjusted_information(f: np.ndarray, labels: np.ndarray, n_blocks: int) -> np.ndarray:
    """Return ``S``, the information on the model coefficients once the (sum-coded) block effects are estimated."""
    z = np.vstack([np.eye(n_blocks - 1), -np.ones((1, n_blocks - 1))])[np.asarray(labels) - 1]
    return f.T @ f - f.T @ z @ np.linalg.solve(z.T @ z, z.T @ f)


def _adjusted_log_det(design: pd.DataFrame, n_blocks: int, labels: np.ndarray | None = None) -> float:
    """Return ``log det(S)`` for a quadratic model in the design's ``X`` columns."""
    names = [c for c in design.columns if c.startswith("X")]
    labels = design["Block"].to_numpy() if labels is None else labels
    return float(
        np.linalg.slogdet(_adjusted_information(_quadratic_rows(design[names].to_numpy(float)), labels, n_blocks))[1]
    )


def _blocked(k: int, budget: int, n_blocks: int, **kwargs) -> pd.DataFrame:
    """Return the design of a quadratic D-optimal design in ``n_blocks`` blocks, warnings silenced."""
    kwargs.setdefault("design_type", "d_optimal")
    kwargs.setdefault("model_type", "quadratic")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return generate_design(_factors(k), budget=budget, n_blocks=n_blocks, random_state=0, **kwargs)


def _blocked_afterwards(k: int, budget: int, n_blocks: int) -> float:
    """Return ``log det(S)`` of the unblocked quadratic D-optimum split into blocks by the old exchange."""
    unblocked = generate_design(_factors(k), "d_optimal", budget=budget, model_type="quadratic", random_state=0)
    x = unblocked.design[[f"X{i}" for i in range(k)]]
    labels = exchange_blocks(x.to_numpy(float), n_blocks, np.random.default_rng(0)).labels
    return _adjusted_log_det(x, n_blocks, labels)


class TestBetterThanBlockingAfterwards:
    """Choosing the runs for the blocked model is never worse, and sometimes better, than blocking an optimum."""

    def test_two_factors_two_blocks(self) -> None:
        """The issue's case: 2 factors, quadratic, 2 blocks. At 11 runs the joint design is 0.9% more D-efficient."""
        joint, afterwards = _adjusted_log_det(_blocked(2, 11, 2).design, 2), _blocked_afterwards(2, 11, 2)
        assert np.exp((joint - afterwards) / 6) > 1.008

    @pytest.mark.parametrize(("k", "budget", "n_blocks"), [(2, 8, 2), (2, 12, 2), (2, 16, 2), (2, 9, 3), (2, 16, 4)])
    def test_never_worse(self, k: int, budget: int, n_blocks: int) -> None:
        """Over a range of sizes the joint design matches or beats blocking afterwards."""
        joint = _adjusted_log_det(_blocked(k, budget, n_blocks).design, n_blocks)
        assert joint >= _blocked_afterwards(k, budget, n_blocks) - 1e-9

    def test_many_small_blocks(self) -> None:
        """Twelve runs in six pairs: 2.4% more D-efficient than pairing the unblocked optimum's runs."""
        joint, afterwards = _adjusted_log_det(_blocked(2, 12, 6).design, 6), _blocked_afterwards(2, 12, 6)
        assert np.exp((joint - afterwards) / 6) > 1.02


class TestAugmentationInANewBlock:
    """Runs already made are a block of their own: the follow-up runs are chosen knowing they come on another day."""

    @pytest.fixture(scope="class")
    def fixed(self) -> pd.DataFrame:
        """Return yesterday's 2^2 factorial."""
        return pd.DataFrame({"X0": [-1.0, 1.0, -1.0, 1.0], "X1": [-1.0, -1.0, 1.0, 1.0]})

    def test_fixed_runs_are_the_first_block_and_keep_their_order(self, fixed: pd.DataFrame) -> None:
        """The four runs already made come first, unshuffled, in block 1; the five new ones are block 2."""
        result = _blocked(2, 9, 2, fixed_runs=fixed)
        design = result.design
        assert design["Block"].tolist() == [1] * 4 + [2] * 5
        np.testing.assert_array_equal(design[["X0", "X1"]].to_numpy()[:4], fixed.to_numpy())
        assert design["RunOrder"].tolist()[:4] == [1, 2, 3, 4]
        assert result.metadata["blocking"]["method"] == "optimal_exchange"

    def test_beats_augmenting_without_the_block(self, fixed: pd.DataFrame) -> None:
        """Analyzed with the day effect, the blocked augmentation is 13% more D-efficient than ignoring the day."""
        blocked = _adjusted_log_det(_blocked(2, 9, 2, fixed_runs=fixed).design, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            unblocked = generate_design(
                _factors(2), "d_optimal", budget=9, model_type="quadratic", fixed_runs=fixed, random_state=0
            )
        ignoring = _adjusted_log_det(unblocked.design, 2, np.repeat([1, 2], [4, 5]))
        assert np.exp((blocked - ignoring) / 6) > 1.10


class TestTheBlockedDesign:
    """Structure and metadata of a blocked optimal design."""

    def test_metadata_reports_the_blocks_adjusted_log_det(self) -> None:
        """``log_det_information`` is ``log det(S)``, computed here independently; the labels are not left behind."""
        result = _blocked(2, 12, 3)
        assert result.metadata["log_det_information"] == pytest.approx(_adjusted_log_det(result.design, 3), rel=1e-10)
        assert result.metadata["blocking"] == {
            "method": "optimal_exchange",
            "generators": [],
            "confounded_with": [],
            "model": "quadratic",
        }
        assert "block_labels" not in result.metadata

    def test_blocks_are_near_equal_and_run_in_turn(self) -> None:
        """Eleven runs in three blocks: sizes 4, 4, 3, and the run sheet takes the blocks one after another."""
        design = _blocked(2, 11, 3).design
        assert sorted(design["Block"].value_counts().tolist()) == [3, 4, 4]
        assert design["Block"].is_monotonic_increasing

    def test_a_optimal_scores_the_adjusted_trace(self) -> None:
        """A-optimality reports ``trace(S^-1)``, the summed variance of the coefficients adjusted for blocks."""
        result = _blocked(2, 12, 2, design_type="a_optimal")
        s = _adjusted_information(
            _quadratic_rows(result.design[["X0", "X1"]].to_numpy(float)), result.design["Block"], 2
        )
        assert result.metadata["trace_criterion"] == pytest.approx(np.trace(np.linalg.inv(s)), rel=1e-9)
        assert result.metadata["blocking"]["method"] == "optimal_exchange"

    def test_i_optimal_is_blocked_in_the_exchange(self) -> None:
        """I-optimality blocks its runs too, in near-equal blocks."""
        result = _blocked(2, 12, 2, design_type="i_optimal")
        assert result.metadata["blocking"]["method"] == "optimal_exchange"
        assert result.design["Block"].value_counts().tolist() == [6, 6]

    def test_constraints_and_categorical_factors(self) -> None:
        """Every run satisfies the constraint, and a three-level categorical factor is blocked with the rest."""
        factors = [*_factors(2), Factor(name="Supplier", type="categorical", levels=["a", "b", "c"])]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = generate_design(
                factors,
                "d_optimal",
                budget=16,
                n_blocks=2,
                model_type="interactions",
                constraints=["X0 + X1 <= 1"],
                random_state=0,
            )
        design = result.design_actual
        assert (design["X0"] + design["X1"] <= 1 + 1e-9).all()
        assert result.metadata["blocking"]["method"] == "optimal_exchange"
        assert design["Block"].value_counts().tolist() == [8, 8]

    def test_a_candidate_set(self) -> None:
        """Runs chosen from a list are blocked too, and each selection names a row of the list."""
        candidates = pd.DataFrame(
            {"X0": [-1, 0, 1, -1, 0, 1, -1, 0, 1], "X1": [-1, -1, -1, 0, 0, 0, 1, 1, 1]},
            index=[f"point_{i}" for i in range(9)],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = generate_design(
                _factors(2), "d_optimal", budget=12, n_blocks=2, model_type="quadratic", candidates=candidates
            )
        selected = result.metadata["selected_candidates"]
        assert set(selected) <= set(candidates.index)
        assert sum(selected.values()) == 12
        assert result.design["Block"].value_counts().tolist() == [6, 6]

    def test_a_polished_design_keeps_its_blocks(self) -> None:
        """Six factors: the coarse grid is polished on a finer one, and the moves keep each run's block."""
        result = _blocked(6, 32, 2)
        assert result.metadata["polish_levels"] == 5
        assert result.design["Block"].value_counts().tolist() == [16, 16]
        assert result.metadata["log_det_information"] == pytest.approx(_adjusted_log_det(result.design, 2), rel=1e-10)

    def test_the_analysis_fits_the_blocks(self) -> None:
        """A shift between the blocks is estimated as the Block effect and leaves the factor effects alone."""
        design = _blocked(2, 12, 2, model_type="interactions").design
        x0, x1 = design["X0"], design["X1"]
        y = 10 + 3 * x0 - 2 * x1 + x0 * x1 + np.where(design["Block"] == 1, 5.0, -5.0)
        result = analyze_experiment(design.assign(y=y), response_column="y", analysis_type="coefficients")
        coefficients = {row["term"]: row["coefficient"] for row in result["coefficients"]}
        assert coefficients["Block1"] == pytest.approx(5.0)
        assert coefficients["X0"] == pytest.approx(3.0)
        assert coefficients["X0:X1"] == pytest.approx(1.0)


class TestWhenBlocksAreAssignedAfterwards:
    """Criteria and settings the exchange cannot block keep the old assignment."""

    def test_e_optimal(self) -> None:
        """E-optimality's search does not take blocks: the runs are split afterwards."""
        assert _blocked(2, 12, 2, design_type="e_optimal").metadata["blocking"]["method"] == "exchange"

    def test_replicated_designs(self) -> None:
        """A replicated design is blocked after it is replicated."""
        assert _blocked(2, 16, 2, n_replicates=2).metadata["blocking"]["method"] == "exchange"


class TestLimits:
    """Budgets the blocks do not fit in."""

    def test_a_budget_short_of_the_block_effects_is_refused(self) -> None:
        """A quadratic model in 2 factors has 6 coefficients; 3 blocks add 2, so 7 runs are too few."""
        with pytest.raises(ValueError, match=r"adds 2 block effect\(s\).*at least 8 runs, more than budget=7"):
            _blocked(2, 7, 3)
        assert len(_blocked(2, 8, 3).design) == 8

    def test_the_default_budget_counts_the_block_effects(self) -> None:
        """Without a budget, 2k + 1 = 5 runs would be refused; the default counts the 6 + 2 coefficients."""
        factors = [Factor(name=f"x{i}", low=-1, high=1) for i in range(2)]
        result = generate_design(factors, design_type="d_optimal", model_type="quadratic", n_blocks=3)
        assert len(result.design) >= 8

    def test_too_many_blocks_for_the_budget(self) -> None:
        """Four blocks need at least two runs each, more than a budget of 6 leaves."""
        with pytest.raises(ValueError, match="fewer blocks"):
            _blocked(2, 6, 4, model_type="main_effects")


def test_block_columns_are_sum_coded() -> None:
    """Block ``b`` has a 1 in column ``b``; the last block has -1 in every column, as analyze_experiment codes it."""
    np.testing.assert_array_equal(block_columns(np.array([0, 1, 2]), 3), [[1, 0], [0, 1], [-1, -1]])


def test_starts_are_dealt_out_to_the_blocks() -> None:
    """A start's runs go to the blocks in turn, each to the same point in its block's copy of the candidates."""
    segment = np.repeat([1, 2, 3], 10)  # three blocks, ten candidate points
    rows = _spread_over_blocks(np.array([13, 24, 5, 27]), segment)
    np.testing.assert_array_equal(rows, [3, 14, 25, 7])
    np.testing.assert_array_equal(segment[rows], [1, 2, 3, 1])


def _interaction_rows(x: np.ndarray) -> np.ndarray:
    """Return the model rows with two-factor interactions: intercept, main effects, interactions."""
    return _quadratic_rows(x)[:, : -x.shape[1]]


def _blocked_start(
    f: np.ndarray, sizes: tuple[int, ...], rng: np.random.Generator, *, n_fixed: int = 0, pools: list | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the candidates, the fixed rows, a start and the candidates' blocks, laid out as the search lays them.

    Each block the free runs fill has a copy of the model rows ``f`` with that block's columns; the fixed runs are
    a first block of their own. Block ``b`` of the start holds ``sizes[b]`` runs drawn from the points ``pools[b]``
    (any point without ``pools``), and the runs are dealt to the blocks in turn, as the search deals a start.
    """
    n_points, n_free = len(f), len(sizes)
    n_blocks = n_free + bool(n_fixed)
    segment = np.repeat(np.arange(n_blocks - n_free, n_blocks), n_points)
    f_cand = np.hstack([np.tile(f, (n_free, 1)), block_columns(segment, n_blocks)])
    pools = pools or [np.arange(n_points)] * n_free
    rows = np.concatenate([b * n_points + rng.choice(pools[b], size) for b, size in enumerate(sizes)])
    dealt = np.argsort(np.concatenate([np.arange(size) for size in sizes]), kind="stable")
    f_fixed = np.hstack([f[rng.choice(pools[0], n_fixed)], block_columns(np.zeros(n_fixed, dtype=int), n_blocks)])
    return f_cand, f_fixed, rows[dealt], segment


def _blocked_criterion(name: str, f: np.ndarray, f_cand: np.ndarray, segment: np.ndarray) -> Criterion:
    """Return the D, A or I criterion for model rows ``f`` run in the blocks of ``f_cand``."""
    criterion = {"D": Criterion.d(), "A": Criterion.a(f.shape[1]), "I": Criterion.i(f)}[name]
    return criterion.blocked(f_cand.shape[1] - f.shape[1], segment)


def _condition_number(f_cand: np.ndarray, f_fixed: np.ndarray, rows: np.ndarray) -> float:
    """Return the condition number of ``X'X`` for the fixed rows and the ``rows`` of the candidates."""
    x = np.vstack([f_fixed, f_cand[rows]])
    return float(np.linalg.cond(x.T @ x))


def _trade_values(f_cand: np.ndarray, f_fixed: np.ndarray, rows: np.ndarray, criterion: Criterion) -> list:
    """Return ``(value, rows)`` for every trade of two runs' blocks, in the order of the pairs, each scored whole."""
    n_points = len(criterion.segment) // len(np.unique(criterion.segment))
    block, point = np.divmod(rows, n_points)
    trades = []
    for i, k in itertools.product(range(len(rows)), repeat=2):
        if block[i] < block[k]:
            traded = rows.copy()
            traded[[i, k]] = point[[i, k]] + n_points * block[[k, i]]
            x = np.vstack([f_fixed, f_cand[traded]])
            trades.append((criterion.value(x.T @ x), traded))
    return trades


def _one_by_one(f_cand: np.ndarray, f_fixed: np.ndarray, rows: np.ndarray, criterion: Criterion) -> np.ndarray | None:
    """Return ``rows`` after the best trade of two runs' blocks, found one trade at a time; None if none gains.

    The plain search ``_interchange_blocks`` must agree with. A trade is taken when it beats the best so far by
    more than rounding (``1e-9``, relative above 1), so of trades that tie the first is made, and the first one
    taken must gain more than ``1e-9``.
    """
    x = np.vstack([f_fixed, f_cand[rows]])
    best, best_value = None, criterion.value(x.T @ x) + 1e-9
    for value, traded in _trade_values(f_cand, f_fixed, rows, criterion):
        beats = value > best_value + 1e-9 * max(1.0, abs(best_value)) if np.isfinite(best_value) else value > best_value
        if beats:
            best, best_value = traded, value
    return best


def _confounded_points(rng: np.random.Generator, off: float, *, grid: bool = False) -> tuple[np.ndarray, list]:
    """Return 30 points in 3 factors and each block's points: those with the first factor low, or high.

    A start that takes block 1 and 3 from the low points and block 2 from the high ones has the first factor
    confounded with its blocks, exactly when ``off`` is 0 and nearly so when it scatters the two levels a little.
    No setting is a whole number, unless the other two factors are on a ``grid`` of three levels: many trades
    are then equally good, or nearly so.
    """
    points = rng.choice([-1.0, 0.0, 1.0], (30, 3)) if grid else rng.uniform(-1, 1, (30, 3))
    level = 1.0 if grid else rng.uniform(0.2, 0.9)
    points[:, 0] = np.where(np.arange(30) % 2, level, -level) * (1 + off * rng.uniform(-1, 1, 30))
    low, high = np.flatnonzero(points[:, 0] < 0), np.flatnonzero(points[:, 0] > 0)
    return points, [low, high, low]


_CRITERIA = ("D", "A", "I")
_BLOCK_SIZES = ((8, 8), (10, 6), (6, 5, 5))


class TestTradesOfBlocks:
    """The trade of two runs' blocks the search makes is the one a search of the trades one by one makes."""

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("sizes", _BLOCK_SIZES)
    @pytest.mark.parametrize("n_fixed", [0, 3])
    def test_a_sound_start(self, name: str, sizes: tuple[int, ...], n_fixed: int) -> None:
        """Runs anywhere in any block, in blocks of equal and unequal size, with and without fixed runs."""
        for seed in range(3):
            rng = np.random.default_rng(seed)
            f = _interaction_rows(rng.uniform(-1, 1, (30, 3)))
            f_cand, f_fixed, rows, segment = _blocked_start(f, sizes, rng, n_fixed=n_fixed)
            assert _condition_number(f_cand, f_fixed, rows) < search._WELL_CONDITIONED
            criterion = _blocked_criterion(name, f, f_cand, segment)
            expected = _one_by_one(f_cand, f_fixed, rows, criterion)
            assert expected is not None
            np.testing.assert_array_equal(_interchange_blocks(f_cand, f_fixed, rows, criterion), expected)

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("sizes", _BLOCK_SIZES)
    @pytest.mark.parametrize("n_fixed", [0, 3])
    @pytest.mark.parametrize("off", [0.0, 1e-5, 1e-3])
    def test_a_factor_confounded_with_the_blocks(
        self, name: str, sizes: tuple[int, ...], n_fixed: int, off: float
    ) -> None:
        """A start whose ``X'X`` is singular, or nearly so (off by 1e-5 and 1e-3): the trade made repairs it."""
        for seed in range(3):
            rng = np.random.default_rng(seed)
            points, pools = _confounded_points(rng, off)
            f = _interaction_rows(points)
            f_cand, f_fixed, rows, segment = _blocked_start(f, sizes, rng, n_fixed=n_fixed, pools=pools[: len(sizes)])
            assert _condition_number(f_cand, f_fixed, rows) > (1e12 if off == 0 else 0.1 / off**2)
            criterion = _blocked_criterion(name, f, f_cand, segment)
            expected = _one_by_one(f_cand, f_fixed, rows, criterion)
            assert expected is not None
            assert np.linalg.matrix_rank(np.vstack([f_fixed, f_cand[expected]])) == f_cand.shape[1]
            np.testing.assert_array_equal(_interchange_blocks(f_cand, f_fixed, rows, criterion), expected)

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("sizes", _BLOCK_SIZES)
    @pytest.mark.parametrize("n_fixed", [0, 3])
    @pytest.mark.parametrize("grid", [False, True])
    def test_a_factor_partly_confounded_with_the_blocks(
        self, name: str, sizes: tuple[int, ...], n_fixed: int, grid: bool
    ) -> None:
        """Off by 0.1: a condition number above 1e3, and still low enough to score the trades through the inverse."""
        for seed in (2, 9, 36):
            rng = np.random.default_rng(seed)
            points, pools = _confounded_points(rng, 0.1, grid=grid)
            f = _interaction_rows(points)
            f_cand, f_fixed, rows, segment = _blocked_start(f, sizes, rng, n_fixed=n_fixed, pools=pools[: len(sizes)])
            assert 1e3 < _condition_number(f_cand, f_fixed, rows) < search._WELL_CONDITIONED
            criterion = _blocked_criterion(name, f, f_cand, segment)
            expected = _one_by_one(f_cand, f_fixed, rows, criterion)
            assert expected is not None
            np.testing.assert_array_equal(_interchange_blocks(f_cand, f_fixed, rows, criterion), expected)

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("sizes", _BLOCK_SIZES)
    @pytest.mark.parametrize("n_fixed", [0, 3])
    def test_a_grid_nearly_confounded_with_the_blocks(self, name: str, sizes: tuple[int, ...], n_fixed: int) -> None:
        """Off by 1e-3 on a grid, where the best trades differ by 1e-5 or less: ``X'X`` has a condition number of 1e7.

        The inverse of such an ``X'X`` scores the trades of A and I to 3 digits: enough to tell trades of points
        drawn at random apart, and too few here.
        """
        for seed in (0, 2, 6, 8, 9, 11):
            rng = np.random.default_rng(seed)
            points, pools = _confounded_points(rng, 1e-3, grid=True)
            f = _interaction_rows(points)
            f_cand, f_fixed, rows, segment = _blocked_start(f, sizes, rng, n_fixed=n_fixed, pools=pools[: len(sizes)])
            assert 1e7 < _condition_number(f_cand, f_fixed, rows) < 1e10
            criterion = _blocked_criterion(name, f, f_cand, segment)
            expected = _one_by_one(f_cand, f_fixed, rows, criterion)
            assert expected is not None
            np.testing.assert_array_equal(_interchange_blocks(f_cand, f_fixed, rows, criterion), expected)

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("confounded", [False, True])
    def test_of_trades_that_tie_the_first_is_made(self, name: str, confounded: bool) -> None:
        """On a grid many trades are equally good: the first of them, in the order of the pairs, is the one made."""
        grid = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=2)))
        f = _interaction_rows(grid)
        low, high = np.flatnonzero(grid[:, 0] < 0), np.flatnonzero(grid[:, 0] > 0)
        for seed in (0, 1, 2, 5, 7, 9):  # starts that a trade improves, with two or more trades the best
            rng = np.random.default_rng(seed)
            pools = [low, high] if confounded else None
            f_cand, f_fixed, rows, segment = _blocked_start(f, (6, 6), rng, pools=pools)
            assert (_condition_number(f_cand, f_fixed, rows) > search._WELL_CONDITIONED) == confounded
            criterion = _blocked_criterion(name, f, f_cand, segment)
            trades = _trade_values(f_cand, f_fixed, rows, criterion)
            values = np.array([value for value, _ in trades])
            tied = np.flatnonzero(values >= values.max() - 1e-9)
            assert len(tied) > 1
            np.testing.assert_array_equal(_one_by_one(f_cand, f_fixed, rows, criterion), trades[tied[0]][1])
            np.testing.assert_array_equal(_interchange_blocks(f_cand, f_fixed, rows, criterion), trades[tied[0]][1])

    @pytest.mark.parametrize("name", _CRITERIA)
    def test_none_when_no_trade_gains(self, name: str) -> None:
        """Each block holds the four corners: a trade of the same corner changes nothing, and any other loses."""
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=2)))
        f = np.column_stack([np.ones(4), corners])
        f_cand, f_fixed, _, segment = _blocked_start(f, (4, 4), np.random.default_rng(0))
        rows = np.arange(8)
        criterion = _blocked_criterion(name, f, f_cand, segment)
        values = [value for value, _ in _trade_values(f_cand, f_fixed, rows, criterion)]
        x = f_cand[rows]
        assert max(values) == pytest.approx(criterion.value(x.T @ x), abs=1e-12)
        assert _interchange_blocks(f_cand, f_fixed, rows, criterion) is None

    @pytest.mark.parametrize("name", _CRITERIA)
    def test_none_when_every_trade_confounds_a_factor(self, name: str) -> None:
        """A 2^2 factorial in two blocks of two, the interaction confounded: any trade confounds a main effect."""
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=2)))
        f = np.column_stack([np.ones(4), corners])
        f_cand, f_fixed, _, segment = _blocked_start(f, (2, 2), np.random.default_rng(0))
        rows = np.array([0, 3, 4 + 1, 4 + 2])
        assert _condition_number(f_cand, f_fixed, rows) == pytest.approx(1.0)
        criterion = _blocked_criterion(name, f, f_cand, segment)
        assert all(value == -np.inf for value, _ in _trade_values(f_cand, f_fixed, rows, criterion))
        assert _interchange_blocks(f_cand, f_fixed, rows, criterion) is None

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("seed", [1, 5, 8, 9, 12])
    def test_trades_that_leave_a_singular_design(self, name: str, seed: int) -> None:
        """Six runs at the corners of a square for four terms and a block: two of the nine trades cannot be fitted."""
        f = _interaction_rows(np.array(list(itertools.product((-1.0, 1.0), repeat=2))))
        f_cand, f_fixed, rows, segment = _blocked_start(f, (3, 3), np.random.default_rng(seed))
        assert _condition_number(f_cand, f_fixed, rows) < 20
        criterion = _blocked_criterion(name, f, f_cand, segment)
        assert sum(value == -np.inf for value, _ in _trade_values(f_cand, f_fixed, rows, criterion)) == 2
        expected = _one_by_one(f_cand, f_fixed, rows, criterion)
        assert (expected is None) == (seed in (5, 8))
        result = _interchange_blocks(f_cand, f_fixed, rows, criterion)
        if expected is None:
            assert result is None
        else:
            np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("name", ["A", "I"])
    def test_none_when_no_trade_repairs_the_start(self, name: str) -> None:
        """Runs at two points cannot estimate a model of seven terms, whichever blocks they are in."""
        rng = np.random.default_rng(0)
        f = _interaction_rows(rng.uniform(-1, 1, (30, 3)))
        f_cand, f_fixed, rows, segment = _blocked_start(f, (8, 8), rng, pools=[np.array([0, 1])] * 2)
        criterion = _blocked_criterion(name, f, f_cand, segment)
        assert _interchange_blocks(f_cand, f_fixed, rows, criterion) is None

    @pytest.mark.parametrize("name", _CRITERIA)
    def test_none_when_the_new_runs_fill_one_block(self, name: str) -> None:
        """Runs added to fixed runs in one new block have no other block to trade with."""
        rng = np.random.default_rng(0)
        f = _interaction_rows(rng.uniform(-1, 1, (30, 3)))
        f_cand, f_fixed, rows, segment = _blocked_start(f, (8,), rng, n_fixed=6)
        criterion = _blocked_criterion(name, f, f_cand, segment)
        assert _interchange_blocks(f_cand, f_fixed, rows, criterion) is None

    @pytest.mark.parametrize("name", _CRITERIA)
    @pytest.mark.parametrize("confounded", [False, True])
    def test_trades_scored_a_few_at_a_time(self, name: str, confounded: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        """The trades are scored in chunks to bound the memory: chunks of 7 trades give the trade one chunk gives."""
        rng = np.random.default_rng(1)
        points, pools = _confounded_points(rng, 0.0)
        f = _interaction_rows(points)
        f_cand, f_fixed, rows, segment = _blocked_start(
            f, (6, 5, 5), rng, n_fixed=3, pools=pools if confounded else None
        )
        assert (_condition_number(f_cand, f_fixed, rows) > search._WELL_CONDITIONED) == confounded
        criterion = _blocked_criterion(name, f, f_cand, segment)
        expected = _interchange_blocks(f_cand, f_fixed, rows, criterion)
        np.testing.assert_array_equal(expected, _one_by_one(f_cand, f_fixed, rows, criterion))
        monkeypatch.setattr(search, "_TRADE_ENTRIES", 7 * f_cand.shape[1] ** 2)
        np.testing.assert_array_equal(_interchange_blocks(f_cand, f_fixed, rows, criterion), expected)
