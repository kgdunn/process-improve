"""Blocking in ``generate_design(n_blocks=...)`` and ``augment_design(..., "add_blocks")``."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import _blocking, augment_design, generate_design
from process_improve.experiments._blocking import confounding_blocks, exchange_blocks
from process_improve.experiments.factor import Factor


def _factors(k: int) -> list[Factor]:
    return [Factor(name=f"x{i}", low=0, high=10) for i in range(k)]


def _within_block_centred(x: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    out = x.copy()
    for b in np.unique(blocks):
        out[blocks == b] -= x[blocks == b].mean(axis=0)
    return out


@pytest.mark.parametrize(("k", "n_blocks"), [(3, 2), (4, 2), (4, 4), (5, 4), (6, 8), (7, 8)])
def test_factorial_blocks_are_orthogonal_to_main_effects_and_interactions(k: int, n_blocks: int) -> None:
    """With blocks from confounded words, main effects and 2FIs keep their full information."""
    result = generate_design(_factors(k), "full_factorial", n_blocks=n_blocks, n_center_points=0)
    x = result.design[[f"x{i}" for i in range(k)]].to_numpy(dtype=float)
    blocks = result.design["Block"].to_numpy()
    model = np.column_stack([x, *[x[:, i] * x[:, j] for i in range(k) for j in range(i + 1, k)]])
    centred = _within_block_centred(model, blocks)
    # Every main effect stays orthogonal to blocks; 2FIs too, except any the blocks confound.
    confounded = set(result.metadata["blocking"]["confounded_with"])
    assert np.allclose(centred[:, :k], x)
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    for column, (i, j) in zip(centred.T[k:], pairs, strict=True):
        if f"x{i}:x{j}" not in confounded:
            np.testing.assert_allclose(column, x[:, i] * x[:, j])
    assert np.all(np.bincount(blocks)[1:] == len(x) // n_blocks)


def test_four_blocks_of_a_two_to_the_four_confound_only_one_interaction() -> None:
    """Every 4-block scheme of a 2^4 confounds some two-factor interaction; never a main effect (#bug: D was)."""
    result = generate_design(_factors(4), "full_factorial", n_blocks=4, n_center_points=0)
    confounded = result.metadata["blocking"]["confounded_with"]
    sizes = [len(word.split(":")) for word in confounded]
    assert min(sizes) >= 2  # no single factor
    assert sizes.count(2) == 1


def test_runs_are_randomised_within_blocks_and_blocks_run_in_turn() -> None:
    result = generate_design(_factors(4), "full_factorial", n_blocks=2, n_center_points=2, random_state=3)
    blocks = result.design["Block"].tolist()
    assert blocks == sorted(blocks)
    assert blocks.count(1) == blocks.count(2) == 9


@pytest.mark.parametrize(("design_type", "k", "method"), [("box_behnken", 4, "exchange"), ("dsd", 6, "foldover_pairs")])
def test_other_designs_keep_their_main_effects_beside_the_blocks(design_type: str, k: int, method: str) -> None:
    """A Box-Behnken design is blocked by exchange; a definitive screening design by its fold-over pairs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the blocked screening design leaves no error for its analysis
        result = generate_design(_factors(k), design_type, n_blocks=2)
    assert result.metadata["blocking"]["method"] == method
    x = result.design[[f"x{i}" for i in range(k)]].to_numpy(dtype=float)
    blocks = result.design["Block"].to_numpy()
    # Main effects keep (nearly) all of their information once each block has its own mean.
    full = (x - x.mean(axis=0)).T @ (x - x.mean(axis=0))
    blocked = _within_block_centred(x, blocks).T @ _within_block_centred(x, blocks)
    assert np.linalg.det(blocked) >= 0.95 * np.linalg.det(full)


def test_a_model_the_design_cannot_estimate_in_one_block_is_passed_over() -> None:
    """With center runs as their only third level, the squares of two factors are the same column.

    The quadratic model is then singular however the runs are split, and the exchange used to
    maximize a determinant that was rounding error: the blocks it picked differed between platforms.
    The third factor is categorical, so its center runs sit at its labels, coded -1 and +1.
    """
    cube = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    design = np.vstack([cube, cube, [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]])
    blocking = exchange_blocks(design, 2, np.random.default_rng(42))
    assert blocking.model == "interactions"


def test_a_factorial_with_a_categorical_factor_keeps_its_model_beside_the_blocks() -> None:
    """Center runs hold a categorical factor at a label, but the other runs are a regular factorial all the same.

    Its two replicates are the two blocks, which keep nearly all of the interactions model's information: with one
    center run in each block, the supplier's label there differs between them.
    """
    factors = [*_factors(2), Factor(name="supplier", type="categorical", levels=["A", "B"])]
    result = generate_design(factors, "full_factorial", n_blocks=2, n_replicates=2, n_center_points=2, random_state=42)
    assert result.metadata["blocking"]["method"] == "whole_replicates"
    assert result.metadata["blocking"]["partly_confounded_with"] == {"supplier": pytest.approx(1 / 81)}
    x = result.design[["x0", "x1"]].to_numpy(dtype=float)
    supplier = result.design["supplier"].map({"A": -1.0, "B": 1.0}).to_numpy(dtype=float)
    x = np.column_stack([x, supplier])
    model = np.column_stack([x, x[:, 0] * x[:, 1], x[:, 0] * x[:, 2], x[:, 1] * x[:, 2]])
    full = (model - model.mean(axis=0)).T @ (model - model.mean(axis=0))
    blocked = _within_block_centred(model, result.design["Block"].to_numpy())
    assert np.linalg.det(blocked.T @ blocked) / np.linalg.det(full) > 0.98


def test_a_later_start_must_beat_an_earlier_one_by_more_than_rounding(monkeypatch) -> None:
    """Starts that reach the same value, to rounding, keep the first: rounding differs between platforms."""
    design = np.vstack([np.array(list(itertools.product((-1.0, 1.0), repeat=3)))] * 2)
    values = iter([5.0, 5.0 + 1e-14, 5.0 - 1e-14, 5.0 + 2e-14])
    monkeypatch.setattr(_blocking, "_climb", lambda _x, labels, _n_blocks: (labels.copy(), next(values)))
    first = np.random.default_rng(0).permutation(np.arange(16) % 2)
    blocking = exchange_blocks(design, 2, np.random.default_rng(0))
    np.testing.assert_array_equal(blocking.labels, first + 1)


def test_blocks_must_be_a_power_of_two_for_a_factorial() -> None:
    with pytest.raises(ValueError, match="2, 4, 8"):
        confounding_blocks(np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=float), 3, ["a", "b"])


def test_too_many_blocks_for_the_runs_raises() -> None:
    with pytest.raises(ValueError, match="between 2 and half"):
        exchange_blocks(np.eye(4), 3, np.random.default_rng(1))


def test_blocks_with_fixed_runs_raise_unless_the_exchange_blocks_them() -> None:
    """E-optimal designs are blocked afterwards, which cannot move runs already made; D-optimal ones block them in."""
    fixed = pd.DataFrame({"x0": [0.0], "x1": [0.0]})
    with pytest.raises(ValueError, match="fixed_runs"):
        generate_design(_factors(2), "e_optimal", budget=8, fixed_runs=fixed, n_blocks=2)
    result = generate_design(_factors(2), "d_optimal", budget=8, fixed_runs=fixed, n_blocks=2)
    assert result.design["Block"].iloc[0] == 1
    assert (result.design["Block"].iloc[1:] == 2).all()


def test_add_blocks_never_confounds_a_main_effect() -> None:
    """augment_design used ABCD and ABC as generators for 4 blocks, whose product D is a main effect."""
    base = generate_design(_factors(4), "full_factorial", n_center_points=0)
    design = base.design[[f"x{i}" for i in range(4)]]
    result = augment_design(design, "add_blocks", n_additional_runs=4)
    blocks = np.array([row["Block"] for row in result["augmented_design"]])
    x = design.to_numpy(dtype=float)
    np.testing.assert_allclose(_within_block_centred(x, blocks), x)
    assert all(len(word) >= 4 for word in result["confounded_with"])


class TestCentralCompositeBlocks:
    """A CCD is blocked by its portions: the axial runs in one block, the cube runs in the others (#513)."""

    @staticmethod
    def _quadratic_terms(x: np.ndarray) -> np.ndarray:
        k = x.shape[1]
        pairs = [x[:, i] * x[:, j] for i in range(k) for j in range(i + 1, k)]
        return np.column_stack([x, *pairs, x**2])

    def _block_correlation(self, result, k: int) -> float:
        """Largest |correlation| between a block indicator and any term of the full quadratic model."""
        x = result.design[[f"x{i}" for i in range(k)]].to_numpy(dtype=float)
        blocks = result.design["Block"].to_numpy()
        indicators = np.column_stack([(blocks == b).astype(float) for b in np.unique(blocks)])
        terms = self._quadratic_terms(x)
        a, b = indicators - indicators.mean(axis=0), terms - terms.mean(axis=0)
        return float(np.max(np.abs(a.T @ b) / np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))))

    @pytest.mark.parametrize(("k", "n_replicates"), [(2, 1), (3, 1), (4, 1), (3, 2)])
    def test_two_blocks_are_orthogonal_to_the_quadratic_model(self, k: int, n_replicates: int) -> None:
        result = generate_design(_factors(k), "ccd", n_blocks=2, n_center_points=6, n_replicates=n_replicates)
        blocking = result.metadata["blocking"]
        assert (blocking["method"], blocking["orthogonal"]) == ("ccd_portions", True)
        assert result.metadata["alpha_rule"] == "orthogonal_blocks"
        assert self._block_correlation(result, k) == pytest.approx(0.0, abs=1e-12)
        cube_runs = n_replicates * 2**k
        assert sorted(np.bincount(result.design["Block"])[1:].tolist()) == sorted(
            [cube_runs + 3, (result.n_runs - cube_runs - 3)]
        )

    def test_two_factors_in_two_blocks_take_root_two(self) -> None:
        """Montgomery's example: a 2^2 cube and three center runs per block is rotatable and orthogonally blocked."""
        result = generate_design(_factors(2), "ccd", n_blocks=2, n_center_points=6)
        assert result.alpha == pytest.approx(np.sqrt(2))

    def test_three_blocks_split_the_cube_by_confounding(self) -> None:
        """With two center runs in each cube block, all three blocks are orthogonal to every term."""
        result = generate_design(_factors(3), "ccd", n_blocks=3, n_center_points=4)
        assert result.metadata["blocking"]["confounded_with"] == ["x0:x1:x2"]
        assert result.metadata["blocking"]["orthogonal"]
        assert self._block_correlation(result, 3) == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize(
        ("k", "centers", "cube", "printed"),
        [(3, [2, 2, 2], "full", 1.63299), (4, [2, 2, 2], "full", 2.0), (5, [6, 1], "fractional", 2.0)],
    )
    def test_center_runs_given_by_block_give_nist_s_axial_distances(
        self, k: int, centers: list[int], cube: str, printed: float
    ) -> None:
        """NIST/SEMATECH e-Handbook 5.3.3.6.4, Tables 3.30 to 3.32: each block holds the center runs it is given."""
        result = generate_design(_factors(k), "ccd", n_blocks=len(centers), n_center_points=centers, cube=cube)
        assert result.alpha == pytest.approx(printed, abs=5e-6)
        x = result.design[[f"x{i}" for i in range(k)]].to_numpy(dtype=float)
        center = np.all(np.isclose(x, 0.0), axis=1)
        counts = np.bincount(result.design["Block"][center], minlength=len(centers) + 1)[1:]
        assert counts.tolist() == centers
        assert result.metadata["blocking"]["orthogonal"]
        assert self._block_correlation(result, k) == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize(
        ("centers", "n_blocks", "design_type", "message"),
        [
            ([2, 3, 2], 3, "ccd", "same number of center runs"),
            ([2, 2], 3, "ccd", "each block of a blocked central composite design"),
            ([2, 2, 2], None, "ccd", "each block of a blocked central composite design"),
            ([-1, 2, 2], 3, "ccd", "whole number >= 0"),
            ([2.5, 2.5, 2], 3, "ccd", "whole number >= 0"),
            ([2, 2], 2, "full_factorial", "each block of a blocked central composite design"),
        ],
    )
    def test_center_runs_by_block_are_refused_where_they_cannot_be_honored(
        self, centers: list[float], n_blocks: int | None, design_type: str, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            generate_design(_factors(3), design_type, n_blocks=n_blocks, n_center_points=centers)

    def test_a_total_puts_the_center_runs_where_the_cube_blocks_can_share_them(self) -> None:
        """Six center runs in three blocks are two in each, as in Table 3.30: three could not be split in two."""
        result = generate_design(_factors(3), "ccd", n_blocks=3, n_center_points=6)
        assert result.alpha == pytest.approx(1.63299, abs=5e-6)

    @pytest.mark.parametrize("k", [2, 3, 4])
    @pytest.mark.parametrize(("n_blocks", "n_replicates"), [(2, 1), (3, 1), (3, 2), (4, 3), (5, 1), (5, 2)])
    @pytest.mark.parametrize("centers", [None, 0, 1, 2, 5, 6, 7])
    @pytest.mark.filterwarnings("ignore:Splitting this central composite")
    @pytest.mark.filterwarnings("ignore:This 'ccd' design sets factors beyond")
    def test_blocks_called_orthogonal_are(self, k: int, n_blocks: int, n_replicates: int, centers: int | None) -> None:
        """Every number of center runs gives blocks orthogonal to the lines and squares, as ``alpha_rule`` says.

        Three center runs, the default, put one with a cube of two blocks, and the squares were correlated with
        them. ``orthogonal`` says whether the interactions are clear too: four blocks of a 2^4 lose one.
        """
        if k == 2 and n_blocks == 5 and n_replicates == 1:
            n_replicates = 4  # four blocks of one run each would confound the main effects
        result = generate_design(
            _factors(k), "ccd", n_blocks=n_blocks, n_replicates=n_replicates, n_center_points=centers
        )
        assert result.metadata["alpha_rule"] == "orthogonal_blocks"
        x = result.design[[f"x{i}" for i in range(k)]].to_numpy(dtype=float)
        blocks = result.design["Block"].to_numpy()
        indicators = (blocks[:, None] == np.unique(blocks)).astype(float)
        products = np.abs((indicators - indicators.mean(axis=0)).T @ self._quadratic_terms(x)).max(axis=0)
        n_pairs = k * (k - 1) // 2
        lines_and_squares = [*products[:k], *products[k + n_pairs :]]
        assert max(lines_and_squares) < 1e-9
        assert result.metadata["blocking"]["orthogonal"] == bool(products.max() < 1e-9)

    def test_a_chosen_alpha_is_kept_and_its_blocks_reported(self) -> None:
        result = generate_design(_factors(3), "ccd", n_blocks=2, alpha="rotatable")
        assert result.alpha == pytest.approx(8**0.25)
        assert result.metadata["blocking"]["orthogonal"] is False

    def test_the_block_count_must_suit_the_portions(self) -> None:
        with pytest.raises(ValueError, match="2, 3, 5, 9"):
            generate_design(_factors(3), "ccd", n_blocks=4)

    def test_losing_an_interaction_to_blocks_warns(self) -> None:
        """Four cube blocks of a 2^4 confound a two-factor interaction, which the quadratic model then loses."""
        with pytest.warns(UserWarning, match=r"confounds x\d:x\d with blocks"):
            generate_design(_factors(4), "ccd", n_blocks=5)


def test_blocking_alpha_matches_the_orthogonality_condition() -> None:
    from process_improve.experiments._blocking import squares_orthogonal_to_blocks
    from process_improve.experiments.designs_response_surface import blocking_alpha

    alpha = blocking_alpha(8, 3, 3, 2)
    cube = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
    star = np.vstack([sign * alpha * np.eye(3)[i] for i in range(3) for sign in (-1, 1)])
    design = np.vstack([cube, np.zeros((3, 3)), star, np.zeros((2, 3))])
    labels = np.array([1] * 11 + [2] * 8)
    assert squares_orthogonal_to_blocks(design, labels)
    assert not squares_orthogonal_to_blocks(design * np.r_[np.ones(11), 1.1 * np.ones(8)][:, None], labels)


@pytest.mark.parametrize(
    ("n_cube_runs", "n_center_cube", "n_factors", "n_center_axial", "n_axial_replicates"),
    [(8, 3, 3, 2, 1), (16, 4, 4, 2, 1), (16, 6, 4, 3, 1), (8, 4, 3, 0, 2), (32, 6, 5, 4, 2)],
)
def test_blocking_center_points_inverts_blocking_alpha(
    n_cube_runs: int, n_center_cube: int, n_factors: int, n_center_axial: int, n_axial_replicates: int
) -> None:
    """The axial block's center runs for orthogonal blocking at blocking_alpha's alpha are the ones it was given."""
    from process_improve.experiments.designs_response_surface import blocking_alpha, blocking_center_points

    alpha = blocking_alpha(n_cube_runs, n_center_cube, n_factors, n_center_axial, n_axial_replicates)
    found = blocking_center_points(alpha, n_cube_runs, n_center_cube, n_factors, n_axial_replicates)
    assert found == pytest.approx(n_center_axial)


def test_blocking_center_points_of_box_and_drapers_exercise_15_8_and_a_rotatable_alpha_too_small() -> None:
    """The star run twice at alpha = 2**0.5 needs no center run; at 8**0.25 with no cube center runs, no count fits."""
    from process_improve.experiments.designs_response_surface import blocking_center_points

    assert blocking_center_points(2**0.5, 8, 4, 3, n_axial_replicates=2) == 0.0
    assert blocking_center_points(8**0.25, 8, 0, 3) < 0
    with pytest.raises(ValueError, match="alpha must be positive"):
        blocking_center_points(0.0, 8, 4, 3)


def _climbed_afresh(x: np.ndarray, labels: np.ndarray, n_blocks: int) -> np.ndarray:
    """Climb as the exchange was first written: score every swap afresh and keep the first that gains."""
    value = _blocking._within_block_information(x, labels, n_blocks)
    for _ in range(_blocking._EXCHANGE_PASSES):
        improved = False
        for i, j in itertools.combinations(range(len(labels)), 2):
            if labels[i] == labels[j]:
                continue
            labels[i], labels[j] = labels[j], labels[i]
            trial = _blocking._within_block_information(x, labels, n_blocks)
            if trial > value + _blocking._EXCHANGE_GAIN:
                value, improved = trial, True
            else:
                labels[i], labels[j] = labels[j], labels[i]
        if not improved:
            break
    return labels


def test_a_swap_s_gain_is_the_change_in_the_within_block_information() -> None:
    """Scored from one inverse, each swap's gain is the change in ``log det(Xc'Xc)`` scored afresh (#1593)."""
    rng = np.random.default_rng(3)
    x = _blocking._model_columns(rng.choice([-1.0, 0.0, 1.0], size=(13, 3)), "quadratic")
    labels = np.arange(13) % 3  # blocks of 5, 4 and 4 runs
    value = _blocking._within_block_information(x, labels, 3)
    for run in range(13):
        others = np.flatnonzero(labels != labels[run])
        afresh = []
        for other in others:
            swapped = labels.copy()
            swapped[[run, other]] = swapped[[other, run]]
            afresh.append(_blocking._within_block_information(x, swapped, 3) - value)
        gains, afresh = _blocking._swap_gains(x, labels, 3, run, others), np.array(afresh)
        # a swap that leaves a column inestimable scores -inf, or rounding error afresh: neither is kept
        assert np.array_equal(gains > _blocking._EXCHANGE_GAIN, afresh > _blocking._EXCHANGE_GAIN)
        kept = afresh > -10
        assert (~kept).sum() < len(kept)
        np.testing.assert_allclose(gains[kept], afresh[kept], atol=1e-9)


#: A Box-Behnken design of three factors with one center run: in four blocks its quadratic columns can start
#: singular while ``slogdet`` still finds a finite value, and the inverse of the screen is rounding error.
_BOX_BEHNKEN = np.array(
    [
        np.where(np.arange(3) == i, a, np.where(np.arange(3) == j, b, 0.0))
        for i, j in itertools.combinations(range(3), 2)
        for a in (-1.0, 1.0)
        for b in (-1.0, 1.0)
    ]
    + [[0.0, 0.0, 0.0]]
)


#: Runs 11 and 12 are the same: swapping their blocks gains nothing, which the screen's rounding can score just
#: above ``_EXCHANGE_GAIN`` and scoring afresh just below, so the screen keeps a margin. It starts singular.
_TWO_IDENTICAL_RUNS = np.array(
    [
        [1, 1, 1, 1, -1],
        [1, 1, 0, -1, 0],
        [-1, -1, 1, 0, 0],
        [-1, 0, 0, 0, 0],
        [-1, 0, 1, -1, -1],
        [-1, 1, 1, 1, 0],
        [1, 1, 1, 1, -1],
        [-1, -1, 0, 0, 0],
        [-1, 0, 1, -1, 1],
        [-1, 1, 0, -1, 1],
        [1, 0, -1, -1, -1],
        [-1, 0, -1, 0, 0],
        [-1, 0, -1, 0, 0],
        [1, 1, 0, 1, -1],
        [1, -1, -1, 0, 0],
        [-1, 1, -1, 0, 1],
        [1, 1, 1, -1, 1],
        [1, -1, 0, -1, 0],
        [-1, -1, -1, 0, 0],
        [-1, -1, -1, -1, 1],
        [1, 0, -1, 1, 1],
        [1, -1, 1, -1, 1],
    ],
    dtype=float,
)
_TWO_IDENTICAL_RUNS_START = np.array([1, 1, 0, 1, 1, 0, 2, 2, 0, 1, 2, 0, 0, 2, 0, 1, 0, 1, 2, 0, 2, 2])


@pytest.mark.parametrize(
    ("design", "model", "n_blocks", "seed"),
    [
        (np.array(list(itertools.product((-1.0, 1.0), repeat=5))), "interactions", 4, 0),
        (np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3))), "interactions", 3, 0),
        (np.random.default_rng(5).uniform(-1, 1, size=(30, 4)), "interactions", 5, 0),
        *((_BOX_BEHNKEN, "quadratic", 4, seed) for seed in (2, 9, 12, 17)),
        (_TWO_IDENTICAL_RUNS, "quadratic", 3, None),
    ],
)
def test_the_climb_keeps_the_swaps_that_scoring_each_afresh_keeps(design, model, n_blocks, seed) -> None:
    """The swaps screened together reach the blocks that scoring each swap afresh reaches, swap for swap (#1593)."""
    x = _blocking._model_columns(design, model)
    start = (
        _TWO_IDENTICAL_RUNS_START
        if seed is None
        else np.random.default_rng(seed).permutation(np.arange(len(x)) % n_blocks)
    )
    climbed, _ = _blocking._climb(x, start.copy(), n_blocks)
    np.testing.assert_array_equal(climbed, _climbed_afresh(x, start.copy(), n_blocks))
