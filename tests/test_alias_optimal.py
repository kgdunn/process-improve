"""Alias-optimal designs: least aliasing of the terms left out of the model, at a D-efficiency floor.

Jones and Nachtsheim (2011, Technometrics 53(1), 62-71) minimize ``tr(A'A)``, with
``A = (X1'X1)^-1 X1'X2`` the alias matrix, among the designs whose D-efficiency is at least a
fraction of the D-optimal design's. The tests compute both measures from their definitions
and check the search against every possible design on small cases.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Constraint, Factor, designs_alias, evaluate_design, generate_design
from process_improve.experiments.designs_alias import _swap_measures, alias_measures


def factors_named(names: str) -> list[Factor]:
    return [Factor(name=name, low=-1, high=1) for name in names]


def grid(names: str, levels: tuple[float, ...] = (-1.0, 1.0)) -> pd.DataFrame:
    return pd.DataFrame(list(itertools.product(levels, repeat=len(names))), columns=list(names))


def columns(x: np.ndarray, model: str) -> np.ndarray:
    """Return the model's columns for the settings ``x``: the intercept, the factors, then the larger terms."""
    pairs = list(itertools.combinations(range(x.shape[1]), 2))
    found = [np.ones(len(x)), *x.T]
    if model in ("interactions", "quadratic"):
        found += [x[:, i] * x[:, j] for i, j in pairs]
    if model == "quadratic":
        found += list((x**2).T)
    return np.column_stack(found)


def measures(x: np.ndarray, model: str, larger: str) -> tuple[float, float]:
    """Return ``log det(X1'X1)`` and ``tr(A'A)`` from their definitions."""
    primary, whole = columns(x, model), columns(x, larger)
    alias = whole[:, primary.shape[1] :]
    information = primary.T @ primary
    return float(np.linalg.slogdet(information)[1]), float((np.linalg.solve(information, primary.T @ alias) ** 2).sum())


def every_design(
    candidates: np.ndarray, n_runs: int, model: str, larger: str, fixed: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``log det(X1'X1)`` and ``tr(A'A)`` of every design of ``n_runs`` candidates, repeats allowed.

    The ``fixed`` settings, when given, are in every design beside the ``n_runs`` candidates.
    """
    primary, whole = columns(candidates, model), columns(candidates, larger)
    alias = whole[:, primary.shape[1] :]
    held = columns(candidates[:0] if fixed is None else fixed, larger)
    held_primary, held_alias = held[:, : primary.shape[1]], held[:, primary.shape[1] :]
    rows = np.array(list(itertools.combinations_with_replacement(range(len(candidates)), n_runs)))
    information = np.einsum("dnp,dnq->dpq", primary[rows], primary[rows]) + held_primary.T @ held_primary
    cross = np.einsum("dnp,dnq->dpq", primary[rows], alias[rows]) + held_primary.T @ held_alias
    estimable = np.linalg.matrix_rank(information, tol=1e-8) == primary.shape[1]
    log_det, total = np.full(len(rows), -np.inf), np.full(len(rows), np.inf)
    log_det[estimable] = np.linalg.slogdet(information[estimable])[1]
    total[estimable] = (np.linalg.solve(information[estimable], cross[estimable]) ** 2).sum(axis=(1, 2))
    return log_det, total


def settings(result, names: str) -> np.ndarray:
    return result.design[list(names)].to_numpy(float)


def build(names: str, budget: int, **kwargs):
    kwargs = {"model_type": "main_effects", "random_state": 1, "factors": factors_named(names)} | kwargs
    return generate_design(design_type="alias_optimal", budget=budget, **kwargs)


@pytest.fixture(params=["exchanges", "every design"])
def searched(request, monkeypatch):
    """Search by the exchanges, or score every design: these grids are small enough for both (#1653)."""
    if request.param == "exchanges":
        monkeypatch.setattr(designs_alias, "_EVERY_DESIGN_WORK", 0)
        yield
        return
    scored = []
    every = designs_alias._every_design
    monkeypatch.setattr(designs_alias, "_every_design", lambda *args: scored.append(every(*args)) or scored[-1])
    yield
    assert scored, "no design was searched"
    assert all(found is not None for found in scored), "the grid is too large to score every design"


# ---------------------------------------------------------------------------
# The two measures, and the search for the optimum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "budget", "model", "larger", "floor"),
    [
        ("ABCDE", 12, "main_effects", "interactions", 0.9),
        ("ABC", 10, "interactions", "quadratic", 0.85),
        ("ABC", 9, "main_effects", "quadratic", 0.95),
    ],
)
def test_the_reported_measures_are_those_of_the_definitions(names, budget, model, larger, floor):
    levels = (-1.0, 1.0) if larger == "interactions" else (-1.0, 0.0, 1.0)
    kwargs = {"model_type": model, "candidates": grid(names, levels)}
    found = build(names, budget, alias_terms=larger, min_d_efficiency=floor, **kwargs)
    log_det, total = measures(settings(found, names), model, larger)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(total, abs=1e-9)
    assert found.metadata["log_det_information"] == pytest.approx(log_det, abs=1e-9)

    d_optimal = generate_design(factors_named(names), "d_optimal", budget=budget, random_state=1, **kwargs)
    best, its_total = measures(settings(d_optimal, names), model, larger)
    n_coefficients = columns(np.zeros((1, len(names))), model).shape[1]
    relative = np.exp((log_det - best) / n_coefficients)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(relative, abs=1e-9)
    assert relative >= floor - 1e-9
    assert total <= its_total + 1e-9
    assert found.metadata["min_d_efficiency"] == floor
    assert found.metadata["model_type"] == model


@pytest.mark.parametrize("budget", [6, 7, 8])
def test_a_singular_start_is_ranked_last_not_refused(budget):
    """A start that cannot estimate the model has a log-determinant of minus infinity, which is ranked (#1169)."""
    factors = [Factor(name=name, low=-1, high=1) for name in "ABCDE"]
    result = generate_design(
        factors,
        design_type="alias_optimal",
        budget=budget,
        model_type="main_effects",
        alias_terms="interactions",
        random_state=0,
    )
    assert len(result.design) == budget


def test_evaluate_design_reports_the_same_aliasing():
    found = build("ABCDEF", 12)
    assessed = evaluate_design(found, model="main_effects", metric="alias_matrix", alias_terms="interactions")
    norm = assessed["alias_matrix"]["frobenius_norm"]
    assert norm**2 == pytest.approx(found.metadata["alias_sum_of_squares"], abs=1e-9)
    assert assessed["alias_matrix"]["alias_terms"] == found.metadata["alias_terms"]


@pytest.mark.parametrize(
    ("names", "budget", "levels", "model", "larger"),
    [
        ("ABC", 6, (-1.0, 1.0), "main_effects", "interactions"),
        ("ABCD", 6, (-1.0, 1.0), "main_effects", "interactions"),
        ("AB", 6, (-1.0, 0.0, 1.0), "main_effects", "quadratic"),
        ("AB", 7, (-1.0, 0.0, 1.0), "interactions", "quadratic"),
        ("ABC", 5, (-1.0, 0.0, 1.0), "main_effects", "interactions"),
    ],
)
@pytest.mark.usefixtures("searched")
def test_no_design_of_the_candidates_is_less_aliased_at_the_floor(names, budget, levels, model, larger):
    candidates = grid(names, levels)
    log_det, total = every_design(candidates.to_numpy(), budget, model, larger)
    n_coefficients = columns(candidates.to_numpy()[:1], model).shape[1]
    for floor in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7):
        least = total[log_det >= log_det.max() + n_coefficients * np.log(floor) - 1e-9].min()
        kwargs = {"model_type": model, "alias_terms": larger, "min_d_efficiency": floor, "candidates": candidates}
        found = build(names, budget, **kwargs)
        assert found.metadata["alias_sum_of_squares"] == pytest.approx(least, abs=1e-8), floor
        # the least aliased of the D-optimal designs found: no D-optimal design is less aliased, nor the design
        # returned when it is D-optimal itself
        of_d_optimal = found.metadata["alias_sum_of_squares_of_d_optimal"]
        assert of_d_optimal >= total[log_det >= log_det.max() - 1e-9].min() - 1e-8
        if floor == 1.0:
            assert of_d_optimal <= found.metadata["alias_sum_of_squares"] + 1e-8


@pytest.mark.usefixtures("searched")
def test_a_floor_near_zero_returns_a_design_that_can_estimate_the_model():
    """A singular design can come out of ``slogdet`` with a sign of 1 and a log det near -35 (#1653).

    A floor of 1e-6 let such a design through, and its meaningless ``tr(A'A)`` beat every design that can estimate
    the model; the exchanges then never stopped.
    """
    candidates = grid("AB", (-1.0, 0.0, 1.0))
    log_det, total = every_design(candidates.to_numpy(), 4, "interactions", "quadratic")
    least = total[log_det >= log_det.max() + 4 * np.log(1e-6) - 1e-9].min()
    found = build("AB", 4, model_type="interactions", min_d_efficiency=1e-6, candidates=candidates)
    assert np.linalg.matrix_rank(columns(settings(found, "AB"), "interactions")) == 4
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(least, abs=1e-8)


@pytest.mark.parametrize(("budget", "floor", "seed"), [(6, 0.6, 1), (8, 0.8, 3)])
def test_a_design_reached_under_the_floor_is_raised_back_to_it(monkeypatch, budget, floor, seed):
    """These seeds stopped at 0.599 and 1.185 (#1653): the way to the least aliased design passed under the floor."""
    monkeypatch.setattr(designs_alias, "_EVERY_DESIGN_WORK", 0)  # the grid is small enough to score every design
    candidates = grid("AB", (-1.0, 0.0, 1.0))
    log_det, total = every_design(candidates.to_numpy(), budget, "main_effects", "quadratic")
    least = total[log_det >= log_det.max() + 3 * np.log(floor) - 1e-9].min()
    kwargs = {"alias_terms": "quadratic", "min_d_efficiency": floor, "candidates": candidates, "random_state": seed}
    assert build("AB", budget, **kwargs).metadata["alias_sum_of_squares"] == pytest.approx(least, abs=1e-8)


def test_a_floor_out_of_reach_raises_nothing():
    """The exchanges stop where no single one raises ``log det(X1'X1)``, short of a floor no design meets."""
    candidates = grid("AB", (-1.0, 0.0, 1.0)).to_numpy()
    pool = (columns(candidates, "main_effects"), columns(candidates, "quadratic")[:, 3:])
    rows, held = np.array([0, 0, 4, 4, 8, 8]), (pool[0][:0], pool[1][:0])  # on the diagonal: A and B confounded
    assert designs_alias._raised(rows, pool, np.inf, None, held, None) is None
    floor = every_design(candidates, 6, "main_effects", "quadratic")[0].max() + 3 * np.log(0.9)
    raised = designs_alias._raised(rows, pool, floor, None, held, None)
    assert alias_measures(pool[0][raised], pool[1][raised])[0] >= floor


def cut_grid() -> pd.DataFrame:
    """Return the five-level grid of two factors cut by ``A + B <= 1``: the 22 points the library builds for it."""
    found = grid("AB", (-1.0, -0.5, 0.0, 0.5, 1.0))
    return found[found["A"] + found["B"] <= 1].reset_index(drop=True)


def test_a_pair_exchange_gains_where_one_run_at_a_time_stops():
    """A design the single exchange leaves at 0.896 (#1653): only two runs moved together reach a less aliased one."""
    candidates = cut_grid().to_numpy()
    pool, held = (columns(candidates, "main_effects"), columns(candidates, "quadratic")[:, 3:]), (np.empty((0, 3)),) * 2
    index = {tuple(row): i for i, row in enumerate(candidates)}
    rows = np.array([index[point] for point in [(1, 0), (-1, -0.5), (0, 1), (0, 1), (-1, 0.5), (1, -1), (0, -1)]])
    floor = np.log(224 * 0.8**3)  # det(X1'X1) of the D-optimal seven runs is 224
    _, log_det, total = designs_alias._least_aliased(rows, pool, floor, None, held, None)
    assert (log_det, total) == pytest.approx(alias_measures(pool[0][rows], pool[1][rows]))
    paired, paired_log_det, paired_total = designs_alias._pair_exchanged(rows, pool, floor, held, None)
    assert paired_log_det >= floor
    assert paired_total < total - 0.01
    assert (paired_log_det, paired_total) == pytest.approx(alias_measures(pool[0][paired], pool[1][paired]))
    assert designs_alias._polished(rows, pool, floor, held, None)[2] == pytest.approx(0.8058, abs=1e-4)
    # with a floor no design reaches, every pair is passed over and nothing is exchanged
    assert designs_alias._pair_exchanged(rows, pool, np.inf, held, None) is None


@pytest.mark.slow
@pytest.mark.parametrize("floor", [0.8, 0.7])
def test_the_grid_cut_by_a_constraint_reaches_the_least_aliased_design_at_every_seed(floor):
    """At floors 0.8 and 0.7, 7 and 8 seeds of 10 missed the least aliased design before the pair exchange (#1653)."""
    log_det, total = every_design(cut_grid().to_numpy(), 7, "main_effects", "quadratic")
    least = total[log_det >= log_det.max() + 3 * np.log(floor) - 1e-9].min()
    rule = Constraint(expression="A + B <= 1")
    for seed in range(1, 5):
        kwargs = {"alias_terms": "quadratic", "min_d_efficiency": floor, "constraints": [rule], "random_state": seed}
        assert build("AB", 7, **kwargs).metadata["alias_sum_of_squares"] == pytest.approx(least, abs=1e-8), seed


@pytest.mark.parametrize(
    ("names", "budget", "levels", "model", "larger", "fixed"),
    [
        ("ABC", 7, (-1.0, 1.0), "main_effects", "interactions", [(1.0, 1.0, 1.0), (1.0, 1.0, -1.0)]),
        ("AB", 6, (-1.0, 0.0, 1.0), "main_effects", "quadratic", [(0.0, 0.0), (0.0, 0.0)]),
        ("AB", 6, (-1.0, 0.0, 1.0), "interactions", "quadratic", [(1.0, 1.0), (-1.0, 0.0)]),
    ],
)
@pytest.mark.usefixtures("searched")
def test_fixed_runs_are_kept_and_no_design_that_keeps_them_is_less_aliased(names, budget, levels, model, larger, fixed):
    """The floor is set from the D-optimal design that holds the fixed runs, and each exchange scores them (#1653)."""
    candidates, held = grid(names, levels), np.array(fixed)
    log_det, total = every_design(candidates.to_numpy(), budget - len(held), model, larger, held)
    n_coefficients = columns(held[:1], model).shape[1]
    for floor in (1.0, 0.9, 0.85, 0.8):
        least = total[log_det >= log_det.max() + n_coefficients * np.log(floor) - 1e-9].min()
        kwargs = {"model_type": model, "alias_terms": larger, "min_d_efficiency": floor, "candidates": candidates}
        found = build(names, budget, fixed_runs=pd.DataFrame(held, columns=list(names)), **kwargs)
        assert found.metadata["alias_sum_of_squares"] == pytest.approx(least, abs=1e-8), floor
        found_log_det, _ = measures(settings(found, names), model, larger)
        efficiency = np.exp((found_log_det - log_det.max()) / n_coefficients)
        assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(efficiency), floor
        assert found.metadata["n_fixed_runs"] == len(held)
        np.testing.assert_array_equal(settings(found, names)[: len(held)], held)
        assert len(found.design) == budget


@pytest.mark.parametrize(
    "fixed",
    [
        pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=4))[:9], columns=list("ABCD")),
        pd.DataFrame(0.0, index=range(6), columns=list("ABCD")),
    ],
    ids=["nine corners", "six center runs"],
)
def test_the_default_budget_leaves_room_past_the_fixed_runs(fixed):
    """Nine runs is the default for four factors; the fixed runs take nine, or leave four coefficients to estimate."""
    asked = {"design_type": "alias_optimal", "model_type": "main_effects", "random_state": 0}
    found = generate_design(factors_named("ABCD"), fixed_runs=fixed, **asked)
    assert len(found.design) == 10
    assert found.metadata["n_fixed_runs"] == len(fixed)


def test_a_budget_the_fixed_runs_fill_is_refused_when_called_directly():
    fixed = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3))[:4], columns=list("ABC"))
    options = designs_alias.AliasOptions(fixed_runs=fixed)
    with pytest.raises(ValueError, match="fixed_runs has 4 runs but budget is 4; budget must exceed"):
        designs_alias.alias_optimal_design(factors_named("ABC"), 4, None, options)


def every_blocked_design(
    candidates: np.ndarray, sizes: list[int], larger: str, n_blocks: int, held: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``log det`` and ``tr(A'A)`` of the main effects adjusted for the blocks, for every design dealt into blocks.

    The ``held`` runs are block 1 and the new runs fill the others in ``sizes``. The blocks are
    sum-to-zero columns after the model's, and only the model's rows of ``A`` count.
    """
    coding = np.vstack([np.eye(n_blocks - 1), -np.ones(n_blocks - 1)])
    labels = np.r_[np.zeros(len(held), dtype=int), np.repeat(np.arange(n_blocks - len(sizes), n_blocks), sizes)]
    parts = [list(itertools.combinations_with_replacement(range(len(candidates)), size)) for size in sizes]
    rows = np.array([[i for part in combo for i in part] for combo in itertools.product(*parts)])
    settings_ = np.concatenate([np.broadcast_to(held, (len(rows), *held.shape)), candidates[rows]], axis=1)
    whole = np.stack([columns(x, larger) for x in settings_])
    n_coefficients = len(candidates[0]) + 1
    x1 = np.concatenate(
        [whole[:, :, :n_coefficients], np.broadcast_to(coding[labels], (len(rows), len(labels), n_blocks - 1))], axis=2
    )
    information = np.einsum("dnp,dnq->dpq", x1, x1)
    cross = np.einsum("dnp,dnq->dpq", x1, whole[:, :, n_coefficients:])
    estimable = np.linalg.matrix_rank(information, tol=1e-8) == x1.shape[2]
    log_det, total = np.full(len(rows), -np.inf), np.full(len(rows), np.inf)
    block_part = np.linalg.slogdet(coding[labels].T @ coding[labels])[1]
    log_det[estimable] = np.linalg.slogdet(information[estimable])[1] - block_part
    aliases = np.linalg.solve(information[estimable], cross[estimable])[:, :n_coefficients]
    total[estimable] = (aliases**2).sum(axis=(1, 2))
    return log_det, total


@pytest.mark.parametrize(
    ("names", "budget", "levels", "larger", "n_blocks", "fixed"),
    [
        ("ABC", 6, (-1.0, 1.0), "interactions", 2, []),
        ("AB", 6, (-1.0, 0.0, 1.0), "quadratic", 2, []),
        ("AB", 6, (-1.0, 0.0, 1.0), "quadratic", 3, []),
        ("AB", 7, (-1.0, 0.0, 1.0), "quadratic", 3, [(0.0, 0.0)]),
        pytest.param("AB", 7, (-1.0, 0.0, 1.0), "quadratic", 2, [], marks=pytest.mark.slow),
    ],
)
def test_no_split_into_blocks_is_less_aliased_at_the_floor(names, budget, levels, larger, n_blocks, fixed):
    """The block effects join the model, and the aliasing counted is that of the main effects adjusted for them."""
    candidates, held = grid(names, levels), np.array(fixed).reshape(-1, len(names))
    free_blocks, n_free = n_blocks - (len(held) > 0), budget - len(held)
    sizes = [n_free // free_blocks + (i < n_free % free_blocks) for i in range(free_blocks)]
    log_det, total = every_blocked_design(candidates.to_numpy(), sizes, larger, n_blocks, held)
    n_coefficients = len(names) + 1
    for floor in (0.9, 0.8):
        least = total[log_det >= log_det.max() + n_coefficients * np.log(floor) - 1e-9].min()
        kwargs = {"alias_terms": larger, "min_d_efficiency": floor, "candidates": candidates, "n_blocks": n_blocks}
        if len(held):
            kwargs["fixed_runs"] = pd.DataFrame(held, columns=list(names))
        found = build(names, budget, **kwargs)
        assert found.metadata["alias_sum_of_squares"] == pytest.approx(least, abs=1e-8), floor
        efficiency = np.exp((found.metadata["log_det_information"] - log_det.max()) / n_coefficients)
        assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(efficiency), floor
        counts = found.design["Block"].value_counts().sort_index().tolist()
        assert counts == [len(held)] * (len(held) > 0) + sizes


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 4])
def test_eight_runs_in_three_blocks_reach_the_least_aliased_split(seed):
    """Seeds 1 and 4 stopped at 0.980 (#1653). The optimum, 8/9, is from all 1.2 million splits, too many to list here.

    Its blocks of three runs each hold one diagonal of the square, a corner twice; the block of two holds the center
    twice.
    """
    candidates = grid("AB", (-1.0, 0.0, 1.0))
    kwargs = {"alias_terms": "quadratic", "min_d_efficiency": 0.8, "candidates": candidates, "n_blocks": 3}
    found = build("AB", 8, random_state=seed, **kwargs)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(8 / 9, abs=1e-9)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] >= 0.8 - 1e-9


def test_eight_runs_in_two_blocks_keep_the_main_effects_clear_of_the_blocks():
    """The full factorial, each block a half that confounds an interaction, which biases no main effect."""
    found = build("ABC", 8, n_blocks=2)
    x, blocks = settings(found, "ABC"), found.design["Block"].to_numpy()
    assert sorted(map(tuple, x)) == sorted(map(tuple, grid("ABC").to_numpy()))
    np.testing.assert_array_equal(x[blocks == 1].sum(axis=0), 0)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-12)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1)
    assert found.metadata["blocking"]["method"] == "optimal_exchange"


@pytest.mark.slow
def test_eight_factors_in_two_blocks_of_eight_runs_reach_the_blocked_resolution_four_fraction():
    """The 2^(8-4) fraction blocked on an interaction chain: no aliasing at full efficiency, not a design it beats."""
    found = build("ABCDEFGH", 16, n_blocks=2)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-9)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1)


def test_a_whole_number_of_blocks_given_as_a_float_is_taken():
    found = build("ABC", 8, n_blocks=2.0)
    assert found.design["Block"].value_counts().tolist() == [4, 4]


def test_a_center_run_kept_first_and_the_resolution_four_half_fraction_after_it():
    found = build("ABCD", 9, fixed_runs=pd.DataFrame({name: [0.0] for name in "ABCD"}))
    x = settings(found, "ABCD")
    np.testing.assert_array_equal(x[0], 0.0)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-12)
    assert len(set(x[1:].prod(axis=1))) == 1  # one defining relation, I = ABCD or I = -ABCD


@pytest.mark.parametrize("n_runs", [4, 5, 9])
def test_every_exchange_is_scored_as_the_definitions_give(n_runs):
    """Four runs are too few once one is taken out, so those exchanges are scored by the slower way."""
    candidates = grid("ABC", (-1.0, 0.0, 1.0)).to_numpy()
    primary, whole = columns(candidates, "main_effects"), columns(candidates, "quadratic")
    alias, rng = whole[:, 4:], np.random.default_rng(n_runs)
    for _ in range(20):
        rows, run = rng.integers(27, size=n_runs), int(rng.integers(n_runs))
        log_dets, totals = _swap_measures((primary[rows], alias[rows]), run, (primary, alias), -np.inf)
        for candidate in range(27):
            swapped = np.where(np.arange(n_runs) == run, candidate, rows)
            log_det, total = alias_measures(primary[swapped], alias[swapped])
            assert log_dets[candidate] == pytest.approx(log_det, abs=1e-9)
            assert totals[candidate] == pytest.approx(total, abs=1e-9)


def test_on_a_small_grid_every_seed_finds_the_few_designs_with_no_aliasing():
    """Three factors on three levels in five runs at a floor of 0.5: 7 seeds of 10 stopped at 0.47 (#1653).

    Of the 169,911 designs, 6 meet the floor with ``tr(A'A) = 0``; the most efficient of them is
    returned, and the D-optimal design's ``tr(A'A)`` is the least of those that tie for the most efficient.
    """
    candidates = grid("ABC", (-1.0, 0.0, 1.0))
    log_det, total = every_design(candidates.to_numpy(), 5, "main_effects", "interactions")
    allowed = (log_det >= log_det.max() + 4 * np.log(0.5) - 1e-9) & (total < 1e-9)
    assert allowed.sum() == 6
    for seed in range(1, 4):  # every design is scored, so the seed no longer matters
        found = build("ABC", 5, min_d_efficiency=0.5, candidates=candidates, random_state=seed)
        assert measures(settings(found, "ABC"), "main_effects", "interactions") == pytest.approx(
            (log_det[allowed].max(), 0.0), abs=1e-9
        )
        assert found.metadata["alias_sum_of_squares"] == pytest.approx(0.0, abs=1e-12)
        assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(
            np.exp((log_det[allowed].max() - log_det.max()) / 4)
        )
        most = total[log_det >= log_det.max() - 1e-9].min()
        assert found.metadata["alias_sum_of_squares_of_d_optimal"] == pytest.approx(most, abs=1e-9)


def test_a_lower_floor_never_gives_more_aliasing():
    totals = [
        build("ABCDE", 12, min_d_efficiency=floor).metadata["alias_sum_of_squares"] for floor in (1.0, 0.95, 0.9, 0.8)
    ]
    # Two floors can reach the same design, whose total then differs in the last digits from one platform to another.
    assert all(later <= earlier + 1e-12 for earlier, later in itertools.pairwise(totals))
    assert totals[0] > totals[-1]


# ---------------------------------------------------------------------------
# Designs known from the theory of two-level fractions
# ---------------------------------------------------------------------------


def test_four_factors_in_eight_runs_give_the_resolution_four_half_fraction():
    """Its main effects are clear of every two-factor interaction, and it is D-optimal.

    So it is the least aliased of the D-optimal designs, though the D-optimal search can return one of resolution III.
    """
    found = build("ABCD", 8)
    x = settings(found, "ABCD")
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-12)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1, abs=1e-12)
    assert found.metadata["alias_sum_of_squares_of_d_optimal"] == pytest.approx(0, abs=1e-12)
    assert abs(x.prod(axis=1).sum()) == 8  # the defining relation I = ABCD, or I = -ABCD
    assert x.T @ x == pytest.approx(8 * np.eye(4), abs=1e-12)


def test_eight_factors_in_sixteen_runs_give_a_resolution_four_fraction():
    found = build("ABCDEFGH", 16, min_d_efficiency=1.0)
    x = settings(found, "ABCDEFGH")
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-10)
    assert x.T @ x == pytest.approx(16 * np.eye(8), abs=1e-12)


def test_six_factors_in_twelve_runs_give_up_efficiency_for_main_effects_clear_of_interactions():
    """The D-optimal design is a Plackett-Burman design, every interaction aliased with four main effects by 1/3."""
    found = build("ABCDEF", 12)
    x = settings(found, "ABCDEF")
    assert found.metadata["alias_sum_of_squares_of_d_optimal"] == pytest.approx(15 * 4 / 9, abs=1e-9)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(2 / 3, abs=1e-9)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(0.917829, abs=1e-6)

    primary, whole = columns(x, "main_effects"), columns(x, "interactions")
    alias_matrix = np.linalg.solve(primary.T @ primary, primary.T @ whole[:, 7:])
    assert alias_matrix[1:] == pytest.approx(0, abs=1e-12)  # no main effect is biased by an interaction
    runs = {tuple(row) for row in x}
    assert all(tuple(-np.array(row)) in runs for row in runs)  # a foldover: each run with its mirror image
    assert np.abs(x.T @ x - 12 * np.eye(6)).max() == pytest.approx(4)  # the main effects are correlated


def test_a_floor_of_one_gives_a_d_optimal_design():
    found = build("ABCDEF", 12, min_d_efficiency=1.0)
    x = settings(found, "ABCDEF")
    assert x.T @ x == pytest.approx(12 * np.eye(6), abs=1e-12)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1, abs=1e-12)


def test_a_more_efficient_design_found_on_the_way_sets_the_floor(monkeypatch):
    """The floor is a fraction of the best D-efficiency seen, also when the D-optimal search fell short of it."""
    poor = np.array([0, 1, 2, 3, 4, 5, 6, 8])  # seven of the eight runs have A low
    monkeypatch.setattr(designs_alias, "_climbed_starts", lambda *_: iter([poor]))
    found = build("ABCD", 8)
    assert found.metadata["log_det_information"] == pytest.approx(5 * np.log(8), abs=1e-9)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1, abs=1e-12)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-12)


def test_no_design_is_more_efficient_than_the_one_the_floor_is_set_from():
    """With this seed the D-optimal search alone stops under the orthogonal design, which an exchange then finds."""
    found = build("ABCDEFGH", 12)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] <= 1 + 1e-9
    assert found.metadata["d_efficiency_relative_to_d_optimal"] >= 0.9 - 1e-9


def test_a_middle_setting_among_the_candidates_can_remove_the_aliasing():
    found = build("ABCD", 9, min_d_efficiency=0.8, candidates=grid("ABCD", (-1.0, 0.0, 1.0)))
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-12)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] >= 0.8
    assert (settings(found, "ABCD") == 0).any()


# ---------------------------------------------------------------------------
# Beside the other arguments
# ---------------------------------------------------------------------------


def test_the_alias_terms_default_to_the_next_larger_model():
    assert build("ABC", 6).metadata["alias_terms"] == ["A:B", "A:C", "B:C"]
    assert build("ABC", 9, model_type="interactions").metadata["alias_terms"] == ["A^2", "B^2", "C^2"]


def test_alias_terms_by_name():
    found = build("ABCD", 6, alias_terms=["A:B", "C:D"])
    assert found.metadata["alias_terms"] == ["A:B", "C:D"]
    x = settings(found, "ABCD")
    primary = columns(x, "main_effects")
    alias = np.column_stack([x[:, 0] * x[:, 1], x[:, 2] * x[:, 3]])
    total = (np.linalg.solve(primary.T @ primary, primary.T @ alias) ** 2).sum()
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(total, abs=1e-9)


def test_every_run_satisfies_the_constraints():
    limit = Constraint(expression="A + B <= 1")
    found = build("ABCD", 8, constraints=[limit])
    x = settings(found, "ABCD")
    assert (x[:, 0] + x[:, 1] <= 1 + 1e-9).all()
    assert found.metadata["constraints_enforced"] is True
    assert found.metadata["d_efficiency_relative_to_d_optimal"] >= 0.9 - 1e-9
    assert found.metadata["alias_sum_of_squares"] < found.metadata["alias_sum_of_squares_of_d_optimal"]


def test_a_categorical_factor_and_a_default_budget():
    factors = [*factors_named("ABC"), Factor(name="K", type="categorical", levels=["x", "y", "z"])]
    found = generate_design(factors, "alias_optimal", model_type="main_effects", random_state=1)
    assert found.n_runs == 9
    assert found.metadata["alias_terms"] == ["A:B", "A:C", "A:K", "B:C", "B:K", "C:K"]
    assert set(found.design["K"]) == {"x", "y", "z"}


def test_a_combination_the_rules_forbid_costs_the_model_its_column():
    factors = [
        Factor(name="T", low=150, high=200),
        Factor(name="catalyst", type="categorical", levels=["A", "B"]),
        Factor(name="solvent", type="categorical", levels=["X", "Y"]),
    ]
    rule = "not (catalyst == 'B' and solvent == 'Y')"
    found = generate_design(
        factors, "alias_optimal", budget=10, model_type="interactions", constraints=[rule], random_state=1
    )
    assert found.metadata["inestimable_columns"] == {"catalyst:solvent": 1}
    assert found.metadata["alias_terms"] == ["T^2"]
    assert ("B", "Y") not in set(zip(found.design["catalyst"], found.design["solvent"], strict=True))


def test_candidates_are_counted_by_their_labels():
    candidates = grid("ABC").set_axis([f"run_{i}" for i in range(8)])
    found = build("ABC", 6, candidates=candidates)
    assert found.metadata["candidate_source"] == "user"
    assert sum(found.metadata["selected_candidates"].values()) == 6


def test_the_same_seed_gives_the_same_design():
    first, second = (build("ABCDE", 10, random_state=3) for _ in range(2))
    pd.testing.assert_frame_equal(first.design, second.design)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_d_efficiency": 0}, "min_d_efficiency must be a fraction above 0 and at most 1; got 0"),
        ({"min_d_efficiency": 90}, "min_d_efficiency must be a fraction above 0 and at most 1; got 90"),
        ({"min_d_efficiency": True}, "min_d_efficiency must be a fraction"),
        ({"alias_terms": "main_effects"}, "alias_terms='main_effects' must be a model type larger"),
        ({"model_type": "quadratic", "budget": 16}, "there is none"),
        ({"alias_terms": ["A:Z"]}, r"alias_terms \['A:Z'\] are not terms beyond the 'main_effects' model"),
        ({"alias_terms": []}, "alias_terms must name one term or more"),
        ({"budget": 4}, "budget=4"),
        ({"n_blocks": 5}, "adds 4 block effect.s. to the model's 5 coefficients, so it needs at least 9 runs"),
        ({"n_center_points": 2}, "does not add center points"),
        ({"hard_to_change": ["A"]}, "asks for a split-plot design"),
        ({"fixed_runs": pd.DataFrame({name: [0.0] * 8 for name in "ABCD"})}, "budget must exceed"),
        ({"fixed_runs": pd.DataFrame({name: [2.0] for name in "ABCD"})}, r"coded \[-1, 1\]"),
        ({"potential_terms": "interactions"}, "need design_type='d_optimal'"),
        ({"design_type": "d_optimal", "alias_terms": "interactions"}, "alias_terms need design_type='alias_optimal'"),
    ],
)
def test_requests_that_cannot_be_met_are_refused(kwargs, message):
    asked = {"design_type": "alias_optimal", "budget": 8, "model_type": "main_effects"} | kwargs
    with pytest.raises(ValueError, match=message):
        generate_design(factors_named("ABCD"), **asked)


def test_one_factor_has_no_interaction_to_be_aliased_with():
    with pytest.raises(ValueError, match="alias_terms='interactions' holds no term beyond the 'main_effects' model"):
        build("A", 4)
    assert build("A", 4, alias_terms="quadratic").metadata["alias_terms"] == ["A^2"]


def test_candidates_that_cannot_estimate_the_model_are_refused():
    one_setting_of_a = grid("ABC")[lambda frame: frame["A"] > 0]
    with pytest.raises(ValueError, match="cannot support a 'main_effects' model"):
        build("ABC", 6, candidates=one_setting_of_a)


@pytest.mark.slow
@pytest.mark.parametrize("center_runs", [0, 1])
def test_the_floor_is_set_from_the_orthogonal_design_where_the_starts_miss_it(center_runs) -> None:
    """12 factors in 16 runs: the D-optimal starts reached 97.8% of the orthogonal design, reported as 100% (#1652).

    A center run kept beside them, as a fixed run, adds 1 to the intercept's information.
    """
    factors = [Factor(name=f"x{i}", low=-1, high=1) for i in range(12)]
    fixed = pd.DataFrame(0.0, index=range(center_runs), columns=[f.name for f in factors]) if center_runs else None
    options = designs_alias.AliasOptions(min_d_efficiency=1.0, fixed_runs=fixed)
    _, metadata = designs_alias.alias_optimal_design(factors, 16 + center_runs, None, options, random_state=0)
    assert metadata["log_det_information"] == pytest.approx(np.log(16 + center_runs) + 12 * np.log(16))
    assert metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1.0)


@pytest.mark.slow
@pytest.mark.parametrize(("n_blocks", "seed"), [(None, 0), (2, 1)])
def test_six_factors_in_24_runs_take_the_folded_twelve_run_design(n_blocks, seed):
    """The 12-run Plackett-Burman design and its mirror image: no main effect aliased with an interaction (#1653).

    These seeds stopped at 0.111, and at 0.139 in two blocks. In two blocks the fold is the block, each block the
    other's mirror image.
    """
    found = build("ABCDEF", 24, n_blocks=n_blocks, random_state=seed)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(0, abs=1e-9)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1)
    if n_blocks:
        x, blocks = settings(found, "ABCDEF"), found.design["Block"].to_numpy()
        assert sorted(map(tuple, x[blocks == 1])) == sorted(map(tuple, -x[blocks == 2]))


@pytest.mark.slow
def test_a_raised_design_more_efficient_than_the_floors_sets_the_floor():
    """Seven factors in 12 runs and 3 blocks: a raised design 0.8% more efficient was reported as 1.008 (#1824)."""
    found = build("ABCDEFG", 12, n_blocks=3, min_d_efficiency=1.0, random_state=3)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] == pytest.approx(1)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(found.metadata["alias_sum_of_squares_of_d_optimal"])


# ---------------------------------------------------------------------------
# The coordinate exchange on a large grid (#1653)
# ---------------------------------------------------------------------------


def test_each_candidate_s_neighbours_differ_from_it_in_one_factor_only():
    full = np.array(list(itertools.product([-1.0, 0.0, 1.0], [-1.0, 1.0], [0, 1, 2, 3])))
    some = full[np.random.default_rng(0).random(len(full)) < 0.6]
    for candidates in (full, some, full[:1]):
        for i, near in enumerate(designs_alias._neighbours(candidates)):
            one_apart = np.flatnonzero((candidates != candidates[i]).sum(axis=1) == 1)
            assert sorted(near.tolist()) == one_apart.tolist()


def test_a_grid_too_large_for_the_row_exchange_is_searched_one_factor_at_a_time(monkeypatch):
    """With the work cut, every exchange moves a run along one factor, and the design still meets its floor."""
    monkeypatch.setattr(designs_alias, "_START_WORK", 1)
    pools: list = []
    original = designs_alias._least_aliased

    def recorded(rows, candidates, floor, neighbours=None, fixed=None, blocks=None):
        pools.append(neighbours)
        return original(rows, candidates, floor, neighbours, fixed, blocks)

    monkeypatch.setattr(designs_alias, "_least_aliased", recorded)
    found = build("ABCDEF", 12)
    assert pools
    assert all(near is not None for near in pools)
    _, total = measures(settings(found, "ABCDEF"), "main_effects", "interactions")
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(total, abs=1e-9)
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(2 / 3, abs=1e-9)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] >= 0.9 - 1e-9

    # in blocks, each block's copy of the grid has its own neighbours, so a run moves within its block
    pools.clear()
    blocked = build("ABCDEF", 12, n_blocks=2)
    assert pools
    assert all(near is not None and len(near) == 2 * 2**6 for near in pools)
    assert blocked.design["Block"].value_counts().tolist() == [6, 6]
    assert blocked.metadata["d_efficiency_relative_to_d_optimal"] >= 0.9 - 1e-9

    # a candidate of the user's, or a grid a rule has cut, may leave a run no neighbour: those keep the row exchange
    monkeypatch.setattr(designs_alias, "_EVERY_DESIGN_WORK", 0)  # three factors in eight runs: 6,435 designs
    levels = [Factor(name=name, type="categorical", levels=["x", "y"]) for name in "KL"]
    rule = Constraint(expression="not (K == 'x' and L == 'x')")
    for kwargs in ({"candidates": grid("ABC")}, {"factors": [*factors_named("ABC"), *levels], "constraints": [rule]}):
        pools.clear()
        build("ABC", 8, **kwargs)
        assert pools
        assert all(near is None for near in pools)


def test_the_points_of_a_grid_too_large_to_list_are_made_as_a_run_reaches_them():
    """A sampled point's neighbours are its one-factor moves, made once with their model rows."""
    from process_improve.experiments.designs_constrained import model_matrix, region_with_rules

    region = region_with_rules([*factors_named("ABC"), Factor(name="K", type="categorical", levels=list("xyz"))], [])
    sample = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=3)))[::2]  # every level is in it
    cats = np.arange(len(sample))[:, None] % 3
    f_rows = model_matrix(region, sample, cats, "interactions")
    extra = np.arange(f_rows.shape[1]) >= 6  # the terms past the intercept and the main effects are the alias terms
    lattice = designs_alias._Lattice(region, "interactions", (sample, cats), (f_rows, extra), 12)
    assert lattice.n_moves == 3 * 2 + 2
    assert lattice.n == len(sample), "three levels and a categorical factor: no orthogonal design to hold"

    near = lattice[0]
    coded, held, counts = lattice.reported({"n_candidates": len(sample)})
    points = np.c_[coded, held]
    assert counts == {"n_candidates": len(points)}
    assert len(near) == lattice.n_moves
    assert ((points[near] != points[0]).sum(axis=1) == 1).all()
    assert len(np.unique(points, axis=0)) == len(points) > len(sample)
    made = model_matrix(region, coded, held.astype(int), "interactions")
    assert np.array_equal(lattice.held[0], made[:, ~extra])
    assert np.array_equal(lattice.held[1], made[:, extra])
    assert lattice[0] is near  # made once

    for row in range(len(sample)):
        assert len(lattice[row]) == lattice.n_moves, "every move of every point is made: none is cut"


def test_a_full_lattice_adds_no_point_and_looks_again(monkeypatch):
    """With no room left a run moves among the points held, its list not kept, so no factor's moves are cut."""
    from process_improve.experiments.designs_constrained import model_matrix, region_with_rules

    monkeypatch.setattr(designs_alias, "_LATTICE_ROOM", 1)
    monkeypatch.setattr(designs_alias, "_LATTICE_BYTES", 0)
    region = region_with_rules(factors_named("ABC"), [])
    sample = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))[[0, 1, 2, 7]]  # each level of each factor
    f_rows = model_matrix(region, sample, np.zeros((4, 0), dtype=int), "interactions")
    extra = np.arange(f_rows.shape[1]) >= 4
    lattice = designs_alias._Lattice(region, "interactions", (sample, np.zeros((4, 0))), (f_rows, extra), 7)
    assert lattice.n == 4, "the room is the sample"
    assert set(lattice[0]) == {1, 2}, "points 1 and 2 differ from point 0 in one factor; the third move is not held"
    assert 0 not in lattice.found


def test_the_points_of_an_orthogonal_design_are_held_beside_the_sample():
    """A two-level sample can miss every orthogonal design: their points are added, so the floor is set from one."""
    from process_improve.experiments.designs_constrained import model_matrix, region_with_rules

    region = region_with_rules(factors_named("ABCDEFG"), [])
    sample = np.array(list(itertools.product([-1.0, 1.0], repeat=7)))[::9]
    no_cats = np.zeros((len(sample), 0), dtype=int)
    f_rows = model_matrix(region, sample, no_cats, "interactions")
    extra = np.arange(f_rows.shape[1]) >= 8
    assert designs_alias._orthogonal_starts(f_rows[:, ~extra], 8) == []
    lattice = designs_alias._Lattice(region, "interactions", (sample, no_cats), (f_rows, extra), 8)
    starts = designs_alias._orthogonal_starts(lattice.held[0], 8)
    assert starts
    x = lattice.held[0][starts[0]]
    assert np.allclose(x.T @ x, 8 * np.eye(8))


def test_no_orthogonal_columns_past_the_runs_or_the_largest_design():
    """As many columns as runs, or more runs than the largest orthogonal design built, give no columns."""
    from process_improve.experiments.designs_constrained import _MOST_ORTHOGONAL_RUNS

    assert designs_alias._orthogonal_columns(8, 8) == []
    assert designs_alias._orthogonal_columns(3, 2 * _MOST_ORTHOGONAL_RUNS) == []
    columns = designs_alias._orthogonal_columns(7, 8)
    assert columns
    assert all(np.allclose(c.T @ c, 8 * np.eye(7)) for c in columns)


def test_a_grid_too_large_to_list_is_searched_beyond_its_sample(monkeypatch):
    """A sampled grid's runs move along one factor at a time to points the sample did not hold (#1653).

    The full grid of eight factors is cut to a sample of 100 points: the search must make
    points past the sample, and the design's measures are those of its runs. In blocks the
    row exchange keeps to the sample.
    """
    from process_improve.experiments import designs_constrained

    monkeypatch.setattr(designs_constrained, "MAX_CANDIDATES", 100)
    monkeypatch.setattr(designs_constrained, "_SAMPLED_CANDIDATES", 100)
    monkeypatch.setattr(designs_alias, "_START_WORK", 1000)  # the coordinate exchange, at once
    monkeypatch.setattr(designs_alias, "_MIN_STARTS", 10)
    pools: list = []
    original = designs_alias._least_aliased

    def recorded(rows, candidates, floor, neighbours=None, fixed=None, blocks=None):
        pools.append(neighbours)
        return original(rows, candidates, floor, neighbours, fixed, blocks)

    monkeypatch.setattr(designs_alias, "_least_aliased", recorded)
    names = "ABCDEFGH"
    found = build(names, 12)
    assert found.metadata["grid_sampled"]
    assert found.metadata["n_candidates"] > 100 + 12, "the sample, the orthogonal design's runs, and points made"
    assert pools
    assert all(isinstance(near, designs_alias._Lattice) for near in pools)
    x = settings(found, names)
    assert set(np.unique(x)) == {-1.0, 1.0}
    sample = designs_constrained._lattice_points([2] * 8, 8, 100) * 2.0 - 1.0
    assert not {row.tobytes() for row in x} <= {row.tobytes() for row in sample}
    _, total = measures(x, "main_effects", "interactions")
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(total, abs=1e-9)
    assert found.metadata["d_efficiency_relative_to_d_optimal"] >= 0.9 - 1e-9

    pools.clear()
    blocked = build(names, 12, n_blocks=2)
    assert pools
    assert all(near is None for near in pools)
    assert blocked.metadata["grid_sampled"]


def test_a_three_level_grid_too_large_to_list_keeps_the_row_exchange_until_one_start_is_too_much(monkeypatch):
    """On three levels the coordinate exchange reaches more aliased designs, so it waits for a larger grid (#1653).

    While one row exchange over the sample costs up to ``_MIN_STARTS`` times the work allowed all
    the starts, the row exchange is kept; past it the runs move one factor at a time to points of
    every level.
    """
    from process_improve.experiments import designs_constrained

    monkeypatch.setattr(designs_constrained, "MAX_CANDIDATES", 60)
    monkeypatch.setattr(designs_constrained, "_SAMPLED_CANDIDATES", 60)
    monkeypatch.setattr(designs_alias, "_MIN_STARTS", 10)
    pools: list = []
    original = designs_alias._least_aliased

    def recorded(rows, candidates, floor, neighbours=None, fixed=None, blocks=None):
        pools.append(neighbours)
        return original(rows, candidates, floor, neighbours, fixed, blocks)

    monkeypatch.setattr(designs_alias, "_least_aliased", recorded)
    worked: list = []
    moves = designs_alias._moves

    def counted(grid, candidates, budget, n_points):
        worked.append(budget * n_points * candidates[0].shape[1] * candidates[1].shape[1])
        return moves(grid, candidates, budget, n_points)

    monkeypatch.setattr(designs_alias, "_moves", counted)
    monkeypatch.setattr(designs_alias, "_START_WORK", 10)
    for lattice in (True, False):
        pools.clear()
        found = build("ABCD", 14, model_type="interactions")
        assert found.metadata["grid_sampled"]
        assert pools
        assert all(isinstance(near, designs_alias._Lattice) is lattice for near in pools)
        x = settings(found, "ABCD")
        assert set(np.unique(x)) == {-1.0, 0.0, 1.0}
        _, total = measures(x, "interactions", "quadratic")
        assert found.metadata["alias_sum_of_squares"] == pytest.approx(total, abs=1e-9)
        # one row exchange over the sample now costs exactly _MIN_STARTS times the work allowed
        monkeypatch.setattr(designs_alias, "_START_WORK", worked[-1] // 10)
        assert worked[-1] % 10 == 0, "the boundary is hit exactly"


@pytest.mark.slow
def test_seventeen_two_level_factors_are_searched_past_the_sample():
    """Past 2^16 corners the grid is sampled, and the coordinate exchange searches the whole grid (#1653).

    The orthogonal design of 24 runs is held beside the sample, so the floor is a fraction of its
    D-efficiency, which no design exceeds.
    """
    from process_improve.experiments import designs_constrained

    names = "ABCDEFGHJKLMNPQRS"
    found = build(names, 24, min_d_efficiency=0.95)
    assert found.metadata["grid_sampled"]
    x = settings(found, names)
    assert set(np.unique(x)) == {-1.0, 1.0}
    sample = designs_constrained._lattice_points([2] * 17, 17, designs_constrained._SAMPLED_CANDIDATES) * 2.0 - 1.0
    assert not {row.tobytes() for row in x} <= {row.tobytes() for row in sample}
    log_det, total = measures(x, "main_effects", "interactions")
    assert found.metadata["alias_sum_of_squares"] == pytest.approx(total, abs=1e-9)
    assert np.exp((log_det - 18 * np.log(24)) / 18) >= 0.95 - 1e-9, "D-efficiency against the orthogonal design"
