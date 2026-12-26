"""Tests for the saturated designs: Box's regular simplex and Koshal's designs (Box and Draper 2007, 15.2 and 15.6)."""

import itertools
import math
import warnings

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design, koshal_design, reference_catalogue, regular_simplex


def factors_of(k: int) -> list[Factor]:
    """Return ``k`` continuous factors, each with its own range."""
    return [Factor(name=f"x{i + 1}", low=10.0 * i, high=10.0 * i + 4) for i in range(k)]


def runs_of(design) -> np.ndarray:
    """Return the coded runs of a design."""
    return design.design[design.factor_names].to_numpy(dtype=float)


def monomials(runs: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    """Return the model matrix of the terms whose exponents are the rows of ``exponents``."""
    return np.prod(runs[:, None, :] ** exponents[None, :, :], axis=2)


# ---------------------------------------------------------------------------
# The regular simplex
# ---------------------------------------------------------------------------


def test_the_regular_simplex_for_three_factors_is_box_and_drapers_table_scaled_by_its_printed_factors():
    """P. 488's integer table times p. 487's scale factors 2^(1/2), (2/3)^(1/2) and 1/3^(1/2)."""
    printed = np.array([[-1, -1, -1], [1, -1, -1], [0, 2, -1], [0, 0, 3]])
    assert regular_simplex(3) == pytest.approx(printed * [2**0.5, (2 / 3) ** 0.5, 3**-0.5])


@pytest.mark.parametrize("k", range(1, 9))
@pytest.mark.parametrize("scale", [1.0, 0.25])
def test_the_regular_simplex_is_orthogonal_and_every_run_and_edge_is_alike(k, scale):
    design, n_runs = regular_simplex(k, scale), k + 1
    assert design.shape == (n_runs, k)
    assert design.T @ design == pytest.approx(scale * n_runs * np.eye(k))
    assert design.sum(axis=0) == pytest.approx(np.zeros(k), abs=1e-12)
    assert np.linalg.norm(design, axis=1) == pytest.approx(np.full(n_runs, math.sqrt(scale * (n_runs - 1))))
    edges = [np.linalg.norm(a - b) for a, b in itertools.combinations(design, 2)]
    assert edges == pytest.approx(np.full(len(edges), math.sqrt(2 * scale * n_runs)))


@pytest.mark.parametrize(("k", "squared_edge"), [(4, 10), (5, 12), (6, 14)])
def test_exercise_15_9s_edges_are_the_square_roots_of_10_12_and_14(k, squared_edge):
    first, second = regular_simplex(k)[:2]
    assert np.sum((first - second) ** 2) == pytest.approx(squared_edge)


def test_generate_design_puts_the_regular_simplex_inside_the_ranges_with_center_runs():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no run past a factor's range
        design = generate_design(factors_of(3), design_type="regular_simplex")
    runs = runs_of(design)
    simplex = runs[np.abs(runs).sum(axis=1) > 0]
    assert len(simplex) == 4
    assert len(runs) - len(simplex) == 3  # the default center runs
    assert np.linalg.norm(simplex, axis=1) == pytest.approx(np.ones(4))
    assert simplex.T @ simplex == pytest.approx(4 / 3 * np.eye(3))
    assert np.abs(simplex).max() == pytest.approx(1.0)
    assert design.metadata["scale"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("k", [3, 7, 11])
def test_inside_the_ranges_a_slope_of_the_simplex_has_k_times_the_variance_of_a_two_level_design_s(k):
    """The module said that it estimates every slope as precisely: that holds at the published scale alone."""

    def slope_variances(runs):
        model = np.column_stack([np.ones(len(runs)), runs])
        return np.diag(np.linalg.inv(model.T @ model))[1:]

    two_level = runs_of(generate_design(factors_of(k), design_type="plackett_burman", n_center_points=0))
    simplex = runs_of(generate_design(factors_of(k), design_type="regular_simplex", n_center_points=0))
    assert len(two_level) == len(simplex) == k + 1
    assert slope_variances(simplex) == pytest.approx(k * slope_variances(two_level))
    assert slope_variances(regular_simplex(k)) == pytest.approx(slope_variances(two_level))


def test_generate_design_takes_no_center_run_for_the_regular_simplex():
    assert generate_design(factors_of(5), design_type="regular_simplex", n_center_points=0).n_runs == 6


# ---------------------------------------------------------------------------
# Koshal's designs
# ---------------------------------------------------------------------------


def printed_runs(table: str) -> list[list[int]]:
    """Return the runs of a table written one run per word, one digit per factor: ``"00 10 01"``."""
    return [[int(level) for level in run] for run in table.split()]


@pytest.mark.parametrize(
    ("k", "order", "printed"),
    [
        (2, 1, "00 10 01"),
        (4, 1, "0000 1000 0100 0010 0001"),
        (3, 2, "000 100 010 001 200 020 002 110 101 011"),  # Table 15.14a
        (  # Table 15.15, its left group of ten runs first
            3,
            3,
            "000 100 010 001 200 020 002 110 101 011 300 030 003 120 210 102 201 012 021 111",
        ),
    ],
)
def test_koshals_designs_are_box_and_drapers_tables_run_for_run(k, order, printed):
    assert koshal_design(k, order).tolist() == printed_runs(printed)


@pytest.mark.parametrize(("k", "order"), [(k, d) for k in range(1, 6) for d in range(1, 4)])
def test_a_koshal_design_has_a_run_per_coefficient_and_estimates_every_one(k, order):
    design = koshal_design(k, order)
    assert len(design) == math.comb(k + order, order)
    model = monomials(design, design)  # each run is a term's exponents
    assert np.linalg.matrix_rank(model) == len(design)


@pytest.mark.parametrize(("model_type", "n_terms"), [("main_effects", 5), ("interactions", 11), ("quadratic", 15)])
def test_generate_design_gives_a_koshal_run_per_coefficient_from_each_factors_low(model_type, n_terms):
    design = generate_design(factors_of(4), design_type="koshal", model_type=model_type)
    runs = runs_of(design)
    assert len(runs) == n_terms
    assert np.isclose(runs, -1).all(axis=1).sum() == 1  # the base run: every factor at its low
    assert runs.min() == pytest.approx(-1.0)
    assert runs.max() == pytest.approx(1.0)
    order = {"main_effects": 1, "interactions": 2, "quadratic": 2}[model_type]
    exponents = koshal_design(4, order)
    if model_type == "interactions":
        exponents = exponents[(exponents < 2).all(axis=1)]
    assert np.linalg.matrix_rank(monomials(runs, exponents)) == n_terms


@pytest.mark.parametrize(
    ("factors", "options", "said"),
    [
        (factors_of(3), {"model_type": "cubic"}, "'main_effects', 'interactions' or 'quadratic'"),
        (factors_of(3), {"n_center_points": 2}, "does not add center points"),
        (factors_of(3), {"n_blocks": 2}, "none to spare"),
        ([*factors_of(1), Factor(name="b", type="categorical", levels=["p", "q"])], {}, "categorical"),
    ],
)
def test_what_a_koshal_design_cannot_take_is_refused(factors, options, said):
    with pytest.raises(ValueError, match=said):
        generate_design(factors, design_type="koshal", **options)


@pytest.mark.parametrize(
    ("make", "said"),
    [
        (lambda: regular_simplex(0), "at least 1 factor"),
        (lambda: regular_simplex(3, scale=0), "scale must be a positive, finite number"),
        (lambda: regular_simplex(3, scale=math.inf), "scale must be a positive, finite number"),
        (lambda: regular_simplex(3, scale=math.nan), "scale must be a positive, finite number"),
        (lambda: koshal_design(0), "at least 1 factor"),
        (lambda: koshal_design(3, order=0), "order of at least 1"),
        (lambda: koshal_design(40, order=8), "more than 10000000 settings"),
        (lambda: koshal_design(1000, order=2), "more than 10000000 settings"),
    ],
)
def test_a_design_that_cannot_be_built_is_refused(make, said):
    with pytest.raises(ValueError, match=said):
        make()


def test_a_replicated_koshal_design_can_be_blocked():
    """Replicated, it has runs to spare for the blocks' means."""
    design = generate_design(factors_of(3), design_type="koshal", n_replicates=2, n_blocks=2, random_state=1)
    assert len(design.design) == 14
    assert sorted(design.design["Block"].unique()) == [1, 2]


def test_a_first_order_koshal_design_in_many_factors_is_built_from_its_terms_alone():
    """The runs grow as the terms do, C(k + order, order), not as the factors' subsets."""
    levels = koshal_design(1000)
    assert levels.shape == (1001, 1000)
    assert (levels[1:] == np.eye(1000)).all()
    assert koshal_design(150, order=2).shape == (math.comb(152, 2), 150)


def test_the_catalogue_reads_no_geometry_off_a_simplex_that_is_not_regular(monkeypatch):
    """The radius, edge and cosine are each read only when every run, or every pair, agrees."""
    assert reference_catalogue._simplex_geometry(3) == pytest.approx(
        {"radius": 3**0.5, "edge": 8**0.5, "cosine": -1 / 3}
    )
    uneven = regular_simplex(3) * [1.0, 1.0, 1.1]
    monkeypatch.setattr(reference_catalogue, "regular_simplex", lambda *_: uneven)
    assert all(math.isnan(value) for value in reference_catalogue._simplex_geometry(3).values())
