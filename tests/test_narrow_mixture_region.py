"""A mixture region that is narrow takes the design of a wide one: the exchange searches in a basis of its own.

A component that moves over a hundredth of the blend, or bounds that leave the blend a few thousandths of room,
give the Scheffé model columns that are nearly dependent. The exchange then took the small eigenvalues of ``X'X``
for none and returned a design short of rank, which ``generate_design`` refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from process_improve.experiments import Constraint, Factor, generate_design
from process_improve.experiments.designs_constrained import (
    ConstrainedOptions,
    Criterion,
    _search_basis,
    fedorov_exchange,
)
from process_improve.experiments.designs_mixture_constrained import constrained_mixture_design, scheffe_matrix

MODEL = "scheffe_quadratic"
#: The metadata key each criterion's value is reported under.
REPORTED = {
    "d_optimal": "log_det_information",
    "a_optimal": "trace_criterion",
    "i_optimal": "trace_criterion",
    "g_optimal": "max_prediction_variance",
}


def _components(low: float = 0.0, q: int = 4) -> list[Factor]:
    return [Factor(name=f"M{i}", type="mixture", low=low) for i in range(q)]


def _log_det(x: np.ndarray) -> float:
    """``log det(X'X)`` from the singular values of ``X``, which keep their digits where ``X'X`` loses them."""
    return float(2 * np.log(np.linalg.svd(x, compute_uv=False)).sum())


def _trace_of_inverse(x: np.ndarray) -> float:
    return float((1 / np.linalg.svd(x, compute_uv=False) ** 2).sum())


def _design(low: float, criterion: str) -> tuple[np.ndarray, dict]:
    options = ConstrainedOptions(model_type=MODEL, criterion=criterion)
    return constrained_mixture_design(_components(low), 15, None, options, random_state=1)


@pytest.mark.parametrize("width", [0.01, 0.001])
def test_a_component_that_moves_over_a_hundredth_of_the_blend_takes_a_quadratic_design(width: float) -> None:
    """A trace component, the others free: the design was refused for 'too few distinct blends'."""
    factors = [Factor(name="M0", type="mixture", low=0.0, high=width), *_components()[1:]]
    design = generate_design(factors, design_type="mixture", model_type=MODEL, budget=15, random_state=0)
    blends = design.design[[f.name for f in factors]].to_numpy(float)
    assert np.linalg.matrix_rank(scheffe_matrix(blends, MODEL)) == 10
    assert blends[:, 0].max() == pytest.approx(width)
    assert not design.metadata.get("inestimable_columns")


@pytest.mark.parametrize("width", [0.01, 0.001])
def test_a_sliver_between_two_constraints_takes_a_quadratic_design(width: float) -> None:
    limits = [Constraint(expression="M0 + M1 <= 0.5"), Constraint(expression=f"M0 + M1 >= {0.5 - width!r}")]
    design = generate_design(
        _components(), design_type="mixture", model_type=MODEL, budget=15, constraints=limits, random_state=0
    )
    blends = design.design[["M0", "M1", "M2", "M3"]].to_numpy(float)
    assert np.linalg.matrix_rank(scheffe_matrix(blends, MODEL)) == 10


def test_a_region_a_part_in_100_000_wide_loses_its_curvature_as_a_flat_one_does() -> None:
    """Below the tolerance of a column that can be estimated the design is built for the others, not refused."""
    design = generate_design(
        _components(low=(1 - 1e-5) / 4), design_type="mixture", model_type=MODEL, budget=15, random_state=0
    )
    lost = design.metadata["inestimable_columns"]
    assert len(lost) == 6
    assert all(":" in column for column in lost), "the four linear blending terms are kept"
    blends = design.design[["M0", "M1", "M2", "M3"]].to_numpy(float)
    assert np.linalg.matrix_rank(blends) == 4


@pytest.mark.parametrize("criterion", list(REPORTED))
@pytest.mark.parametrize("width", [0.02, 0.004, 0.0004])
def test_a_narrow_region_takes_the_design_of_the_whole_simplex(criterion: str, width: float) -> None:
    """Lower bounds that leave ``width`` of room make a small simplex, whose L-pseudocomponents are the whole one.

    A Scheffé model spans the same polynomials in either, so the best design is the same blends, in
    pseudocomponents: its criterion there is that of the design the whole simplex gets.
    """
    low = (1 - width) / 4
    narrow, narrow_meta = _design(low, criterion)
    whole, whole_meta = _design(0.0, criterion)
    in_pseudocomponents = scheffe_matrix((narrow - low) / width, MODEL)
    whole_rows = scheffe_matrix(whole, MODEL)
    if criterion == "d_optimal":
        assert _log_det(in_pseudocomponents) == pytest.approx(_log_det(whole_rows), abs=1e-6)
    elif criterion == "a_optimal":
        # by the simplex's symmetry the design that is A-optimal for the components' own coefficients is the
        # one that is A-optimal for the pseudocomponents'
        assert _trace_of_inverse(in_pseudocomponents) == pytest.approx(_trace_of_inverse(whole_rows), rel=1e-6)
    else:  # a prediction variance, which no basis changes
        assert narrow_meta[REPORTED[criterion]] == pytest.approx(whole_meta[REPORTED[criterion]], rel=1e-6)


@pytest.mark.parametrize("width", [0.02, 0.0004])
def test_the_value_reported_is_in_the_components_own_basis(width: float) -> None:
    """The search's basis is its own business: ``log det(X'X)`` and ``trace((X'X)^-1)`` are of the model's rows."""
    low = (1 - width) / 4
    d_design, d_meta = _design(low, "d_optimal")
    assert d_meta["log_det_information"] == pytest.approx(_log_det(scheffe_matrix(d_design, MODEL)), abs=1e-5)
    a_design, a_meta = _design(low, "a_optimal")
    assert a_meta["trace_criterion"] == pytest.approx(_trace_of_inverse(scheffe_matrix(a_design, MODEL)), rel=1e-5)


class TestSearchBasis:
    """When the exchange changes basis, and what the change keeps."""

    @staticmethod
    def _narrow(rng: np.random.Generator, rows: int = 40) -> np.ndarray:
        """Model rows whose third column is the sum of the first two, to within 1e-6 of their length."""
        first = rng.normal(size=(rows, 2))
        return np.column_stack([first, first.sum(axis=1) + 1e-6 * rng.normal(size=rows)])

    def test_rows_that_are_far_from_dependent_keep_the_models_basis(self) -> None:
        rows = np.random.default_rng(0).normal(size=(40, 3))
        assert _search_basis(rows, Criterion.d()) is None

    def test_rows_that_are_nearly_dependent_are_made_orthogonal_with_unit_mean_square(self) -> None:
        rows = self._narrow(np.random.default_rng(0))
        basis = _search_basis(rows, Criterion.d())
        assert basis is not None
        moved = rows @ basis
        np.testing.assert_allclose(moved.T @ moved / len(rows), np.eye(3), atol=1e-8)

    @pytest.mark.parametrize("criterion", [Criterion.e(), Criterion.k()])
    def test_a_criterion_of_the_eigenvalues_keeps_the_models_basis(self, criterion: Criterion) -> None:
        """E and K are of the eigenvalues of ``X'X`` in the model's own basis, which another basis does not have."""
        assert _search_basis(self._narrow(np.random.default_rng(0)), criterion) is None

    def test_a_design_in_blocks_keeps_the_models_basis(self) -> None:
        rows = self._narrow(np.random.default_rng(0))
        blocked = Criterion.d().blocked(0, np.zeros(len(rows), dtype=int))
        assert _search_basis(rows, blocked) is None

    def test_rows_that_cannot_estimate_the_model_keep_its_basis_for_the_caller_to_refuse(self) -> None:
        first = np.random.default_rng(0).normal(size=(40, 2))
        dependent = np.column_stack([first, first.sum(axis=1)])
        assert _search_basis(dependent, Criterion.d()) is None
        assert _search_basis(first[:1], Criterion.d()) is None  # fewer rows than columns

    def test_every_criterion_keeps_its_value_in_another_basis(self) -> None:
        """D rises by ``2 log |det B|``; A, I and G are as they were."""
        rng = np.random.default_rng(3)
        rows, region, basis = rng.normal(size=(12, 3)), rng.normal(size=(50, 3)), rng.normal(size=(3, 3))
        info, moved = rows.T @ rows, (rows @ basis).T @ (rows @ basis)
        shift = 2 * np.linalg.slogdet(basis)[1]
        assert Criterion.d().in_basis(basis).value(moved) == pytest.approx(Criterion.d().value(info) + shift)
        for criterion in (Criterion.a(3), Criterion.i(region), Criterion.g(region)):
            assert criterion.in_basis(basis).value(moved) == pytest.approx(criterion.value(info))

    def test_the_weights_of_i_are_the_moments_of_the_rows_once_moved(self) -> None:
        """``B' W B`` would lose the digits ``B`` is large by; the moments of the moved rows keep them."""
        rng = np.random.default_rng(3)
        region, basis = rng.normal(size=(50, 3)), rng.normal(size=(3, 3))
        moved = Criterion.i(region).in_basis(basis)
        np.testing.assert_allclose(moved.weights, (region @ basis).T @ (region @ basis) / 50)

    @pytest.mark.parametrize("criterion", [Criterion.d(), Criterion.a(3)])
    def test_the_exchange_returns_a_design_of_full_rank_and_its_value_in_the_models_basis(
        self, criterion: Criterion
    ) -> None:
        rows = self._narrow(np.random.default_rng(0))
        chosen, value = fedorov_exchange(rows, 6, rows[:0], np.random.default_rng(1), criterion)
        design = rows[chosen]
        assert np.linalg.matrix_rank(design) == 3
        expected = _log_det(design) if criterion.name == "d_optimal" else -_trace_of_inverse(design)
        assert value == pytest.approx(expected, rel=1e-6)
