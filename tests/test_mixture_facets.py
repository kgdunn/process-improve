"""A ``face_centroid`` of a mixture region is the centroid of a facet: a face of one dimension less than the region.

The dimension of a face is the rank of its vertices less one, since every blend sums to 1.
"""

from __future__ import annotations

import numpy as np
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments.designs_mixture_constrained import mixture_candidates, mixture_inequalities


def facet_centroids(vertices: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the centroid of each face that a row cuts and whose vertices have rank ``q - 1``, sorted."""
    q = a.shape[1]
    found = set()
    for row, bound in zip(a, b, strict=True):
        on = vertices[np.abs(vertices @ row - bound) <= 1e-9 * np.linalg.norm(row)]
        if len(on) > 2 and np.linalg.matrix_rank(on, tol=1e-7) == q - 1:
            found.add(tuple(on.mean(axis=0).round(8) + 0.0))
    return np.array(sorted(found)).reshape(-1, q)


def random_region(rng: np.random.Generator, redundant: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``a @ x <= b`` for random bounds and one random limit; *redundant* adds one that only touches the region.

    The added limit is on the sum of some of the components at their lower bounds: ``sum of the others <= 1 - ...``
    follows from those bounds, and holds with equality where all of them are at the bound.
    """
    q = int(rng.integers(3, 6))
    low = rng.uniform(0.0, 0.5 / q, q).round(3)
    eye = np.eye(q)
    a, b = np.vstack([-eye, eye]), np.concatenate([-low, np.ones(q)])
    weights = rng.normal(size=q)
    middle = low + (1 - low.sum()) / q
    a, b = np.vstack([a, weights]), np.append(b, weights @ middle + rng.uniform(0.0, 0.2))
    if redundant:
        held = rng.permutation(q)[: int(rng.integers(2, q))]
        others = np.ones(q)
        others[held] = 0.0
        a, b = np.vstack([a, others]), np.append(b, 1.0 - low[held].sum())
    return a, b


@pytest.mark.slow
@pytest.mark.parametrize("redundant", [False, True])
def test_every_face_centroid_is_of_a_facet(redundant: bool) -> None:
    rng = np.random.default_rng(20 + redundant)
    for _ in range(100):
        a, b = random_region(rng, redundant)
        found = mixture_candidates(a, b)
        expected = facet_centroids(found["vertex"], a, b)
        got = np.array(sorted(map(tuple, found["face_centroid"].round(8) + 0.0))).reshape(-1, a.shape[1])
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, atol=2e-8)


def test_a_limit_that_touches_a_region_of_five_components_adds_no_blend() -> None:
    """The region is a simplex of five facets; ``x1 + x2 + x3 <= 0.8`` meets it where x4 = x5 = 0.1 alone."""
    factors = [Factor(name=f"x{i + 1}", type="mixture", low=0.1 if i > 2 else 0.0) for i in range(5)]
    a, b = mixture_inequalities(factors, None)
    without = mixture_candidates(a, b)
    touching = mixture_candidates(np.vstack([a, [1, 1, 1, 0, 0]]), np.append(b, 0.8))
    assert len(touching["face_centroid"]) == 5
    for kind, blends in without.items():
        np.testing.assert_array_equal(touching[kind], blends)
    made = generate_design(
        factors, design_type="extreme_vertices", model_type="scheffe_linear", constraints=["x1 + x2 + x3 <= 0.8"]
    )
    assert made.metadata["n_facets"] == 5
