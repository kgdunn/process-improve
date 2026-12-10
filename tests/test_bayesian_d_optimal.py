"""Bayesian D-optimal designs: terms that may be active, beside the model the runs must estimate.

DuMouchel and Jones (1994, Technometrics 36(1), 37-47) maximize ``det(X'X + K / tau^2)``. The
tests compute that from its definition and check the search against every possible design on
small cases. The designs the paper reports for four factors in nine runs are in
``tests/test_doe_conformance.py``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, evaluate_design, generate_design


def factors_named(names: str) -> list[Factor]:
    return [Factor(name=name, low=-1, high=1) for name in names]


def grid(names: str, levels: tuple[float, ...] = (-1.0, 0.0, 1.0)) -> pd.DataFrame:
    return pd.DataFrame(list(itertools.product(levels, repeat=len(names))), columns=list(names))


def columns(x: np.ndarray, model: str) -> dict[str, np.ndarray]:
    """Return the model's columns by term name, for the settings ``x``."""
    names = "ABCDEFG"[: x.shape[1]]
    found = {"1": np.ones(len(x))} | {name: x[:, i] for i, name in enumerate(names)}
    pairs = list(itertools.combinations(range(x.shape[1]), 2))
    if model in ("interactions", "quadratic"):
        found |= {f"{names[i]}:{names[j]}": x[:, i] * x[:, j] for i, j in pairs}
    if model == "quadratic":
        found |= {f"{name}^2": x[:, i] ** 2 for i, name in enumerate(names)}
    return found


def log_det_posterior(
    design: np.ndarray, candidates: np.ndarray, potential: list[str], tau: float = 1.0, blocks: np.ndarray | None = None
) -> float:
    """Return ``log det(X'X + K / tau^2)`` from the definition, the primary model being the main effects.

    With ``blocks`` (a label per run), the block effects enter the model with a flat prior, and the
    value is for the factor effects adjusted for them: ``log det(M) - log det(Z'Z)``, ``Z`` being the
    block columns, which is the log determinant of the Schur complement of ``Z'Z`` in ``M``.
    """

    def split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        primary, larger = columns(x, "main_effects"), columns(x, "quadratic")
        return np.column_stack(list(primary.values())), np.column_stack([larger[name] for name in potential])

    (cand_primary, cand_potential), (primary, raw) = split(candidates), split(design)
    slopes = np.linalg.solve(cand_primary.T @ cand_primary, cand_primary.T @ cand_potential)
    residual = cand_potential - cand_primary @ slopes
    scaled = (raw - primary @ slopes) / (residual.max(axis=0) - residual.min(axis=0))
    x = np.hstack([primary, scaled])
    prior = np.diag([0.0] * primary.shape[1] + [1.0] * scaled.shape[1]) / tau**2
    if blocks is None:
        return float(np.linalg.slogdet(x.T @ x + prior)[1])
    labels = np.unique(blocks, return_inverse=True)[1]
    z = np.vstack([np.eye(labels.max()), -np.ones(labels.max())])[labels]  # sum-to-zero, as the library codes blocks
    information = np.hstack([x, z]).T @ np.hstack([x, z])
    information[: len(prior), : len(prior)] += prior
    return float(np.linalg.slogdet(information)[1] - np.linalg.slogdet(z.T @ z)[1])


def potential_names(names: str, kind: str) -> list[str]:
    larger = columns(np.zeros((1, len(names))), kind)
    return [name for name in larger if name not in columns(np.zeros((1, len(names))), "main_effects")]


def settings(result, names: str) -> np.ndarray:
    return result.design[list(names)].to_numpy(float)


def build(names: str, budget: int, **kwargs):
    kwargs = {"model_type": "main_effects", "random_state": 1} | kwargs
    return generate_design(factors_named(names), "d_optimal", budget=budget, **kwargs)


# ---------------------------------------------------------------------------
# The criterion, and the search for its optimum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("potential", "tau"),
    [("interactions", 1.0), ("quadratic", 1.0), ("quadratic", 0.4), (["A^2", "B:C"], 2.5)],
)
def test_the_reported_value_is_the_criterion_from_its_definition(potential, tau):
    found = build("ABC", 7, potential_terms=potential, tau=tau, candidates=grid("ABC"))
    names = potential_names("ABC", potential) if isinstance(potential, str) else ["B:C", "A^2"]
    assert found.metadata["potential_terms"] == names
    assert found.metadata["tau"] == tau
    assert found.metadata["model_type"] == "main_effects"
    expected = log_det_posterior(settings(found, "ABC"), grid("ABC").to_numpy(), names, tau)
    assert found.metadata["log_det_posterior_precision"] == pytest.approx(expected, abs=1e-9)
    assert "log_det_information" not in found.metadata


@pytest.mark.parametrize(("budget", "tau"), [(4, 1.0), (5, 1.0), (6, 0.5), (7, 3.0)])
def test_no_design_of_the_candidates_does_better(budget, tau):
    candidates = grid("AB")
    names = potential_names("AB", "quadratic")
    best = max(
        log_det_posterior(candidates.to_numpy()[list(rows)], candidates.to_numpy(), names, tau)
        for rows in itertools.combinations_with_replacement(range(9), budget)
    )
    found = build("AB", budget, potential_terms="quadratic", tau=tau, candidates=candidates)
    assert found.metadata["log_det_posterior_precision"] == pytest.approx(best, abs=1e-9)


@pytest.mark.slow
def test_six_factors_in_twelve_runs_with_every_interaction_a_potential_term():
    """Twenty-two terms and twelve runs: the search does as well as 40 coordinate exchanges of the definition."""
    candidates = grid("ABCDEF", (-1.0, 1.0)).to_numpy()
    names = potential_names("ABCDEF", "interactions")
    found = build("ABCDEF", 12, potential_terms="interactions")
    assert len(found.metadata["potential_terms"]) == 15
    value = found.metadata["log_det_posterior_precision"]
    assert value == pytest.approx(log_det_posterior(settings(found, "ABCDEF"), candidates, names), abs=1e-9)

    rng, best = np.random.default_rng(0), -np.inf
    for _ in range(40):
        x = rng.choice([-1.0, 1.0], size=(12, 6))
        here, improved = log_det_posterior(x, candidates, names), True
        while improved:
            improved = False
            for cell in np.ndindex(x.shape):
                x[cell] *= -1
                after = log_det_posterior(x, candidates, names)
                if after > here + 1e-10:
                    here, improved = after, True
                else:
                    x[cell] *= -1
        best = max(best, here)
    assert value >= best - 1e-9
    assert value == pytest.approx(28.067942, abs=1e-6)
    # a Plackett-Burman design estimates the main effects best, and guards against the interactions less
    start = np.array([1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1], dtype=float)
    plackett_burman = np.vstack([*(np.roll(start, i) for i in range(11)), -np.ones(11)])[:, :6]
    assert log_det_posterior(plackett_burman, candidates, names) == pytest.approx(26.318098, abs=1e-6)


# ---------------------------------------------------------------------------
# What tau does
# ---------------------------------------------------------------------------


def test_a_small_tau_gives_the_d_optimal_design_of_the_primary_model():
    def log_det_primary(result) -> float:
        x = np.column_stack([np.ones(9), settings(result, "ABCD")])
        return float(np.linalg.slogdet(x.T @ x)[1])

    plain = build("ABCD", 9, candidates=grid("ABCD"))
    guarded = build("ABCD", 9, potential_terms="quadratic", tau=1e-4, candidates=grid("ABCD"))
    assert log_det_primary(guarded) == pytest.approx(log_det_primary(plain), abs=1e-9)
    assert log_det_primary(build("ABCD", 9, potential_terms="quadratic")) < log_det_primary(plain) - 0.1


def test_a_large_tau_gives_the_d_optimal_design_of_the_whole_model():
    def log_det_whole(result) -> float:
        x = np.column_stack(list(columns(settings(result, "AB"), "quadratic").values()))
        return float(np.linalg.slogdet(x.T @ x)[1])

    whole = build("AB", 8, model_type="quadratic", candidates=grid("AB"))
    guarded = build("AB", 8, potential_terms="quadratic", tau=1e4, candidates=grid("AB"))
    assert log_det_whole(guarded) == pytest.approx(log_det_whole(whole), abs=1e-9)


def test_the_potential_terms_bias_the_main_effects_less():
    """Four factors in nine runs: the largest alias of an interaction on a main effect falls from 0.85 to 0.08."""

    def largest_alias(result) -> float:
        found = evaluate_design(result, model="main_effects", metric="alias_matrix", alias_terms="interactions")
        return found["alias_matrix"]["max_abs"]

    assert largest_alias(build("ABCD", 9)) == pytest.approx(0.846, abs=1e-3)
    assert largest_alias(build("ABCD", 9, potential_terms="interactions")) == pytest.approx(0.077, abs=1e-3)


# ---------------------------------------------------------------------------
# Beside the other arguments
# ---------------------------------------------------------------------------


def test_fixed_runs_count_among_the_runs():
    center = pd.DataFrame({"A": [0.0], "B": [0.0], "C": [0.0]})
    found = build("ABC", 7, potential_terms="quadratic", fixed_runs=center, candidates=grid("ABC"))
    x = settings(found, "ABC")
    assert (x[0] == 0).all()
    expected = log_det_posterior(x, grid("ABC").to_numpy(), potential_names("ABC", "quadratic"))
    assert found.metadata["log_det_posterior_precision"] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("tau", [1.0, 0.5])
def test_blocks_enter_the_model_with_a_flat_prior(tau):
    """Two blocks of three runs: no split of the candidates does better on the factor effects adjusted for blocks."""
    candidates = grid("AB").to_numpy()
    names = potential_names("AB", "quadratic")
    blocks = np.repeat([1, 2], 3)
    trios = list(itertools.combinations_with_replacement(range(9), 3))
    best = max(
        log_det_posterior(candidates[[*first, *second]], candidates, names, tau, blocks)
        for first, second in itertools.combinations_with_replacement(trios, 2)
    )
    found = build("AB", 6, potential_terms="quadratic", tau=tau, n_blocks=2, candidates=grid("AB"))
    assert found.design["Block"].tolist() == blocks.tolist()
    value = found.metadata["log_det_posterior_precision"]
    assert value == pytest.approx(log_det_posterior(settings(found, "AB"), candidates, names, tau, blocks), abs=1e-9)
    assert value == pytest.approx(best, abs=1e-9)


@pytest.mark.parametrize("seed", [6, 11])
def test_two_runs_trade_blocks_where_no_single_swap_gains(seed):
    """The 2^3 factorial with ABC confounded with two blocks; these seeds stopped short of it without the trade."""
    cube = grid("ABC", (-1.0, 1.0)).to_numpy()
    blocks = np.where(cube.prod(axis=1) > 0, 1, 2)
    names = potential_names("ABC", "interactions")
    found = build("ABC", 8, potential_terms="interactions", n_blocks=2, random_state=seed, candidates=grid("ABC"))
    expected = log_det_posterior(cube, grid("ABC").to_numpy(), names, 1.0, blocks)
    assert found.metadata["log_det_posterior_precision"] == pytest.approx(expected, abs=1e-9)


def test_the_default_budget_leaves_two_new_runs_in_each_block():
    found = generate_design(
        factors_named("AB"), "d_optimal", model_type="main_effects", n_blocks=3, potential_terms="quadratic"
    )
    assert found.design["Block"].value_counts().min() >= 2


def test_a_large_tau_does_not_hide_the_rank_of_the_fixed_runs():
    fixed = pd.DataFrame({"A": [-1.0, 1.0], "B": [-1.0, 1.0]})
    found = build("AB", 6, potential_terms="quadratic", tau=1e16, n_blocks=2, fixed_runs=fixed)
    assert found.n_runs == 6


def test_the_runs_need_only_cover_the_primary_model():
    found = build("ABC", 4, potential_terms="interactions")
    assert found.n_runs == 4
    assert np.linalg.matrix_rank(np.column_stack([np.ones(4), settings(found, "ABC")])) == 4
    with pytest.raises(ValueError, match=r"budget=3 .* cannot estimate the 'main_effects' model"):
        build("ABC", 3, potential_terms="interactions")


def test_a_categorical_factor_takes_part_in_the_potential_interactions():
    factors = [*factors_named("AB"), Factor(name="K", type="categorical", levels=["x", "y", "z"])]
    kwargs = {"budget": 8, "model_type": "main_effects", "random_state": 1}
    found = generate_design(factors, "d_optimal", potential_terms="interactions", **kwargs)
    assert found.metadata["potential_terms"] == ["A:B", "A:K", "B:K"]
    assert set(found.design["K"]) == {"x", "y", "z"}
    named = generate_design(factors, "d_optimal", potential_terms=["A:K"], **kwargs)
    assert named.metadata["potential_terms"] == ["A:K"]


def test_the_same_seed_gives_the_same_design():
    first, second = (build("ABCD", 9, potential_terms="quadratic", random_state=7) for _ in range(2))
    pd.testing.assert_frame_equal(first.design, second.design)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"design_type": "i_optimal"}, "need design_type='d_optimal'; got design_type='i_optimal'"),
        ({"design_type": None}, "need design_type='d_optimal'"),
        ({"n_blocks": 3, "budget": 5}, "adds 2 block effect.s. to the model's 4 coefficients, so it needs at least 6"),
        ({"tau": 0}, "tau must be a positive number; got 0"),
        ({"tau": True}, "tau must be a positive number"),
        ({"tau": float("inf")}, "tau must be a positive number"),
        ({"potential_terms": "main_effects"}, "must be a model type larger than model_type='main_effects'"),
        ({"potential_terms": "quadratic", "model_type": "quadratic", "budget": 12}, "there is none"),
        ({"potential_terms": ["A:B", "A:Z"]}, r"\['A:Z'\] are not terms beyond the 'main_effects' model"),
        ({"potential_terms": ["A"]}, r"those are \['A:B', 'A:C', 'B:C'\]"),
        ({"potential_terms": []}, "must name one term or more"),
        ({"potential_terms": [1]}, "must name one term or more"),
        ({"hard_to_change": ["A"]}, "not supported with hard_to_change"),
        ({"backend": "pyoptex"}, "not supported with backend='pyoptex'"),
        (
            {"potential_terms": ["A^2"], "candidates": grid("ABC", (-1.0, 1.0))},
            r"potential terms \['A\^2'\] are combinations of the 'main_effects' model's terms",
        ),
    ],
)
def test_requests_that_cannot_be_met_are_refused(kwargs, message):
    asked = {"design_type": "d_optimal", "budget": 7, "model_type": "main_effects"}
    asked |= {"potential_terms": "interactions"} | kwargs
    with pytest.raises(ValueError, match=message):
        generate_design(factors_named("ABC"), **asked)


def test_potential_terms_that_add_nothing_are_refused():
    """One factor has no interaction, so there is no potential term to guard against."""
    with pytest.raises(ValueError, match=r"potential_terms='interactions' holds no term beyond .* of 1 factor"):
        generate_design(
            factors_named("A"), "d_optimal", budget=4, model_type="main_effects", potential_terms="interactions"
        )


def test_mixture_components_are_refused():
    blend = [Factor(name=name, type="mixture", low=0, high=1) for name in "XYZ"]
    with pytest.raises(ValueError, match="not supported with mixture components"):
        generate_design(blend, "d_optimal", model_type="scheffe_linear", potential_terms="quadratic")
