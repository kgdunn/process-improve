"""Properties of the optimizer's answers and of the surface checks, held on random models (EX7A-19).

Each is checked against something worked out here: the same call in other units, or the model evaluated over a
grid. The models are drawn from the seeds in the parametrization, and a property is held for those models: with a
goal to hit a target, other seeds give settings that move with the units of a response by more than the first
test allows.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import (
    DesignRegion,
    Factor,
    curvature_contrast,
    optimize_responses,
    third_order_contrasts,
)

NAMES = ("A", "B", "C")
#: Other units, or another zero, of a response: what each value is multiplied by, and what is then added.
CHANGES = {"times 1e6": (1e6, 0.0), "times 1e-9": (1e-9, 0.0), "plus 1000": (1.0, 1000.0), "minus 1000": (1.0, -1000.0)}


def _terms(names: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Name the terms of a second-order model, each with the factors that it multiplies."""
    squares = {f"I({name} ** 2)": (name, name) for name in names}
    products = {f"{a}:{b}": (a, b) for a, b in itertools.combinations(names, 2)}
    return {"Intercept": ()} | {name: (name,) for name in names} | squares | products


def _model(response: str, values: dict[str, float], change: tuple[float, float] = (1.0, 0.0)) -> dict[str, Any]:
    """Return the fitted model with these coefficients, its response in other units."""
    scale, shift = change
    coefficients = [
        {"term": term, "coefficient": value * scale + (shift if term == "Intercept" else 0.0)}
        for term, value in values.items()
    ]
    return {"response_name": response, "factor_names": list(NAMES), "coefficients": coefficients}


def _predicted(values: dict[str, float], settings: np.ndarray) -> np.ndarray:
    """Evaluate a second-order model at the rows of ``settings``, one column a factor."""
    columns = dict(zip(NAMES, settings.T, strict=False))
    total = np.zeros(len(settings))
    for term, factors in _terms(NAMES).items():
        total += values.get(term, 0.0) * np.prod([columns[name] for name in factors], axis=0)
    return total


def _grid(levels: int, n_factors: int = 3) -> np.ndarray:
    return np.array(list(itertools.product(np.linspace(-1.0, 1.0, levels), repeat=n_factors)))


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
@pytest.mark.parametrize("goal", ["maximize", "minimize", "target"])
@pytest.mark.parametrize("seed", range(3))
def test_the_best_settings_do_not_change_with_the_units_or_the_zero_of_a_response(
    seed: int, goal: str, change: tuple[float, float]
) -> None:
    """Two responses, the limits of both moved with them. The second is always to be maximized."""
    rng = np.random.default_rng(seed)
    rows = [dict(zip(_terms(NAMES), rng.normal(size=10), strict=True)) for _ in range(2)]
    grid = _grid(9)
    limits = []
    for row in rows:
        y = _predicted(row, grid)
        limits.append({"low": float(y.min()) - 1.0, "high": float(y.max()) + 1.0})
    if goal == "target":
        limits[0]["target"] = float(np.median(_predicted(rows[0], grid)))

    def best(moved: tuple[float, float]) -> dict[str, Any]:
        goals = [
            {"response": f"y{i}", "goal": goal if i == 0 else "maximize"}
            | {name: value * moved[0] + moved[1] for name, value in limit.items()}
            for i, limit in enumerate(limits)
        ]
        models = [_model(f"y{i}", row, moved) for i, row in enumerate(rows)]
        return optimize_responses(models, goals)["desirability"]

    plain, moved = best((1.0, 0.0)), best(change)
    # The search ends where the composite hardly changes: on these seeds, over five linear-algebra kernels, the
    # composite moved by at most 6.3e-7, and the settings, along a direction in which it is nearly flat, by 0.0028 in
    # coded units. Other seeds move further, for a goal with a target.
    np.testing.assert_allclose(
        [moved["optimal_coded"][name] for name in NAMES], [plain["optimal_coded"][name] for name in NAMES], atol=0.01
    )
    assert moved["composite_desirability"] == pytest.approx(plain["composite_desirability"], abs=2e-6)


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
@pytest.mark.parametrize("seed", range(3))
def test_the_stationary_point_does_not_change_with_the_units_or_the_zero_of_a_response(
    seed: int, change: tuple[float, float]
) -> None:
    """Against the solution of ``2 B x = -b`` on the model as it was drawn."""
    values = dict(zip(_terms(NAMES), np.random.default_rng(seed).normal(size=10), strict=True))
    slopes = np.array([values[name] for name in NAMES])
    curvature = np.array([[values[f"I({a} ** 2)"] if a == b else 0.0 for b in NAMES] for a in NAMES])
    for a, b in itertools.combinations(range(3), 2):
        curvature[a, b] = curvature[b, a] = values[f"{NAMES[a]}:{NAMES[b]}"] / 2
    found = optimize_responses([_model("y", values, change)], method="stationary_point")["stationary_point"]
    np.testing.assert_allclose(
        [found["stationary_point_coded"][name] for name in NAMES], np.linalg.solve(-2 * curvature, slopes), rtol=1e-9
    )


@pytest.mark.parametrize("seed", range(10))
def test_no_point_of_a_grid_dominates_a_point_of_the_front_of_a_random_pair(seed: int) -> None:
    """Each model of the pair has the intercept and a random half of the other terms, so some leave a factor out."""
    rng = np.random.default_rng(seed)
    terms = list(_terms(NAMES))
    rows = [
        {"Intercept": 5.0} | {terms[i]: float(rng.normal()) for i in sorted(rng.choice(range(1, 10), 4, replace=False))}
        for _ in range(2)
    ]
    signs = rng.choice([-1.0, 1.0], size=2)
    goals = [{"response": f"y{i}", "goal": "maximize" if sign > 0 else "minimize"} for i, sign in enumerate(signs)]
    models = [_model(f"y{i}", row) for i, row in enumerate(rows)]
    front = optimize_responses(models, goals, method="pareto_front", n_pareto_points=11)["pareto_front"]["front"]
    grid = _grid(41)
    on_grid = np.column_stack([sign * _predicted(row, grid) for sign, row in zip(signs, rows, strict=True)])
    slack = 1e-4 * np.ptp(on_grid, axis=0)
    assert front
    for entry in front:
        settings = np.array([[entry["coded"][name] for name in NAMES]])
        assert np.abs(settings).max() <= 1.0 + 1e-9
        own = [sign * _predicted(row, settings)[0] for sign, row in zip(signs, rows, strict=True)]
        assert not np.any(np.all(on_grid > own + slack, axis=1)), entry


@pytest.mark.parametrize("goal", ["maximize", "minimize"])
@pytest.mark.parametrize("seed", range(5))
def test_the_best_blend_sums_to_one_inside_its_bounds_and_no_blend_of_a_grid_beats_it(seed: int, goal: str) -> None:
    """A random quadratic blending model of three components, each from 0.1 to at most 0.6."""
    rng = np.random.default_rng(seed)
    lows, highs = np.full(3, 0.1), np.array([0.5, 0.6, 0.6])
    linear, cross = rng.normal(size=3) * 10, rng.normal(size=3) * 20
    pairs = list(itertools.combinations(range(3), 2))

    def response(blends: np.ndarray) -> np.ndarray:
        return blends @ linear + sum(c * blends[:, a] * blends[:, b] for c, (a, b) in zip(cross, pairs, strict=True))

    fifty = np.array([(i, j, 50 - i - j) for i in range(51) for j in range(51 - i)]) / 50
    grid = fifty[np.all((fifty >= lows - 1e-9) & (fifty <= highs + 1e-9), axis=1)]
    model = {
        "response_name": "y",
        "factor_names": list(NAMES),
        "coefficients": [{"term": name, "coefficient": float(v)} for name, v in zip(NAMES, linear, strict=True)]
        + [{"term": f"{NAMES[a]}:{NAMES[b]}", "coefficient": float(v)} for v, (a, b) in zip(cross, pairs, strict=True)],
    }
    region = DesignRegion(
        [Factor(name=n, type="mixture", low=lo, high=hi) for n, lo, hi in zip(NAMES, lows, highs, strict=True)]
    )
    y = response(grid)
    limits = {"low": float(y.min()) - 1.0, "high": float(y.max()) + 1.0}
    found = optimize_responses([model], [{"response": "y", "goal": goal} | limits], region=region)["desirability"]
    blend = np.array([found["optimal_coded"][name] for name in NAMES])
    assert blend.sum() == pytest.approx(1.0, abs=1e-6)  # 2.3e-7 at the most, over kernels and releases
    assert np.all((blend >= lows - 1e-9) & (blend <= highs + 1e-9))
    sign = 1.0 if goal == "maximize" else -1.0
    assert sign * response(blend[np.newaxis])[0] >= (sign * y).max() - 1e-6


@pytest.mark.parametrize("goal", ["maximize", "minimize", "target"])
@pytest.mark.parametrize("seed", range(4))
def test_the_best_level_of_a_categorical_factor_is_one_of_its_levels(seed: int, goal: str) -> None:
    """A two-level factor C beside two continuous ones; the answer is the best of both levels over a grid."""
    rng = np.random.default_rng(seed)
    values = {term: float(rng.normal()) for term in _terms(NAMES) if term != "I(C ** 2)"}
    model = _model("y", values) | {"factor_coding": {"C": {"low": "Dry", "high": "Wet"}}}
    between = _grid(201, 2)
    y = np.concatenate([_predicted(values, np.column_stack([between, np.full(len(between), c)])) for c in (-1.0, 1.0)])
    low, high = float(y.min()) - 1.0, float(y.max()) + 1.0
    asked = {"response": "y", "goal": goal, "low": low, "high": high}
    if goal == "target":
        asked["target"] = float(np.quantile(y, 0.9))
    found = optimize_responses([model], [asked])["desirability"]
    assert abs(found["optimal_coded"]["C"]) == 1.0
    assert found["levels"] == {"C": "Wet" if found["optimal_coded"]["C"] > 0 else "Dry"}
    predicted = _predicted(values, np.array([[found["optimal_coded"][name] for name in NAMES]]))[0]
    if goal == "target":
        assert predicted == pytest.approx(asked["target"], abs=1e-5)
    else:
        assert predicted >= y.max() - 1e-6 if goal == "maximize" else predicted <= y.min() + 1e-6


@pytest.mark.parametrize("contrast", [third_order_contrasts, curvature_contrast])
@pytest.mark.parametrize("k", [2, 3])
def test_a_contrast_of_an_exactly_quadratic_surface_is_zero_whatever_runs_are_lost(k: int, contrast: Any) -> None:  # noqa: ANN401
    """A composite design in two blocks, up to three of its runs lost: the contrasts are 0, or are refused."""
    rng = np.random.default_rng(k)
    names = list(NAMES[:k])
    cube = np.repeat(_grid(2, k), 2, axis=0)
    star = np.repeat(np.vstack([-1.6 * np.eye(k), 1.6 * np.eye(k)]), 2, axis=0)
    center = np.zeros((3, k))
    x = np.vstack([cube, center, star, center])
    block = np.repeat([1, 2], [len(cube) + 3, len(star) + 3])
    answered = refused = 0
    for _ in range(400):
        linear, quadratic = rng.normal(size=k), rng.normal(size=(k, k))
        y = 50 + x @ linear + np.einsum("ij,jk,ik->i", x, quadratic, x) + 5.0 * block
        runs = pd.DataFrame(x, columns=names).assign(Block=block, y=y)
        lost = rng.choice(len(runs), size=rng.integers(0, 4), replace=False)
        try:
            found = contrast(runs.drop(index=lost), "y", names, sigma=1.0)
        except ValueError:
            refused += 1
            continue
        answered += 1
        each = found["contrasts"].values() if "contrasts" in found else [found]
        assert [one["contrast"] for one in each] == pytest.approx([0.0] * len(each), abs=1e-11)
    assert min(answered, refused) > 50
