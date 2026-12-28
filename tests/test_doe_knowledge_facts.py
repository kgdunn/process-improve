"""The facts in the knowledge base's YAML files, against the designs and the functions they speak of."""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from process_improve.experiments import generate_design
from process_improve.experiments._desirability import composite_desirability
from process_improve.experiments.designs_response_surface import blocking_alpha
from process_improve.experiments.factor import Factor
from process_improve.experiments.knowledge import engine
from process_improve.experiments.strategy.budget import CCD_HALF_FRACTION_FROM

DATA = Path(engine.__file__).parent / "data"
DESIGN_TYPES = {
    entry["id"]: entry for entry in yaml.safe_load((DATA / "design_types.yaml").read_text(encoding="utf-8"))
}
CONCEPTS = {entry["id"]: entry for entry in yaml.safe_load((DATA / "concepts.yaml").read_text(encoding="utf-8"))}
RULES = {rule["id"]: rule for rule in yaml.safe_load((DATA / "decision_rules.yaml").read_text(encoding="utf-8"))}

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")  # axial runs past the ranges, a DSD with no error df


def _factors(k: int, kind: str = "continuous") -> list[Factor]:
    if kind == "three_level":
        return [Factor(name=f"X{i}", type="categorical", levels=["a", "b", "c"]) for i in range(k)]
    low = 0 if kind == "mixture" else -1
    return [Factor(name=f"X{i}", type=kind, low=low, high=1) for i in range(k)]


def _runs(design_type: str, k: int, **options: Any) -> int:  # noqa: ANN401
    kind = "mixture" if design_type.startswith("mixture") else "continuous"
    return generate_design(_factors(k, kind), design_type=design_type, **options).n_runs


def _ccd(k: int) -> int:
    """Return the runs of the CCD the strategy adviser plans: a half fraction as its cube from six factors."""
    return _runs("ccd", k, cube="fractional" if k >= CCD_HALF_FRACTION_FROM else "full")


def _example(design_type: str, key: str, runs: int) -> int:
    """Build the design an example of ``min_runs`` speaks of and return its runs."""
    k, _, kind = key.partition("_")
    if design_type == "ccd":
        return _ccd(int(k))
    if kind == "three_level":
        return generate_design(_factors(int(k), "three_level"), design_type=design_type).n_runs
    options: dict[str, Any] = {}
    if design_type in ("full_factorial", "fractional_factorial", "plackett_burman"):
        options["n_center_points"] = 0  # the entries count the design without its optional center runs
    if kind.startswith("res_"):
        options["resolution"] = {"III": 3, "IV": 4, "V": 5}[kind.removeprefix("res_")]
    if design_type == "mixture":
        options["model_type"] = "scheffe_quadratic"
    if design_type.endswith("_optimal"):
        options = {"model_type": "quadratic", "budget": 1}  # never fewer runs than the model has coefficients
        with pytest.raises(ValueError, match=str(runs)):
            _runs(design_type, int(k), **options)
        options["budget"] = runs
    return _runs(design_type, int(k), **options)


@pytest.mark.parametrize(
    ("design_type", "key"),
    [(name, key) for name, entry in DESIGN_TYPES.items() for key in entry["min_runs"]["examples"]],
)
def test_a_run_count_example_is_the_size_of_the_design_built(design_type: str, key: str) -> None:
    """EX7B-17: six and seven factors had the runs of a CCD on a full cube, which the strategy adviser never plans."""
    runs = DESIGN_TYPES[design_type]["min_runs"]["examples"][key]
    assert _example(design_type, key, runs) == runs


def _prose(value: object) -> str:
    """Join every text of a YAML entry, with single spaces."""
    if isinstance(value, dict):
        return " ".join(_prose(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_prose(v) for v in value)
    return " ".join(value.split()) if isinstance(value, str) else ""


def _counted_phrases() -> list[tuple[str, str]]:
    """Return ``(entry, phrase)`` for each run count in the prose, written with the count of the design built."""
    bare = {"n_center_points": 0}
    pb11, dsd6 = _runs("plackett_burman", 11, **bare), _runs("dsd", 6)
    minimal = _runs("dsd", 4, budget=9)
    default = _runs("dsd", 4)
    six_to_eight = {_runs("fractional_factorial", k, resolution=4, **bare) for k in (6, 7, 8)}
    (fraction,) = six_to_eight
    supersaturated = _runs("supersaturated", 10)
    doehlert2 = _runs("doehlert", 2, n_center_points=1)
    dsd21 = _runs("dsd", 21)
    return [
        ("plackett_burman", f"eleven factors in {pb11} runs"),
        ("plackett_burman", f"±1/3 in the {pb11}-run design"),
        ("plackett_burman", f"±0.2 or ±0.6 in the {_runs('plackett_burman', 19, **bare)}-run design"),
        ("doehlert", f"{doehlert2} runs against {_runs('ccd', 2, n_center_points=1)} for two factors"),
        ("dsd", f"{dsd6} runs for six factors"),
        ("dsd", f"The {minimal}-run design for 3 or 4 factors cannot"),
        ("dsd", f"the {default}-run design for them, with fake factors; budget=9 gives the {minimal}-run one"),
        ("dsd", f"{dsd21} runs for 21 or 22 factors"),
        ("taguchi", f"equivalent to the {pb11}-run Plackett-Burman design"),
        ("supersaturated", f"{supersaturated} runs for 10 factors from the {pb11}-run Plackett-Burman design"),
        (
            "screening_many_factors_tight_budget",
            f"the budget holds {fraction} runs, a resolution IV fraction of six to",
        ),
        ("screening_few_factors", f"A 2^3 takes {_runs('full_factorial', 3, **bare)} runs"),
        (
            "screening_moderate_factors",
            (
                f"{_runs('fractional_factorial', 4, resolution=4, **bare)} runs for four factors and "
                f"{_runs('fractional_factorial', 6, resolution=4, **bare)} runs for five or six"
            ),
        ),
        ("rsm_few_factors_fresh", f"BBD needs {_runs('box_behnken', 3)} runs against {_ccd(3)} for a CCD at k=3"),
        ("rsm_few_factors_fresh", f"{_ccd(6)} runs at k=6, against {_runs('box_behnken', 6)} for the BBD"),
        ("two_factor_optimization", f"A 2^2 takes {_runs('full_factorial', 2, **bare)} runs"),
        ("two_factor_study", f"Only {_runs('full_factorial', 2, **bare)} runs for a 2^2"),
    ]


def test_every_run_count_in_the_prose_is_that_of_the_design_built() -> None:
    entries = {**DESIGN_TYPES, **RULES}
    prose = {name: _prose(entry) for name, entry in entries.items()}
    for name, phrase in _counted_phrases():
        assert phrase in prose[name]
        prose[name] = prose[name].replace(phrase, "")
    assert _runs("dsd", 21) == _runs("dsd", 22)
    assert {_runs("box_behnken", 4), _ccd(4)} == {27}
    assert "the same 27 at k=4" in prose["rsm_few_factors_fresh"]
    # A new count in the prose joins the list above: every other "12 runs" or "12-run" is unchecked.
    unchecked = {
        name: found
        for name, text in prose.items()
        if (found := re.findall(r"(?<![+^\w/])(?<!\+ )\d+(?: |-)runs?\b", text))
    }
    assert not unchecked


def test_a_box_behnken_design_needs_no_more_runs_than_a_ccd_up_to_five_factors() -> None:
    box = {k: _runs("box_behnken", k) for k in range(3, 8)}
    ccd = {k: _ccd(k) for k in range(3, 8)}
    assert [k for k in box if box[k] <= ccd[k]] == [3, 4, 5, 7]
    assert [k for k in box if box[k] < ccd[k]] == [3, 5, 7]
    assert (
        "for up to five factors, needs no more runs than a CCD"
        in RULES["rsm_few_factors_fresh"]["recommend"]["rationale"]
    )
    assert "allows, with three, five or seven factors" in _prose(DESIGN_TYPES["box_behnken"]["suitable_for"])


def _coded(k: int, design_type: str, **options: Any) -> np.ndarray:  # noqa: ANN401
    design = generate_design(_factors(k), design_type=design_type, **options)
    return design.design_actual[[f"X{i}" for i in range(k)]].to_numpy(dtype=float)


def _quadratic(x: np.ndarray) -> np.ndarray:
    pairs = itertools.combinations_with_replacement(range(x.shape[1]), 2)
    return np.column_stack([np.ones(len(x)), x, *(x[:, i] * x[:, j] for i, j in pairs)])


def test_the_box_behnken_designs_that_are_rotatable_are_the_ones_named() -> None:
    """The entry said "Nearly" of them all."""
    rotatable = []
    for k in range(3, 8):
        directions = np.random.default_rng(0).normal(size=(200, k))
        rows = _quadratic(directions / np.linalg.norm(directions, axis=1, keepdims=True))
        x = _quadratic(_coded(k, "box_behnken"))
        variance = np.einsum("ij,ji->i", rows, np.linalg.solve(x.T @ x, rows.T))
        if np.ptp(variance) < 1e-9:
            rotatable.append(k)
    assert rotatable == [4, 7]
    assert DESIGN_TYPES["box_behnken"]["properties"]["rotatable"].startswith("For four and seven factors; nearly")


def _square_correlation(alpha: str) -> float:
    x = _coded(3, "ccd", alpha=alpha)
    return float(np.corrcoef(x[:, 0] ** 2, x[:, 1] ** 2)[0, 1])


def test_a_ccd_is_orthogonal_at_one_axial_distance_with_no_blocks() -> None:
    assert _square_correlation("orthogonal") == pytest.approx(0, abs=1e-9)
    assert abs(_square_correlation("face_centered")) > 0.1
    assert "alpha='orthogonal'" in DESIGN_TYPES["ccd"]["properties"]["orthogonal"]


def test_a_definitive_screening_design_has_no_resolution() -> None:
    x = _coded(6, "dsd")
    second = _quadratic(x)[:, 7:]
    np.testing.assert_allclose(x.T @ second, 0, atol=1e-9)
    assert DESIGN_TYPES["dsd"]["properties"]["resolution"].startswith("None, as it is not a regular fraction")
    assert "III+" not in _prose(DESIGN_TYPES["dsd"])


# --------------------------------------------------------------------------- the concepts (EX7B-11)


def _stated_axial_distance(cube: int, k: int, cube_centers: int, axial_centers: int) -> float:
    """Evaluate the formula for orthogonal blocks as the entry on blocking writes it."""
    text = _prose(CONCEPTS["blocking"]["content"]["expert"])
    stated = re.search(r"alpha\^2 = F \((\d)k \+ c_a\) / \((\d) \(F \+ c_c\)\)", text)
    assert stated is not None
    return float(np.sqrt(cube * (int(stated[1]) * k + axial_centers) / (int(stated[2]) * (cube + cube_centers))))


@pytest.mark.parametrize(("k", "cube_centers", "axial_centers"), [(2, 3, 3), (3, 3, 2), (3, 4, 2), (4, 4, 2)])
def test_the_condition_for_orthogonal_blocks_is_the_one_blocking_alpha_uses(
    k: int, cube_centers: int, axial_centers: int
) -> None:
    """The entry gave ``n_a * d^2 = n_f * alpha^2`` with ``d`` never defined."""
    alpha = _stated_axial_distance(2**k, k, cube_centers, axial_centers)
    assert alpha == pytest.approx(blocking_alpha(2**k, cube_centers, k, axial_centers))
    # The definition: each block holds the same fraction of a factor's sum of squares as of the runs.
    axial_runs, runs = 2 * k + axial_centers, 2**k + cube_centers + 2 * k + axial_centers
    assert 2 * alpha**2 / (2**k + 2 * alpha**2) == pytest.approx(axial_runs / runs)


def test_generate_design_takes_that_distance_for_a_blocked_ccd() -> None:
    built = generate_design(_factors(3), design_type="ccd", n_blocks=2, n_center_points=6)
    x = built.design_actual[["X0", "X1", "X2"]].to_numpy(dtype=float)
    centers = built.design_actual[(x == 0).all(axis=1)]["Block"].value_counts()
    axial_block = built.design_actual["Block"][np.abs(x).max(axis=1) > 1].iloc[0]
    alpha = _stated_axial_distance(8, 3, int(centers.drop(axial_block).sum()), int(centers[axial_block]))
    assert np.abs(x).max() == pytest.approx(alpha)


def test_the_three_principles_are_kept_apart() -> None:
    """Heredity was given as the formal version of hierarchy, and hierarchy as the basis of Lenth's method."""
    text = _prose(CONCEPTS["effect_hierarchy"]["content"]["expert"])
    assert "one of three separate principles" in text
    sparsity = text[text.index("Effect sparsity:") : text.index("Effect heredity:")]
    assert "Lenth's method" in sparsity
    assert "effect_sparsity" in CONCEPTS["effect_hierarchy"]["related_to"]
    assert "effect_hierarchy" in CONCEPTS["effect_sparsity"]["related_to"]


def test_the_two_desirability_formulas_are_the_ones_composite_desirability_works() -> None:
    """The weighted geometric mean was given as the formula of the 1980 paper, which has no weights."""
    text = _prose(CONCEPTS["desirability"]["content"]["intermediate"])
    first, later = text.split("A later extension")
    d, w = np.array([0.2, 0.5, 0.9]), np.array([1.0, 3.0, 2.0])
    assert "D = (d_1 * d_2 * ... * d_m)^(1/m)" in first
    assert composite_desirability(d.tolist()) == pytest.approx(np.prod(d) ** (1 / 3))
    assert "D = (d_1^w_1 * d_2^w_2 * ... * d_m^w_m)^(1/sum(w))" in later
    assert composite_desirability(d.tolist(), w.tolist()) == pytest.approx(np.prod(d**w) ** (1 / 6))


def test_resolution_bounds_the_order_of_an_alias_from_below() -> None:
    """In the 2^(5-2) with D = AB and E = AC, resolution III, A is aliased with BD, with CE and with ABCDE."""
    words = [{0, 1, 3}, {0, 2, 4}, {1, 2, 3, 4}]  # ABD, ACE and their product BCDE
    resolution = min(map(len, words))
    orders = {len({0} ^ word) for word in words}
    assert min(orders) == resolution - 1
    assert max(orders) > resolution - 1
    assert "order (resolution - r) or higher" in _prose(CONCEPTS["resolution"]["content"]["intermediate"])
