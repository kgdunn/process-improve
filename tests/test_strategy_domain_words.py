"""What the domain templates of ``recommend_strategy`` say, against the designs and the plans they speak of."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from process_improve.experiments import generate_design
from process_improve.experiments.factor import Factor, Response
from process_improve.experiments.strategy.budget import allocate_budget
from process_improve.experiments.strategy.domain_templates import DOMAIN_TEMPLATES
from process_improve.experiments.strategy.engine import recommend_strategy


def _words(domain: str) -> str:
    """Every sentence a template can put in a plan."""
    template = DOMAIN_TEMPLATES[domain]
    considerations = [*template["special_considerations"], *template.get("soft_range_considerations", [])]
    return " ".join([*template["notes"].values(), *considerations])


def _model(points: np.ndarray) -> np.ndarray:
    pairs = itertools.combinations_with_replacement(range(points.shape[1]), 2)
    return np.column_stack([np.ones(len(points)), points, *(points[:, i] * points[:, j] for i, j in pairs)])


@pytest.fixture
def variance():
    """Return a function: the prediction variance, over sigma squared, of a CCD's quadratic model at coded points."""

    def at(k: int, alpha: str, points: np.ndarray) -> np.ndarray:
        factors = [Factor(name=f"X{i}", low=-1, high=1) for i in range(k)]
        design = generate_design(factors, design_type="ccd", alpha=alpha, n_center_points=3)
        x = _model(design.design_actual[[f.name for f in factors]].to_numpy(dtype=float))
        rows = _model(points)
        return np.einsum("ij,ji->i", rows, np.linalg.solve(x.T @ x, rows.T))

    return at


@pytest.mark.filterwarnings("ignore:This 'ccd' design sets factors beyond:UserWarning")
class TestTheExtractionNoteOnRotatableDesigns:
    """The note gave a rotatable design "uniform prediction variance across the region"."""

    @pytest.mark.parametrize("k", [2, 3, 4, 5])
    def test_the_variance_is_the_same_at_one_distance_and_changes_with_it(self, variance, k: int) -> None:
        directions = np.random.default_rng(1).normal(size=(50, k))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        near, far = (variance(k, "rotatable", radius * directions) for radius in (1.0, np.sqrt(k)))
        np.testing.assert_allclose(near, near[0], rtol=1e-9)
        np.testing.assert_allclose(far, far[0], rtol=1e-9)
        assert far[0] > 1.5 * near[0]
        words = _words("extraction")
        assert "the same at every point at the same distance from the center, and still changes with" in words
        assert "uniform" not in words

    @pytest.mark.parametrize("k", [2, 3, 4, 5])
    def test_on_average_it_predicts_better_on_the_faces_of_the_ranges(self, variance, k: int) -> None:
        points = np.random.default_rng(2).uniform(-1, 1, size=(4000, k))
        points[np.arange(4000), np.arange(4000) % k] = np.sign(points[np.arange(4000), np.arange(4000) % k])
        assert variance(k, "rotatable", points).mean() < variance(k, "face_centered", points).mean()
        assert "predicts better on average at the region boundaries" in _words("extraction")


def test_the_general_note_names_the_stages_and_the_split_the_planner_gives() -> None:
    """The note named four phases, of which the planner has two, and a split the code does not apply."""
    note = DOMAIN_TEMPLATES["general"]["notes"]["intermediate"]
    split = allocate_budget(1000, 5, needs_screening=True, needs_rsm=True)
    percent = ", ".join(f"{split[s] / 10:.0f}% {s}" for s in ("screening", "optimization", "confirmation"))
    assert percent == "34% screening, 56% optimization, 10% confirmation"
    assert f"A budget is allocated {percent}" in note
    factors = [Factor(name=f"X{i}", low=0, high=1) for i in range(7)]
    stages = recommend_strategy(factors=factors, responses=[Response(name="y", goal="maximize")])["stages"]
    assert ", ".join(s["stage_name"].lower() for s in stages) == "screening, optimization, confirmation"
    assert "three stages: screening, optimization and confirmation" in note


def test_a_design_space_is_something_the_applicant_may_propose() -> None:
    """ICH Q8(R2), glossary: "Design space is proposed by the applicant and is subject to regulatory assessment"."""
    words = _words("pharma_formulation")
    assert "may propose" in words
    assert "is needed for" not in words
    assert "also need the design space" not in words


def test_the_robustness_test_takes_the_designs_its_source_gives() -> None:
    """Vander Heyden and others (2001) use Plackett-Burman and fractional factorial designs, not resolution IV alone."""
    template = DOMAIN_TEMPLATES["analytical_method"]
    for text in (template["notes"]["intermediate"], template["special_considerations"][1]):
        assert "two-level Plackett-Burman or fractional factorial" in text
    assert "resolution IV" not in _words("analytical_method")


def test_the_fermentation_note_says_when_the_screening_runs_can_be_the_cube() -> None:
    note = DOMAIN_TEMPLATES["fermentation"]["notes"]["intermediate"]
    assert "only when the screening was a two-level factorial in the same factors and ranges" in note
