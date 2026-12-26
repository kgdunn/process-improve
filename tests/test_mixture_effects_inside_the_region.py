"""The effects of mixture components are read inside the region the design was made for.

A limit on several components together cuts the line a component moves along before the range of any single
component does. The ends of the part of each line inside the region are found here by linear programs on the
region's own inequalities, written out in this file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from process_improve.experiments import DesignRegion, Factor, analyze_experiment, generate_design, visualize_doe
from process_improve.experiments._analyses.mixture import component_limits

#: Components, single bounds and limits ``a @ x <= b`` on several components together: (names, low, high, limits).
REGIONS = {
    "3, one limit": ("ABC", {}, {}, {"A + B <= 0.6": ([1, 1, 0], 0.6)}),
    "3, two limits": ("ABC", {}, {}, {"A + B <= 0.6": ([1, 1, 0], 0.6), "A - B <= 0.2": ([1, -1, 0], 0.2)}),
    "4, one limit": ("ABCD", {"A": 0.1}, {"B": 0.5}, {"A + B <= 0.55": ([1, 1, 0, 0], 0.55)}),
    "4, two limits": (
        "ABCD",
        {"C": 0.05},
        {},
        {"A + 2 * B <= 0.7": ([1, 2, 0, 0], 0.7), "C - D <= 0.1": ([0, 0, 1, -1], 0.1)},
    ),
    "5, one limit": ("ABCDE", {}, {"A": 0.4}, {"A + B - C <= 0.3": ([1, 1, -1, 0, 0], 0.3)}),
    "5, two limits": (
        "ABCDE",
        {"E": 0.1},
        {},
        {"A + B <= 0.4": ([1, 1, 0, 0, 0], 0.4), "C - D <= 0.15": ([0, 0, 1, -1, 0], 0.15)},
    ),
}


def region(case: str) -> tuple[list[Factor], list[str], np.ndarray, np.ndarray]:
    """Return a region's components and limits, and all its inequalities as ``(a, b)``."""
    names, low, high, limits = REGIONS[case]
    factors = [Factor(name=n, type="mixture", low=low.get(n, 0.0), high=high.get(n, 1.0)) for n in names]
    eye = np.eye(len(names))
    a = np.vstack([-eye, eye, *(np.array([row], dtype=float) for row, _ in limits.values())])
    b = np.array([*(-f.low for f in factors), *(f.high for f in factors), *(bound for _, bound in limits.values())])
    return factors, list(limits), a, b


def response(runs: pd.DataFrame, names: str) -> np.ndarray:
    """Return a response that curves over the blends, with a little noise."""
    x = runs[list(names)].to_numpy(dtype=float)
    noise = np.random.default_rng(4).normal(0.0, 0.05, len(x))
    return x @ np.arange(1.0, len(names) + 1.0) + 9.0 * x[:, 0] * x[:, 1] + noise


def step(reference: np.ndarray, i: int, origin: np.ndarray) -> np.ndarray:
    """Return the change of the blend as component ``i`` takes up 1 more, along the line that ``origin`` gives."""
    above = reference - origin
    others = -above / (above.sum() - above[i])
    others[i] = 1.0
    return others


@pytest.mark.parametrize("direction", ["cox", "piepel"])
@pytest.mark.parametrize("case", REGIONS)
def test_each_effect_is_over_the_part_of_its_line_inside_the_region(case: str, direction: str) -> None:
    factors, limits, a, b = region(case)
    names = [f.name for f in factors]
    made = generate_design(factors, design_type="mixture", constraints=limits, random_state=0)
    runs = made.design.assign(y=response(made.design, names))
    found = analyze_experiment(runs, response_column="y", analysis_type="effects", effect_direction=direction)
    x = made.design[names].to_numpy(dtype=float)
    reference = np.unique(x.round(10), axis=0).mean(axis=0)
    origin = x.min(axis=0) if direction == "piepel" else np.zeros(len(names))
    # The analysis stays within what each component takes in the runs as well: a design need not reach every vertex.
    a_all, b_all = np.vstack([a, -np.eye(len(names)), np.eye(len(names))]), np.r_[b, -x.min(axis=0), x.max(axis=0)]
    for i, name in enumerate(names):
        line = step(reference, i, origin)
        # reference + t * line inside every limit: the least and the most t.
        ends = [
            linprog([sign], A_ub=(a_all @ line)[:, None], b_ub=b_all - a_all @ reference + 1e-13, bounds=[(None, None)])
            for sign in (1.0, -1.0)
        ]
        expected = [reference[i] + float(end.x[0]) for end in ends]
        assert found["effect_range"][name] == pytest.approx(expected, abs=1e-8)
        blends = [reference + (x_i - reference[i]) * line for x_i in found["effect_range"][name]]
        assert all((a @ blend - b).max() <= 1e-9 for blend in blends)
    assert "inside the region the design was made for" in found["effects_note"]


def test_the_effect_is_the_change_between_two_blends_that_can_be_made() -> None:
    """Recomputed from the coefficients at the ends of the line, for the region where Cox's line of A leaves it."""
    factors, limits, _, _ = region("3, two limits")
    made = generate_design(factors, design_type="mixture", constraints=limits)
    runs = made.design.assign(y=response(made.design, "ABC"))
    found = analyze_experiment(runs, response_column="y", analysis_type=["effects", "coefficients"])
    weights = {row["term"]: row["coefficient"] for row in found["coefficients"]}
    # The reference blend is (0.15, 0.2, 0.65); on Cox's line B is 4/17 of what A leaves: A - B = 0.2 at A = 37/105.
    assert found["effect_range"]["A"] == pytest.approx([0.0, 37 / 105])

    def fitted(amount_of_a: float) -> float:
        x = {"A": amount_of_a, "B": 4 / 17 * (1 - amount_of_a), "C": 13 / 17 * (1 - amount_of_a)}
        return sum(w * np.prod([x[part] for part in term.split(":")]) for term, w in weights.items())

    assert found["effects"]["A"] == pytest.approx(fitted(37 / 105) - fitted(0.0))


def test_runs_without_a_region_say_what_limits_the_span() -> None:
    factors, limits, _, _ = region("3, two limits")
    made = generate_design(factors, design_type="mixture", constraints=limits)
    bare = pd.DataFrame({n: made.design[n].to_numpy() for n in "ABC"}).assign(y=response(made.design, "ABC"))
    found = analyze_experiment(bare, response_column="y", analysis_type="effects")
    assert found["effect_range"]["A"] == pytest.approx([0.0, 0.4])  # the range of A alone
    assert "Only the range that each single component takes in the runs limits a span" in found["effects_note"]


def test_blends_written_over_are_not_read_inside_the_region_their_frame_carries() -> None:
    """A frame keeps the region of its design when its blends are replaced: their centroid says it is not theirs."""
    factors, limits, a, b = region("3, two limits")
    runs = generate_design(factors, design_type="mixture", constraints=limits).design
    whole_simplex = np.array(
        [*np.eye(3), *(1 - np.eye(3)) / 2, [1 / 3] * 3, [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6]]
    )
    assert len(runs) >= len(whole_simplex)
    runs[list("ABC")] = np.resize(whole_simplex, (len(runs), 3))
    assert (a @ whole_simplex.mean(axis=0) - b).max() > 0.1  # A + B is 0.70 at the centroid, and its limit 0.6
    assert [c["expression"] for c in runs.pi_region["constraints"]] == limits
    runs = runs.assign(y=response(runs, "ABC"))
    options = {"response_column": "y", "model": "scheffe_linear", "analysis_type": "effects"}
    found = analyze_experiment(runs, **options)
    bare = analyze_experiment(pd.DataFrame({c: runs[c].to_numpy() for c in [*"ABC", "y"]}), **options)
    for key in ("effects", "effect_std_errors", "effect_range", "effect_reference"):
        assert found[key] == bare[key]
    assert found["effects"]["B"] != 0.0
    assert "the centroid of the runs is outside the region their design was made for" in found["effects_note"]
    assert "Each span lies inside" not in found["effects_note"]


@pytest.mark.parametrize("direction", ["cox", "piepel"])
def test_a_region_of_single_bounds_alone_gives_the_effects_of_the_runs_alone(direction: str) -> None:
    """To the last bit: the bounds already limit the span through the runs."""
    factors = [
        Factor(name=n, type="mixture", low=lo, high=hi)
        for n, lo, hi in [("A", 0.1, 0.5), ("B", 0.2, 0.6), ("C", 0.05, 0.7)]
    ]
    made = generate_design(factors, design_type="mixture")
    runs = made.design.assign(y=response(made.design, "ABC"))
    options = {"response_column": "y", "analysis_type": "effects", "effect_direction": direction}
    inside = analyze_experiment(runs, **options)
    bare = analyze_experiment(pd.DataFrame({c: runs[c].to_numpy() for c in runs}), **options)
    for key in ("effects", "effect_std_errors", "effect_range"):
        assert inside[key] == bare[key]


def test_a_component_named_as_a_function_of_a_formula_keeps_its_limits() -> None:
    """``I`` and ``C`` are fitted under stand-in names, and the limits that name them go with them."""
    factors = [Factor(name=n, type="mixture") for n in "ICE"]
    limits = ["I + C <= 0.6", "I - C <= 0.2"]
    made = generate_design(factors, design_type="mixture", constraints=limits)
    runs = made.design.assign(y=response(made.design, "ICE"))
    # The full cubic model calls I(), which hides a component of that name.
    cubic = "-1 + I + C + E + I:C + I(I * C * (I - C))"
    found = analyze_experiment(runs, response_column="y", model=cubic, analysis_type="effects")
    assert found["effect_range"]["I"] == pytest.approx([0.0, 37 / 105])


def test_a_line_that_leaves_the_region_at_once_has_no_effect_to_read() -> None:
    """``A + B`` held at 0.5: along Cox's line A cannot move at all, as B and the others would have to change."""
    factors = [Factor(name=n, type="mixture") for n in "ABCD"]
    made = generate_design(
        factors, design_type="mixture", model_type="scheffe_linear", constraints=["A + B <= 0.5", "A + B >= 0.5"]
    )
    runs = made.design.assign(y=response(made.design, "ABCD"))
    found = analyze_experiment(runs, response_column="y", model="scheffe_linear", analysis_type="effects")
    assert found["effects"] == dict.fromkeys("ABCD", 0.0)
    assert found["effect_std_errors"] == dict.fromkeys("ABCD")
    assert "leaves A, B, C, D no span" in found["effects_note"]


def test_the_note_says_that_a_least_amount_when_used_does_not_limit_the_span() -> None:
    factors = [Factor(name="A", type="mixture", min_when_used=0.1), *(Factor(name=n, type="mixture") for n in "BC")]
    made = generate_design(factors, design_type="mixture", constraints=["A + B <= 0.6"], budget=9)
    runs = made.design.assign(y=response(made.design, "ABC"))
    found = analyze_experiment(runs, response_column="y", analysis_type="effects")
    assert "can hold blends that a min_when_used" in found["effects_note"]


@pytest.mark.parametrize("as_dict", [True, False])
def test_the_cox_trace_from_runs_and_a_region_stays_inside_it(as_dict: bool) -> None:
    factors, limits, _, _ = region("3, two limits")
    made = generate_design(factors, design_type="mixture", constraints=limits)
    runs = made.design.assign(y=response(made.design, "ABC"))
    fitted = analyze_experiment(runs, response_column="y", analysis_type="coefficients")
    spec = made.metadata["region"]
    drawn = visualize_doe(
        plot_type="cox_trace",
        analysis_results=fitted,
        design_data=runs[["A", "B", "C", "y"]].to_dict("records"),
        response_column="y",
        region=spec if as_dict else DesignRegion.from_dict(spec),
    )
    assert drawn["data"]["metadata"]["effect_range"]["A"] == pytest.approx([0.0, 37 / 105])


def test_the_limits_are_those_of_the_components_alone() -> None:
    """A design beside a process factor carries both; the limits are asked for in the components it names."""
    factors = [*(Factor(name=n, type="mixture") for n in "ABC"), Factor(name="T", low=20, high=80)]
    made = generate_design(factors, design_type="d_optimal", random_state=0)
    limits, in_pieces = component_limits(made.design.pi_region, ["C", "A", "B"])
    assert limits is not None
    a, b = limits
    assert not in_pieces
    np.testing.assert_allclose(a, np.vstack([-np.eye(3), np.eye(3)])[:, [2, 0, 1]])
    np.testing.assert_allclose(b, [0, 0, 0, 1, 1, 1])
    assert component_limits(made.design.pi_region, ["A", "B"]) == (None, False)
