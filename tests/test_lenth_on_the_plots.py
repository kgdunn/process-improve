"""The plots of effects judge them by one margin of error, and say which rule and which level it is."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization.plots import create_plot
from process_improve.visualization.colors import DOE_PALETTE

FACTORS = list("ABCD")
#: The process development example of Box, Hunter and Hunter (1978, table 10.7), in standard order.
CONVERSION = [71, 61, 90, 82, 68, 61, 87, 80, 61, 50, 89, 83, 59, 51, 85, 78]


def _standard_order() -> pd.DataFrame:
    return pd.DataFrame([run[::-1] for run in itertools.product([-1, 1], repeat=4)], columns=FACTORS)


def _analysis(y: Any, **options: Any) -> dict[str, Any]:  # noqa: ANN401
    design = _standard_order()
    kinds = ["effects", "lenth_method"]
    return analyze_experiment(design, pd.Series(y, name="y"), model="A*B*C*D", analysis_type=kinds, **options)


def _margin(effects: dict[str, float], alpha: float) -> float:
    """Return Lenth's (1989) margin of error, written out."""
    sizes = np.abs(list(effects.values()))
    s0 = 1.5 * np.median(sizes)
    pse = 1.5 * np.median(sizes[sizes < 2.5 * s0])
    return float(stats.t.ppf(1 - alpha / 2, len(sizes) / 3) * pse)


def _named(spec: Any) -> set[str]:  # noqa: ANN401
    """Return the effects the chart names, after a check that they are the ones it colors."""
    points, _, labels = spec.panels[0].layers
    colored = zip(points.data, points.style["colors"], strict=True)
    red = {row["name"] for row, color in colored if color == DOE_PALETTE["negative"]}
    assert {row["text"].strip() for row in labels.data} == red
    return red


@pytest.mark.parametrize("level", [0.80, 0.95, 0.99])
def test_the_daniel_and_the_half_normal_plot_name_the_effects_beyond_the_margin_at_their_level(level: float) -> None:
    analysis = _analysis(CONVERSION)
    margin = _margin(analysis["effects"], 1 - level)
    beyond = {term for term, effect in analysis["effects"].items() if abs(effect) > margin}
    for kind, drawn in (("half_normal", [margin]), ("daniel", [margin, -margin])):
        spec = create_plot(kind, analysis_results=analysis, confidence_level=level).to_spec()
        assert _named(spec) == beyond, kind
        assert [line.value for line in spec.panels[0].annotations] == pytest.approx(drawn), kind
        assert all(f"α={1 - level:g}" in line.label for line in spec.panels[0].annotations), kind  # noqa: RUF001


def test_a_margin_of_the_analysis_judges_without_its_flags_and_the_flags_without_a_margin() -> None:
    effects = {"A": 5.0, "B": 1.0}
    entries = [{"term": "A", "effect": 5.0}, {"term": "B", "effect": 1.0, "active_ME": True}]
    for lenth, expected in (
        ({"ME": 2.0, "effects": entries}, {"A"}),
        ({"effects": entries}, {"B"}),
    ):
        for kind in ("half_normal", "daniel"):
            spec = create_plot(kind, analysis_results={"effects": effects, "lenth_method": lenth}).to_spec()
            assert _named(spec) == expected, kind


def test_without_highlighting_no_margin_is_drawn() -> None:
    for kind in ("half_normal", "daniel"):
        spec = create_plot(kind, analysis_results=_analysis(CONVERSION), highlight_significant=False).to_spec()
        assert _named(spec) == set()
        assert spec.panels[0].annotations == []


def _between_the_rules() -> dict[str, Any]:
    """Return an analysis with an effect of simulated p-value below 5% and of a size inside Lenth's 5% margin."""
    noise = np.random.default_rng(7).normal(size=16)
    return _analysis(10 + 3 * _standard_order()["A"].to_numpy() + noise)


@pytest.mark.parametrize("kind", ["half_normal", "daniel", "pareto"])
def test_an_effect_the_margin_and_the_p_value_judge_differently_is_named_on_the_chart(kind: str) -> None:
    analysis = _between_the_rules()
    entries = {entry["term"]: entry for entry in analysis["lenth_method"]["effects"]}
    margin = _margin(analysis["effects"], 0.05)
    differs = [t for t, e in analysis["effects"].items() if (abs(e) > margin) != (entries[t]["p_value"] < 0.05)]
    assert differs, "the example has such an effect"
    spec = create_plot(kind, analysis_results=analysis).to_spec()
    found = spec.metadata["lenth"]
    assert [entry["term"] for entry in found["p_value_disagrees"]] == differs
    assert found["p_value_disagrees"][0]["p_value"] == entries[differs[0]]["p_value"]
    assert found["p_value_disagrees"][0]["beyond_margin_of_error"] is False
    assert found["margin_of_error"] == pytest.approx(margin)
    assert (found["rule"], found["alpha"]) == ("Lenth's t", 0.05)
    names = ", ".join(term.replace(":", "·") for term in differs[:3])
    assert spec.title.endswith(f"(ME and the simulated p-value disagree on {names})")
    assert spec.panels[0].annotations[0].label == "ME, one effect (Lenth's t, α=0.05)"  # noqa: RUF001


def test_a_chart_on_which_the_two_rules_agree_has_its_plain_title() -> None:
    for kind, title in (("half_normal", "Half-Normal Plot of Effects"), ("pareto", "Pareto Chart of Effects")):
        spec = create_plot(kind, analysis_results=_analysis(CONVERSION)).to_spec()
        assert spec.metadata["lenth"]["p_value_disagrees"] == []
        assert spec.title == title


def test_more_than_three_such_effects_are_counted_and_simulated_margins_are_called_so() -> None:
    entries = [{"term": name, "effect": 1.0, "p_value": 0.01} for name in FACTORS] + [
        {"term": "E", "effect": 9.0, "p_value": 0.9}
    ]
    lenth = {"PSE": 1.0, "ME": 2.0, "SME": 4.0, "margins": "simulated", "effects": entries}
    analysis = {"effects": {entry["term"]: entry["effect"] for entry in entries}, "lenth_method": lenth}
    spec = create_plot("pareto", analysis_results=analysis).to_spec()
    assert spec.title.endswith("disagree on A, B, C and 2 more)")
    assert spec.metadata["lenth"]["p_value_disagrees"][-1]["beyond_margin_of_error"] is True
    assert [line.label for line in spec.panels[0].annotations] == [
        "ME, one effect (simulated, α=0.05)",  # noqa: RUF001
        "SME, all effects (simulated, α=0.05)",  # noqa: RUF001
    ]


def test_the_running_line_is_named_for_the_sum_it_is_a_percentage_of() -> None:
    """Effects of 6, -2 and 1 are 9 in all: 6, 8 and 9 of 9. Of the sum of squares they are 36, 40 and 41 of 41."""
    spec = create_plot("pareto", analysis_results={"effects": {"A": 6.0, "B": -2.0, "C": 1.0}}).to_spec()
    (panel,) = spec.panels
    line = panel.layers[-1]
    assert [row["cum_pct"] for row in line.data] == pytest.approx([600 / 9, 800 / 9, 100])
    assert {line.name, line.y.title, panel.secondary_y_title} == {"Cumulative % of the sum of |effects|"}
