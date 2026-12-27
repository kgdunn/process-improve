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
