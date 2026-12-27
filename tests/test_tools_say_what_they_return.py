"""What a tool's description and result fields say, held against a value the tool did not compute (#1973).

Every case calls the tool through the registry, as an assistant does, and compares its answer with the estimator
called directly, with the formula written out, or with the signature of the function the description is about.
"""

import numpy as np
import pytest

from process_improve.tool_spec import execute_tool_call, get_tool_specs


def _description(tool: str) -> str:
    """Return the description of ``tool``, as an assistant reads it."""
    return get_tool_specs(names=[tool])[0]["description"]


# ---------------------------------------------------------------------------
# control_chart: the limits each point of an EWMA chart is judged against (UNI-20)
# ---------------------------------------------------------------------------


def test_control_chart_gives_the_limits_each_ewma_point_was_judged_against() -> None:
    """An early alarm inside the steady-state limits is outside the limits of its own sample."""
    values = 10 + 0.1 * np.random.default_rng(12).standard_normal(30)
    values[0] = 10.45
    result = execute_tool_call("control_chart", {"values": values.tolist(), "chart_type": "ewma", "style": "regular"})

    # The exact limits at sample t: target +/- 3 s sqrt(w / (2 - w) (1 - (1 - w)^(2 t))), with w = 0.2.
    t = np.arange(1, 31)
    half_width = 3 * values.std(ddof=1) * np.sqrt(0.2 / 1.8 * (1 - 0.8 ** (2 * t)))
    upper, lower = np.array(result["ewma_upper_limits"]), np.array(result["ewma_lower_limits"])
    np.testing.assert_allclose(upper, values.mean() + half_width, rtol=1e-12)
    np.testing.assert_allclose(lower, values.mean() - half_width, rtol=1e-12)

    statistic = np.empty(30)
    previous = values.mean()
    for i, value in enumerate(values):
        previous = statistic[i] = 0.2 * value + 0.8 * previous
    assert result["out_of_control_indices"] == np.flatnonzero((statistic > upper) | (statistic < lower)).tolist()
    assert 0 in result["out_of_control_indices"]
    assert result["lower_control_limit"] < statistic[0] < result["upper_control_limit"]
    assert result["upper_control_limit"] == pytest.approx(values.mean() + 3 * values.std(ddof=1) / 3)
    assert "ewma_upper_limits" in _description("control_chart")


def test_only_the_ewma_chart_has_limits_for_each_sample() -> None:
    """The other charts judge every point against one pair of limits, or against none."""
    values = (10 + 0.1 * np.random.default_rng(12).standard_normal(30)).tolist()
    for chart_type in ("shewhart", "holt_winters", "cusum"):
        assert "ewma_upper_limits" not in execute_tool_call(
            "control_chart", {"values": values, "chart_type": chart_type}
        )
