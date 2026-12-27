import json
import re

import numpy as np
import pytest

from process_improve.bivariate import _elbow_peak
from process_improve.bivariate.methods import find_elbow_point, find_line_intersection
from process_improve.bivariate.tools import get_bivariate_tool_specs
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call


@pytest.fixture
def straight_line() -> tuple:
    """Create straight line test data."""
    slope = 2.5
    intercept = -13
    delta = 0.1
    x = np.arange(0, 5, delta)
    y0 = np.zeros_like(x)
    y1 = slope * x + intercept
    y2 = np.ones_like(x)
    return x, y0, y1, y2


def test__validate_nan_output(straight_line: tuple) -> None:
    """Is the elbow where we expect it? For clean, perfect data."""
    x, y0, y1, y2 = straight_line
    # Horizontal line
    elbow = find_elbow_point(x, y0)
    assert np.isnan(elbow)

    # Vertical line
    elbow = find_elbow_point(x, y2)
    assert np.isnan(elbow)

    # A line, but no elbow.
    elbow = find_elbow_point(x, y1)
    assert np.isnan(elbow)


@pytest.fixture
def elbow_with_synthetic_data() -> tuple:
    """Create simulated data to test against.

    Create a line with slope of 2.0 between 0 and 5 on the x-axis.
    Then a line of slope of 3.0 between 5 and 10.
    The intersection is of course an elbow, at the break point of x=5.
    Add no noise: the function must still be able to find it.
    """
    delta = 0.1
    slope_2 = 2
    slope_3 = 3
    break_pt = 5
    intercept_2 = 0.0
    line_2 = np.arange(0, break_pt, delta) * slope_2 + intercept_2
    line_3 = np.arange(break_pt, break_pt * 2, delta) * slope_3 + (slope_2 - slope_3) * break_pt
    x = np.arange(0, break_pt * 2, delta)
    y = np.concatenate((line_2, line_3))

    return x, y, break_pt


def test__validate_with_synthetic_data(elbow_with_synthetic_data: tuple) -> None:
    """Is the elbow where we expect it? For clean, perfect data."""
    x, y, break_pt = elbow_with_synthetic_data
    expected_elbow = np.argmin(np.abs(x - break_pt))
    assert expected_elbow == find_elbow_point(x, y)


def test__validate_with_synthetic_data_plus_noise(elbow_with_synthetic_data: tuple) -> None:
    """Is the elbow where we expect it? For low noisy data.

    Use normally distributed noise, with standard deviation = 2% of the range of y.

    Elbow should be found within +/- 10 index positions from actual point
    """
    # Test with an odd number of points
    x, y, break_pt = elbow_with_synthetic_data
    rng = np.random.default_rng(12)
    y_range = (y.max() - y.min()) * 0.02
    y = y + rng.standard_normal(y.shape[0]) * y_range
    expected_elbow = np.argmin(np.abs(x - break_pt))
    found_elbow = find_elbow_point(x, y)
    assert abs(found_elbow - expected_elbow) < 10

    # Test with an even number of points
    x, y, break_pt = elbow_with_synthetic_data
    y_range = (y.max() - y.min()) * 0.02
    y = y + rng.standard_normal(y.shape[0]) * y_range
    expected_elbow = np.argmin(np.abs(x - break_pt))
    found_elbow = find_elbow_point(x, y, max_iter=40)
    assert abs(found_elbow - expected_elbow) < 10


def test__robust_to_gross_outliers(elbow_with_synthetic_data: tuple) -> None:
    """A handful of gross outliers should not move the detected elbow far."""
    x, y, break_pt = elbow_with_synthetic_data
    y = y.copy()
    rng = np.random.default_rng(3)
    outlier_idx = rng.choice(len(y), size=5, replace=False)
    y[outlier_idx] += 50.0
    expected_elbow = np.argmin(np.abs(x - break_pt))
    found_elbow = find_elbow_point(x, y)
    assert abs(found_elbow - expected_elbow) < 10


def _noisy_elbow_in_hours() -> tuple[np.ndarray, np.ndarray]:
    """Return 60 noisy points over 10 hours, rising steeply to an elbow at 4 hours and slowly after it."""
    rng = np.random.default_rng(0)
    hours = np.linspace(0, 10, 60)
    y = np.where(hours < 4, 2.0 * hours, 8.0 + 0.3 * (hours - 4)) + rng.normal(0, 0.3, hours.size)
    return hours, y


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning")
def test__elbow_does_not_depend_on_the_units_of_either_axis() -> None:
    """Hours, minutes or seconds on x, or y times 1000, give one elbow; in raw units it was 24, 26 and 38 (#513)."""
    hours, y = _noisy_elbow_in_hours()
    elbows = {
        find_elbow_point(x, y_scaled)
        for x, y_scaled in [(hours, y), (hours * 60, y), (hours * 3600, y), (hours, y * 1000)]
    }
    assert elbows == {24}


def test__each_window_size_is_fitted_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """On 60 points the 41 steps floor to 27 window sizes: 54 robust fits, where there were 82 (#513)."""
    hours, y = _noisy_elbow_in_hours()
    calls = []
    real_fit = _elbow_peak.fit_robust_lm

    def counting_fit(x_window: np.ndarray, y_window: np.ndarray) -> np.ndarray:
        calls.append(x_window.size)
        return real_fit(x_window, y_window)

    monkeypatch.setattr(_elbow_peak, "fit_robust_lm", counting_fit)
    assert find_elbow_point(hours, y) == 24
    assert len(calls) == 2 * 27


@pytest.mark.parametrize("steeper", [False, True], ids=["flattens", "steepens"])
@pytest.mark.parametrize("bend", [0.7, 1.0, 1.5, 2.0, 5.0, 8.0, 8.5, 9.0])
def test__an_elbow_near_an_end_is_found_where_it_is(bend: float, steeper: bool) -> None:
    """Two lines that meet at a known x, with a little noise: a bend at 1 was found at 2.0, and one at 9 at 8.0."""
    x = np.linspace(0, 10, 101)
    y = 2 * x + (1.0 if steeper else -1.7) * np.maximum(x - bend, 0) + np.random.default_rng(3).normal(0, 0.02, 101)
    assert x[find_elbow_point(x, y)] == pytest.approx(bend, abs=0.101)


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning")
def test__sides_that_are_parallel_leave_the_elbow_of_the_windows() -> None:
    """A step from 0 to 1 has two flat sides, which meet nowhere: fitted by themselves they have no elbow to give.

    The function answers with the point the windows gave, as it did before it fitted the sides.
    """
    y = np.array([0.0] * 9 + [3.0] + [1.0] * 5)
    assert find_elbow_point(np.arange(15.0), y) == 14


def test__corner_case() -> None:
    """Test corner case with all NaN input."""
    found_elbow = find_elbow_point(
        [np.nan] * 11,
        [np.nan] * 11,
    )
    assert found_elbow == -1


def test__mismatched_lengths_raise() -> None:
    """Vectors of different lengths raise a clear ValueError."""
    with pytest.raises(ValueError, match="same length"):
        find_elbow_point(np.arange(12.0), np.arange(11.0))


def test__too_few_non_missing_values_raise() -> None:
    """Ten or fewer non-missing pairs raise, even if the raw vectors are longer."""
    x = np.arange(13.0)
    y = 2.0 * x
    y[[2, 5, 8]] = np.nan  # 10 non-missing pairs remain
    with pytest.raises(ValueError, match="more than 10 values"):
        find_elbow_point(x, y)


def test_find_line_intersection_parallel_lines() -> None:
    """Essentially parallel lines have no intersection: returns (nan, nan)."""
    x, y = find_line_intersection(m1=2.0, b1=0.0, m2=2.0, b2=5.0)
    assert np.isnan(x)
    assert np.isnan(y)


def test_find_line_intersection_known_point() -> None:
    """Two crossing lines intersect where algebra says they should."""
    # y = x and y = -x + 4 cross at (2, 2).
    x, y = find_line_intersection(m1=1.0, b1=0.0, m2=-1.0, b2=4.0)
    assert x == pytest.approx(2.0)
    assert y == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Agent-tool wrapper: process_improve.bivariate.tools
# ---------------------------------------------------------------------------


def test_find_elbow_tool_returns_index_on_clean_data(elbow_with_synthetic_data: tuple) -> None:
    """The tool wrapper returns an integer index plus the (x, y) at the elbow."""
    x, y, break_pt = elbow_with_synthetic_data
    result = execute_tool_call("find_elbow", {"x": list(x), "y": list(y)})

    assert "error" not in result
    assert result["n"] == len(x)
    expected_idx = int(np.argmin(np.abs(x - break_pt)))
    assert result["elbow_index"] == expected_idx
    assert result["elbow_x"] == x[expected_idx]
    assert result["elbow_y"] == y[expected_idx]


def test_find_elbow_tool_reports_error_on_too_few_points() -> None:
    """Inputs shorter than the pydantic min_length raise ToolInputInvalidError (ENG-04)."""
    with pytest.raises(ToolInputInvalidError):
        execute_tool_call("find_elbow", {"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})


def test_get_bivariate_tool_specs_lists_find_elbow() -> None:
    """The module-level convenience returns at least the find_elbow spec."""
    specs = get_bivariate_tool_specs()
    assert isinstance(specs, list)
    names = {spec.get("name") for spec in specs}
    assert "find_elbow" in names


@pytest.mark.parametrize("order", ["ascending", "descending", "shuffled", "with a gap first"])
def test_find_elbow_tool_gives_the_same_point_in_any_order(order: str) -> None:
    """The index into the sorted pairs was read in the lists as given: x = 21 for an elbow at 10 (UNI-28)."""
    x = np.arange(1.0, 31.0)
    y = np.where(x <= 10, 100 - 9 * x, 10 - 0.1 * (x - 10))
    rows = {
        "ascending": np.arange(30),
        "descending": np.arange(30)[::-1],
        "shuffled": np.random.default_rng(1).permutation(30),
    }.get(order, np.arange(30))
    x, y = x[rows], y[rows]
    if order == "with a gap first":
        x, y = np.insert(x, 0, 0.5), np.insert(y, 0, np.nan)
    result = execute_tool_call("find_elbow", {"x": x.tolist(), "y": y.tolist()})
    assert (result["elbow_x"], result["elbow_y"]) == (10.0, 10.0)
    assert x[result["elbow_index"]] == 10.0


def test_find_elbow_does_not_depend_on_the_order_of_points_at_one_x() -> None:
    """The sort by x left points at one x as the input had them, which moved the elbow in 11 of 120 cases."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x = np.sort(rng.integers(1, 16, 30)).astype(float)
        y = np.where(x < 7, 5 * (7 - x), 0) + rng.normal(0, 0.5, 30).round(3)
        order = rng.permutation(30)
        found = [
            execute_tool_call("find_elbow", {"x": list(a), "y": list(b)}) for a, b in ((x, y), (x[order], y[order]))
        ]
        assert (found[0]["elbow_x"], found[0]["elbow_y"]) == (found[1]["elbow_x"], found[1]["elbow_y"])
        assert find_elbow_point(x, y) == find_elbow_point(x[order], y[order])


@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
@pytest.mark.parametrize("y", [[2.0] * 12, [float("nan")] * 12])
def test_find_elbow_tool_says_when_there_is_no_elbow(y: list[float]) -> None:
    result = execute_tool_call("find_elbow", {"x": list(range(12)), "y": y})
    assert result["error"].startswith("No elbow was found")


def test_find_elbow_tool_takes_the_fewest_points_the_function_takes() -> None:
    """The schema took 6 points, and its own example of 8 failed in the function (UNI-29)."""
    x = [float(i) for i in range(11)]
    y = [max(20.0 - 4 * i, 0.0) for i in range(11)]
    assert execute_tool_call("find_elbow", {"x": x, "y": y})["elbow_x"] == 5.0
    with pytest.raises(ToolInputInvalidError):
        execute_tool_call("find_elbow", {"x": x[:10], "y": y[:10]})


def test_find_elbow_tool_example_runs() -> None:
    examples = next(s for s in get_bivariate_tool_specs() if s["name"] == "find_elbow")["description"]
    x, y = (json.loads(found) for found in re.findall(r"[xy]=(\[.*?\])", examples))
    assert "error" not in execute_tool_call("find_elbow", {"x": x, "y": y})
