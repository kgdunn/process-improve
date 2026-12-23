"""A ``@tool_spec`` tool gives the same numbers when the rows of its input come in another order.

A mean, a fitted model and a test statistic do not depend on which row is first. A tool that sorts, groups or
resamples by position can, and nothing in its output says so. This test takes the one valid input that
``tests/test_tool_reproducibility.py`` holds for each tool, shuffles every top-level list of three or more
entries in it (lists of one length with one permutation, so paired columns stay paired), and compares the two
outputs after ``canonical`` has rounded the floats and sorted the rows. A new tool whose sample input has such a
list is checked from the day it has the input, which ``test_every_registered_tool_has_a_sample_input`` requires.
A tool whose sample input has no such list is not checked: one that takes no rows, or takes them nested, as a
design inside a comparison or a table held in a session.

A tool that fails belongs in one of four tables, each with its reason: its rows have an order that is data
(``ORDER_IS_DATA``), some keys of its output name rows by position or read them in order by design
(``KEYS_THAT_FOLLOW_THE_ORDER``), an iterative search leaves it fewer digits (``DIGITS``), or it is wrong and an
issue holds it (``KNOWN``, which fails when the tool is fixed and not taken out).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from process_improve.simulation.context import simulator_host_context
from process_improve.tool_spec import clean, execute_tool_call
from tests import test_tool_reproducibility
from tests._invariance import canonical
from tests.test_tool_reproducibility import _MARKS, SAMPLE_INPUTS

#: The hidden model that the simulator tools read from the host: the fixture of the test that holds the inputs.
simulator_state = test_tool_reproducibility.simulator_state

#: Tools whose input rows have an order that is part of the data.
ORDER_IS_DATA: dict[str, str] = {
    "control_chart": "a time series: the limits come from the first points and the rules read runs of points",
    "write_run_sheet": "the run order, which the sheet prints",
    "open_in_factorial": "the factors, in the order of the page's columns",
}

#: Keys of a tool's output that are left out of the comparison, and why they follow the order of the rows.
KEYS_THAT_FOLLOW_THE_ORDER: dict[str, tuple[tuple[str, ...], str]] = {
    "detect_outliers": (("outlier_indices",), "positions in the input"),
    "detect_multivariate_outliers": (("outlier_indices", "outlier_details"), "positions in the input"),
    "fit_pca": (("outlier_indices", "outlier_details"), "positions in the input"),
    "fit_linear_model": (("summary_text",), "the summary's Durbin-Watson statistic reads the residuals in order"),
    "robust_regression": (
        ("slope_confidence_interval", "prediction_interval_lower", "prediction_interval_upper"),
        "a seeded bootstrap draws rows by position, so its intervals differ by their Monte Carlo error",
    ),
    "sensory_validate_descriptive": (("content_hash",), "a hash of the rows as given"),
}

#: Tools whose numbers agree to fewer than ``canonical``'s six digits, how many, and why.
DIGITS: dict[str, tuple[int, str]] = {
    "fit_gaussian_process": (3, "the likelihood search stops within its tolerance, at a point the row order moves"),
    "suggest_next_runs": (3, "it fits the same Gaussian process: on Windows the search stops a sixth digit away"),
}

#: Tools that give other numbers for the same rows in another order: the audit item and the issue that holds it.
KNOWN: dict[str, str] = {
    "find_elbow": "UNI-28 in #1972: the coordinates of the wrong point when x is not sorted ascending",
}


def _rows(tool_input: dict[str, Any]) -> dict[str, list[Any]]:
    """Return the entries of *tool_input* that are lists long enough to have an order worth changing."""
    return {key: value for key, value in tool_input.items() if isinstance(value, list) and len(value) >= 3}


def _in_another_order(tool_input: dict[str, Any]) -> dict[str, Any]:
    """Return *tool_input* with each list of rows permuted; lists of one length get the same permutation."""
    changed = dict(tool_input)
    for key, rows in _rows(tool_input).items():
        order = np.random.default_rng(len(rows)).permutation(len(rows))
        if np.array_equal(order, np.arange(len(rows))):
            order = np.roll(order, 1)
        changed[key] = [rows[i] for i in order]
    return changed


def _sample(tool: str) -> dict[str, Any]:
    given = SAMPLE_INPUTS[tool]
    return given() if callable(given) else given


def _has_rows(tool: str) -> bool:
    # A sample input that needs an optional package is built only when its test runs, where the marks skip it.
    try:
        return bool(_rows(_sample(tool)))
    except ImportError:
        return True


def _params() -> list[Any]:
    params = []
    for tool in sorted(set(SAMPLE_INPUTS) - set(ORDER_IS_DATA)):
        if _has_rows(tool):
            marks = [*_MARKS.get(tool, ())]
            if tool in KNOWN:
                marks.append(pytest.mark.xfail(reason=KNOWN[tool], strict=True))
            params.append(pytest.param(tool, marks=marks))
    return params


@pytest.mark.parametrize("tool", _params())
def test_the_tool_gives_the_same_numbers_for_its_rows_in_another_order(
    tool: str, simulator_state: dict[str, Any]
) -> None:
    tool_input = _sample(tool)
    left_out = KEYS_THAT_FOLLOW_THE_ORDER.get(tool, ((), ""))[0]
    outputs = []
    for given in (tool_input, _in_another_order(tool_input)):
        with simulator_host_context(simulator_state=simulator_state, confirmed=True):
            output = json.loads(json.dumps(clean(execute_tool_call(tool, given))))
        assert "error" not in output, output
        kept = {key: value for key, value in output.items() if key not in left_out}
        outputs.append(canonical(kept, digits=DIGITS.get(tool, (6, ""))[0]))
    assert outputs[0] == outputs[1]


def test_each_exception_names_a_tool_that_has_a_sample_input_and_is_in_one_table_only() -> None:
    tables = [set(ORDER_IS_DATA), set(KEYS_THAT_FOLLOW_THE_ORDER), set(KNOWN)]
    assert set.union(*tables, set(DIGITS)) <= set(SAMPLE_INPUTS)
    assert sum(len(table) for table in tables) == len(set.union(*tables))


def test_a_key_left_out_is_one_the_tool_returns() -> None:
    """A key that a tool no longer returns would leave its row in the table for nothing."""
    for tool, (keys, _) in KEYS_THAT_FOLLOW_THE_ORDER.items():
        assert set(keys) <= set(execute_tool_call(tool, _sample(tool))), tool
