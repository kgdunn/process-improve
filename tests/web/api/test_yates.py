"""Yates's algorithm on the corner runs of a two-level full factorial, as "For the statistician" shows it (#803).

Box, Hunter and Hunter's pilot plant (1978, Table 10.5): eight runs of a 2^3 factorial, its three columns, its effects
and the checks on the columns' sums of squares. The table is for a check by hand, so it takes only the runs at the
corners, a corner's replicates averaged, and stays away where the corners are not a full factorial.
"""

from __future__ import annotations

import pytest

from tests.web._support import factors_named, held_of

#: The pilot plant's yields in standard order, temperature T changing fastest, then concentration C, then catalyst K.
YIELDS = [60.0, 72.0, 54.0, 68.0, 52.0, 83.0, 45.0, 80.0]
#: The corners of the cube in standard order.
CUBE = [[t, c, k] for k in (-1, 1) for c in (-1, 1) for t in (-1, 1)]


def yates(api, runs: list[list[float]], responses: list[float], names: tuple[str, ...] = ("T", "C", "K")) -> dict:
    """Make a design of the runs as given, analyze it with the responses, and return the reply's Yates table."""
    design = api.ok("api_make_design", {"design_type": "given", "factors": factors_named(*names), "runs": runs})
    return api.ok("api_analyze_runs", {**held_of(design), "responses": responses})["yates"]


def test_the_pilot_plant_s_table_is_box_hunter_and_hunter_s(api):
    order = [7, 2, 5, 0, 3, 6, 1, 4]  # the runs in another order: the table puts them back in standard order
    table = yates(api, [CUBE[i] for i in order], [YIELDS[i] for i in order])
    rows = table["rows"]
    assert [r["response"] for r in rows] == YIELDS
    assert [r["signs"] for r in rows] == CUBE
    assert [[r["columns"][j] for r in rows] for j in range(3)] == [
        [132, 122, 135, 125, 12, 14, 31, 35],
        [254, 260, 26, 66, -10, -10, 2, 4],
        [514, 92, -20, 6, 6, 40, 0, 2],
    ]
    assert [r["effect"] for r in rows] == ["Mean", "T", "C", "T·C", "K", "T·K", "C·K", "T·C·K"]
    assert [r["estimate"] for r in rows] == [64.25, 23.0, -5.0, 1.5, 1.5, 10.0, 0.0, 0.5]
    assert table["sums_of_squares"] == [34_342, 68_684, 137_368, 274_736], "each column twice the one before"
    assert (table["replicates"], table["left_out"]) == ([1], 0)


def test_an_effect_is_twice_its_coefficient(api):
    design = api.ok("api_make_design", {"design_type": "given", "factors": factors_named("T", "C", "K"), "runs": CUBE})
    result = api.ok("api_analyze_runs", {**held_of(design), "responses": YIELDS})
    fitted = {c["label"]: c["coefficient"] for c in result["coefficients"]}
    for row in result["yates"]["rows"][1:]:
        if row["effect"] in fitted:
            assert row["estimate"] == pytest.approx(2 * fitted[row["effect"]]), row["effect"]


def test_replicates_are_averaged_and_center_runs_left_out(api):
    runs = [*CUBE, CUBE[0], [0, 0, 0], [0, 0, 0]]
    table = yates(api, runs, [*YIELDS, 62.0, 64.0, 66.0])
    assert table["rows"][0]["response"] == 61.0, "the first corner's two runs, 60 and 62, averaged"
    assert (table["replicates"], table["left_out"]) == ([1, 2], 2)


@pytest.mark.parametrize(
    ("runs", "why"),
    [
        ([*CUBE[:4], [-1, -1, 1], [1, 1, 1], [-1, -1, 1], [1, 1, 1]], "a corner twice and two never: not a full 2^3"),
        ([[t, c, t * c] for c in (-1, 1) for t in (-1, 1)], "a half fraction"),
    ],
)
def test_no_table_where_the_corners_are_not_a_full_factorial(api, runs, why):
    assert yates(api, runs, [float(i) for i in range(len(runs))]) is None, why


def test_no_table_where_a_factor_has_the_name_of_a_column_the_table_adds(api):
    """A factor named "effect" would clash with the table's own column of that name; the rest of Learn stands."""
    assert yates(api, CUBE, YIELDS, names=("T", "C", "effect")) is None
