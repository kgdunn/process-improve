"""Limits on a mixture's components (#815): told over the blends, kept by extreme vertices, searched by Learn.

A limit on a blend is straight in the proportions, such as ``A + B <= 0.6`` or ``A <= 2 * B``. The
limits panel tells what each rules out of the blends the bounds allow; extreme vertices keep their
blends inside the limits, which the study stores; and Learn's best blend is searched only among the
blends the limits allow.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.web._support import run_sheet
from tests.web.api.test_best_blend import best_of, blend_of, components, results

#: Three components with blank bounds: every blend from 0 to 1.
BLANK = components()


def told(api, *limits: str, factors: list[dict] = BLANK) -> dict:
    """Return what the limits panel shows for a mixture's limits."""
    request = {"mixture": True, "factors": factors, "constraints": [{"expression": text} for text in limits]}
    return api.ok("api_limits", request)


def made(api, *limits: str, factors: list[dict] = BLANK) -> dict:
    """Make extreme vertices for the quadratic blending model, inside ``limits``."""
    request = {
        "design_type": "extreme_vertices",
        "mixture_model": "scheffe_quadratic",
        "factors": factors,
        "constraints": [{"expression": text} for text in limits],
    }
    return api.ok("api_make_design", request)


# --------------------------------------------------------------------------- the limits panel
def test_each_limit_is_told_by_the_fraction_of_the_blends_it_rules_out(api):
    """``A + B <= 0.6`` keeps the blends with C of 0.4 or more, a triangle 0.6 the side of the whole: 36% of it."""
    reply = told(api, "A+B<=0.6", "A <= 2*B")
    first, second = reply["constraints"]
    assert first["expression"] == "A + B <= 0.6", "in the text a study stores"
    assert first["removed"] == pytest.approx(0.64, abs=0.01)
    assert second["removed"] == pytest.approx(1 / 3, abs=0.01), "A at most twice B: the third of the blends next to A"
    assert first["linear"] == {"lhs": "A + B", "low": None, "high": 0.6}
    assert reply["kept"] == pytest.approx(0.24, abs=0.01)
    assert reply["mixture"] is True
    assert (reply["probes"], reply["picture"], reply["refusal"]) == (None, None, None)


def test_a_limit_that_rules_out_no_blend_says_so_and_one_the_others_cover_too(api):
    """The corners of the blends decide a straight limit: A <= 1.5 keeps them all, A <= 0.95 those A <= 0.9 keeps."""
    reply = told(api, "A <= 1.5", "A <= 0.9", "A <= 0.95")
    assert [c["redundant"] for c in reply["constraints"]] == ["alone", None, "others"]


def test_the_ranges_the_limits_narrow_are_told_from_those_the_bounds_leave(api):
    """C runs from 0 to 0.7 under its bounds; ``A + B >= 0.5`` brings its top down to 0.5, and leaves A and B."""
    bounded = components(bounds={"C": (0.0, 0.7)})
    assert told(api, "A + B >= 0.5", factors=bounded)["bounds"] == [
        {"name": "C", "low": None, "high": pytest.approx(0.5)}
    ]


def test_a_limit_not_straight_in_the_proportions_says_what_to_change_and_leaves_the_others_told(api):
    reply = told(api, "A * B <= 0.1", "A <= 0.5")
    curved, straight = reply["constraints"]
    assert curved["problem"].startswith("Constraint 'A * B <= 0.1' is not linear in the mixture proportions.")
    assert reply["refusal"] == curved["problem"]
    assert straight["removed"] == pytest.approx(0.25, abs=0.01)


@pytest.mark.parametrize(
    ("limits", "refusal"),
    [
        (["A + B <= 0.3", "A >= 0.5"], "No blend in your bounds meets every limit: loosen a limit, or widen a bound."),
        (
            ["A + B <= 0.5", "A >= 0.5"],
            "Your bounds and limits leave one blend only: loosen a limit, or widen a bound.",
        ),
    ],
)
def test_limits_that_leave_no_blend_or_one_are_refused_as_the_design_refuses_them(api, limits, refusal):
    assert told(api, *limits)["refusal"] == refusal
    assert (
        api.error(
            "api_make_design",
            {
                "design_type": "extreme_vertices",
                "factors": BLANK,
                "constraints": [{"expression": text} for text in limits],
            },
        )
        == refusal
    )


@pytest.mark.parametrize(
    ("limits", "held"),
    [
        (["A <= 0"], "hold A at 0"),
        (["A + B >= 1"], "hold C at 0"),
        (["A + B <= 0.5", "A + B >= 0.5"], "hold C at 0.5"),
    ],
    ids=["a component held at zero", "the others summed to one", "two limits meeting"],
)
def test_limits_that_leave_the_blends_no_room_in_one_direction_say_which_component_they_hold(api, limits, held):
    """Such blends lie on a line or a face, and the quadratic blending model cannot be fitted on them."""
    said = f"Your bounds and limits {held}: loosen a limit, or widen a bound."
    assert told(api, *limits)["refusal"] == said
    request = {
        "design_type": "extreme_vertices",
        "mixture_model": "scheffe_quadratic",
        "factors": BLANK,
        "constraints": [{"expression": text} for text in limits],
    }
    assert api.error("api_make_design", request) == said


def test_a_limit_that_names_no_component_says_so_in_a_mixture_s_words(api):
    said = "The limit 'D <= 0.3' names D, which is not one of your components: A, B and C."
    assert told(api, "D <= 0.3")["refusal"] == said


def test_a_mixture_with_process_variables_takes_no_limits_yet(api):
    factors = [*BLANK, {"name": "T", "low": 40, "high": 80, "units": "C", "process": True}]
    said = "Limits on a mixture with process variables are not yet offered on this page: remove the limits."
    assert (
        api.error("api_limits", {"mixture": True, "factors": factors, "constraints": [{"expression": "A <= 0.5"}]})
        == said
    )


# --------------------------------------------------------------------------- the design
def test_extreme_vertices_keep_every_blend_inside_the_limits_and_the_study_stores_them(api):
    """With a limit, extreme vertices need no bound: the corners of the blends the limit leaves, and their midpoints."""
    design = made(api, "A + B <= 0.6", "A <= 2 * B")
    blends = run_sheet(design)[["A", "B", "C"]].to_numpy(dtype=float)
    np.testing.assert_allclose(blends.sum(axis=1), 1.0, atol=1e-11)
    assert (blends[:, 0] + blends[:, 1] <= 0.6 + 1e-11).all()
    assert (blends[:, 0] <= 2 * blends[:, 1] + 1e-11).all()
    assert design["spec"]["constraints"] == [
        {"expression": "A + B <= 0.6", "type": "linear"},
        {"expression": "A <= 2 * B", "type": "linear"},
    ]


def test_the_limits_come_back_with_the_study_and_are_checked_again(api):
    """A study sent back keeps its limits; one whose limits were changed to leave no blend is refused."""
    design = made(api, "A + B <= 0.6")
    held = {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}
    assert api.ok("api_analyze_runs", {**held, "responses": results(held, {"A": 1.0, "B": 2.0, "C": 3.0})})
    broken = {**held["spec"], "constraints": [{"expression": "A + B <= 0.3"}, {"expression": "A >= 0.5"}]}
    error = api.error("api_analyze_runs", {**held, "spec": broken, "responses": [1.0] * len(held["rows"])})
    assert error == "No blend in your bounds meets every limit: loosen a limit, or widen a bound."


# --------------------------------------------------------------------------- Learn
def test_the_best_blend_is_searched_only_among_the_blends_the_limits_allow(api):
    """Pure A is best on this surface; with A at most 0.4 the best blend the page finds is at that limit."""
    design = made(api, "A <= 0.4")
    held = {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}
    best = best_of(api, held, results(held, {"A": 10.0, "B": 2.0, "C": 1.0}))
    blend = dict(zip(["A", "B", "C"], blend_of(best), strict=True))
    assert blend["A"] == pytest.approx(0.4, abs=1e-6)
    assert sum(blend.values()) == pytest.approx(1.0)


#: Hardness is greatest at pure A, so a limit on A binds; cost is lowest at pure B, so a limit on A leaves it be.
TWO = [{"name": "Hardness", "goal": "maximize"}, {"name": "Cost", "goal": "minimize"}]
HARDNESS = {"A": 10.0, "B": 2.0, "C": 1.0}
COST = {"A": 5.0, "B": 1.0, "C": 4.0}


def held_in(api, limit: str = "A <= 0.4", **more) -> dict:
    """Make extreme vertices inside one limit, and return them as the page holds them."""
    design = api.ok(
        "api_make_design",
        {
            "design_type": "extreme_vertices",
            "mixture_model": "scheffe_quadratic",
            "factors": BLANK,
            "constraints": [{"expression": limit}],
            **more,
        },
    )
    return {"spec": design["spec"], "columns": design["columns"], "rows": design["rows"]}


def test_a_target_out_of_reach_is_come_closest_to_inside_the_limits(api):
    held = held_in(api)
    found = api.ok("api_target_settings", {**held, "responses": results(held, HARDNESS), "targets": {"y": 12.0}})
    blend = {s["name"]: s["value"] for s in found["settings"]}
    assert blend["A"] == pytest.approx(0.4, abs=0.01), "as near pure A as the limit lets it"
    assert blend["A"] <= 0.4 + 1e-9
    assert sum(blend.values()) == pytest.approx(1.0, abs=1e-9)


def test_the_specification_is_judged_over_the_blends_the_limits_allow(api):
    held = held_in(api)
    judged = api.ok("api_specification", {**held, "responses": results(held, HARDNESS), "windows": {"y": [5.0, None]}})
    # Hardness 10A + 2B + C is 5 or more when A is at least about 0.37: a thin strip under A <= 0.4.
    step = np.linspace(0, 1, 201)
    a, b = (grid.ravel() for grid in np.meshgrid(step, step))
    inside = (a + b <= 1) & (a <= 0.4)
    meets = 10 * a + 2 * b + (1 - a - b) >= 5
    assert judged["fraction"] == pytest.approx(meets[inside].mean(), abs=0.03)
    assert judged["surest"]["settings"]["A"] <= 0.4 + 1e-9


def test_the_balance_and_its_trade_offs_keep_to_the_limits(api):
    held = held_in(api, responses=TWO)
    sent = {**held, "responses": results(held, HARDNESS), "more_responses": {"Cost": results(held, COST, seed=1)}}
    balance = api.ok("api_balance", sent)
    assert balance["coded"]["A"] <= 0.4 + 1e-9
    found = api.ok("api_trade_offs", {**sent, "at": balance["coded"]})
    settings = pd.DataFrame(found["candidates"]["settings"])
    assert (settings["A"] <= 0.4 + 1e-6).all(), "every blend drawn keeps to the limit"
    assert all(other["settings"]["A"] <= 0.4 + 1e-6 for other in found["alternatives"])


def test_the_workbook_carries_the_limits_back(api):
    held = held_in(api, "A + B <= 0.6")
    book = api.ok("api_workbook", {**held, "responses": results(held, HARDNESS)})
    read = api.ok("api_read_workbook", book)
    assert read["spec"]["constraints"] == [{"expression": "A + B <= 0.6", "type": "linear"}]


def test_a_blend_is_judged_against_the_limits_in_its_proportions(api):
    """The what-if panel: a blend past a limit is named as breaking it, and one inside breaks none."""
    spec = made(api, "A + B <= 0.6")["spec"]

    def broken(**blend: float) -> list[str]:
        return [b["expression"] for b in api.ok("api_outside_limits", {"spec": spec, "settings": blend})["broken"]]

    assert broken(A=0.3, B=0.2, C=0.5) == []
    assert broken(A=0.4, B=0.4, C=0.2) == ["A + B <= 0.6"]
    assert broken(A=0.0, B=0.0, C=1.0) == []


def test_the_best_blend_says_the_limits_it_is_on_and_its_neighbours_keep_to_them(api):
    """Hardness rises toward pure A, so the best blend sits on ``A <= 2 * B``: it says so, its blend to weigh out keeps
    to the limit, and a step that would cross it is not runnable.
    """
    held = held_in(api, "A <= 2 * B")
    best = best_of(api, held, results(held, HARDNESS))
    blend = dict(zip(["A", "B", "C"], blend_of(best), strict=True))
    assert blend["A"] == pytest.approx(2 * blend["B"], abs=1e-6)
    assert [(limit["expression"], limit["beyond"]) for limit in best["limits"]] == [("A <= 2 * B", True)]
    rounded = best["confirm_at"]
    assert sum(rounded.values()) == pytest.approx(1.0, abs=1e-9)
    assert rounded["A"] <= 2 * rounded["B"] + 1e-9, "the blend to weigh out keeps to the limit too"
    steps = {s["name"]: (s["down_runnable"], s["up_runnable"]) for s in best["sensitivity"]}
    assert steps["A"][1] is False, "more A crosses the limit"
    assert steps["B"][0] is False, "less B crosses it too"


def test_only_the_limits_a_best_blend_is_on_are_named(api):
    held = held_in(api, "A <= 0.4")
    best = best_of(api, held, results(held, {"A": 1.0, "B": 2.0, "C": 10.0}))
    assert blend_of(best) == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    assert best["limits"] == [], "pure C sits at two bounds, and on no limit"


def test_the_overlay_shades_no_blend_outside_the_limits(api):
    held = held_in(api, responses=TWO)
    sent = {**held, "responses": results(held, HARDNESS), "more_responses": {"Cost": results(held, COST, seed=1)}}
    overlay = api.ok("api_balance", sent)["overlay"]
    a = np.array(overlay["a"])
    acceptable = np.array(overlay["acceptable"], dtype=bool)
    assert acceptable.any()
    assert (a[acceptable] <= 0.4 + 1e-9).all()


def test_the_cox_traces_through_the_best_blend_stop_at_the_limits(api):
    """Four components are traced along Cox directions; no point of a trace breaks ``A + B <= 0.6``."""
    pytest.importorskip("plotly", reason="the page installs plotly for its first chart")
    held = held_in(api, "A + B <= 0.6", factors=components("ABCD"))
    responses = results(held, {"A": 10.0, "B": 2.0, "C": 1.0, "D": 3.0})
    best = best_of(api, held, responses)
    x = blend_of(best)
    assert x[0] + x[1] == pytest.approx(0.6, abs=1e-6), "the best blend is on the limit"
    traces = api.ok("api_plots", {**held, "responses": responses, "best": best["coded"]})["cox"]["traces"]
    for i, trace in enumerate(traces):
        for change in trace["change"]:
            moved = x * (1 - x[i] - change) / (1 - x[i])
            moved[i] = x[i] + change
            assert moved[0] + moved[1] <= 0.6 + 1e-6, (trace["component"], change)
