"""The path of steepest ascent as sources set it out, and the next design on it (``sequential.py``, #798)."""

from __future__ import annotations

import doctest
import importlib
import itertools
import math

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import (
    NoSteepestDirectionError,
    analyze_experiment,
    locate_on_path,
    next_design,
    steepest_path,
)
from process_improve.experiments.optimization import optimize_responses

#: Davies (1956), Table 11-21: a 2^(5-2) with x4 = x1x2x3 and x5 = -x2x3, in coded units, and the yields (%).
_DAVIES_RUNS = [
    (-1, -1, -1, -1, -1, 34.4), (-1, -1, 1, 1, 1, 51.6), (-1, 1, -1, 1, 1, 31.2), (-1, 1, 1, -1, -1, 45.1),
    (1, -1, -1, 1, -1, 54.1), (1, -1, 1, -1, 1, 62.4), (1, 1, -1, -1, 1, 50.2), (1, 1, 1, 1, -1, 58.6),
]  # fmt: skip
#: Davies's ranges (Table 11-2): x1 solvent in c.c., x2 and x5 in mol per mol of A, x3 in %, x4 in hours.
_DAVIES_RANGES = {"x1": (200, 250), "x2": (4.0, 4.5), "x3": (90, 93), "x4": (1, 2), "x5": (3.0, 3.5)}


def _model(slopes: dict[str, float], ranges: dict[str, tuple[float, float]] | None = None, **terms: float) -> dict:
    """Return a fitted model written out by hand: an intercept of 50, ``slopes``, and any other ``terms``."""
    rows = [{"term": "Intercept", "coefficient": 50.0}, *({"term": t, "coefficient": b} for t, b in slopes.items())]
    rows += [{"term": t.replace("__", ":"), "coefficient": b} for t, b in terms.items()]
    model = {"coefficients": rows, "factor_names": list(slopes)}
    if ranges:
        model["factor_coding"] = {name: {"low": low, "high": high} for name, (low, high) in ranges.items()}
    return model


@pytest.fixture(scope="module")
def davies() -> dict:
    """Davies's first-order fit, from the runs in the factors' own units, coded from their ranges as by default."""
    columns = list(_DAVIES_RANGES)
    coded = pd.DataFrame(_DAVIES_RUNS, columns=[*columns, "y"])
    actual = coded.assign(
        **{name: (low + high) / 2 + coded[name] * (high - low) / 2 for name, (low, high) in _DAVIES_RANGES.items()}
    )
    return analyze_experiment(actual, response_column="y", model=" + ".join(columns), analysis_type="coefficients")


class TestSteepestPathAsSourcesSetItOut:
    def test_davies_steps_ten_cc_of_solvent(self, davies: dict) -> None:
        """Davies, Table 11-22: the change in each level per 10 c.c. of x1, and trials (9) and (10) on the path."""
        path = steepest_path(davies, step={"x1": 10}, n_steps=7)
        change = path["increment"]["actual"]
        assert path["lead"] == "x1"
        assert change["x1"] == pytest.approx(10.0)
        assert round(change["x2"], 3) == -0.028
        assert round(change["x5"], 3) == 0.005
        # The book prints 0.456 and 0.010, worked from slopes rounded to one decimal (9.0/197.5 and 0.2/197.5).
        assert change["x3"] == pytest.approx(0.4552, abs=5e-5)
        assert change["x4"] == pytest.approx(0.0108, abs=5e-5)
        trial_9, trial_10 = path["steps"][5]["actual"], path["steps"][7]["actual"]
        assert [trial_9["x1"], round(trial_9["x2"], 2), round(trial_9["x3"], 1), round(trial_9["x4"], 1)] == [
            275.0, 4.11, 93.8, 1.6,
        ]  # fmt: skip
        assert [trial_10["x1"], round(trial_10["x2"], 2), round(trial_10["x3"], 1), round(trial_10["x4"], 1)] == [
            295.0, 4.06, 94.7, 1.6,
        ]  # fmt: skip
        # The book adds its rounded step of 0.005 to x5, so prints 3.27 and 3.28.
        assert (trial_9["x5"], trial_10["x5"]) == pytest.approx((3.2754, 3.2856), abs=5e-5)

    def test_box_hunter_and_hunter_step_five_minutes_of_time(self) -> None:
        """BHH, Table 15.2: time up 5 minutes a step, the temperature 4.50/2.35 = 1.91 coded units a step."""
        model = _model({"time": 2.35, "temperature": 4.50}, {"time": (70, 80), "temperature": (127.5, 132.5)})
        steps = steepest_path(model, step={"time": 5}, n_steps=5)["steps"][1:]
        assert [s["actual"]["time"] for s in steps] == [80.0, 85.0, 90.0, 95.0, 100.0]
        assert [round(s["actual"]["temperature"], 1) for s in steps] == [134.8, 139.6, 144.4, 149.1, 153.9]
        assert [round(s["coded"]["temperature"], 2) for s in steps] == [1.91, 3.83, 5.74, 7.66, 9.57]

    def test_schmidt_and_launsby_lead_with_the_smaller_slope(self) -> None:
        """Schmidt and Launsby, pp. 7-11: g = (4.55, -1.45) over 1.45, so R1 is (3.14, -1) coded, f1 = 307."""
        model = _model({"x1": 4.55, "x2": -1.45}, {"x1": (100, 200), "x2": (125, 175)})
        r1 = steepest_path(model, step={"x2": 25}, n_steps=1)["steps"][1]
        assert (round(r1["coded"]["x1"], 2), r1["coded"]["x2"]) == (3.14, -1.0)
        assert round(r1["actual"]["x1"]) == 307

    def test_a_lead_factor_coded_from_high_to_low_steps_up_the_slope(self) -> None:
        """A coded from 120 down to 100 rises as its setting falls: 5 a step is half a coded unit, and B takes 1."""
        model = _model({"A": 1.0, "B": 2.0}, {"A": (120, 100), "B": (1, 3)})
        path = steepest_path(model, {"A": 5}, 3)
        assert [row["actual"] for row in path["steps"]] == [
            pytest.approx({"A": 110.0 - 5.0 * k, "B": 2.0 + k}) for k in range(4)
        ]
        assert [row["predicted_response"] for row in path["steps"]] == pytest.approx([50.0, 52.5, 55.0, 57.5])
        assert locate_on_path(path, {"A": 105.0, "B": 3.0})["distance"] == pytest.approx(0.0, abs=1e-12)
        design = next_design(path, at_step=1, design_type="full_factorial")
        assert (design.design_actual["A"].min(), design.design_actual["A"].max()) == pytest.approx((95.0, 115.0))

    def test_a_coded_lead_step_without_the_coding(self) -> None:
        """A model with no coding steps its lead in coded units, and reports no actual settings."""
        path = steepest_path(_model({"A": 2.0, "B": -1.0}), step={"A": 1.0}, n_steps=2)
        assert [s["coded"] for s in path["steps"]] == [
            {"A": 0.0, "B": 0.0},
            {"A": 1.0, "B": -0.5},
            {"A": 2.0, "B": -1.0},
        ]
        assert "actual" not in path["steps"][0]
        assert "actual" not in path["increment"]

    def test_a_distance_in_coded_units_is_what_optimize_responses_steps(self) -> None:
        model = _model({"A": 4.0, "B": 3.0}, {"A": (10, 20), "B": (1, 2)})
        path = steepest_path(model, 0.5, 4)
        assert path["lead"] is None
        assert path["step_size"] == pytest.approx(0.5)
        assert path["increment"]["coded"] == pytest.approx({"A": 0.4, "B": 0.3})
        assert path == optimize_responses([model], method="steepest_ascent", step_size=0.5, n_steps=4)["steepest_path"]

    def test_descent_goes_the_other_way(self) -> None:
        model = _model({"A": 4.0, "B": 3.0})
        up, down = (steepest_path(model, 1.0, 1, goal=goal) for goal in ("maximize", "minimize"))
        assert (up["direction"], down["direction"]) == ("ascent", "descent")
        assert down["steps"][1]["coded"] == pytest.approx({"A": -0.8, "B": -0.6})
        assert down["steps"][1]["predicted_response"] < down["steps"][0]["predicted_response"]

    def test_a_base_off_centre_follows_the_slopes_there(self) -> None:
        """The model 50 + 2A + B - A^2 has slopes (1, 1) at A = 0.5 (coded), so the path goes at 45 degrees."""
        model = _model({"A": 2.0, "B": 1.0}, **{"I(A ** 2)": -1.0})
        path = steepest_path(model, math.sqrt(2) / 2, 1, base={"A": 0.5})
        assert path["steps"][0]["coded"] == {"A": 0.5, "B": 0.0}
        assert path["steps"][1]["coded"] == pytest.approx({"A": 1.0, "B": 0.5})

    def test_the_base_is_in_the_factors_own_units(self) -> None:
        model = _model({"A": 2.0, "B": 1.0}, {"A": (100, 120), "B": (1, 3)})
        path = steepest_path(model, step={"A": 10}, n_steps=1, base={"A": 115})
        assert path["steps"][0]["actual"] == {"A": 115.0, "B": 2.0}
        assert path["steps"][1]["actual"] == pytest.approx({"A": 125.0, "B": 2.5})

    def test_each_appearance_of_a_factor_in_a_term_adds_to_its_slope(self) -> None:
        """The slopes of A:I(B ** 2) and A:B at a point are those a central difference measures."""
        model = _model({"A": 1.0, "B": -2.0, "C": 0.5}, **{"A__I(B ** 2)": 0.7, "A__B": -1.3, "I(C ** 2)": 0.4})
        at = {"A": 0.3, "B": -0.6, "C": 0.2}
        path = steepest_path(model, 1e-6, 1, base=at)
        steps = path["steps"]
        moved = np.array([steps[1]["coded"][f] - at[f] for f in at])
        slopes = []
        for name in at:
            ahead, behind = dict(at), dict(at)
            ahead[name] += 1e-5
            behind[name] -= 1e-5
            values = [
                steepest_path(model, 1.0, 1, base=point)["steps"][0]["predicted_response"] for point in (ahead, behind)
            ]
            slopes.append((values[0] - values[1]) / 2e-5)
        assert moved / np.linalg.norm(moved) == pytest.approx(np.array(slopes) / np.linalg.norm(slopes), abs=1e-6)


class TestSteepestPathRefusals:
    def test_a_flat_model_has_no_steepest_direction(self) -> None:
        with pytest.raises(NoSteepestDirectionError, match="flat at the base"):
            steepest_path(_model({"A": 0.0, "B": 0.0}))
        assert issubclass(NoSteepestDirectionError, ValueError)

    def test_a_slope_left_by_cancelling_terms_is_zero(self) -> None:
        """At the top of 50 + 0.2A - 0.3A^2, A = 1/3, the slope is rounding error, 3e-17: the model is flat there."""
        with pytest.raises(NoSteepestDirectionError):
            steepest_path(_model({"A": 0.2}, **{"I(A ** 2)": -0.3}), base={"A": 1 / 3})

    def test_a_response_in_small_units_still_has_a_path(self) -> None:
        """Slopes of 1e-9 are slopes: flatness is judged against the terms, not in the units of the response."""
        path = steepest_path(_model({"A": 2e-9, "B": 1e-9}), 1.0, 1)
        assert path["direction_vector"] == pytest.approx({"A": 2 / math.sqrt(5), "B": 1 / math.sqrt(5)})

    def test_optimize_responses_still_reports_a_flat_model_as_an_error(self) -> None:
        result = optimize_responses([_model({"A": 0.0, "B": 0.0})], method="steepest_ascent")
        assert result["steepest_path"] == {"error": "All linear coefficients are zero - no steepest direction."}

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"goal": "max"}, "goal must be"),
            ({"n_steps": 0}, "n_steps must be"),
            ({"n_steps": 2.5}, "n_steps must be"),
            ({"n_steps": True}, "n_steps must be"),
            ({"step": -1.0}, "step must be a positive number"),
            ({"step": 0.0}, "step must be a positive number"),
            ({"step": float("nan")}, "step must be a positive number"),
            ({"step": True}, "step must be a positive number"),
            ({"step": {"A": 1.0, "B": 1.0}}, "one lead factor"),
            ({"step": {"D": 1.0}}, "'D', which is not a factor"),
            ({"step": {"A": 0.0}}, "The step of 'A' must be a positive number"),
            ({"step": {"C": 1.0}}, r"does not move 'C'.*\['A', 'B'\]"),
            ({"base": {"D": 1.0}}, r"base names \['D'\]"),
        ],
    )
    def test_options_the_path_cannot_take_are_refused(self, options: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            steepest_path(_model({"A": 2.0, "B": 1.0, "C": 0.0}), **options)

    def test_a_model_without_its_terms_is_refused(self) -> None:
        with pytest.raises(ValueError, match="model has no"):
            steepest_path({"factor_names": ["A"]})

    @pytest.mark.parametrize("ends", [(5.0, 5.0), (-math.inf, 5.0), (0.0, math.inf)])
    def test_a_base_on_a_factor_coded_from_no_range_is_refused(self, ends: tuple[float, float]) -> None:
        """A coding with equal ends divided by zero, and one with an infinite end turned the base into NaN."""
        model = _model({"A": 2.0, "B": 1.0}, {"A": ends, "B": (0.0, 1.0)})
        with pytest.raises(ValueError, match=r"'A' is coded from .+, which gives no coded unit"):
            steepest_path(model, base={"A": 5.0})
        assert steepest_path(model, base={"B": 0.5})["steps"][0]["coded"] == {"A": 0.0, "B": 0.0}

    def test_a_run_on_a_factor_coded_from_no_range_is_refused(self) -> None:
        path = steepest_path(_model({"A": 2.0, "B": 1.0}, {"A": (5.0, 5.0), "B": (0.0, 1.0)}))
        with pytest.raises(ValueError, match="which gives no coded unit"):
            locate_on_path(path, {"A": 5.0, "B": 0.5})


#: Box and Draper (2007), Exercise 6.4: the slopes b, rebuilt from the printed c, e and lambda0 (b = e + c a), and
#: the coding x1 = X1 - 8, x2 = X2 - 14, x3 = 2(X3 - 7).
_EXERCISE_6_4 = _model({"X1": -4.1, "X2": -9.25, "X3": 4.9}, {"X1": (7, 9), "X2": (13, 15), "X3": (6.5, 7.5)})


class TestSteepestPathAlongLimits:
    def test_box_draper_exercise_6_4_turns_along_the_limit_it_meets(self) -> None:
        """The path meets X1 + X2 + X3 = 26.4 at lambda0 = 0.23853 and goes on along e = b - c a, c = -4.8444."""
        path = steepest_path(_EXERCISE_6_4, 0.1, 30, constraints=["X1 + X2 + X3 >= 26.4"])
        first, second = path["legs"]
        assert first["limits"] == []
        assert first["meets"] == ["X1 + X2 + X3 >= 26.4"]
        assert first["theta_end"] == pytest.approx(0.23853, abs=5e-6)
        assert list(second["start"]["coded"].values()) == pytest.approx([-0.978, -2.206, 1.169], abs=5e-4)
        # The book writes the limit as a = (1, 1, 1/2) in coded units; as "<=" its normal is -a, so c = -multiple.
        (limit,) = second["limits"]
        assert limit["normal"] == pytest.approx({"X1": -1.0, "X2": -1.0, "X3": -0.5})
        assert limit["multiple"] == pytest.approx(4.8444, abs=5e-5)
        assert list(second["direction"]["coded"].values()) == pytest.approx([0.7444, -4.4056, 7.3222], abs=5e-5)
        assert second["theta_end"] is None
        assert path["end"] is None
        # At mu = 0.114 the book's point is (7.107, 11.291, 8.002) in actual units.
        start = np.array(list(second["start"]["coded"].values()))
        at = start + 0.114 * np.array(list(second["direction"]["coded"].values()))
        actual = at + np.array([8, 14, 0]) + np.array([0, 0, 7 - at[2] / 2])
        assert actual == pytest.approx([7.107, 11.291, 8.002], abs=5e-4)

    def test_box_draper_section_19_6_dog_leg_meets_a_second_limit(self) -> None:
        """Exercise 19.6: the second leg reaches x3 = 2 at (-0.894, -2.707, 2), lambda = 4.40567 there."""
        path = steepest_path(_EXERCISE_6_4, 0.1, 30, constraints=["X1 + X2 + X3 >= 26.4", "X3 <= 8"])
        second, third = path["legs"][1:]
        assert second["meets"] == ["X3 <= 8"]
        # The book works from f and e rounded to three and four figures: -0.894 is -0.8935 here.
        assert list(second["end"]["coded"].values()) == pytest.approx([-0.894, -2.707, 2.0], abs=1e-3)
        # The book writes the leg as f + (2 lambda)^-1 e.
        assert 1 / (2 * second["theta_end"]) == pytest.approx(4.40567, abs=2e-3)
        assert [limit["limit"] for limit in third["limits"]] == ["X1 + X2 + X3 >= 26.4", "X3 <= 8"]
        assert third["direction"]["coded"]["X3"] == pytest.approx(0.0, abs=1e-12)

    def test_steps_keep_their_length_round_the_turns(self) -> None:
        path = steepest_path(_EXERCISE_6_4, 0.1, 40, constraints=["X1 + X2 + X3 >= 26.4", "X3 <= 8"])
        coded = np.array([list(row["coded"].values()) for row in path["steps"]])
        along = np.linalg.norm(np.diff(coded, axis=0), axis=1)
        # A step that cuts a corner is shorter than 0.1 in a straight line; every other is 0.1.
        assert np.sum(~np.isclose(along, 0.1)) == 2
        assert {row["leg"] for row in path["steps"]} == {0, 1, 2}
        for row in path["steps"]:
            leg = path["legs"][row["leg"]]
            start, way = (np.array(list(leg[key]["coded"].values())) for key in ("start", "direction"))
            assert list(row["coded"].values()) == pytest.approx(start + row["theta"] * way)

    def test_the_path_stops_at_a_corner_where_nothing_within_the_limits_improves(self) -> None:
        path = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.5, 10, constraints=["A <= 1", "B <= 1"])
        assert [leg["meets"] for leg in path["legs"]] == [["A <= 1"], ["B <= 1"]]
        assert path["end"] == {"coded": {"A": 1.0, "B": 1.0}}
        # 1.118 to the first turn and 0.5 to the corner: steps 0 to 3 are on the path, step 4 is past its end.
        assert [row["step"] for row in path["steps"]] == [0, 1, 2, 3]

    def test_two_limits_met_at_once_are_both_named(self) -> None:
        path = steepest_path(_model({"A": 1.0, "B": 1.0}), 0.5, 10, constraints=["A <= 1", "B <= 1"])
        (leg,) = path["legs"]
        assert leg["meets"] == ["A <= 1", "B <= 1"]
        assert path["end"] == {"coded": {"A": 1.0, "B": 1.0}}

    def test_a_limit_the_path_moves_away_from_is_never_met(self) -> None:
        free = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.5, 4)
        path = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.5, 4, constraints=["A >= -5", "-3 <= B"])
        assert len(path["legs"]) == 1
        assert path["steps"] == free["steps"]

    def test_a_base_on_a_limit_the_path_leaves_holds_no_multiple_of_it(self) -> None:
        path = steepest_path(_model({"A": -1.0, "B": 1.0}), 0.5, 2, base={"A": 0.0}, constraints=["A <= 0"])
        (leg,) = path["legs"]
        assert leg["limits"] == []
        assert leg["direction"]["coded"] == {"A": -1.0, "B": 1.0}

    def test_a_base_on_a_limit_starts_along_it_and_the_lead_steps_that_leg(self) -> None:
        model = _model({"A": 2.0, "B": 1.0}, {"A": (100, 120), "B": (1, 3)})
        path = steepest_path(model, step={"B": 0.5}, n_steps=2, base={"A": 120}, constraints=["A <= 120"])
        assert path["legs"][0]["limits"][0]["limit"] == "A <= 120"
        assert [row["actual"] for row in path["steps"]] == [
            {"A": 120.0, "B": 2.0},
            {"A": 120.0, "B": 2.5},
            {"A": 120.0, "B": 3.0},
        ]
        with pytest.raises(ValueError, match="does not move 'A'"):
            steepest_path(model, step={"A": 5}, base={"A": 120}, constraints=["A <= 120"])

    def test_descent_turns_along_its_limits_too(self) -> None:
        path = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.5, 4, goal="minimize", constraints=["A >= -1"])
        assert path["legs"][1]["direction"]["coded"] == pytest.approx({"A": 0.0, "B": -1.0})

    def test_the_gradient_and_its_multiple_at_each_step(self) -> None:
        """Box and Draper write the path as theta b, and quote the length of b (#798 S5)."""
        path = steepest_path(_EXERCISE_6_4, 0.5, 3)
        assert path["gradient"] == {"X1": -4.1, "X2": -9.25, "X3": 4.9}
        assert path["gradient_norm"] == pytest.approx(math.sqrt(4.1**2 + 9.25**2 + 4.9**2))
        for row in path["steps"]:
            assert row["leg"] == 0
            assert list(row["coded"].values()) == pytest.approx(row["theta"] * np.array([-4.1, -9.25, 4.9]))
        descent = steepest_path(_EXERCISE_6_4, 0.5, 1, goal="minimize")
        assert descent["gradient"] == path["gradient"]

    @pytest.mark.parametrize(
        ("constraints", "base", "message"),
        [
            ("A <= 1", None, "must be a list"),
            ([1.0], None, "must be a list"),
            (["A * B <= 1"], None, "linear limits only; 'A \\* B <= 1'"),
            (["C <= 1"], None, "Unknown name"),
            (["A <= -0.5"], None, "breaks the limit 'A <= -0.5', by 0.5 in coded units"),
            (["A <= 0.5", "B <= 0"], {"A": 0.5}, "no direction within them follows the gradient"),
            ((), None, "must be a list"),
            ("", None, "must be a list"),
        ],
    )
    def test_limits_the_path_cannot_take_are_refused(
        self, constraints: object, base: dict | None, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            steepest_path(_model({"A": 2.0, "B": 1.0}), base=base, constraints=constraints)

    def test_a_limit_linear_over_the_ranges_only_is_refused(self) -> None:
        """With A from 1 to 3, abs(A) <= 5 reads as A <= 5 there; the path, which leaves the ranges, may not use it."""
        model = _model({"A": -2.0, "B": 1.0}, {"A": (1, 3), "B": (0, 1)})
        for limit in ("abs(A) <= 5", "abs(A) + B <= 5"):
            with pytest.raises(ValueError, match=r"linear limits only; 'abs\(A\)"):
                steepest_path(model, constraints=[limit])

    def test_a_path_without_limits_needs_no_region(self) -> None:
        """A coding with its low end above its high makes no region; a path without limits went on as before."""
        model = _model({"A": 2.0}, {"A": (120, 100)})
        expected = steepest_path(model, n_steps=2)["steps"]
        assert steepest_path(model, n_steps=2, constraints=[])["steps"] == expected
        assert [row["actual"]["A"] for row in expected] == pytest.approx([110.0, 105.0, 100.0])

    def test_a_coding_from_high_to_low_takes_limits_too(self) -> None:
        """A region's factor needs its low below its high, so any limit refused a coding that runs the other way."""
        model = _model({"A": 2.0, "B": 1.0}, {"A": (120, 100), "B": (0, 2)})
        path = steepest_path(model, 0.5, 4, constraints=["A >= 105"])
        first, second = path["legs"]
        # A falls as its coded setting rises: the path meets A = 105 half a coded unit of A from the center.
        assert first["end"]["actual"] == pytest.approx({"A": 105.0, "B": 1.25})
        assert first["meets"] == ["A >= 105"]
        assert second["direction"]["coded"] == pytest.approx({"A": 0.0, "B": 1.0})
        assert all(row["actual"]["A"] >= 105.0 - 1e-9 for row in path["steps"])
        with pytest.raises(ValueError, match="'A' is coded from 5 to 5, which gives no coded unit"):
            steepest_path(_model({"A": 2.0, "B": 1.0}, {"A": (5, 5), "B": (0, 2)}), constraints=["B <= 3"])

    @pytest.mark.parametrize("length", [487, 500])
    def test_an_equality_as_long_as_a_limit_may_be_is_taken(self, length: int) -> None:
        """An equality was rewritten about 14 characters longer, and then refused as longer than 500."""
        model = _model({"x1": 3.0, "x2": 1.0, "x3": -1.0})
        base = {"x1": 0.2, "x2": 0.3, "x3": 0.5}
        long = "x1+x2+x3" + "+0" * ((length - 11) // 2) + "==1"
        long += " " * (length - len(long))
        assert len(long) == length
        path = steepest_path(model, 0.5, 2, base=base, constraints=[long])
        short = steepest_path(model, 0.5, 2, base=base, constraints=["x1 + x2 + x3 == 1"])
        assert path["steps"] == short["steps"]
        with pytest.raises(ValueError, match="longer than 500 characters"):
            steepest_path(model, 0.5, 2, base=base, constraints=[long + "+0" * 7])

    def test_an_equality_s_normal_is_its_left_side_less_its_right(self) -> None:
        model = _model({"x1": 3.0, "x2": 1.0, "x3": -1.0})
        base = {"x1": 0.2, "x2": 0.3, "x3": 0.5}
        (left,) = steepest_path(model, base=base, constraints=["x1 + x2 + x3 == 1"])["legs"]
        (right,) = steepest_path(model, base=base, constraints=["1 == x1 + x2 + x3"])["legs"]
        (both,) = steepest_path(model, base=base, constraints=["x1 + x2 == 1 - x3"])["legs"]
        assert left["limits"][0]["normal"] == {"x1": 1.0, "x2": 1.0, "x3": 1.0}
        assert right["limits"][0]["normal"] == {"x1": -1.0, "x2": -1.0, "x3": -1.0}
        assert right["limits"][0]["multiple"] == pytest.approx(-left["limits"][0]["multiple"])
        assert both["limits"][0]["normal"] == left["limits"][0]["normal"]
        assert right["direction"] == left["direction"] == both["direction"]

    def test_an_equality_of_a_factor_named_beyond_ascii_is_read_where_it_stands(self) -> None:
        """Python counts a column in bytes: the ``==`` after an accented name sits further on than its characters."""
        model = _model({"température": 2.0, "B": 1.0})
        (leg,) = steepest_path(model, constraints=["température + B == 0"])["legs"]
        assert leg["direction"]["coded"] == pytest.approx({"température": 0.5, "B": -0.5})
        # Three accented names before the ``==`` put it three bytes beyond its character: cut by characters, it is lost.
        (leg,) = steepest_path(_model({"é": 2.0, "B": 1.0}), constraints=["é+é+é+B==0"])["legs"]
        assert leg["direction"]["coded"] == pytest.approx({"é": -0.1, "B": 0.3})

    @pytest.mark.parametrize("limit", ["(A + B ==\n 0)", "(A + B\n == 0)", "(A +\n B) == 0", "(A +\r\n B) == 0"])
    def test_an_equality_written_over_several_lines_is_read_as_on_one(self, limit: str) -> None:
        """Python counts a column from the start of its line, so the ``==`` is found on the text as one line."""
        model = _model({"A": 2.0, "B": 1.0})
        (leg,) = steepest_path(model, constraints=[limit])["legs"]
        assert leg["direction"]["coded"] == pytest.approx({"A": 0.5, "B": -0.5})

    def test_a_path_ends_at_a_corner_where_more_limits_meet_than_there_are_factors(self) -> None:
        """Three limits through one corner of two factors have dependent normals, all on at once."""
        limits = ["A <= 1", "B <= 1", "A + B <= 2"]
        path = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.25, 20, constraints=limits)
        first, second = path["legs"]
        assert first["meets"] == ["A <= 1"]
        assert second["meets"] == ["B <= 1", "A + B <= 2"]
        assert path["end"]["coded"] == pytest.approx({"A": 1.0, "B": 1.0})
        straight = steepest_path(_model({"A": 1.0, "B": 1.0}), 0.25, 20, constraints=limits)
        assert straight["legs"][0]["meets"] == limits
        assert straight["end"]["coded"] == pytest.approx({"A": 1.0, "B": 1.0})

    def test_a_path_from_the_apex_of_a_pyramid_takes_the_nearest_direction_its_four_faces_allow(self) -> None:
        """Four limits meet at the apex of a pyramid in three factors: any three of their normals give the fourth.

        The direction the path leaves along is the one within the limits nearest the gradient. It is
        checked against the nearest of the directions found by running along every set of the faces.
        """
        faces = np.array([[1.0, 0, 1], [-1.0, 0, 1], [0, 1.0, 1], [0, -1.0, 1]])
        limits = ["A + C <= 1", "C - A <= 1", "B + C <= 1", "C - B <= 1"]
        sets = [held for size in range(5) for held in itertools.combinations(range(4), size)]
        rng = np.random.default_rng(798)
        stopped = 0
        for way in rng.normal(size=(200, 3)):
            along = []
            for held in sets:
                rows = faces[list(held)]
                direction = way - rows.T @ np.linalg.lstsq(rows.T, way, rcond=None)[0] if held else way
                if (faces @ direction <= 1e-9).all():
                    along.append(direction)
            nearest = min(along, key=lambda direction: float(np.linalg.norm(way - direction)))
            model = _model(dict(zip("ABC", way, strict=True)))
            if np.linalg.norm(nearest) < 1e-9:
                stopped += 1
                with pytest.raises(ValueError, match="no direction within them follows the gradient"):
                    steepest_path(model, base={"C": 1.0}, constraints=limits)
            else:
                first = steepest_path(model, base={"C": 1.0}, constraints=limits)["legs"][0]
                assert list(first["direction"]["coded"].values()) == pytest.approx(nearest, abs=1e-9)
        assert 0 < stopped < 200, "some gradients point out of the apex, and some along a face or an edge"

    def test_a_limit_held_along_a_long_leg_is_held_at_its_end(self) -> None:
        """Legs 1e8 coded units long left rounding in the slack of the limit they ran along.

        The limit, dropped at the end of the leg, was taken again on the next: the legs alternated
        between the two without end.
        """
        model = _model({"B": 3.0}, dict.fromkeys("ABC", (-1e-08, 1e-08)))
        model["factor_names"] = ["A", "B", "C"]
        path = steepest_path(model, 0.5, 5, constraints=["2*C <= A", "A + B >= 0", "A + B - C <= 1"])
        assert len(path["legs"]) == 2
        assert list(path["end"]["actual"].values()) == pytest.approx([-2.0, 2.0, -1.0], abs=1e-9)

    def test_an_equality_holds_the_path_on_its_plane(self) -> None:
        """A mixture's proportions add to 1: the path takes the gradient less its part across that plane."""
        model = _model({"x1": 3.0, "x2": 1.0, "x3": -1.0})
        base = {"x1": 0.2, "x2": 0.3, "x3": 0.5}
        path = steepest_path(model, 0.5, 6, base=base, constraints=["x1 + x2 + x3 == 1", "x3 >= 0"])
        first, second = path["legs"]
        # The gradient (3, 1, -1) less its mean, 1, on every factor.
        assert first["direction"]["coded"] == pytest.approx({"x1": 2.0, "x2": 0.0, "x3": -2.0})
        assert [limit["limit"] for limit in first["limits"]] == ["x1 + x2 + x3 == 1"]
        assert first["meets"] == ["x3 >= 0"]
        assert [limit["limit"] for limit in second["limits"]] == ["x1 + x2 + x3 == 1", "x3 >= 0"]
        assert second["direction"]["coded"] == pytest.approx({"x1": 1.0, "x2": -1.0, "x3": 0.0}, abs=1e-12)
        assert [sum(row["coded"].values()) for row in path["steps"]] == pytest.approx([1.0] * 7)

    @pytest.mark.filterwarnings("ignore")  # an intercept beside components that sum to 1 is one term too many
    @pytest.mark.parametrize("model", [None, "main_effects"])
    def test_a_fit_to_blends_needs_its_total_held(self, model: str | None) -> None:
        """The default Scheffe fit went from (0, 0, 0) to (1.09, 0.55, 0.87); so did one in coded units, alike."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (0.4, 0.3, 0.3)]
        runs = pd.DataFrame(blends, columns=["x1", "x2", "x3"]).assign(
            y=lambda d: 10 * d["x1"] + 5 * d["x2"] + 8 * d["x3"]
        )
        fit = analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients")
        words = (
            r"would leave the simplex\. Give steepest_path the constraint 'x1 \+ x2 \+ x3 == 1' and a base that is a"
        )
        base = {"x1": 0.2, "x2": 0.3, "x3": 0.5}
        for given in (fit, {"y": fit, "again": fit}):
            for constraints in (None, ["x1 <= 0.8"], ["x1 + x2 == 0.5"]):
                with pytest.raises(ValueError, match=words):
                    steepest_path(given, 0.1, 3, base=base, constraints=constraints)
            with pytest.raises(ValueError, match=r"hold the total of the components .* at 1\.5, not at 1"):
                steepest_path(given, constraints=["x1 + x2 + x3 == 1.5"])
            with pytest.raises(ValueError, match="breaks the limit 'x2 >= 0'"):
                steepest_path(given, base={"x1": 0.7, "x2": -0.2, "x3": 0.5}, constraints=["x1 + x2 + x3 == 1"])

    @pytest.mark.filterwarnings("ignore")
    @pytest.mark.parametrize("model", [None, "main_effects"])
    def test_a_path_of_blends_turns_where_a_component_runs_out(self, model: str | None) -> None:
        """With the total held alone the path went on to (3.05, -3.66, 1.62). It ends at x1 = 1, the best blend."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (0.4, 0.3, 0.3)]
        runs = pd.DataFrame(blends, columns=["x1", "x2", "x3"]).assign(
            y=lambda d: 10 * d["x1"] + 5 * d["x2"] + 8 * d["x3"]
        )
        fit = analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients")
        base = {"x1": 0.2, "x2": 0.3, "x3": 0.5}
        for given in (fit, {"y": fit, "again": fit}):
            path = steepest_path(given, 0.1, 40, base=base, constraints=["x1 + x2 + x3 == 1"])
            settings = np.array([list(row.get("actual", row["coded"]).values()) for row in path["steps"]])
            np.testing.assert_allclose(settings.sum(axis=1), 1.0)
            assert settings.min() >= -1e-12
            assert "x2 >= 0" in path["legs"][0]["meets"]
            assert list(path["end"].get("actual", path["end"]["coded"]).values()) == pytest.approx([1, 0, 0], abs=1e-9)
            stated = ["x1 + x2 + x3 == 1", "x1 >= 0", "x2 >= 0", "x3 >= 0"]  # to say it again changes nothing
            again = steepest_path(given, 0.1, 40, base=base, constraints=stated)
            also = np.array([list(row.get("actual", row["coded"]).values()) for row in again["steps"]])
            np.testing.assert_allclose(also, settings, atol=1e-9)

    def test_an_equality_in_actual_units_holds_the_actual_total(self) -> None:
        model = _model({"A": 2.0, "B": 1.0}, {"A": (10, 30), "B": (20, 60)})
        path = steepest_path(model, {"A": 5}, 3, base={"A": 20, "B": 40}, constraints=["A + B == 60"])
        actual = np.array([list(row["actual"].values()) for row in path["steps"]])
        assert actual == pytest.approx(np.array([[20.0 + 5 * k, 40.0 - 5 * k] for k in range(4)]))
        # In coded units the plane is 10 A + 20 B = 0: the path takes (2, 1) less 40/500 of that normal.
        (leg,) = path["legs"]
        assert leg["limits"][0]["normal"] == pytest.approx({"A": 10.0, "B": 20.0})
        assert leg["direction"]["coded"] == pytest.approx({"A": 1.2, "B": -0.6})

    def test_a_limit_whose_two_ends_are_equal_is_an_equality(self) -> None:
        """60 <= A + B <= 60 holds the path on the plane A + B = 60, as A + B == 60 does, by one normal."""
        model = _model({"A": 2.0, "B": 1.0}, {"A": (10, 30), "B": (20, 60)})
        paths = [
            steepest_path(model, {"A": 5}, 3, base={"A": 20, "B": 40}, constraints=[limit])
            for limit in ["A + B == 60", "60 <= A + B <= 60"]
        ]
        equality, both_ends = (np.array([list(row["actual"].values()) for row in path["steps"]]) for path in paths)
        assert both_ends == pytest.approx(equality)
        (leg,) = paths[1]["legs"]
        assert [limit["normal"] for limit in leg["limits"]] == [pytest.approx({"A": 10.0, "B": 20.0})]

    def test_two_equalities_hold_the_path_on_both_planes(self) -> None:
        """Each equality as two opposite inequalities gave nnls a problem it solved wrongly, and the path left them."""
        model = _model({"a": 2.0, "b": 1.0, "c": 2.0})
        limits = ["-3*b + -1*c == 0.26", "3*a + 3*b + -3*c == -0.69", "2*a + -2*b + 1*c <= 1.219"]
        base = {"a": -0.13, "b": -0.09, "c": 0.01}
        path = steepest_path(model, 0.1, 100, base=base, goal="minimize", constraints=limits)
        (leg,) = path["legs"]
        assert leg["direction"]["coded"] == pytest.approx({"a": -2.0, "b": 0.5, "c": -1.5})
        assert [limit["limit"] for limit in leg["limits"]] == limits[:2]
        settings = np.array([list(row["coded"].values()) for row in path["steps"]])
        assert settings @ [0, -3, -1] == pytest.approx(np.full(101, 0.26))
        assert settings @ [3, 3, -3] == pytest.approx(np.full(101, -0.69))

    def test_every_leg_lists_the_equality_it_runs_along(self) -> None:
        model = _model({"x1": 3.0, "x2": 1.0, "x3": -1.0})
        base = {"x1": 0.2, "x2": 0.3, "x3": 0.5}
        path = steepest_path(model, 0.5, 6, base=base, goal="minimize", constraints=["x1 + x2 + x3 == 1", "x1 >= 0"])
        assert len(path["legs"]) == 2
        for leg in path["legs"]:
            assert leg["limits"][0]["limit"] == "x1 + x2 + x3 == 1"
            assert leg["limits"][0]["normal"] == {"x1": 1.0, "x2": 1.0, "x3": 1.0}

    def test_a_gradient_almost_across_the_plane_keeps_the_path_on_it(self) -> None:
        """A direction 1e-6 of the gradient's length runs legs 1e5 long, whose rounding left the plane."""
        model = _model({"a": 1 + 1e-6, "b": 1 - 1e-6, "c": 1.0})
        limits = ["a + b + c == 0", "a <= 0.5", "c >= -0.3", "b >= -0.7", "a - c <= 0.9"]
        path = steepest_path(model, 0.1, 20, constraints=limits)
        ends = np.array([list(leg["start"]["coded"].values()) for leg in path["legs"]])
        assert np.abs(ends.sum(axis=1)).max() < 1e-12
        assert all(leg["theta_end"] is None or leg["theta_end"] >= 0 for leg in path["legs"])

    @pytest.mark.parametrize(
        ("constraints", "base", "message"),
        [
            (
                ["A + B == 1"],
                None,
                "breaks the limit 'A \\+ B == 1', by 0.707 in coded units; start it inside the limits",
            ),
            (["2*A == B + 1"], {"A": 1.0, "B": 1.0}, "no direction within them follows the gradient"),
            (["A == B == 1"], None, "An equality has two sides"),
            (["0 <= A == B"], None, "chains more"),
            (["A = 1"], None, "not a valid expression"),
        ],
    )
    def test_equalities_the_path_cannot_take_are_refused(
        self, constraints: list[str], base: dict | None, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            steepest_path(_model({"A": 2.0, "B": -1.0}), base=base, constraints=constraints)

    def test_an_equality_linear_over_the_ranges_only_is_refused(self) -> None:
        model = _model({"A": -2.0, "B": 1.0}, {"A": (1, 3), "B": (0, 1)})
        with pytest.raises(ValueError, match=r"linear limits only; 'abs\(A\) == 2'"):
            steepest_path(model, base={"A": 2}, constraints=["abs(A) == 2"])


class TestSeveralResponses:
    """A path that improves several responses together: the sum of their pulls (#798 S3)."""

    def test_equal_weights_go_halfway_between_the_two_paths(self) -> None:
        up, cost = _model({"A": 2.0}), _model({"B": 3.0})
        cost["factor_names"] = up["factor_names"] = ["A", "B"]
        path = steepest_path({"up": up, "cost": cost}, 0.5, 2, goal={"up": "maximize", "cost": "minimize"})
        assert path["direction"] == "compromise"
        assert path["goal"] == {"up": "maximize", "cost": "minimize"}
        assert path["direction_vector"] == pytest.approx({"A": math.sqrt(0.5), "B": -math.sqrt(0.5)})
        assert path["gradient"] == pytest.approx({"A": 1.0, "B": -1.0})
        for name, slope in (("up", 2.0), ("cost", 3.0)):
            its = path["responses"][name]
            assert its["gradient_norm"] == pytest.approx(slope)
            assert its["fraction_of_steepest"] == pytest.approx(math.sqrt(0.5))
        assert "predicted_response" not in path["steps"][1]
        assert path["steps"][2]["predicted_responses"] == pytest.approx(
            {"up": 50.0 + 2.0 * math.sqrt(0.5), "cost": 50.0 - 3.0 * math.sqrt(0.5)}
        )

    def test_each_response_pulls_along_its_gradient_at_the_base(self) -> None:
        """50 + 2 A + 4 A B has the slopes (2 + 4 B, 4 A): (2, 0) at the center and (2, 4) at A = 1."""
        models = {"curved": _model({"A": 2.0, "B": 0.0}, A__B=4.0), "plain": _model({"A": 1.0, "B": 0.0})}
        centred = steepest_path(models, 0.5, 1)
        assert centred["direction_vector"] == pytest.approx({"A": 1.0, "B": 0.0})
        path = steepest_path(models, 0.5, 1, base={"A": 1.0})
        assert path["responses"]["curved"]["gradient"] == pytest.approx({"A": 2.0, "B": 4.0})
        assert path["responses"]["curved"]["gradient_norm"] == pytest.approx(math.sqrt(20.0))
        pull = np.array([1.0, 2.0]) / math.sqrt(5.0) + np.array([1.0, 0.0])
        assert list(path["direction_vector"].values()) == pytest.approx(pull / np.linalg.norm(pull))
        assert path["steps"][0]["predicted_responses"] == pytest.approx({"curved": 52.0, "plain": 51.0})

    def test_a_limit_the_base_is_on_lowers_the_fraction_of_the_steepest_rate(self) -> None:
        """Slopes (2, 1) held on A + B = 0 leave the direction (1, -1): 1 / root 10 of the steepest rate."""
        path = steepest_path({"y": _model({"A": 2.0, "B": 1.0})}, constraints=["A + B == 0"])
        assert path["responses"]["y"]["fraction_of_steepest"] == pytest.approx(1 / math.sqrt(10.0))

    def test_weights_set_how_hard_each_response_pulls(self) -> None:
        models = {"up": _model({"A": 2.0, "B": 0.0}), "cost": _model({"A": 0.0, "B": 30.0})}
        goal = {"up": "maximize", "cost": "minimize"}
        path = steepest_path(models, 0.5, 1, goal=goal, weights={"up": 3, "cost": 4})
        assert path["increment"]["coded"] == pytest.approx({"A": 0.3, "B": -0.4})
        assert {name: its["weight"] for name, its in path["responses"].items()} == {"up": 3.0, "cost": 4.0}
        assert path["responses"]["up"]["fraction_of_steepest"] == pytest.approx(0.6)
        assert path["responses"]["cost"]["fraction_of_steepest"] == pytest.approx(0.8)
        # A weight left out is 1, and the units of a response do not count: 30 a coded unit pulls as hard as 2.
        default = steepest_path(models, 0.5, 1, goal=goal, weights={"up": 1})
        assert default["direction_vector"] == pytest.approx({"A": math.sqrt(0.5), "B": -math.sqrt(0.5)})

    def test_one_goal_is_the_goal_of_every_response(self) -> None:
        models = {"first": _model({"A": 1.0, "B": 0.0}), "second": _model({"A": 0.0, "B": 1.0})}
        path = steepest_path(models, goal="minimize")
        assert path["goal"] == {"first": "minimize", "second": "minimize"}
        assert path["direction_vector"] == pytest.approx({"A": -math.sqrt(0.5), "B": -math.sqrt(0.5)})

    def test_one_response_alone_follows_its_own_path(self) -> None:
        model = _model({"A": 4.0, "B": 3.0}, {"A": (100, 120), "B": (1, 3)})
        alone = steepest_path({"y": model}, {"A": 10}, 3, goal="minimize")
        own = steepest_path(model, {"A": 10}, 3, goal="minimize")
        assert alone["responses"]["y"]["fraction_of_steepest"] == pytest.approx(1.0)
        assert [row["actual"] for row in alone["steps"]] == [pytest.approx(row["actual"]) for row in own["steps"]]
        assert [row["predicted_responses"]["y"] for row in alone["steps"]] == pytest.approx(
            [row["predicted_response"] for row in own["steps"]]
        )

    def test_a_third_response_can_be_made_worse_and_the_path_says_so(self) -> None:
        models = {
            "first": _model({"A": 1.0, "B": 0.0}),
            "second": _model({"A": 0.0, "B": 1.0}),
            "third": _model({"A": -1.0, "B": -1.0}),
        }
        path = steepest_path(models, weights={"first": 2, "second": 2, "third": 1})
        assert path["responses"]["third"]["fraction_of_steepest"] == pytest.approx(-1.0)
        assert path["responses"]["first"]["fraction_of_steepest"] == pytest.approx(math.sqrt(0.5))

    def test_the_path_turns_along_its_limits_and_steps_a_lead_factor(self) -> None:
        ranges = {"A": (100, 120), "B": (1, 3)}
        models = {"up": _model({"A": 2.0, "B": 0.0}, ranges), "cost": _model({"A": 0.0, "B": 5.0}, ranges)}
        goal = {"up": "maximize", "cost": "minimize"}
        path = steepest_path(models, {"A": 5}, 4, goal=goal, constraints=["B >= 1"])
        first, second = path["legs"]
        assert path["lead"] == "A"
        assert first["meets"] == ["B >= 1"]
        assert first["end"]["actual"] == pytest.approx({"A": 120.0, "B": 1.0})
        assert second["direction"]["coded"] == pytest.approx({"A": 1.0, "B": 0.0})
        assert [row["actual"]["A"] for row in path["steps"][:3]] == pytest.approx([110.0, 115.0, 120.0])
        assert path["steps"][2]["predicted_responses"] == pytest.approx({"up": 52.0, "cost": 45.0})

    def test_models_on_different_factors_share_the_path_s_factors(self) -> None:
        """A factor that a response's model leaves out has no slope in it."""
        models = {"first": _model({"A": 2.0}), "second": _model({"B": 1.0, "C": 1.0})}
        path = steepest_path(models, 1.0, 1)
        assert list(path["direction_vector"]) == ["A", "B", "C"]
        assert path["responses"]["first"]["gradient"] == {"A": 2.0, "B": 0.0, "C": 0.0}
        assert path["gradient"] == pytest.approx({"A": 1.0, "B": math.sqrt(0.5), "C": math.sqrt(0.5)})

    def test_a_response_flat_at_the_base_pulls_nowhere(self) -> None:
        curved = _model({"A": 0.0, "B": 0.0}, A__B=4.0)
        path = steepest_path({"curved": curved, "tilted": _model({"A": 1.0, "B": 2.0})}, 0.5, 1)
        assert path["responses"]["curved"]["fraction_of_steepest"] == 0.0
        assert path["direction_vector"] == pytest.approx({"A": 1 / math.sqrt(5), "B": 2 / math.sqrt(5)})

    def test_pulls_that_cancel_leave_no_direction(self) -> None:
        models = {"first": _model({"A": 1.0, "B": 0.0}), "second": _model({"A": 4.0, "B": 0.0})}
        with pytest.raises(NoSteepestDirectionError, match="each is flat there, or their pulls cancel"):
            steepest_path(models, goal={"first": "maximize", "second": "minimize"})
        with pytest.raises(NoSteepestDirectionError, match="each is flat there"):
            steepest_path({"first": _model({"A": 0.0}), "second": _model({"A": 0.0})})
        # Slopes whose unit vectors are not exact in floating point cancel to round-off, not to zero.
        models = {"first": _model({"A": 0.1, "B": 0.3}), "second": _model({"A": 0.7, "B": 2.1})}
        with pytest.raises(NoSteepestDirectionError, match="their pulls cancel"):
            steepest_path(models, goal={"first": "maximize", "second": "minimize"})

    def test_models_that_are_not_models_are_refused(self) -> None:
        up = _model({"A": 2.0, "B": 0.0})
        with pytest.raises(ValueError, match="model is one fitted model, or a dict of the responses' models"):
            steepest_path([up, up])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="pass model as a dict of the responses' models and nothing else"):
            steepest_path({"up": up, "cost": 3}, goal={"up": "maximize", "cost": "minimize"})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match=r"The model of 'cost' has no \['coefficients', 'factor_names'\]"):
            steepest_path({"up": up, "cost": {}})

    def test_the_run_of_a_path_is_located_and_the_next_design_centred_on_it(self) -> None:
        ranges = {"A": (100, 120), "B": (1, 3)}
        models = {"up": _model({"A": 2.0, "B": 0.0}, ranges), "cost": _model({"A": 0.0, "B": 5.0}, ranges)}
        path = steepest_path(models, 0.5, 4, goal={"up": "maximize", "cost": "minimize"})
        assert locate_on_path(path, path["steps"][3]["actual"])["step"] == pytest.approx(3.0)
        design = next_design(path, at_step=2, design_type="full_factorial")
        centre = path["steps"][2]["actual"]
        assert design.design_actual["A"].mean() == pytest.approx(centre["A"])
        assert design.design_actual["B"].mean() == pytest.approx(centre["B"])

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"goal": {"up": "maximize"}}, r"goal names \['up'\], and the responses are \['cost', 'up'\]"),
            ({"goal": {"up": "maximize", "cost": "lower"}}, "must be 'maximize' or 'minimize'; got {'cost': 'lower'}"),
            ({"weights": {"yield": 2}}, r"weights names \['cost', 'up', 'yield'\]"),
            ({"weights": {"up": 0}}, "weight must be a positive number; got {'up': 0}"),
            ({"weights": {"up": math.inf}}, "weight must be a positive number"),
            ({"weights": {"up": True}}, "weight must be a positive number"),
            ({"n_steps": 0}, "n_steps must be a whole number"),
            ({"weights": [1, 2]}, "weights is a dict of numbers by response"),
            ({"goal": ["maximize", "minimize"]}, "goal is 'maximize', 'minimize' or a dict of them by response"),
        ],
    )
    def test_goals_and_weights_the_path_cannot_take_are_refused(self, options: dict, message: str) -> None:
        models = {"up": _model({"A": 2.0, "B": 0.0}), "cost": _model({"A": 0.0, "B": 5.0})}
        with pytest.raises(ValueError, match=message):
            steepest_path(models, **options)

    def test_models_the_path_cannot_put_together_are_refused(self) -> None:
        up = _model({"A": 2.0}, {"A": (100, 120)})
        with pytest.raises(ValueError, match="code A from different ranges"):
            steepest_path({"up": up, "cost": _model({"A": 1.0}, {"A": (0, 1)})})
        with pytest.raises(ValueError, match=r"The model of 'cost' has no \['factor_names'\]"):
            steepest_path({"up": up, "cost": {"coefficients": []}})

    @pytest.mark.parametrize("options", [{"weights": {"y": 1}}, {"goal": {"y": "maximize"}}])
    def test_weights_and_a_goal_for_each_response_need_the_responses_models(self, options: dict) -> None:
        with pytest.raises(ValueError, match="are for a path of several responses"):
            steepest_path(_model({"A": 2.0}), **options)


class TestLocateOnPath:
    def test_box_draper_second_stage_runs_lie_on_the_path(self) -> None:
        """Box and Draper's answer (pp. 655-656): the six second-stage runs are on the path, at these theta."""
        corners = pd.DataFrame(
            {"X1": [80, 100, 80, 100, 90], "X2": [10, 10, 30, 30, 20], "y": [11.0, 0.0, 29.0, 6.0, 12.0]}
        )
        model = analyze_experiment(corners, response_column="y", model="X1 + X2", analysis_type="coefficients")
        path = steepest_path(model, 0.5, 1)
        runs = [(64.5, 38), (47.5, 50), (39, 56), (30.5, 62), (43.25, 53), (34.75, 59)]
        for (x1, x2), theta in zip(runs, [0.3, 0.5, 0.6, 0.7, 0.55, 0.65], strict=True):
            found = locate_on_path(path, {"X1": x1, "X2": x2})
            assert found["distance"] == pytest.approx(0.0, abs=1e-9)
            assert (found["leg"], found["theta"]) == (0, pytest.approx(theta))
            assert found["nearest"]["actual"] == pytest.approx({"X1": x1, "X2": x2})

    def test_every_step_of_a_turning_path_is_found_at_its_step(self) -> None:
        path = steepest_path(_EXERCISE_6_4, 0.1, 40, constraints=["X1 + X2 + X3 >= 26.4", "X3 <= 8"])
        for row in path["steps"]:
            found = locate_on_path(path, row["actual"])
            assert found["distance"] == pytest.approx(0.0, abs=1e-9)
            assert (found["leg"], found["theta"]) == (row["leg"], pytest.approx(row["theta"]))
            assert found["step"] == pytest.approx(row["step"])

    def test_a_step_where_two_legs_join_is_found_on_the_first(self) -> None:
        """Step 5 ends the first leg; the second leg's start was nearer by rounding, so it was named."""
        path = steepest_path(_model({"A": 3.0, "B": 4.0}), 0.1, 8, constraints=["A <= 0.3"])
        assert (path["steps"][5]["leg"], path["steps"][5]["theta"]) == (0, pytest.approx(0.1))
        for row in path["steps"]:
            found = locate_on_path(path, row["coded"])
            assert (found["leg"], found["theta"]) == (row["leg"], pytest.approx(row["theta"]))

    def test_a_run_off_the_path_is_found_nearest_to_its_closest_point(self) -> None:
        """The quiz's run (-1, -1) is not on the path of 84.2 + 3.25 x_A + 1.25 x_B: the base is its nearest point."""
        path = steepest_path(_model({"A": 3.25, "B": 1.25}), 1.0, 3)
        behind = locate_on_path(path, {"A": -1, "B": -1})
        assert behind["distance"] == pytest.approx(math.sqrt(2))
        assert (behind["leg"], behind["theta"], behind["step"]) == (0, 0.0, 0.0)
        assert behind["nearest"] == {"coded": {"A": 0.0, "B": 0.0}}
        # Two units along A, the path is at B = 2 x 1.25 / 3.25 = 0.77, so a run at B = 1 is 0.21 from it.
        beside = locate_on_path(path, {"A": 2, "B": 1})
        assert beside["distance"] == pytest.approx(abs(1 - 2 * 1.25 / 3.25) * 3.25 / math.hypot(3.25, 1.25))

    def test_a_run_past_the_end_of_a_path_that_stops_is_nearest_its_end(self) -> None:
        path = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.5, 10, constraints=["A <= 1", "B <= 1"])
        found = locate_on_path(path, {"A": 3, "B": 3})
        assert found["nearest"] == path["end"]
        assert found["leg"] == 1
        assert found["distance"] == pytest.approx(math.sqrt(8))
        assert found["step"] == pytest.approx((math.hypot(1, 0.5) + 0.5) / 0.5)

    @pytest.mark.parametrize(
        ("run", "message"),
        [
            ({"A": 1}, r"run leaves out \['B'\]"),
            ({"A": 1, "B": np.nan}, "finite number; got {'B': nan}"),
            ({"A": 1, "B": "0.5"}, "finite number; got {'B': '0.5'}"),
            ({"A": True, "B": 0.5}, "finite number; got {'A': True}"),
        ],
    )
    def test_a_run_that_is_not_a_setting_of_the_path_s_factors_is_refused(self, run: dict, message: str) -> None:
        path = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.5, 2)
        with pytest.raises(ValueError, match=message):
            locate_on_path(path, run)

    def test_a_row_of_a_table_with_its_response_is_a_run(self) -> None:
        path = steepest_path(_model({"A": 2.0, "B": 1.0}), 0.5, 2)
        row = pd.DataFrame({"y": [3.2], "B": [0.5], "A": [1.0]}).iloc[0]
        assert locate_on_path(path, row) == locate_on_path(path, {"A": 1.0, "B": 0.5})


class TestNextDesign:
    def test_the_next_design_is_centred_on_a_step_with_its_ranges_kept_or_scaled(self) -> None:
        model = _model({"time": 2.35, "temperature": 4.50}, {"time": (70, 80), "temperature": (127.5, 132.5)})
        path = steepest_path(model, step={"time": 5}, n_steps=5)
        new = next_design(path, 5, scale={"temperature": 2.0}, design_type="full_factorial", n_center_points=1)
        settings = new.design_actual
        assert sorted(set(settings["time"])) == [95.0, 100.0, 105.0]
        centre = path["steps"][5]["actual"]["temperature"]
        assert sorted(set(settings["temperature"])) == pytest.approx([centre - 5.0, centre, centre + 5.0])
        assert new.n_runs == 5

    def test_a_path_without_the_coding_is_set_out_in_the_first_design_s_coded_units(self) -> None:
        path = steepest_path(_model({"A": 2.0, "B": -1.0}), step={"A": 1.0}, n_steps=2)
        new = next_design(path, 2, design_type="full_factorial", n_center_points=0)
        assert sorted(set(new.design_actual["A"])) == [1.0, 3.0]
        assert sorted(set(new.design_actual["B"])) == [-2.0, 0.0]

    @pytest.mark.parametrize(
        ("at_step", "scale", "message"),
        [
            (3, None, "at_step must be a step of the path, 0 to 2"),
            (-1, None, "at_step must be"),
            (True, None, "at_step must be"),
            (1, {"C": 2.0}, r"scale names \['C'\]"),
            (1, {"A": 0.0}, "positive, finite width ratio"),
            (1, {"A": float("inf")}, "positive, finite width ratio"),
        ],
    )
    def test_steps_and_scales_the_path_does_not_hold_are_refused(self, at_step: int, scale: dict, message: str) -> None:
        path = steepest_path(_model({"A": 2.0, "B": -1.0}), step={"A": 1.0}, n_steps=2)
        with pytest.raises(ValueError, match=message):
            next_design(path, at_step, scale=scale, design_type="full_factorial")


def test_the_examples_in_the_docstrings_print_what_they_show() -> None:
    """No CI step runs doctests, so an example whose output drifted would go unnoticed."""
    result = doctest.testmod(importlib.import_module("process_improve.experiments.sequential"), report=False)
    assert result.attempted > 0
    assert result.failed == 0
