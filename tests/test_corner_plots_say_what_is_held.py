"""The cube and the square plot say where they hold the factors they do not draw, and write nothing for no run."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from process_improve.experiments import analyze_experiment
from process_improve.experiments.visualization.plots import create_plot

CUBE = pd.DataFrame(list(itertools.product([-1, 1], repeat=3)), columns=list("ABC"))


def _coefficients(**terms: float) -> list[dict]:
    return [{"term": term.replace("_", ":"), "coefficient": value} for term, value in terms.items()]


#: y = 10 + A + 4 D + 3 A D, over the half fraction D = ABC, which the model fits exactly.
FIT = {
    "coefficients": _coefficients(Intercept=10, A=1, D=4, A_D=3),
    "model_summary": {"formula": "y ~ A + D + A:D"},
}
HALF = CUBE.assign(D=CUBE["A"] * CUBE["B"] * CUBE["C"])
HALF["y"] = 10 + HALF["A"] + 4 * HALF["D"] + 3 * HALF["A"] * HALF["D"]


@pytest.mark.parametrize(("hold", "at"), [({}, 0.0), ({"D": 0.5}, 0.5), ({"D": -1}, -1.0)])
def test_the_title_says_where_the_fourth_factor_is_held(hold: dict, at: float) -> None:
    rows = HALF.to_dict("records")
    asked = {"analysis_results": FIT, "design_data": rows, "response_column": "y", "hold_values": hold}
    spec = create_plot("cube_plot", factors_to_plot=["A", "B", "C"], **asked).to_spec()
    assert spec.title == f"Cube Plot: A x B x C, D held at {at:g}"
    assert spec.metadata["held"] == {"D": at}
    _, corners, runs = spec.panels[0].layers
    assert corners.data[0]["value"] == pytest.approx(10 - 1 + 4 * at - 3 * at), "the model at that D"
    assert runs.data[0]["hover"].endswith("mean response, at the runs' own D: 8"), "this run is at D = -1"
    square = create_plot("square_plot", factors_to_plot=["A", "D"], **asked).to_spec()
    assert (square.title, square.metadata["held"]) == ("Square Plot: A x D", {}), "the model has no other factor"
    square = create_plot("square_plot", factors_to_plot=["A", "B"], **asked).to_spec()
    assert square.title == f"Square Plot: A x B, D held at {at:g}"


def test_a_factor_of_labels_is_held_at_a_label_or_averaged() -> None:
    runs = CUBE.assign(S=["x", "y"] * 4, T=["p", "p", "q", "q", "r", "r", "p", "q"])
    runs["y"] = 5.0 + runs["A"] + (runs["S"] == "y") * 2 + (runs["T"] == "r") * 3 + [0.1, 0, 0.2, 0, 0, 0.1, 0, 0]
    fit = analyze_experiment(runs, response_column="y", model="A + B + S + T", analysis_type="coefficients")
    asked = {"analysis_results": fit, "factors_to_plot": ["A", "B"]}
    spec = create_plot("square_plot", **asked).to_spec()
    assert (spec.metadata["held"], spec.title[-24:]) == ({"S": "average", "T": "average"}, ", S averaged, T averaged")
    spec = create_plot("square_plot", hold_values={"S": "y", "T": "r"}, **asked).to_spec()
    assert spec.metadata["held"] == {"S": "y", "T": "r"}
    assert spec.title == "Square Plot: A x B, S held at y, T held at r"


def test_a_corner_that_was_not_run_has_no_text() -> None:
    rows = [{"A": -1, "B": -1, "y": 1.5}, {"A": 1, "B": -1, "y": 2.0}, {"A": 1, "B": 1, "y": 3.5}]
    spec = create_plot("square_plot", design_data=rows, response_column="y").to_spec()
    texts = {(row["x"], row["y"]): row["text"] for row in spec.panels[0].layers[2].data}
    assert texts[-1.0, 1.0] == ""
    assert {at: float(text) for at, text in texts.items() if text} == {(-1, -1): 1.5, (1, -1): 2.0, (1, 1): 3.5}
    assert spec.title == "Square Plot: A x B"
