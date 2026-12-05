"""Tests for the layout and the planning precision of a gauge R&R study (``msa_design``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import expected_mean_squares, msa_design

CROSSED = {"part": 10, "operator": 3}
PLANNED = {"part": 1.0, "operator": 0.02, "part:operator": 0.01, "Error": 0.04}


# --------------------------------------------------------------------------- the layout
def test_a_crossed_study_measures_every_part_by_every_operator_in_rounds():
    """Each round is one replicate; in it each operator measures every part once, in a random order."""
    runs = msa_design(CROSSED, n_replicates=2, random_state=3)["runs"]
    assert list(runs.columns) == ["RunOrder", "replicate", "part", "operator"]
    assert runs["RunOrder"].tolist() == list(range(1, 61))
    assert not runs.duplicated(["replicate", "part", "operator"]).any()
    blocks = [runs.iloc[i : i + 10] for i in range(0, 60, 10)]
    assert [(b["replicate"].iloc[0], b["operator"].iloc[0]) for b in blocks] == [
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 2),
        (2, 3),
    ]
    for block in blocks:
        assert block[["replicate", "operator"]].nunique().tolist() == [1, 1]
        assert sorted(block["part"]) == list(range(1, 11))
    orders = [tuple(b["part"]) for b in blocks]
    assert len(set(orders)) == len(orders), "each operator's round has its own random order"


def test_a_nested_study_gives_each_operator_parts_of_their_own():
    """A destructive test: part 1 of operator 1 is not part 1 of operator 2, so the labels repeat."""
    study = msa_design({"operator": 3, "part(operator)": 5}, n_replicates=2, random_state=1)
    runs = study["runs"]
    assert len(runs) == 30
    assert list(runs.columns) == ["RunOrder", "replicate", "operator", "part"]
    assert runs.groupby("operator")["part"].apply(lambda p: sorted(set(p))).tolist() == [[1, 2, 3, 4, 5]] * 3
    assert study["components"].to_dict() == {
        "df": {"operator": 2, "part(operator)": 12, "Error": 15},
        "source": {"operator": "reproducibility", "part(operator)": "part", "Error": "repeatability"},
    }


def test_full_randomization_keeps_the_runs_and_mixes_their_order():
    within = msa_design(CROSSED, n_replicates=2, random_state=5)["runs"]
    full = msa_design(CROSSED, n_replicates=2, randomize="full", random_state=5)["runs"]
    again = msa_design(CROSSED, n_replicates=2, randomize="full", random_state=5)["runs"]
    pd.testing.assert_frame_equal(full, again)
    cells = ["replicate", "part", "operator"]
    pd.testing.assert_frame_equal(
        full[cells].sort_values(cells).reset_index(drop=True), within[cells].sort_values(cells).reset_index(drop=True)
    )
    assert full["replicate"].iloc[:30].nunique() == 2, "the rounds are mixed"


@pytest.mark.parametrize(
    "factors", [CROSSED, {"part": 5, "operator": 2, "day": 3}, {"operator": 3, "part(operator)": 4}, {"part": 6}]
)
def test_the_degrees_of_freedom_are_the_analysis_of_variances(factors):
    study = msa_design(factors, n_replicates=3)
    df = study["components"]["df"]
    assert df.sum() == len(study["runs"]) - 1
    assert df.drop("Error").to_dict() == expected_mean_squares(factors, random=list(df.index[:-1]), replicates=3)["df"]
    assert study["components"]["source"].value_counts()["part"] == 1
    assert "precision" not in study


# --------------------------------------------------------------------------- the planning precision
def _crossed_studies(n_studies: int, parts: int, operators: int, replicates: int, rng: np.random.Generator):
    """Simulate the measurements of crossed studies and return their mean squares, for comparison."""
    p, o, po, e = (np.sqrt(PLANNED[k]) for k in ("part", "operator", "part:operator", "Error"))
    y = (
        rng.normal(0, p, (n_studies, parts, 1, 1))
        + rng.normal(0, o, (n_studies, 1, operators, 1))
        + rng.normal(0, po, (n_studies, parts, operators, 1))
        + rng.normal(0, e, (n_studies, parts, operators, replicates))
    )
    cell = y.mean(axis=3)
    by_part, by_operator = cell.mean(axis=2), cell.mean(axis=1)
    grand = cell.mean(axis=(1, 2))[:, None]
    mean_squares = [
        operators * replicates * ((by_part - grand) ** 2).sum(axis=1) / (parts - 1),
        parts * replicates * ((by_operator - grand) ** 2).sum(axis=1) / (operators - 1),
        replicates
        * ((cell - by_part[:, :, None] - by_operator[:, None, :] + grand[:, :, None]) ** 2).sum(axis=(1, 2))
        / ((parts - 1) * (operators - 1)),
        ((y - cell[..., None]) ** 2).sum(axis=(1, 2, 3)) / (parts * operators * (replicates - 1)),
    ]
    return np.array(mean_squares)


def test_the_planning_quantiles_agree_with_studies_of_simulated_measurements():
    """Drawing the mean squares as scaled chi-squares gives the estimates that measurements give."""
    parts, operators, replicates = 10, 3, 2
    ms_part, ms_operator, ms_interaction, ms_error = _crossed_studies(
        8000, parts, operators, replicates, np.random.default_rng(11)
    )
    estimates = {
        "part": (ms_part - ms_interaction) / (operators * replicates),
        "operator": (ms_operator - ms_interaction) / (parts * replicates),
        "part:operator": (ms_interaction - ms_error) / replicates,
        "Error": ms_error,
    }
    estimates = {k: np.maximum(v, 0.0) for k, v in estimates.items()}
    gauge = estimates["operator"] + estimates["part:operator"] + estimates["Error"]
    estimates["%GRR"] = 100 * np.sqrt(gauge / (gauge + estimates["part"]))
    precision = msa_design(CROSSED, n_replicates=2, components=PLANNED, random_state=2)["precision"]
    for name, values in estimates.items():
        spread = values.std()
        for column, q in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95)):
            assert precision.loc[name, column] == pytest.approx(np.quantile(values, q), abs=0.12 * spread), name
        assert precision.loc[name, "zero"] == pytest.approx(np.mean(values == 0), abs=0.02), name


def test_the_planning_table_holds_the_truth_and_is_reproducible():
    precision = msa_design(CROSSED, n_replicates=2, components=PLANNED, random_state=4)["precision"]
    again = msa_design(CROSSED, n_replicates=2, components=PLANNED, random_state=4)["precision"]
    pd.testing.assert_frame_equal(precision, again)
    assert list(precision.index) == ["part", "operator", "part:operator", "Error", "%GRR"]
    assert list(precision.columns) == ["value", "q05", "q50", "q95", "zero"]
    assert precision["value"].iloc[:4].to_dict() == PLANNED
    assert precision.loc["%GRR", "value"] == pytest.approx(100 * np.sqrt(0.07 / 1.07))
    assert (precision["q05"] <= precision["q50"]).all()
    assert (precision["q50"] <= precision["q95"]).all()
    assert precision.loc["operator", "zero"] > 0.05, "three operators often estimate no reproducibility"
    assert precision.loc["Error", "zero"] == 0


def test_more_operators_narrow_the_spread_of_the_grr_estimate():
    spread = {
        operators: msa_design({"part": 10, "operator": operators}, 2, components=PLANNED, random_state=1)["precision"]
        for operators in (2, 6)
    }
    width = {k: v.loc["%GRR", "q95"] - v.loc["%GRR", "q05"] for k, v in spread.items()}
    assert width[6] < width[2]


# --------------------------------------------------------------------------- refusals
@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"factors": {}}, "at least the parts"),
        ({"factors": {"part": 1, "operator": 3}}, "at least 2 levels; 'part' has 1"),
        ({"factors": {"part": 10, "operator": 2.0}}, "'operator' has 2.0"),
        ({"factors": {"part": True, "operator": 3}}, "'part' has True"),
        ({"n_replicates": 1}, "n_replicates must be a whole number of at least 2, not 1"),
        ({"randomize": "blocks"}, r"randomize must be one of \['within_operator', 'full'\]"),
        ({"part": "widget"}, r"part='widget' is not one of the factors \['part', 'operator'\]"),
        ({"components": {"part": 1.0}}, r"missing \['operator', 'part:operator', 'Error'\]"),
        ({"components": PLANNED | {"day": 1.0}}, r"unknown \['day'\]"),
        ({"components": PLANNED | {"Error": -0.1}}, "non-negative number"),
        ({"components": PLANNED | {"Error": float("nan")}}, "non-negative number"),
        ({"components": dict.fromkeys(PLANNED, 0.0)}, "all zero"),
    ],
)
def test_a_study_that_cannot_be_laid_out_or_planned_is_refused(arguments, match):
    with pytest.raises(ValueError, match=match):
        msa_design(**({"factors": CROSSED, "n_replicates": 2} | arguments))
