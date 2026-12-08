"""Tests for the layout, the planning precision and the intervals of a gauge R&R study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import expected_mean_squares, gauge_rr_intervals, msa_design
from process_improve.experiments.msa import _mls_intervals

CROSSED = {"part": 10, "operator": 3}
PLANNED = {"part": 1.0, "operator": 0.02, "part:operator": 0.01, "Error": 0.04}
NESTED_PLAN = {"operator": 0.02, "part(operator)": 1.0, "Error": 0.04}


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
    assert list(precision.columns) == ["value", "q05", "q50", "q95", "zero", "lower", "upper"]
    assert precision["value"].iloc[:4].to_dict() == PLANNED
    assert precision.loc["%GRR", "value"] == pytest.approx(100 * np.sqrt(0.07 / 1.07))
    assert (precision["q05"] <= precision["q50"]).all()
    assert (precision["q50"] <= precision["q95"]).all()
    assert precision.loc["operator", "zero"] > 0.05, "three operators often estimate no reproducibility"
    assert precision.loc["Error", "zero"] == 0
    assert (precision["lower"] <= precision["value"]).all(), "each mean square at its expected value"
    assert (precision["value"] <= precision["upper"]).all()


def test_only_a_crossed_study_that_plans_measurement_variance_has_intervals():
    nested = msa_design({"operator": 3, "part(operator)": 5}, 2, components=NESTED_PLAN, random_state=0)
    assert "lower" not in nested["precision"]
    part_alone = dict.fromkeys(PLANNED, 0.0) | {"part": 1.0}
    crossed = msa_design(CROSSED, 2, components=part_alone, random_state=0)
    assert "lower" not in crossed["precision"]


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


# --------------------------------------------------------------------------- the intervals
# Houf and Berman (1988): 10 parts, each measured 3 times by each of 3 operators.
HOUF = """
37 38 37 41 41 40 41 42 41
42 41 43 42 42 42 43 42 43
30 31 31 31 31 31 29 30 28
42 43 42 43 43 43 42 42 42
28 30 29 29 30 29 31 29 29
42 42 43 45 45 45 44 46 45
25 26 27 28 28 30 29 27 27
40 40 40 43 42 42 43 43 41
25 25 25 27 29 28 26 26 26
35 34 34 35 35 34 35 34 35
"""
# The 95% limits commercial software prints for these data, to its printed digits.
PUBLISHED = {
    "part": (48.29259, 22.69452, 161.63918),
    "operator": (0.56461, 0.07296, 25.75077),
    "part:operator": (0.72798, 0.33273, 1.79272),
    "Error": (0.51111, 0.36816, 0.75754),
    "gauge": (1.80370, 1.20623, 27.01724),
    "total": (50.09630, 24.48844, 166.22217),
    "%GRR": tuple(100 * np.sqrt([0.03600, 0.0093801, 0.37152])),
    "ndc": (7.31767, 1.83939, 14.53334),
}


def _houf() -> pd.DataFrame:
    values = np.array(HOUF.split(), dtype=float).reshape(10, 3, 3)
    index = pd.MultiIndex.from_product([range(1, 11), ["A", "B", "C"], range(3)], names=["part", "operator", "_"])
    return pd.Series(values.ravel(), index=index, name="y").reset_index().drop(columns="_")


def test_the_intervals_reproduce_the_published_limits():
    table = gauge_rr_intervals(_houf(), "y")
    assert list(table.columns) == ["estimate", "lower", "upper"]
    for name, expected in PUBLISHED.items():
        assert tuple(table.loc[name]) == pytest.approx(expected, rel=1e-4), name


def test_the_rows_are_named_by_the_columns_and_the_row_order_does_not_matter():
    data = _houf().rename(columns={"part": "item", "operator": "gauge_user"}).sample(frac=1, random_state=3)
    table = gauge_rr_intervals(data, "y", part="item", operator="gauge_user", confidence=0.9)
    assert list(table.index)[:3] == ["item", "gauge_user", "item:gauge_user"]
    wider = gauge_rr_intervals(_houf(), "y")
    assert table.loc["item", "estimate"] == pytest.approx(wider.loc["part", "estimate"])
    assert wider.loc["part", "lower"] < table.loc["item", "lower"] < table.loc["item", "upper"]
    assert table.loc["item", "upper"] < wider.loc["part", "upper"]


@pytest.mark.slow
def test_the_intervals_cover_the_truth_about_as_often_as_claimed():
    """Over simulated studies each interval holds the true value close to 95% of the time."""
    parts, operators, replicates = 10, 3, 2
    mean_squares = _crossed_studies(1500, parts, operators, replicates, np.random.default_rng(5))
    gauge = PLANNED["operator"] + PLANNED["part:operator"] + PLANNED["Error"]
    truth = PLANNED | {"gauge": gauge, "total": gauge + PLANNED["part"]}
    truth |= {"%GRR": 100 * np.sqrt(gauge / truth["total"]), "ndc": np.sqrt(2 * PLANNED["part"] / gauge)}
    truth = pd.Series(truth)
    limits = [_mls_intervals(list(study), parts, operators, replicates, 0.95) for study in mean_squares.T]
    held = pd.DataFrame([(t["lower"] <= truth) & (truth <= t["upper"]) for t in limits]).mean()
    assert held.between(0.93, 0.995).all(), held


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"columns": "operator"}, r"'operator'"),
        ({"value": np.nan}, "a finite value"),
        ({"value": "wide"}, "number"),
        ({"drop": 0}, "balanced"),
        ({"replicates": 1}, "twice"),
        ({"confidence": 1.0}, "confidence must be a number between 0 and 1, not 1.0"),
        ({"confidence": True}, "not True"),
    ],
)
def test_a_study_whose_intervals_cannot_be_found_is_refused(change, match):
    data = _houf()
    if "replicates" in change:
        data = data.drop_duplicates(["part", "operator"])
    if "columns" in change:
        data = data.drop(columns=change["columns"])
    if "value" in change:
        data["y"] = data["y"].astype(object)
        data.loc[4, "y"] = change["value"]
    if "drop" in change:
        data = data.drop(index=change["drop"])
    with pytest.raises(ValueError, match=match):
        gauge_rr_intervals(data, "y", confidence=change.get("confidence", 0.95))


def test_a_study_without_measurement_variance_is_refused():
    data = _houf()
    data["y"] = data["part"].astype(float)
    with pytest.raises(ValueError, match="the measurement system shows no variance"):
        gauge_rr_intervals(data, "y")
    data["y"] = 0.1 * data["part"]  # 0.1 * part is not exact, so the other mean squares are rounding, not zero
    with pytest.raises(ValueError, match="the measurement system shows no variance"):
        gauge_rr_intervals(data, "y")


def test_a_categorical_part_with_an_unused_category_is_the_parts_it_holds():
    data = _houf()
    expected = gauge_rr_intervals(data, "y")
    data["part"] = pd.Categorical(data["part"], categories=range(1, 12))  # part 11 was never measured
    data["operator"] = data["operator"].astype("category")
    pd.testing.assert_frame_equal(gauge_rr_intervals(data, "y"), expected)


def test_a_low_confidence_with_few_degrees_of_freedom_has_intervals():
    """Ting et al.'s terms for the part's variance sum below zero here; the interval has no width there."""
    data = pd.DataFrame(
        {
            "part": [0, 0, 0, 0, 1, 1, 1, 1],
            "operator": [0, 0, 1, 1, 0, 0, 1, 1],
            "y": [-0.54, -0.32, 0.41, 1.04, -0.13, 1.37, -0.67, 0.35],
        }
    )
    table = gauge_rr_intervals(data, "y", confidence=np.float32(0.5))
    assert (table["lower"] <= table["estimate"]).all()
    assert (table["estimate"] <= table["upper"]).all()


def test_an_estimate_lifted_by_a_component_set_to_zero_stays_within_its_interval():
    """With the part's and the operator's variances below zero, the total adds an interaction its interval omits."""
    table = _mls_intervals([0.001, 0.004, 3.961, 0.29], 2, 2, 2, 0.95)
    assert table.loc["total", "upper"] == table.loc["total", "estimate"] == pytest.approx(1.8355 + 0.29)
    assert (table["lower"] <= table["estimate"]).all()
    assert (table["estimate"] <= table["upper"]).all()


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        ({"operator": "gauge"}, "The column 'gauge' names a row of the table"),
        ({"part": "total"}, "The column 'total' names a row of the table"),
        ({"part": "y"}, "three different columns"),
        ({"operator": "part"}, "three different columns"),
    ],
)
def test_columns_that_would_name_two_rows_alike_are_refused(columns, match):
    data = _houf().rename(columns={"operator": columns.get("operator", "operator")})
    with pytest.raises(ValueError, match=match):
        gauge_rr_intervals(data, "y", **columns)


def test_columns_labelled_by_numbers_are_read():
    data = _houf().rename(columns={"part": 0, "operator": 1, "y": 2})
    table = gauge_rr_intervals(data, 2, part=0, operator=1)  # type: ignore[arg-type]
    assert list(table.index)[:3] == [0, 1, "0:1"]
    assert table.iloc[3:].equals(gauge_rr_intervals(_houf(), "y").iloc[3:])
