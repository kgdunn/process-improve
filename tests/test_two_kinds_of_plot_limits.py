"""Limits on the settings, and fixed runs, in a design with two kinds of plot (#1571).

The searches are checked against every design of two small layouts: a strip-plot design of two
rows and three columns, and a split-split-plot design of two whole plots, each of two subplots,
with five runs. x1 is set by row (whole plot), x2 by column (subplot) and x3 by run; each setting
is -1, 0 or +1, which are the levels the search takes for the main effects, and every run must keep
to x1 + x2 + x3 <= 1. There are 3^11 such designs in each layout.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, generate_design
from process_improve.experiments.designs_split_plot import (
    SplitSplitPlotLayout,
    SplitSplitPlotOptions,
    StripPlotLayout,
    StripPlotOptions,
    split_split_plot_design,
    strip_plot_design,
)
from process_improve.experiments.region import DesignRegion

CODED = [Factor(name=n, low=-1, high=1) for n in ("x1", "x2", "x3")]
LIMIT = ["x1 + x2 + x3 <= 1"]
CELLS = tuple((r, c) for r in range(2) for c in range(3))
PLOTS = ((0, 0), (0, 1), (1, 0), (1, 1), (1, 1))
#: Each run's group for x1 and for x2: rows and columns, or whole plots and subplots numbered over the design.
GROUPS = {
    "strip": (np.array([r for r, _ in CELLS]), np.array([c for _, c in CELLS])),
    "nested": (np.array([w for w, _ in PLOTS]), np.array([0, 1, 2, 3, 3])),
}
FIRST_RUN = (1.0, 0.0, 0.0)


def search(kind: str, ratios: tuple[float, float] = (1.0, 1.0), **kwargs: object) -> tuple[np.ndarray, dict]:
    """Search the layout of ``kind`` for the main effects, with ``region`` or ``fixed_runs`` as given."""
    if kind == "strip":
        options = StripPlotOptions(row_variance_ratio=ratios[0], column_variance_ratio=ratios[1], **kwargs)
        return strip_plot_design(CODED, StripPlotLayout(("x1",), ("x2",), CELLS), options, random_state=1)
    options = SplitSplitPlotOptions(whole_plot_variance_ratio=ratios[0], subplot_variance_ratio=ratios[1], **kwargs)
    return split_split_plot_design(CODED, SplitSplitPlotLayout(("x1",), ("x2",), PLOTS), options, random_state=1)


def log_det(settings: np.ndarray, groups: tuple[np.ndarray, np.ndarray], ratios: tuple[float, float]) -> np.ndarray:
    """Return log|X'V^-1 X| of the main-effects model, for one design or a stack of them."""
    same = [(g[:, None] == g[None, :]).astype(float) for g in groups]
    weight = np.linalg.inv(np.eye(len(groups[0])) + ratios[0] * same[0] + ratios[1] * same[1])
    x = np.concatenate([np.ones((*settings.shape[:-1], 1)), settings], axis=-1)
    return np.linalg.slogdet(np.einsum("...ri,rs,...sj->...ij", x, weight, x))[1]


def best_by_enumeration(kind: str, ratios: tuple[float, float], first_run: tuple | None) -> float:
    """Return the largest log|M| of the designs inside the limit, those whose first run is ``first_run`` if given."""
    first, second = GROUPS[kind]
    n_first, n_second = first.max() + 1, second.max() + 1
    levels = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=n_first + n_second + len(first))))
    settings = np.stack(
        [levels[:, :n_first][:, first], levels[:, n_first : n_first + n_second][:, second], levels[:, -len(first) :]],
        axis=-1,
    )
    inside = (settings.sum(axis=-1) <= 1).all(axis=-1)
    if first_run is not None:
        inside &= (settings[:, 0] == first_run).all(axis=-1)
    return float(log_det(settings[inside], GROUPS[kind], ratios).max())


@pytest.mark.parametrize("kind", ["strip", "nested"])
@pytest.mark.parametrize("ratios", [(1.0, 1.0), (0.1, 10.0), (10.0, 0.1)])
@pytest.mark.parametrize("first_run", [None, FIRST_RUN], ids=["free", "first run fixed"])
def test_the_search_inside_the_limits_reaches_the_best_design_of_all(kind, ratios, first_run):
    fixed = None if first_run is None else pd.DataFrame([first_run], columns=["x1", "x2", "x3"])
    design, meta = search(kind, ratios, region=DesignRegion(CODED, LIMIT), fixed_runs=fixed)

    assert (design.sum(axis=1) <= 1).all()
    assert meta["constraints_enforced"] is True
    assert meta["log_det_information"] == pytest.approx(log_det(design, GROUPS[kind], ratios))
    assert meta["log_det_information"] == pytest.approx(best_by_enumeration(kind, ratios, first_run))
    if first_run is not None:
        assert design[0].tolist() == list(first_run)
        assert meta["n_fixed_runs"] == 1


@pytest.mark.parametrize("kind", ["strip", "nested"])
def test_a_limit_that_every_level_keeps_to_changes_nothing(kind):
    plain, plain_meta = search(kind)
    limited, limited_meta = search(kind, region=DesignRegion(CODED, ["x1 + x2 + x3 <= 3"]))

    np.testing.assert_array_equal(limited, plain)
    assert limited_meta["log_det_information"] == plain_meta["log_det_information"]


@pytest.mark.parametrize("kind", ["strip", "nested"])
def test_a_group_holding_a_fixed_run_keeps_its_setting_off_the_grid(kind):
    fixed = pd.DataFrame({"x1": [0.5], "x2": [-0.25], "x3": [1.0]})

    design, meta = search(kind, fixed_runs=fixed)

    first, second = GROUPS[kind]
    np.testing.assert_array_equal(design[first == first[0], 0], 0.5)
    np.testing.assert_array_equal(design[second == second[0], 1], -0.25)
    assert design[0].tolist() == [0.5, -0.25, 1.0]
    assert set(design[1:, 2]) <= {-1.0, 0.0, 1.0}, "the other runs keep to the grid"
    assert meta["n_fixed_runs"] == 1
    assert "constraints_enforced" not in meta


def test_fixed_runs_in_one_group_that_set_its_factor_differently_are_refused():
    fixed = pd.DataFrame({"x1": [1.0, -1.0], "x2": [1.0, -1.0], "x3": [1.0, 1.0]})  # both in row 0

    with pytest.raises(
        ValueError, match=r"The fixed runs \[1, 2\] are in one group of runs, which shares one setting"
    ) as caught:
        search("strip", fixed_runs=fixed)
    assert "this group holds runs [1, 2, 3]" in str(caught.value), "the message names the row's runs"


def test_a_fixed_run_outside_the_limits_is_kept_with_a_warning(caplog):
    fixed = pd.DataFrame({"x1": [1.0], "x2": [1.0], "x3": [1.0]})

    with caplog.at_level(logging.WARNING, logger="process_improve.experiments.designs_split_plot"):
        design, meta = search("strip", region=DesignRegion(CODED, LIMIT), fixed_runs=fixed)

    assert design[0].tolist() == [1.0, 1.0, 1.0]
    assert (design[1:].sum(axis=1) <= 1).all()
    assert meta["n_fixed_runs_outside_region"] == 1
    assert "1 fixed run(s) lie outside the constrained region" in caplog.text


def test_limits_that_a_fixed_group_leaves_no_room_in_are_refused():
    # Row 0 keeps x1 = 1, so its other runs would need x3 <= -2.
    fixed = pd.DataFrame({"x1": [1.0], "x2": [0.0], "x3": [-1.0]})

    with pytest.raises(ValueError, match="No design with every run inside the limits on the settings was found"):
        search("strip", region=DesignRegion(CODED, ["x1 + x3 <= -1"]), fixed_runs=fixed)


# --------------------------------------------------------------------------- through generate_design
FOUR = [Factor(name=n, low=-1, high=1) for n in ("oven", "mix", "time", "speed")]


@pytest.mark.parametrize("crossed", [False, True], ids=["split-split-plot", "strip-plot"])
def test_generate_design_takes_limits_and_fixed_runs_with_two_kinds_of_plot(crossed):
    fixed = pd.DataFrame({"oven": [0.3], "mix": [1.0], "time": [-1.0], "speed": [1.0]})

    result = generate_design(
        FOUR,
        budget=16,
        model_type="main_effects",
        hard_to_change=["mix"],
        very_hard_to_change=["oven"],
        crossed=crossed,
        constraints=["oven + mix + time <= 1"],
        fixed_runs=fixed,
        random_state=0,
    )

    design, meta = result.design, result.metadata
    assert (design["oven"] + design["mix"] + design["time"] <= 1).all()
    assert design.iloc[0][["oven", "mix", "time", "speed"]].tolist() == [0.3, 1.0, -1.0, 1.0]
    assert design["RunOrder"].tolist() == list(range(1, 17)), "the fixed run is first and the plots keep their order"
    shared = "Row" if crossed else "WholePlot"
    assert (design.loc[design[shared] == design[shared].iloc[0], "oven"] == 0.3).all()
    assert meta["constraints_enforced"] is True
    assert meta["n_fixed_runs"] == 1
