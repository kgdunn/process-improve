"""Doehlert (uniform shell) designs: the design, moving it onto one of its runs, and adding a factor (#1373)."""

from __future__ import annotations

import dataclasses
import doctest
import itertools
import json
import warnings

import numpy as np
import pytest

from process_improve.experiments import (
    Factor,
    add_doehlert_factor,
    compare_designs,
    designs,
    designs_doehlert,
    designs_utils,
    evaluate_design,
    generate_design,
    move_doehlert,
)
from process_improve.experiments._tools.generate_design import _jsonable
from process_improve.experiments.designs_doehlert import doehlert_shell

TYPE = "doehlert"


def factors_of(k: int) -> list[Factor]:
    """Return ``k`` continuous factors, each with its own range."""
    return [Factor(name=f"x{i + 1}", low=10.0 * i, high=10.0 * i + 4) for i in range(k)]


def runs_of(design) -> np.ndarray:
    """Return the coded runs of a design."""
    return design.design[design.factor_names].to_numpy(dtype=float)


@pytest.mark.parametrize("k", range(2, 11))
def test_the_design_has_k_squared_plus_k_runs_on_a_shell_and_fits_the_quadratic_model(k):
    design = generate_design(factors_of(k), design_type=TYPE, n_center_points=1)
    runs = runs_of(design)
    assert design.n_runs == k * k + k + 1
    assert len({tuple(run) for run in runs}) == k * k + k + 1
    pairs = itertools.combinations_with_replacement(range(k), 2)
    model = np.column_stack([np.ones(len(runs)), runs, *[runs[:, i] * runs[:, j] for i, j in pairs]])
    assert np.linalg.matrix_rank(model) == model.shape[1] == (k + 1) * (k + 2) // 2


@pytest.mark.parametrize("k", range(2, 8))
def test_every_run_of_the_shell_is_as_far_from_the_center_as_from_its_nearest_neighbours(k):
    """In the shell's own units: undo the stretch of each column, to its largest setting."""
    shell = doehlert_shell(k)
    largest = [np.sqrt((j + 2) / (2 * (j + 1))) for j in range(k)]  # the j-th vertex's own coordinate
    unstretched = np.vstack([shell * largest, np.zeros(k)])
    distance = np.linalg.norm(unstretched[:, None] - unstretched[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    assert np.allclose(np.linalg.norm(unstretched[:-1], axis=1), 1.0)
    assert np.allclose(distance.min(axis=1), 1.0)


@pytest.mark.parametrize("k", range(2, 8))
def test_the_levels_are_five_seven_and_three_as_the_issue_lists(k):
    design = generate_design(factors_of(k), design_type=TYPE, n_center_points=1)
    runs = runs_of(design)
    for j in range(k):
        levels = sorted({round(value, 9) for value in runs[:, j]})
        if j == 0:
            expected = [-1, -0.5, 0, 0.5, 1]
        elif j == k - 1:
            expected = [-1, 0, 1]
        else:
            i = j + 1  # the factor's position, from 1
            expected = sorted({0, 1, -1, 1 / (i + 1), -1 / (i + 1), i / (i + 1), -i / (i + 1)})
        assert levels == pytest.approx(expected), j
    assert list(design.metadata["n_levels"].values()) == [5, *[7] * (k - 2), 3]
    assert design.metadata["construction"] == "doehlert_uniform_shell"


def test_every_factor_reaches_its_own_low_and_high():
    design = generate_design(factors_of(4), design_type=TYPE)
    for i, name in enumerate(design.factor_names):
        assert design.design_actual[name].min() == pytest.approx(10.0 * i)
        assert design.design_actual[name].max() == pytest.approx(10.0 * i + 4)


def test_two_factors_give_montgomerys_hexagon():
    """Problem 11.10 of Montgomery (2013), in the reference catalogue: x2 printed to three decimals as 0.866."""
    printed = [(1, 0), (0.5, 0.866), (-0.5, 0.866), (-1, 0), (-0.5, -0.866), (0.5, -0.866), *[(0, 0)] * 5]
    factors = [Factor(name="x1", low=-1, high=1), Factor(name="x2", low=-np.sqrt(0.75), high=np.sqrt(0.75))]
    design = generate_design(factors, design_type=TYPE, n_center_points=5)
    made = np.round(design.design_actual[["x1", "x2"]].to_numpy(dtype=float), 3) + 0.0
    assert sorted(map(tuple, made)) == sorted(printed)


def test_the_number_of_center_runs_is_the_total_and_a_budget_does_not_change_the_design():
    assert generate_design(factors_of(3), design_type=TYPE).n_runs == 12 + 3
    assert generate_design(factors_of(3), design_type=TYPE, n_center_points=4).n_runs == 12 + 4
    assert generate_design(factors_of(3), design_type=TYPE, budget=40).n_runs == 12 + 3
    # The center runs are part of the construction, so replication leaves them single, as in a Box-Behnken design.
    assert generate_design(factors_of(2), design_type=TYPE, n_center_points=2, n_replicates=2).n_runs == 2 * 6 + 2


def test_the_design_can_be_evaluated_and_set_beside_a_box_behnken_design():
    design = generate_design(factors_of(3), design_type=TYPE, n_center_points=1)
    assert evaluate_design(design, model="quadratic")["d_efficiency"] > 0
    beside = generate_design(factors_of(3), design_type="box_behnken", n_center_points=1)
    compared = compare_designs({"Doehlert": design, "Box-Behnken": beside}, model="quadratic")
    assert compared.values["Doehlert [n=13]"]["fits"] is True
    assert compared.values["Doehlert [n=13]"]["residual_df"] == 3  # k (k - 1) / 2 for lack of fit


@pytest.mark.parametrize(
    ("design_type", "k", "n_blocks", "needed", "has", "centers"),
    [(TYPE, 2, 3, 8, 7, 2), (TYPE, 3, 5, 14, 13, 2), ("box_behnken", 3, 5, 14, 13, 2)],  # the family's other member
)
def test_blocks_that_leave_too_few_runs_for_the_quadratic_model_warn_and_say_the_model_used(
    design_type, k, n_blocks, needed, has, centers
):
    """The quadratic model's k(k + 3)/2 terms and a mean for each block need more runs than one center run gives."""
    with pytest.warns(UserWarning, match=rf"need {needed} runs, and the design has {has}") as caught:
        design = generate_design(
            factors_of(k), design_type=design_type, n_center_points=1, n_blocks=n_blocks, random_state=0
        )
    assert design.metadata["blocking"]["model"] == "interactions"
    said = str(caught[0].message)
    assert f"the model's {k * (k + 3) // 2} terms besides the intercept" in said
    assert "chosen for the 'interactions' model instead, as the design's metadata records" in said
    assert "metadata[" not in said  # the browser app shows the message as it is
    assert f"n_center_points={centers}" in said
    # The center runs the warning gives are enough: the blocks are then chosen for the quadratic model, in silence.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        enough = generate_design(
            factors_of(k), design_type=design_type, n_center_points=centers, n_blocks=n_blocks, random_state=0
        )
    assert enough.metadata["blocking"]["model"] == "quadratic"


def test_a_box_behnken_design_with_no_center_run_is_told_to_add_one_not_to_use_fewer_blocks():
    """Without a center run the quadratic model cannot be fitted even in one block, so the blocks are not the cause."""
    with pytest.warns(UserWarning, match="even in one block: without a center run") as caught:
        design = generate_design(
            factors_of(3), design_type="box_behnken", n_center_points=0, n_blocks=2, random_state=0
        )
    assert design.metadata["blocking"]["model"] == "interactions"
    said = str(caught[0].message)
    assert said.endswith("Add center runs (n_center_points=1).")
    assert "fewer blocks" not in said
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one = generate_design(factors_of(3), design_type="box_behnken", n_center_points=1, n_blocks=2, random_state=0)
    assert one.metadata["blocking"]["model"] == "quadratic"


def test_blocks_the_exchange_could_not_fit_the_quadratic_model_into_are_told_to_be_fewer(monkeypatch):
    """Runs enough, a center run, and still a smaller model: no design of 2 to 4 factors that was tried does this.

    The exchange is made to return the smaller model, to check what the warning would then say.
    """
    chosen = designs_utils.exchange_blocks
    monkeypatch.setattr(
        designs_utils,
        "exchange_blocks",
        lambda *args: dataclasses.replace(chosen(*args), model="main_effects"),
    )
    with pytest.warns(UserWarning, match="that the exchange tried keeps every term estimable") as caught:
        generate_design(factors_of(2), design_type=TYPE, n_center_points=3, n_blocks=2, random_state=0)
    assert "chosen for the 'main_effects' model instead" in str(caught[0].message)
    assert str(caught[0].message).endswith("Use fewer blocks.")


@pytest.mark.parametrize(
    ("factors", "options", "said"),
    [
        ([Factor(name="a", low=0, high=1)], {}, "at least 2 factors"),
        (factors_of(2), {"n_center_points": 0}, "at least one center run"),
        ([*factors_of(1), Factor(name="b", type="categorical", levels=["p", "q"])], {}, "categorical"),
        ([Factor(name=n, type="mixture", low=0, high=1) for n in "ab"], {}, "mixture proportions"),
    ],
)
def test_what_a_doehlert_design_cannot_take_is_refused(factors, options, said):
    with pytest.raises(ValueError, match=said):
        generate_design(factors, design_type=TYPE, **options)


# ---------------------------------------------------------------------------
# Moving the design, and adding a factor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", range(2, 7))
def test_a_move_onto_any_run_of_the_shell_keeps_two_k_runs(k):
    factors = factors_of(k)
    design = generate_design(factors, design_type=TYPE, n_center_points=1)
    actual = design.design_actual[design.factor_names].to_numpy(dtype=float)
    center = np.array([10.0 * i + 2 for i in range(k)])
    kept = set()
    for run in actual[~np.isclose(actual, center).all(axis=1)]:
        moved = move_doehlert(factors, dict(zip(design.factor_names, run, strict=True)), n_center_points=1)
        assert moved.n_runs == design.n_runs
        made = np.array(moved.metadata["already_made"])
        settings = moved.design_actual[moved.factor_names].to_numpy(dtype=float)
        assert np.isclose(settings[made][:, None], actual[None]).all(axis=2).any(axis=1).all()
        kept.add(int(made.sum()))
    assert kept == {2 * k}


def test_a_moved_design_is_centered_on_the_run_and_keeps_each_range_width():
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    moved = move_doehlert(factors, onto={"T": 140, "P": 2})
    assert moved.design_actual["T"].min() == pytest.approx(120)
    assert moved.design_actual["T"].max() == pytest.approx(160)
    assert moved.design_actual["P"].min() == pytest.approx(1)
    assert moved.design_actual["P"].max() == pytest.approx(3)


@pytest.mark.parametrize(
    ("onto", "said"),
    [
        ({"T": 120, "P": 2}, "not a run of the Doehlert design's shell"),  # the center itself
        ({"T": 130, "P": 2.5}, "not a run of the Doehlert design's shell"),
        ({"T": 140}, r"onto must give a setting of each factor \['T', 'P'\] and nothing else"),
        ({"T": 140, "P": 2, "Q": 9}, "and nothing else; it gives"),
    ],
)
def test_a_center_that_is_not_a_run_of_the_shell_is_refused(onto, said):
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    with pytest.raises(ValueError, match=said):
        move_doehlert(factors, onto=onto)


def test_a_move_of_one_factor_is_refused():
    with pytest.raises(ValueError, match="A Doehlert design needs at least 2 factors; got 1"):
        move_doehlert([Factor(name="T", low=100, high=140)], onto={"T": 140})


def test_a_move_keeps_every_attribute_of_each_factor_and_a_hard_limit_is_not_moved(monkeypatch):
    factors = [
        Factor(name="T", low=100, high=140, units="degC"),
        Factor(name="P", low=1, high=3, units="bar", hard_limits=True),
    ]
    given = []
    make = designs.generate_design
    monkeypatch.setattr(
        designs, "generate_design", lambda moved, **options: given.append(moved) or make(moved, **options)
    )
    move_doehlert(factors, onto={"T": 140, "P": 2})  # along T: P stays where it is
    assert [(f.units, f.hard_limits, f.low, f.high) for f in given[0]] == [
        ("degC", False, 120, 160),
        ("bar", True, 1, 3),
    ]
    with pytest.raises(ValueError, match=r"\['P'\] have hard_limits, so their range cannot move"):
        move_doehlert(factors, onto={"T": 130, "P": 3})


def test_onto_may_be_a_row_of_the_design_or_a_run_as_a_run_sheet_prints_it():
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3), Factor(name="t", low=10, high=30)]
    first = generate_design(factors, design_type=TYPE, n_center_points=1)
    shell = first.design_actual[(first.design[first.factor_names] != 0).any(axis=1).to_numpy()][["T", "P", "t"]]
    row = shell.iloc[0]  # a Series: its names, not its values, are the keys
    assert sum(move_doehlert(factors, onto=row, n_center_points=1).metadata["already_made"]) == 6
    thirds = shell[(shell["P"] - 2).abs().round(6) == round(1 / 3, 6)].iloc[0]  # P at 2 +/- 1/3: 2.333 printed
    printed = {name: round(float(value), 3) for name, value in thirds.items()}
    moved = move_doehlert(factors, onto=printed, n_center_points=1)
    assert sum(moved.metadata["already_made"]) == 6
    assert (moved.design_actual["P"] - 2).abs().max() > 1  # the range moved by a third, not by the printed 0.333


def test_runs_already_made_are_found_far_from_zero():
    """A range a hundredth wide at nine million: the runs are compared from the range's center."""
    factors = [Factor(name="T", low=8852541.0, high=8852541.01), Factor(name="P", low=1, high=3)]
    first = generate_design(factors, design_type=TYPE, n_center_points=1)
    shell = first.design_actual[(first.design[first.factor_names] != 0).any(axis=1).to_numpy()][["T", "P"]]
    for _, run in shell.iterrows():
        assert sum(move_doehlert(factors, onto=run, n_center_points=1).metadata["already_made"]) == 4


@pytest.mark.parametrize("k", range(2, 7))
def test_another_factor_keeps_every_run_and_adds_two_k_plus_two(k):
    factors = factors_of(k)
    earlier = generate_design(factors, design_type=TYPE, n_center_points=1)
    wider = add_doehlert_factor(factors, Factor(name="new", low=5, high=9), n_center_points=1)
    made = np.array(wider.metadata["already_made"])
    assert made.sum() == earlier.n_runs
    assert wider.n_runs - made.sum() == 2 * (k + 1)
    assert (wider.design_actual["new"].to_numpy()[made] == 7).all()  # held at the middle of its range
    assert wider.factor_names[-1] == "new"


def test_a_moved_design_carries_its_factors_to_the_next_move_and_the_next_factor():
    """Two moves along T, then a factor: each step starts from the factors the step before it gave."""
    factors = [Factor(name="T", low=100, high=140, units="degC"), Factor(name="P", low=1, high=3)]
    moved = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1)
    assert [(f.low, f.high, f.units) for f in moved.metadata["factors"]] == [(120, 160, "degC"), (1, 3, "")]
    again = move_doehlert(moved.metadata["factors"], onto={"T": 160, "P": 2}, n_center_points=1)
    assert (again.design_actual["T"].min(), again.design_actual["T"].max()) == (140, 180)
    assert sum(again.metadata["already_made"]) == 4
    wider = add_doehlert_factor(again.metadata["factors"], Factor(name="t", low=10, high=30), n_center_points=1)
    assert [f.name for f in wider.metadata["factors"]] == ["T", "P", "t"]
    assert wider.design_actual["T"].min() == 140


def settings_of_runs(design) -> list[tuple[float, ...]]:
    """Return the runs of a design in the factors' own units, in order, rounded as :func:`settings_of` rounds them."""
    return [tuple(np.round(run, 9) + 0.0) for run in design.design_actual[design.factor_names].to_numpy(dtype=float)]


def settings_of(design) -> set[tuple[float, ...]]:
    """Return the distinct runs of a design in the factors' own units, rounded so equal settings compare equal."""
    return {tuple(np.round(run, 9) + 0.0) for run in design.design_actual[design.factor_names].to_numpy(dtype=float)}


def shell_of(design) -> list[dict[str, float]]:
    """Return the runs of a design other than its center, in the factors' own units, whatever the run order."""
    away = (design.design[design.factor_names] != 0).any(axis=1).to_numpy()
    return design.design_actual[design.factor_names][away].to_dict(orient="records")


@pytest.mark.parametrize("k", [2, 3])
def test_a_second_move_finds_the_runs_of_every_earlier_design(k):
    """Two moves, the second onto each run of the first: a run is made when the first design or the move had it."""
    factors = factors_of(k)
    first = generate_design(factors, design_type=TYPE, n_center_points=1, random_state=0)
    turned = 0
    for onto in shell_of(first)[:3]:  # three of the k(k + 1) first moves, to keep the test short
        moved = move_doehlert(factors, onto, n_center_points=1)
        made_before = settings_of(first) | settings_of(moved)
        assert len(moved.metadata["runs_made"]) == len(made_before)  # every run made, each once
        for again_onto in shell_of(moved):
            chain = moved.metadata["runs_made"]
            again = move_doehlert(moved.metadata["factors"], again_onto, n_center_points=1, runs_made=chain)
            assert sum(again.metadata["already_made"]) == len(settings_of(again) & made_before)
            alone = move_doehlert(moved.metadata["factors"], again_onto, n_center_points=1)
            turned += sum(again.metadata["already_made"]) > sum(alone.metadata["already_made"])
    assert turned  # a move that turns back towards the first design finds runs the move just before did not have


def test_a_move_back_onto_the_first_design_finds_all_its_runs_and_only_one_center_run():
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    moved = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1)
    chain = moved.metadata["runs_made"]
    assert list(chain.columns) == ["T", "P"]
    assert len(chain) == 7 + 3  # the first design's runs, then the three the move added
    back = move_doehlert(moved.metadata["factors"], {"T": 120, "P": 2}, n_center_points=3, runs_made=chain)
    assert settings_of(back) == settings_of(generate_design(factors, design_type=TYPE, n_center_points=1))
    # The first design's six shell runs and one center run: the first move took as many center runs as its own.
    assert sum(back.metadata["already_made"]) == 7
    assert sum(move_doehlert(moved.metadata["factors"], {"T": 120, "P": 2}, 3).metadata["already_made"]) == 4
    assert len(back.metadata["runs_made"]) == len(chain) + 2  # two center runs are new


def test_the_first_move_records_every_center_run_of_a_design_with_as_many_as_the_move():
    """The defaults: a design of 3 center runs, moved with 3, records 14 runs made, and a move back finds all 9."""
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    first = generate_design(factors, design_type=TYPE, random_state=0)
    moved = move_doehlert(factors, onto={"T": 140, "P": 2})
    chain = moved.metadata["runs_made"]
    assert len(chain) == first.n_runs + moved.n_runs - sum(moved.metadata["already_made"]) == 14
    back = move_doehlert(moved.metadata["factors"], {"T": 120, "P": 2}, runs_made=chain)
    assert (back.n_runs, sum(back.metadata["already_made"])) == (9, 9)


def test_a_design_with_another_number_of_center_runs_is_given_as_the_runs_made():
    """A design of 3 center runs moved with 1: its design_actual records the 3, which the default cannot know."""
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    first = generate_design(factors, design_type=TYPE, random_state=0)
    moved = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1, runs_made=first.design_actual)
    assert len(moved.metadata["runs_made"]) == 9 + 3
    back = move_doehlert(moved.metadata["factors"], {"T": 120, "P": 2}, runs_made=moved.metadata["runs_made"])
    assert sum(back.metadata["already_made"]) == 9
    guessed = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1)
    back = move_doehlert(guessed.metadata["factors"], {"T": 120, "P": 2}, runs_made=guessed.metadata["runs_made"])
    assert sum(back.metadata["already_made"]) == 7  # the default took one center run, as the move had


@pytest.mark.parametrize(("decimals", "made"), [(None, 13), (4, 13), (1, 7)])
def test_runs_made_rounded_as_a_run_sheet_prints_them_are_taken_as_the_runs_they_record(decimals, made):
    """Within a thousandth of each half-range a run made is the run of the design; P = 2.3 is not 2.333."""
    factors = [Factor(name="T", low=100, high=160), Factor(name="P", low=1, high=3), Factor(name="t", low=10, high=30)]
    first = generate_design(factors, design_type=TYPE, n_center_points=1, random_state=0)
    moved = move_doehlert(factors, shell_of(first)[0], n_center_points=1)
    chain = moved.metadata["runs_made"]
    sheet = chain if decimals is None else chain.round(decimals)
    back = move_doehlert(moved.metadata["factors"], {"T": 130, "P": 2, "t": 20}, n_center_points=1, runs_made=sheet)
    assert (back.n_runs, sum(back.metadata["already_made"])) == (13, made)
    assert len(back.metadata["runs_made"]) == len(chain) + 13 - made


def test_the_runs_made_can_be_carried_as_json_records():
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    moved = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1)
    carried = json.loads(json.dumps(_jsonable(moved.metadata)))
    factors_again = [Factor.model_validate(f) for f in carried["factors"]]
    back = move_doehlert(factors_again, {"T": 120, "P": 2}, n_center_points=1, runs_made=carried["runs_made"])
    assert sum(back.metadata["already_made"]) == 7


def test_runs_made_without_a_factor_are_refused():
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    with pytest.raises(ValueError, match=r"runs_made must give a setting of each factor \['T', 'P'\].+no \['P'\]"):
        move_doehlert(factors, {"T": 140, "P": 2}, runs_made=[{"T": 140.0}])


def test_a_factor_added_carries_the_runs_made_to_the_next_move():
    factors = factors_of(2)
    wider = add_doehlert_factor(factors, Factor(name="new", low=5, high=9), n_center_points=1)
    chain = wider.metadata["runs_made"]
    assert list(chain.columns) == ["x1", "x2", "new"]
    assert len(chain) == wider.n_runs  # the earlier design's 7 runs, with the new factor at 7, and the 6 new ones
    assert (chain["new"].iloc[:7] == 7).all()
    onto = shell_of(wider)[0]
    moved = move_doehlert(wider.metadata["factors"], onto, n_center_points=1, runs_made=chain)
    assert sum(moved.metadata["already_made"]) == 2 * 3


def test_a_factor_added_after_a_move_carries_the_runs_of_every_earlier_design():
    """The first design's runs, given through the move's runs_made, are found by a move back in three factors."""
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    moved = move_doehlert(factors, onto={"T": 140, "P": 2}, n_center_points=1)
    new = Factor(name="t", low=10, high=30)
    made_before = moved.metadata["runs_made"]
    wider = add_doehlert_factor(moved.metadata["factors"], new, n_center_points=1, runs_made=made_before)
    chain = wider.metadata["runs_made"]
    assert len(chain) == 7 + 3 + 6  # the first design, the move's 3 new runs, then the 6 the new factor adds
    assert (chain["t"].iloc[:10] == 20).all()
    assert sum(wider.metadata["already_made"]) == 7  # the design moved to, as without runs_made
    onto = {"T": 120, "P": 2, "t": 20}  # the first design's center, a run of the shell in three factors
    back = move_doehlert(wider.metadata["factors"], onto, n_center_points=1, runs_made=chain)
    first = {(*run, 20.0) for run in settings_of(generate_design(factors, design_type=TYPE, n_center_points=1))}
    made = {run for run, flag in zip(settings_of_runs(back), back.metadata["already_made"], strict=True) if flag}
    assert first <= made
    without = add_doehlert_factor(moved.metadata["factors"], new, n_center_points=1)
    again = move_doehlert(without.metadata["factors"], onto, 1, runs_made=without.metadata["runs_made"])
    assert sum(back.metadata["already_made"]) == sum(again.metadata["already_made"]) + 3  # the first design's 3


@pytest.mark.parametrize(("decimals", "made"), [(None, 13), (4, 13), (1, 7)])
def test_runs_made_rounded_on_a_run_sheet_are_found_when_a_factor_is_added(decimals, made):
    """In three factors a level is not a round number: rounded to 4 decimals it is still found, to 1 it is not."""
    factors = [Factor(name="T", low=100, high=160), Factor(name="P", low=1, high=3), Factor(name="t", low=10, high=30)]
    moved = move_doehlert(factors, {"T": 160, "P": 2, "t": 20}, n_center_points=1)
    chain = moved.metadata["runs_made"]
    sheet = chain if decimals is None else chain.round(decimals)
    wider = add_doehlert_factor(moved.metadata["factors"], Factor(name="u", low=0, high=4), 1, runs_made=sheet)
    assert (wider.n_runs, sum(wider.metadata["already_made"])) == (21, made)


@pytest.mark.parametrize("unset", [{"T": 120.0}, {"T": 120.0, "P": float("nan")}])
@pytest.mark.parametrize("added", [False, True])
def test_runs_made_with_a_run_without_a_setting_are_refused(unset, added):
    """A missing key or a NaN would be carried into every later runs_made."""
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    made = [*generate_design(factors, design_type=TYPE, n_center_points=1).design_actual.to_dict("records"), unset]

    def make() -> object:
        if added:
            return add_doehlert_factor(factors, Factor(name="t", low=10, high=30), 1, runs_made=made)
        return move_doehlert(factors, {"T": 140, "P": 2}, n_center_points=1, runs_made=made)

    with pytest.raises(ValueError, match=r"runs_made must give a setting of each factor .+ runs \[7\] do not"):
        make()


def test_an_empty_list_of_runs_made_marks_no_run():
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    moved = move_doehlert(factors, {"T": 140, "P": 2}, n_center_points=1, runs_made=[])
    wider = add_doehlert_factor(factors, Factor(name="t", low=10, high=30), 1, runs_made=[])
    assert not any(moved.metadata["already_made"])
    assert not any(wider.metadata["already_made"])


def test_runs_made_and_earlier_center_points_together_are_refused():
    with pytest.raises(ValueError, match="Give runs_made or earlier_center_points, not both"):
        add_doehlert_factor(factors_of(2), Factor(name="new", low=5, high=9), earlier_center_points=1, runs_made=[])


def test_runs_made_of_an_added_factor_without_a_factor_are_refused():
    with pytest.raises(ValueError, match=r"runs_made must give a setting of each factor \['x1', 'x2'\]"):
        add_doehlert_factor(factors_of(2), Factor(name="new", low=5, high=9), runs_made=[{"x1": 0.0}])


@pytest.mark.parametrize(("earlier", "made"), [(None, 3), (1, 1), (5, 3)])
def test_the_earlier_designs_center_runs_are_counted_as_made_up_to_those_it_had(earlier, made):
    """Three center runs now: those the earlier design made are marked, and no more than three."""
    factors = factors_of(2)
    wider = add_doehlert_factor(factors, Factor(name="new", low=5, high=9), 3, earlier_center_points=earlier)
    at_center = (wider.design[wider.factor_names] == 0).all(axis=1).to_numpy()
    assert np.array(wider.metadata["already_made"])[at_center].sum() == made
    assert sum(wider.metadata["already_made"]) == 6 + made


def test_a_factor_added_records_every_center_run_the_earlier_design_made():
    """The earlier design made 3 center runs and the new one has 1: all 3 are runs made, as 15 runs were made."""
    factors = [Factor(name="T", low=100, high=140), Factor(name="P", low=1, high=3)]
    wider = add_doehlert_factor(factors, Factor(name="t", low=10, high=30), n_center_points=1, earlier_center_points=3)
    chain = wider.metadata["runs_made"]
    assert len(chain) == 9 + wider.n_runs - sum(wider.metadata["already_made"]) == 15
    assert ((chain == {"T": 120, "P": 2, "t": 20}).all(axis=1)).sum() == 3
    assert sum(wider.metadata["already_made"]) == 7  # the new design has only one center run to match


@pytest.mark.parametrize("earlier", [0, -1, 1.5, True])
def test_an_earlier_design_without_a_whole_number_of_center_runs_is_refused(earlier):
    with pytest.raises(ValueError, match="earlier_center_points must be a whole number, 1 or more"):
        add_doehlert_factor(factors_of(2), Factor(name="new", low=5, high=9), earlier_center_points=earlier)


@pytest.mark.parametrize(("center", "earlier", "made"), [(np.int64(3), None, 9), (None, None, 9), (3, np.int64(1), 7)])
def test_center_runs_may_be_numpy_integers_or_the_default(center, earlier, made):
    wider = add_doehlert_factor(factors_of(2), Factor(name="new", low=5, high=9), center, earlier_center_points=earlier)
    assert (wider.n_runs, sum(wider.metadata["already_made"])) == (15, made)


def test_no_center_run_is_refused_in_the_name_the_caller_gave():
    with pytest.raises(ValueError, match="n_center_points=0"):
        add_doehlert_factor(factors_of(2), Factor(name="new", low=5, high=9), n_center_points=0)


def test_the_factors_given_back_are_copies_that_json_can_carry():
    factors = factors_of(2)
    wider = add_doehlert_factor(factors, Factor(name="new", low=5, high=9))
    wider.metadata["factors"][0].low = -1
    assert factors[0].low != -1
    moved = move_doehlert(factors, onto=generate_design(factors, design_type=TYPE).design_actual.iloc[0][["x1", "x2"]])
    assert [type(f.low) for f in moved.metadata["factors"]] == [float, float]
    assert json.loads(json.dumps(_jsonable(moved.metadata)))["factors"][0]["name"] == "x1"


def test_a_factor_used_only_from_some_amount_up_is_not_moved_off_zero():
    factors = [Factor(name="V", low=0, high=50, min_when_used=5), Factor(name="P", low=1, high=3)]
    with pytest.raises(ValueError, match="min_when_used"):
        move_doehlert(factors, onto={"V": 50, "P": 2})


def test_a_factor_without_a_range_is_refused():
    with pytest.raises(ValueError, match="continuous factors with a low and a high"):
        add_doehlert_factor(factors_of(2), Factor(name="c", type="categorical", levels=["p", "q"]))


def test_the_examples_in_the_docstrings_run():
    """The guide quotes these numbers (docs/user_guide/next_step.rst)."""
    result = doctest.testmod(designs_doehlert, report=False)
    assert result.attempted >= 4
    assert result.failed == 0
