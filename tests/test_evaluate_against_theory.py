"""What ``evaluate_design`` says of a design, against what theory or numpy says of it.

Each expected answer here is worked in the test (a rank, a correlation, a dense sample of the region)
or is what the theory of the design gives; none is recorded from the package.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import Factor, compare_designs, evaluate_design, generate_design
from process_improve.experiments.compare import MEASURES
from process_improve.experiments.design_bias import integrated_bias
from process_improve.experiments.evaluate import _center_of_symmetry, _term_degree

ALIASING = ["clear_effects", "alias_structure", "confounding"]


def _factors(k: int) -> list[Factor]:
    return [Factor(name=name, low=-1, high=1) for name in "ABCDEFGHJKL"[:k]]


def _runs(design) -> pd.DataFrame:
    """Return a generated design as its coded runs alone, without what the generator recorded."""
    return pd.DataFrame(design.design)[list(design.factor_names)].astype(float)


def _factorial(k: int) -> pd.DataFrame:
    return pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=k)), columns=list("ABCDEFGH"[:k]))


def _plackett_burman_12() -> pd.DataFrame:
    """Return the 12-run design of Plackett and Burman (1946): their first row turned, and a row of -1."""
    row = np.array([1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1], dtype=float)
    return pd.DataFrame(np.vstack([[np.roll(row, i) for i in range(11)], -np.ones(11)]), columns=list("ABCDEFGHJKL"))


def _clear(design, **options) -> list[str]:
    found = evaluate_design(design, model="main_effects", metric="clear_effects", **options)["clear_effects"]
    return found["main_effects"] + found["two_factor_interactions"]


def _not_combinations_of_the_others(runs: pd.DataFrame) -> list[str]:
    """Return the effects whose column raises the rank of the intercept and every other effect's column."""
    columns = {name: runs[name].to_numpy() for name in runs}
    columns |= {f"{a}:{b}": (runs[a] * runs[b]).to_numpy() for a, b in itertools.combinations(runs, 2)}
    names, matrix = list(columns), np.column_stack([np.ones(len(runs)), *columns.values()])
    rank = np.linalg.matrix_rank(matrix)
    return [n for j, n in enumerate(names, 1) if np.linalg.matrix_rank(np.delete(matrix, j, axis=1)) < rank]


class TestClearEffectsOfAnyDesign:
    """EX6-01: an effect called clear is determined by the model of every main effect and interaction."""

    def test_no_effect_of_a_saturated_plackett_burman_design_is_clear(self) -> None:
        """Each main effect is correlated 1/3 with the 45 interactions of the others: 66 effects from 12 runs."""
        runs = _plackett_burman_12()
        np.testing.assert_allclose(runs.T @ runs, 12 * np.eye(11))
        assert _clear(runs) == []

    @pytest.mark.parametrize("k", [4, 5, 6, 7, 8])
    def test_a_definitive_screening_design_has_clear_main_effects_only(self, k: int) -> None:
        """Its main effects are orthogonal to every second-order term; its interactions are partly aliased."""
        assert _clear(generate_design(_factors(k), "dsd", random_state=1)) == list("ABCDEFGH"[:k])

    @pytest.mark.parametrize("lost", range(8))
    def test_every_effect_of_a_factorial_with_one_run_lost_is_clear(self, lost: int) -> None:
        """Seven runs determine the intercept, three main effects and three interactions."""
        assert _clear(_factorial(3).drop(index=lost)) == ["A", "B", "C", "A:B", "A:C", "B:C"]

    @pytest.mark.parametrize(
        ("k", "generators"),
        [
            (3, ["C=AB"]),
            (5, ["D=AB", "E=AC"]),
            (7, ["D=AB", "E=AC", "F=BC", "G=ABC"]),
            (6, ["D=AB", "E=AC", "F=-BC"]),
            (4, ["D=ABC"]),
            (6, ["E=ABC", "F=BCD"]),
            (7, ["F=ABCD", "G=ABDE"]),
            (5, ["E=ABCD"]),
            (8, ["G=ABCD", "H=ABEF"]),
        ],
    )
    def test_a_regular_fraction_answers_as_its_defining_relation_does(self, k: int, generators: list[str]) -> None:
        """Wu and Hamada's definition, worked from the words, whether or not the runs come with their generators."""
        words = [frozenset(g.replace("=", "").replace("-", "")) for g in generators]
        relation = set(words)
        for _ in words:
            relation |= {a ^ b for a, b in itertools.product(relation, words) if a != b}
        effects = [frozenset(e) for order in (1, 2) for e in itertools.combinations("ABCDEFGH"[:k], order)]
        expected = [":".join(sorted(e)) for e in effects if all(len(e ^ word) >= 3 for word in relation)]
        design = generate_design(_factors(k), "fractional_factorial", generators=generators, n_center_points=0)
        assert _clear(design) == expected
        assert _clear(_runs(design)) == expected

    @pytest.mark.parametrize("seed", range(12))
    def test_random_designs_agree_with_numpys_rank(self, seed: int) -> None:
        """Clear effects are the ones that raise the rank, and never more than N - 1 of them."""
        rng = np.random.default_rng(seed)
        n, k = int(rng.integers(6, 17)), int(rng.integers(3, 7))
        runs = pd.DataFrame(rng.choice([-1.0, 0.0, 1.0], size=(n, k)), columns=list("ABCDEF"[:k]))
        clear = _clear(runs)
        assert clear == _not_combinations_of_the_others(runs)
        assert len(clear) <= n - 1

    @pytest.mark.parametrize("seed", [0, 12])
    def test_an_effect_left_out_by_the_threshold_alone_is_named(self, seed: int) -> None:
        """Twelve random runs of four factors determine all ten effects, some with a variance inflated 100 times."""
        runs = pd.DataFrame(np.random.default_rng(seed).uniform(-1, 1, size=(12, 4)), columns=list("ABCD"))
        centered = runs - (runs.min() + runs.max()) / 2
        assert len(_not_combinations_of_the_others(centered)) == 10
        columns = {name: centered[name].to_numpy() for name in runs}
        columns |= {f"{a}:{b}": (centered[a] * centered[b]).to_numpy() for a, b in itertools.combinations(runs, 2)}
        above = []
        for name, column in columns.items():
            others = np.column_stack([np.ones(12), *[other for key, other in columns.items() if key != name]])
            left = column - others @ np.linalg.lstsq(others, column, rcond=None)[0]
            if np.sum(left**2) < (1 - 0.995**2) * np.sum((column - column.mean()) ** 2):
                above.append(name)
        assert 0 < len(above) < 10
        found = evaluate_design(runs, model="main_effects", metric=["clear_effects", "alias_structure"])
        assert set(_clear(runs)) == set(columns) - set(above)
        assert f"although the runs determine them: {', '.join(above)}. " in found["notes"]["clear_effects"]
        assert "although" not in found["notes"]["alias_structure"]

    def test_an_effect_that_only_rounding_separates_is_not_clear(self) -> None:
        """Proportions written to three digits add to 0.999 or 1: no analysis separates the components."""
        blends = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5), (0.333, 0.333, 0.333)]
        runs = pd.DataFrame(blends, columns=list("ABC"), dtype=float)
        assert not {"A", "B", "C"} & set(_clear(runs))

    @pytest.mark.parametrize("coding", [None, "effect", "orthogonal", "treatment"])
    def test_label_factors_are_judged_the_same_in_every_coding(self, coding: str | None) -> None:
        full = pd.DataFrame(list(itertools.product("abc", "xy", [-1.0, 1.0])), columns=["T", "U", "V"])
        assert _clear(full, categorical_coding=coding) == ["T", "U", "V", "T:U", "T:V", "U:V"]
        assert evaluate_design(full, metric="confounding", categorical_coding=coding)["notes"] == {
            "confounding": "No confounding detected."
        }
        # Three labels and two factors tied to them: V is a contrast of T's labels in these runs.
        tied = full.assign(V=np.where(full["T"] == "c", 1.0, -1.0)).drop_duplicates()
        assert not {"T", "V"} & set(_clear(tied, categorical_coding=coding))

    def test_a_label_factor_that_never_changes_has_no_effect(self) -> None:
        assert _clear(_factorial(2).assign(C="x")) == ["A", "B", "A:B"]


def _resolution_iv() -> pd.DataFrame:
    return _factorial(3).assign(D=lambda d: d.A * d.B * d.C)


def _central_composite() -> pd.DataFrame:
    axial = pd.DataFrame(np.vstack([2 * np.eye(3), -2 * np.eye(3), np.zeros((2, 3))]), columns=list("ABC"))
    return pd.concat([_factorial(3), axial], ignore_index=True)


@pytest.mark.filterwarnings("ignore:evaluate_design expects factor settings in coded units")
class TestTheUnitsOfTheSettingsDoNotCount:
    """EX6-01: an effect belongs to coded factors, so the origin and the units of the settings change no answer."""

    DESIGNS: ClassVar = {
        "full factorial": (lambda: _factorial(3), ["A", "B", "C", "A:B", "A:C", "B:C"], []),
        "one run lost": (lambda: _factorial(3).iloc[1:], ["A", "B", "C", "A:B", "A:C", "B:C"], []),
        "resolution IV": (_resolution_iv, list("ABCD"), ["AB = CD", "AC = BD", "AD = BC"]),
        "Plackett-Burman": (_plackett_burman_12, [], []),
        "central composite": (_central_composite, ["A", "B", "C", "A:B", "A:C", "B:C"], []),
    }

    @pytest.mark.parametrize("levels", [(-1, 1), (0, 1), (0.8, 1.0), (150, 170), (-1e-6, 1e-6)])
    @pytest.mark.parametrize("design", DESIGNS)
    def test_every_pair_of_levels_gives_the_answer_of_the_coded_design(
        self, design: str, levels: tuple[float, float]
    ) -> None:
        make, clear, chains = self.DESIGNS[design]
        low, high = levels
        names = dict(zip("ABCDEFGHJKL", ["Temp", "Press", *"CDEFGHJKL"], strict=True))
        coded = make().rename(columns=names)
        settings = (low + high) / 2 + (high - low) / 2 * coded
        found = evaluate_design(settings, model="main_effects", metric=ALIASING, max_alias_order=2)
        expected = evaluate_design(coded, model="main_effects", metric=ALIASING, max_alias_order=2)
        assert found == expected
        named = [":".join(names[letter] for letter in effect.split(":")) for effect in clear]
        assert [*found["clear_effects"]["main_effects"], *found["clear_effects"]["two_factor_interactions"]] == named
        assert len(found["alias_structure"]) == len(chains)
        if chains:
            assert found["alias_structure"][0] == "Temp:Press = C:D"

    def test_the_aliases_of_a_half_fraction_in_actual_units(self) -> None:
        found = evaluate_design(160 + 10 * _resolution_iv(), model="main_effects", metric="alias_structure")
        assert found["alias_structure"] == ["A = BCD", "B = ACD", "C = ABD", "D = ABC", "AB = CD", "AC = BD", "AD = BC"]

    @pytest.mark.parametrize(("center", "unit"), [(0.0, 1.0), (160.0, 10.0), (0.3, 0.1)])
    @pytest.mark.parametrize("change", ["no run lost", "axial run lost", "run added"])
    def test_a_run_lost_or_added_does_not_move_the_center(self, change: str, center: float, unit: float) -> None:
        """The cube of a composite design keeps AB = CD: judged by numpy in the coded units it was made in."""
        axial = 8**0.25 * np.vstack([np.eye(4), -np.eye(4)])
        added = {
            "no run lost": np.vstack([axial, np.zeros((3, 4))]),
            "axial run lost": np.vstack([axial[1:], np.zeros((3, 4))]),
            "run added": np.array([[1.5, 0.0, 0.0, 0.0]]),
        }[change]
        coded = pd.concat([_resolution_iv(), pd.DataFrame(added, columns=list("ABCD"))], ignore_index=True)
        assert np.corrcoef(coded["A"] * coded["B"], coded["C"] * coded["D"])[0, 1] == pytest.approx(1.0)
        runs = center + unit * coded
        found = evaluate_design(runs, model="main_effects", metric=ALIASING, max_alias_order=2)
        assert found["alias_structure"] == ["AB = CD", "AC = BD", "AD = BC"]
        assert _clear(runs) == _not_combinations_of_the_others(coded) == list("ABCD")

    @pytest.mark.parametrize(("center", "unit"), [(0.0, 1.0), (160.0, 10.0)])
    @pytest.mark.parametrize("lost", [False, True])
    def test_an_axial_run_lost_leaves_an_interaction_confounded_with_the_blocks(
        self, lost: bool, center: float, unit: float
    ) -> None:
        """A:B sets the two blocks of the cube, and the axial runs are a third: one value of A:B in each."""
        axial = pd.DataFrame(8**0.25 * np.vstack([np.eye(3), -np.eye(3)]), columns=list("ABC"))
        coded = pd.concat([_factorial(3), axial.iloc[int(lost) :], pd.DataFrame(np.zeros((3, 3)), columns=list("ABC"))])
        block = np.where(coded["A"] * coded["B"] > 0, 1, 2)
        block[8:] = 3
        assert (coded["A"] * coded["B"]).groupby(block).nunique().tolist() == [1, 1, 1]
        runs = (center + unit * coded).assign(Block=block)
        found = evaluate_design(runs, model="main_effects", metric=["clear_effects", "alias_structure"])
        assert found["clear_effects"]["confounded_with_blocks"] == ["A:B"]
        assert "A:B" not in found["clear_effects"]["two_factor_interactions"]
        assert found["alias_structure"] == ["AB = Block"]

    @staticmethod
    def _center_by_counting(settings: pd.Series) -> float:
        """Count, for the middle of every pair of settings, the runs whose mirror image is a setting too."""
        distinct = settings.unique()
        middle = (settings.min() + settings.max()) / 2
        centers = {(a + b) / 2 for a in distinct for b in distinct}
        return min(centers, key=lambda c: (-sum((2 * c - s) in distinct for s in settings), abs(c - middle)))

    @pytest.mark.parametrize("some", [[0, 4, 8, 12, 17, 22], [0, 12, 13, 14, 18, 20]])
    def test_levels_with_no_center_of_symmetry(self, some: list[int]) -> None:
        """Levels 0, 1, 10: the rank of the columns about the setting that the docstring names as the origin."""
        full = pd.DataFrame(list(itertools.product([0.0, 1.0, 10.0], repeat=3)), columns=list("ABC"))
        assert [self._center_by_counting(full[name]) for name in full] == [5.0] * 3  # a tie: the middle of the range
        assert _clear(full) == ["A", "B", "C", "A:B", "A:C", "B:C"]
        runs = full.iloc[some]
        clear = _clear(runs)
        assert clear == _not_combinations_of_the_others(runs - [self._center_by_counting(runs[n]) for n in runs])
        assert len(clear) < 6

    def test_the_center_does_not_depend_on_the_direction_of_a_factor(self) -> None:
        """Two centers as good and as far from the middle, one on each side: the middle is taken."""
        settings = np.array([0.0, 1, 1, 2, 2, 8, 8, 9, 9, 10])
        assert _center_of_symmetry(settings) == pytest.approx(5.0)
        lopsided = np.array([0.0, 3, 3, 4, 4, 5, 5, 16])
        assert _center_of_symmetry(-lopsided) == pytest.approx(-_center_of_symmetry(lopsided)) == pytest.approx(-4.0)
        sided = np.array([0.0, 2, 2, 2, 8, 8, 8, 10.5, 1, 1, 9.5, 9.5])
        assert _center_of_symmetry(-sided) == pytest.approx(-_center_of_symmetry(sided))

    def test_a_factor_of_very_many_settings_takes_the_middle_of_its_range(self) -> None:
        settings = np.linspace(0, 1, 2001) ** 2
        assert _center_of_symmetry(settings) == 0.5

    def test_settings_that_differ_by_rounding_mirror_each_other(self) -> None:
        """0.1 + 0.2 is not 0.3 in floating point, and is one setting with it."""
        settings = np.array([0.1 + 0.2, 0.3, 0.1, 0.1, 0.2, 0.2, 0.9])
        assert _center_of_symmetry(settings) == pytest.approx(0.2)

    @pytest.mark.parametrize("levels", [(-1, 1), (0, 1), (150, 170)])
    def test_the_effects_lost_to_the_blocks_are_the_same(self, levels: tuple[float, float]) -> None:
        """A:B:C sets the blocks of the 2^3 and A:B those of the second: no corner is taken for a center run."""
        low, high = levels
        coded = pd.concat([_factorial(3), pd.DataFrame(np.zeros((2, 3)), columns=list("ABC"))], ignore_index=True)
        block = np.where(coded["A"] * coded["B"] > 0, 1, 2)
        block[-2:] = [1, 2]
        runs = ((low + high) / 2 + (high - low) / 2 * coded).assign(Block=block)
        found = evaluate_design(runs, model="main_effects", metric=["clear_effects", "alias_structure"])
        assert found["clear_effects"]["confounded_with_blocks"] == ["A:B"]
        assert found["alias_structure"] == ["AB = Block"]


class TestPartialAliasesAreNamed:
    """EX6-01: the full aliases stay what they are, and the result says when there are partial ones."""

    @pytest.mark.parametrize("design", ["plackett_burman", "dsd", "one run lost"])
    def test_the_note_counts_the_pairs_and_gives_the_largest_correlation(self, design: str) -> None:
        runs = {
            "plackett_burman": _plackett_burman_12,
            "dsd": lambda: _runs(generate_design(_factors(6), "dsd", random_state=1)),
            "one run lost": lambda: _factorial(3).iloc[1:],
        }[design]()
        columns = [runs[name] for name in runs] + [runs[a] * runs[b] for a, b in itertools.combinations(runs, 2)]
        r = np.abs(np.corrcoef(np.array(columns)))[np.triu_indices(len(columns), 1)]
        found = evaluate_design(runs, model="main_effects", metric=ALIASING)
        assert (found["alias_structure"], found["confounding"]) == ([], [])
        for metric in ALIASING:
            note = found["notes"][metric]
            assert note.startswith(f"{np.sum(r > 1e-8)} of the {r.size} pairs of main effects and two-factor ")
            assert f"|r| up to {r.max():.3g}." in note
            assert "alias_matrix" in note
            assert "column_correlation" in note
        assert "No confounding detected" not in str(found)

    def test_a_design_with_full_and_partial_aliases_lists_the_first_and_notes_the_second(self) -> None:
        """A half fraction with a run lost: A and BC are still one column, and no longer orthogonal to B."""
        half = _factorial(2).assign(C=lambda d: d.A * d.B)
        found = evaluate_design(pd.concat([half, half.iloc[1:]]), model="main_effects", metric=ALIASING)
        assert found["alias_structure"] == ["A = BC", "B = AC", "C = AB"]
        assert found["confounding"][0] == {"effect": "A", "confounded_with": ["BC"]}
        assert all("partly aliased" in found["notes"][metric] for metric in ALIASING)

    @pytest.mark.parametrize("declared", ["by its region", "by its model", "by its proportions"])
    def test_the_components_of_a_mixture_stay_proportions(self, declared: str) -> None:
        """The largest correlation is that of the proportions and their products, and no coded design is spoken of."""
        design = generate_design([Factor(name=n, type="mixture") for n in "xyz"], "mixture", random_state=1)
        runs = _runs(design)
        columns = [runs[name] for name in runs] + [runs[a] * runs[b] for a, b in itertools.combinations(runs, 2)]
        r = np.abs(np.corrcoef(np.array(columns)))[np.triu_indices(6, 1)]
        given, model = {
            "by its region": (design, None),
            "by its model": (runs, "scheffe_quadratic"),
            "by its proportions": (runs, "x + y + z - 1"),
        }[declared]
        found = evaluate_design(given, model=model, metric=ALIASING)
        assert found["clear_effects"]["main_effects"] == []
        for metric in ALIASING:
            note = found["notes"][metric]
            assert f"|r| up to {r.max():.3g}, as the components of a mixture add to 1." in note
            assert "coded" not in note
            assert "main-effects model" not in note

    @pytest.mark.parametrize("design_type", ["full_factorial", "ccd", "box_behnken"])
    def test_a_design_of_orthogonal_effects_has_no_such_note(self, design_type: str) -> None:
        found = evaluate_design(_runs(generate_design(_factors(4), design_type)), model="quadratic", metric=ALIASING)
        assert found["notes"] == {"confounding": "No confounding detected."}


class TestAModelTheDesignCannotFit:
    """EX6-05: no measure of such a model is a number that reads as good."""

    MEASURES = ("condition_number", "scaled_condition_number", "e_optimality", "e_efficiency", "d_efficiency")

    @staticmethod
    def _quadratic(runs: pd.DataFrame) -> np.ndarray:
        a, b = runs["A"], runs["B"]
        return np.column_stack([np.ones(len(runs)), a, b, a * b, a**2, b**2])

    @pytest.mark.parametrize("copies", [1, 3])
    def test_every_measure_is_none_with_the_rank_deficient_note(self, copies: int) -> None:
        """A 2^2 has 4 runs for 6 terms; three copies have 12 runs, and still rank 4."""
        runs = pd.concat([_factorial(2)] * copies, ignore_index=True)
        assert np.linalg.matrix_rank(self._quadratic(runs)) == 4
        metrics = ["condition_number", "scaled_condition_number", "e_optimality", "d_efficiency", "information_matrix"]
        found = evaluate_design(runs, model="quadratic", metric=metrics)
        assert [found[measure] for measure in self.MEASURES[:4]] == [None] * 4
        assert {found["notes"][metric] for metric in metrics[:4]} == {found["notes"]["d_efficiency"]}
        assert found["information_matrix"]["e_criterion"] == 0.0

    @pytest.mark.parametrize("gap", [1e-3, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12])
    def test_nearly_collinear_columns_give_a_number_or_none_and_no_bare_error(self, gap: float) -> None:
        """C is A but for the gap. X keeps its rank long after X'X has lost it, near a condition number of 1e8."""
        runs = pd.DataFrame({"A": [-1.0, -1, 1, 1, 0, 0, 0], "B": [-1.0, 1, -1, 1, 0, 0, 0]})
        runs["C"] = runs["A"] + gap * np.array([1, -2, 3, 1, -1, 2, 0.5])
        x = np.column_stack([np.ones(7), runs])
        metrics = ["condition_number", "scaled_condition_number", "d_efficiency", "vif", "screening_power"]
        found = evaluate_design(runs, model="main_effects", metric=[*metrics, "e_optimality", "clear_effects"])
        assert found["condition_number"] == pytest.approx(np.linalg.cond(x), rel=1e-3)
        assert found["scaled_condition_number"] == pytest.approx(
            np.linalg.cond(x / np.linalg.norm(x, axis=0)), rel=1e-3
        )
        if gap >= 1e-6:
            left = runs["C"] - x[:, :3] @ np.linalg.lstsq(x[:, :3], runs["C"], rcond=None)[0]
            assert found["vif"]["C"] == pytest.approx(
                np.sum((runs["C"] - runs["C"].mean()) ** 2) / np.sum(left**2), 0.01
            )
            assert found["e_optimality"] > 0
        if gap <= 1e-9:
            for metric in ("d_efficiency", "vif", "e_optimality"):
                assert found[metric] is None
                assert np.linalg.matrix_rank(x) == 4
                assert "so nearly collinear that no digit is left" in found["notes"][metric]

    @pytest.mark.parametrize("copies", [1, 3])
    def test_a_square_at_two_levels_has_no_correlation(self, copies: int) -> None:
        """Both squares are 1 in every run, so numpy has no correlation for them: 0.0 and 1.0 were rounding."""
        runs = pd.concat([_factorial(2)] * copies, ignore_index=True)
        assert np.ptp(runs["A"] ** 2) == np.ptp(runs["B"] ** 2) == 0
        found = evaluate_design(runs, model="quadratic", metric=["correlation", "column_correlation"])
        partial, plain = found["correlation"], found["column_correlation"]
        assert (partial["max_abs_r"], partial["mean_abs_r"], partial["by_pair"]) == (None, None, {})
        assert sum(value is None for row in partial["matrix"] for value in row) == 8
        for metric in ("correlation", "column_correlation"):
            assert "I(A ** 2), I(B ** 2)" in found["notes"][metric]
        # A, B and A:B do vary, and are orthogonal.
        assert plain["max_abs_r"] == plain["max_abs_r_main_effects"] == 0.0
        assert plain["constant_terms"] == ["I(A ** 2)", "I(B ** 2)"]

    @pytest.mark.parametrize("design", ["2^(3-1)", "Plackett-Burman"])
    def test_an_interaction_that_the_main_effects_reproduce_has_no_correlation(self, design: str) -> None:
        """Nothing is left of the interactions once the main effects are taken out: 0.87 and 0.90 were rounding."""
        runs = _factorial(2).assign(C=lambda d: d.A * d.B) if design == "2^(3-1)" else _plackett_burman_12()
        base = np.column_stack([np.ones(len(runs)), runs])
        pairs = np.column_stack([runs[a] * runs[b] for a, b in itertools.combinations(runs, 2)])
        left = pairs - base @ np.linalg.lstsq(base, pairs, rcond=None)[0]
        assert np.abs(left).max() < 1e-12
        found = evaluate_design(runs, model="interactions", metric="correlation")
        assert found["correlation"]["max_abs_r"] is None
        assert "A:B" in found["notes"]["correlation"]

    def test_the_pairs_that_have_a_correlation_keep_it(self) -> None:
        """A at two levels and B at three, in seven runs: A's square is left out, and the other pair is numpy's."""
        full = pd.DataFrame(list(itertools.product([-1.0, 1.0], [-1.0, 0.0, 1.0])), columns=["A", "B"])
        runs = pd.concat([full.iloc[:5], full.iloc[:2]], ignore_index=True)
        a, b = runs["A"].to_numpy(), runs["B"].to_numpy()
        base, second = np.column_stack([np.ones(7), a, b]), np.column_stack([a * b, b**2])
        left = second - base @ np.linalg.lstsq(base, second, rcond=None)[0]
        expected = abs(np.corrcoef(left, rowvar=False)[0, 1])
        found = evaluate_design(runs, model="quadratic", metric="correlation")
        assert found["correlation"]["max_abs_r"] == pytest.approx(expected)
        assert found["correlation"]["mean_abs_r"] == pytest.approx(expected)
        assert found["notes"]["correlation"].startswith("No correlation is given for I(A ** 2):")

    def test_a_model_of_terms_that_never_vary_has_no_largest_correlation(self) -> None:
        runs = pd.DataFrame({"A": np.ones(4), "B": np.ones(4)})
        found = evaluate_design(runs, model="main_effects", metric="column_correlation")["column_correlation"]
        assert [found[key] for key in ("max_abs_r", "max_abs_r_main_effects", "max_abs_r_model_and_alias")] == [
            None
        ] * 3

    def test_every_metric_read_from_the_variances_has_the_note(self) -> None:
        metrics = ["a_optimality", "average_prediction_variance", "g_efficiency", "fds", "prediction_variance", "vif"]
        metrics += ["alias_matrix", "estimate_correlation", "estimation_efficiency", "power", "replicates_for_power"]
        found = evaluate_design(_factorial(2), model="quadratic", metric=metrics, effect_size=1.0)
        assert [found[metric] for metric in metrics] == [None] * len(metrics)
        assert {found["notes"][m] for m in metrics} == {"Design is rank-deficient for the specified model."}

    def test_a_model_the_design_fits_has_numpys_numbers(self) -> None:
        runs = pd.DataFrame(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)), columns=["A", "B"])
        x = self._quadratic(runs)
        found = evaluate_design(
            runs, model="quadratic", metric=["condition_number", "scaled_condition_number", "e_optimality"]
        )
        singular = np.linalg.svd(x, compute_uv=False)
        unit = np.linalg.svd(x / np.linalg.norm(x, axis=0), compute_uv=False)
        assert found["condition_number"] == pytest.approx(singular[0] / singular[-1])
        assert found["scaled_condition_number"] == pytest.approx(unit[0] / unit[-1])
        assert found["e_optimality"] == pytest.approx(singular[-1] ** 2)


class TestVifOfRunsThatShareRandomEffects:
    """EX6-03: the VIF is the collinearity of the columns, under random effects too."""

    @staticmethod
    def _split_plot(balanced: bool) -> pd.DataFrame:
        """Return four whole plots of four runs, W set once for each; or the same with three runs lost."""
        runs = pd.DataFrame(
            [(plot, w, a, b) for plot, w in enumerate([-1.0, -1.0, 1.0, 1.0]) for a in (-1.0, 1) for b in (-1.0, 1)],
            columns=["WholePlot", "W", "A", "B"],
        )
        return runs if balanced else runs.drop(index=[0, 5, 6])

    @staticmethod
    def _variance_over_that_of_an_orthogonal_column(runs: pd.DataFrame, ratio: float) -> dict[str, float]:
        """Whiten the runs by the Cholesky factor of V, then regress each column on the others by least squares.

        The constant alone stands for the column being orthogonal to the other effects.
        """
        same_plot = runs["WholePlot"].to_numpy()[:, None] == runs["WholePlot"].to_numpy()[None, :]
        whiten = np.linalg.inv(np.linalg.cholesky(np.eye(len(runs)) + ratio * same_plot))
        x = {name: whiten @ runs[name].to_numpy() for name in "WAB"}
        x |= {f"{a}:{b}": whiten @ (runs[a] * runs[b]).to_numpy() for a, b in itertools.combinations("WAB", 2)}
        constant = whiten @ np.ones(len(runs))

        def left_over(column: np.ndarray, others: list[np.ndarray]) -> float:
            basis = np.column_stack(others)
            return float(np.sum((column - basis @ np.linalg.lstsq(basis, column, rcond=None)[0]) ** 2))

        return {
            name: left_over(column, [constant])
            / left_over(column, [constant, *[other for key, other in x.items() if key != name]])
            for name, column in x.items()
        }

    def test_an_orthogonal_split_plot_design_has_no_collinearity(self) -> None:
        """It was 1 + 4 eta for W, the cost of setting W once for each whole plot."""
        for ratio in (0.0, 1.0, 5.0):
            found = evaluate_design(
                self._split_plot(True), model="interactions", metric="vif", random_effects={"WholePlot": ratio}
            )
            assert found["vif"] == pytest.approx(dict.fromkeys(["W", "A", "B", "W:A", "W:B", "A:B"], 1.0))

    @pytest.mark.parametrize("ratio", [0.3, 1.0, 8.0])
    def test_the_vif_is_the_ratio_of_two_generalized_least_squares_variances(self, ratio: float) -> None:
        runs = self._split_plot(False)
        found = evaluate_design(runs, model="interactions", metric="vif", random_effects={"WholePlot": ratio})
        expected = self._variance_over_that_of_an_orthogonal_column(runs, ratio)
        assert found["vif"] == pytest.approx(expected, rel=1e-9)
        assert max(expected.values()) > 1.05

    def test_the_cost_of_the_whole_plots_stays_in_the_estimation_efficiency(self) -> None:
        """Var(W) is (sigma_wp^2 + sigma^2 / 4) / 4 = 0.3125 with equal variances, and 1/16 for A."""
        found = evaluate_design(
            self._split_plot(True),
            model="main_effects",
            metric="estimation_efficiency",
            random_effects={"WholePlot": 1.0},
        )["estimation_efficiency"]
        assert found["W"]["relative_standard_error"] == pytest.approx(np.sqrt(0.3125))
        assert found["A"]["relative_standard_error"] == pytest.approx(np.sqrt(1 / 16))


class TestTheOrderOfATerm:
    """EX6-11: a term's order is the sum of its factors' exponents, and the second-order metrics hold order two only."""

    MODEL = "A + B + C + A:B + I(A ** 2) + I(A * C) + I(A ** 3) + I(A ** 2):B + A:B:C + T + T:A"
    SECOND_ORDER = ("A:B", "I(A ** 2)", "I(A * C)", "T[O.1]:A", "T[O.2]:A")

    @staticmethod
    def _runs() -> pd.DataFrame:
        rng = np.random.default_rng(3)
        runs = pd.DataFrame(rng.uniform(-1, 1, size=(60, 3)), columns=list("ABC"))
        return runs.assign(T=np.tile(["p", "q", "r"], 20))

    def test_the_second_order_metrics_leave_out_the_cubic_terms(self) -> None:
        found = evaluate_design(self._runs(), model=self.MODEL, metric=["correlation", "estimate_correlation"])
        assert set(found["correlation"]["terms"]) == set(self.SECOND_ORDER)
        assert set(found["estimate_correlation"]["terms"]) == set(self.SECOND_ORDER)
        for metric in ("correlation", "estimate_correlation"):
            note = found["notes"][metric]
            assert note.startswith("Only second-order terms are compared; beyond second order: ")
            assert all(term in note for term in ("I(A ** 3)", "I(A ** 2):B", "A:B:C"))

    def test_a_model_with_one_second_order_term_names_the_cubic_ones_too(self) -> None:
        metrics = ["correlation", "estimate_correlation"]
        found = evaluate_design(self._runs(), model="A + B + A:B + I(A ** 3)", metric=metrics)
        assert all(found["notes"][m].endswith("beyond second order: I(A ** 3).") for m in metrics)
        assert "notes" not in evaluate_design(self._runs(), model="A + B + A:B + I(A ** 2)", metric=metrics)

    def test_a_cubic_term_beside_a_quadratic_model_changes_no_correlation_of_its_terms(self) -> None:
        """Each second-order column less its regression on the constant and main effects, whatever else is fitted."""
        runs = self._runs().drop(columns="T")
        quadratic = "A + B + C + A:B + A:C + I(A ** 2) + I(B ** 2)"
        base = np.column_stack([np.ones(len(runs)), runs])
        a, b, c = (runs[name].to_numpy() for name in "ABC")
        second = {"A:B": a * b, "A:C": a * c, "I(A ** 2)": a**2, "I(B ** 2)": b**2}
        for model in (quadratic, f"{quadratic} + I(A ** 3) + I(A ** 2):B"):
            found = evaluate_design(runs, model=model, metric="correlation")["correlation"]
            assert set(found["terms"]) == set(second)
            columns = np.column_stack([second[term] for term in found["terms"]])
            left = columns - base @ np.linalg.lstsq(base, columns, rcond=None)[0]
            np.testing.assert_allclose(found["matrix"], np.corrcoef(left, rowvar=False), atol=1e-12)

    def test_a_term_too_deep_to_read_is_refused_in_words(self) -> None:
        """Each sign is a level of the expression: the reading of the order runs out of stack and says so."""
        with pytest.raises(ValueError, match="recursion limit"):
            evaluate_design(self._runs(), model=f"A + B + I({'A+' * 900}B)", metric="correlation")

    def test_the_degree_read_from_the_terms_sets_the_exact_average(self) -> None:
        """Over the simplex of three components E[x_i x_j] = (1 + (i == j)) / 12, so the average is a trace."""
        design = generate_design([Factor(name=n, type="mixture") for n in "xyz"], "mixture", random_state=1)
        x = _runs(design).to_numpy()
        expected = np.trace(np.linalg.inv(x.T @ x) @ ((np.ones((3, 3)) + np.eye(3)) / 12))
        found = evaluate_design(
            design, model="scheffe_linear", metric="average_prediction_variance", integration="exact"
        )
        assert found["average_prediction_variance"] == pytest.approx(expected)
        # A factor whose code is not known may be no polynomial.
        assert _term_degree(SimpleNamespace(factors=[object()]), {"x"}) is None

    def test_a_term_that_is_no_polynomial_counts_its_factors(self) -> None:
        """I(A ** 0.5) bends one factor, and C(T, Treatment('A')) is one label factor, whatever its label is called."""
        runs = self._runs().assign(A=lambda d: d["A"].abs(), T=np.tile(["A", "q", "r"], 20))
        model = "I(A ** 0.5) + I(B / (2 + A)) + C(T, Treatment('A')) + A:B"
        found = evaluate_design(runs, model=model, metric=["correlation", "column_correlation"])
        assert set(found["correlation"]["terms"]) == {"A:B", "I(B / (2 + A))"}

    def test_a_curved_term_of_one_factor_is_a_main_effect_of_the_alias_matrix(self) -> None:
        """The largest bias over the rows of A, B and the reciprocal, each regressed on by numpy."""
        runs = self._runs()[["A", "B"]]
        a, b = runs["A"].to_numpy(), runs["B"].to_numpy()
        x = np.column_stack([np.ones(len(runs)), a, b, 1 / (a + 3)])
        weights = np.linalg.lstsq(x, a * b, rcond=None)[0]
        found = evaluate_design(runs, model="A + B + I(1 / (A + 3))", metric="alias_matrix")["alias_matrix"]
        assert found["max_abs_main_effect_rows"] == pytest.approx(np.abs(weights[1:]).max())


def test_each_correlation_of_second_order_terms_is_the_one_its_text_names() -> None:
    """EX6-07: compare_designs gives the plain correlation, and evaluate_design's correlation the partial one."""
    runs = _plackett_burman_12()[list("ABCD")]
    pairs = np.column_stack([runs[a] * runs[b] for a, b in itertools.combinations("ABCD", 2)])
    base = np.column_stack([np.ones(12), runs])
    left = pairs - base @ np.linalg.lstsq(base, pairs, rcond=None)[0]
    plain, partial = (
        np.abs(np.corrcoef(columns, rowvar=False))[np.triu_indices(6, 1)].max() for columns in (pairs, left)
    )
    assert partial > plain + 0.05

    compared = compare_designs({"PB": runs}, model="main_effects")
    found = evaluate_design(runs, model="interactions", metric=["correlation", "column_correlation"])
    assert next(iter(compared.values.values()))["max_r"] == pytest.approx(plain)
    assert found["column_correlation"]["max_abs_r"] == pytest.approx(plain)
    assert found["correlation"]["max_abs_r"] == pytest.approx(partial)
    (measure,) = (m for m in MEASURES if m.key == "max_r")
    assert "plain correlation" in measure.description


class TestTheMaximumOverTheBall:
    """EX6-04: over the ball of radius sqrt(k) the largest prediction variance is at no point exceeded."""

    @staticmethod
    def _second_order(x: np.ndarray) -> np.ndarray:
        pairs = [x[:, i] * x[:, j] for i, j in itertools.combinations(range(x.shape[1]), 2)]
        return np.column_stack([np.ones(len(x)), x, x**2, *pairs])

    def _largest_of_a_dense_sample(self, runs: pd.DataFrame) -> float:
        """Return the largest variance at 200,000 points of the ball and 200,000 of its surface, by numpy alone."""
        k = runs.shape[1]
        directions = np.random.default_rng(99).normal(size=(200_000, k))
        surface = directions / np.linalg.norm(directions, axis=1, keepdims=True) * np.sqrt(k)
        inside = surface * np.random.default_rng(98).uniform(size=(200_000, 1)) ** (1 / k)
        x = self._second_order(runs.to_numpy())
        rows = self._second_order(np.vstack([surface, inside]))
        return float(np.max(np.sum(rows @ np.linalg.inv(x.T @ x) * rows, axis=1)))

    @pytest.mark.parametrize(("design_type", "k"), [("box_behnken", 3), ("ccd", 5), ("dsd", 3)])
    def test_no_point_of_the_ball_has_a_larger_prediction_variance(self, design_type: str, k: int) -> None:
        design = generate_design(_factors(k), design_type, random_state=1)
        dense = self._largest_of_a_dense_sample(_runs(design))
        options = {"model": "quadratic", "metric": "g_efficiency", "region": "spherical", "n_samples": 20_000}
        climbed = evaluate_design(design, max_search="optimize", **options)
        n, p = len(design.design), 1 + 2 * k + k * (k - 1) // 2
        assert climbed["max_prediction_variance"] >= dense * (1 - 1e-9)
        assert climbed["max_prediction_variance"] == pytest.approx(dense, rel=0.02)
        assert climbed["g_efficiency"] == pytest.approx(100 * p / (n * climbed["max_prediction_variance"]))
        # The default takes its largest value from a sample that holds the surface: close, and never above.
        sampled = evaluate_design(design, **options)["max_prediction_variance"]
        assert dense * 0.98 < sampled <= climbed["max_prediction_variance"] * (1 + 1e-9)

    def test_the_default_falls_short_by_more_with_fewer_samples_and_fds_follows_it(self) -> None:
        """A face-centred design in six factors: the search finds the maximum, and the default stays below it."""
        design = generate_design(_factors(6), "ccd", alpha="face_centered", random_state=1)
        options = {"model": "quadratic", "region": "spherical"}
        climbed = evaluate_design(design, metric="g_efficiency", max_search="optimize", n_samples=2000, **options)
        gaps = []
        for n_samples in (1000, 50_000):
            found = evaluate_design(design, metric=["g_efficiency", "fds"], n_samples=n_samples, **options)
            assert found["fds"]["max_prediction_variance"] == found["max_prediction_variance"]
            gaps.append(1 - found["max_prediction_variance"] / climbed["max_prediction_variance"])
        assert gaps[0] > gaps[1] > 0

    def test_a_box_behnken_design_in_three_factors_by_hand(self) -> None:
        """On the axes the points (sqrt(3), 0, 0) are farther out than any run; the variance there is a lower bound."""
        runs = _runs(generate_design(_factors(3), "box_behnken", n_center_points=3, random_state=1))
        x = self._second_order(runs.to_numpy())
        axis = self._second_order(np.array([[np.sqrt(3), 0.0, 0.0]]))[0]
        at_the_axis = axis @ np.linalg.inv(x.T @ x) @ axis
        found = evaluate_design(
            runs, model="quadratic", metric="g_efficiency", region="spherical", max_search="optimize", n_samples=50
        )
        assert found["max_prediction_variance"] >= at_the_axis * (1 - 1e-9)

    def test_the_average_over_the_ball_does_not_see_the_surface_points(self) -> None:
        """The average is over the uniform sample alone: a straight line has 1/N + (sum x^2) / N, E[r^2] = k^2/(k+2)."""
        runs = _factorial(3)
        found = evaluate_design(
            runs, model="main_effects", metric=["average_prediction_variance", "fds"], region="spherical"
        )
        assert found["average_prediction_variance"] == pytest.approx((1 + 9 / 5) / 8, rel=5e-3)
        assert found["fds"]["max_prediction_variance"] == pytest.approx((1 + 3) / 8)

    def test_a_label_factor_keeps_its_labels_while_the_others_climb(self) -> None:
        """T is a -1/+1 factor of its own, orthogonal to the rest: the maximum is that of the ball, plus 1/N."""
        ball = _runs(generate_design(_factors(3), "box_behnken", n_center_points=3, random_state=1))
        both = pd.concat([ball.assign(T="p"), ball.assign(T="q")], ignore_index=True)
        model = "A + B + C + A:B + A:C + B:C + I(A ** 2) + I(B ** 2) + I(C ** 2)"
        options = {"metric": "g_efficiency", "region": "spherical", "max_search": "optimize", "n_samples": 5000}
        alone = evaluate_design(ball, model=model, **options)["max_prediction_variance"]
        found = evaluate_design(both, model=f"{model} + T", **options)["max_prediction_variance"]
        assert found == pytest.approx(alone / 2 + 1 / 30, rel=1e-8)

    def test_a_region_the_search_does_not_climb_in_says_so(self) -> None:
        design = generate_design([Factor(name=n, type="mixture") for n in "xyz"], "mixture", random_state=1)
        found = evaluate_design(design, metric="g_efficiency", max_search="optimize", n_samples=500)
        assert "climbs inside the cuboidal and the spherical region only" in found["notes"]["g_efficiency"]
        assert "notes" not in evaluate_design(design, metric="g_efficiency", n_samples=500)


def test_each_spherical_region_gives_its_radius_and_averages_over_it() -> None:
    """EX6-08: a straight line in a 2^3 has the scaled variance 1 + r^2, and E[r^2] = R^2 k / (k + 2) in a ball."""
    runs = _factorial(3)
    found = evaluate_design(
        runs, model="main_effects", metric="average_prediction_variance", region="spherical", random_state=5
    )
    assert "radius sqrt(3) = 1.732" in found["notes"]["region"]
    assert 8 * found["average_prediction_variance"] == pytest.approx(1 + 3 * 3 / 5, rel=5e-3)
    bias = integrated_bias(runs, degree=1, true_degree=2, region="spherical")
    assert "radius 1 " in bias["region"]
    assert bias["variance"] == pytest.approx(1 + 3 / 5)
    assert "cube" in integrated_bias(runs, region="cuboidal")["region"]
    # A metric that is not taken over the region says nothing of it, and nor does the cube.
    assert "notes" not in evaluate_design(runs, model="main_effects", metric="d_efficiency", region="spherical")
    assert "notes" not in evaluate_design(runs, model="main_effects", metric="g_efficiency")


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("held", [5.0, [0.1 + 0.2, 0.3] * 4], ids=["exactly", "to rounding"])
def test_a_factor_that_does_not_vary_is_not_coded_and_takes_the_main_effects_with_it(held: float | list[float]) -> None:
    """Its interaction with a factor is that factor times a constant, so no main effect is clear."""
    runs = pd.DataFrame(list(itertools.product((-1.0, 1.0), repeat=2)) * 2, columns=["A", "B"]).assign(C=held)
    clear = evaluate_design(runs, metric="clear_effects")["clear_effects"]
    assert clear == {"main_effects": [], "two_factor_interactions": ["A:B"]}
