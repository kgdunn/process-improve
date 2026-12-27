"""Tests for the augment_design() design augmentation API."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments._lm import real_names
from process_improve.experiments.augment import (
    _AUGMENT_REGISTRY,
    _AugmentContext,
    _auto_select_fold_factor,
    _compute_alpha,
    augment_design,
)
from process_improve.experiments.designs import generate_design
from process_improve.experiments.evaluate import evaluate_design
from process_improve.experiments.factor import Factor

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _full_factorial_df(k: int, names: str = "ABCDEFGHIJ") -> pd.DataFrame:
    """Create a 2^k full factorial design as a DataFrame of -1/+1 coded values."""
    n = 2**k
    cols = {}
    for i in range(k):
        cols[names[i]] = [1 if (j >> (k - 1 - i)) & 1 else -1 for j in range(n)]
    return pd.DataFrame(cols)


def _fractional_factorial_df(
    generators: list[str],
    names: str = "ABCDEFGHIJ",
) -> pd.DataFrame:
    """Create a fractional factorial design from generator strings.

    Example: generators=["D=ABC"] with names "ABCD" gives a 2^(4-1) design.
    """
    factors = [Factor(name=names[i], low=0, high=10) for i in range(len(names))]
    result = generate_design(
        factors[: len(names)],
        design_type="fractional_factorial",
        generators=generators,
        n_center_points=0,
    )
    # Extract coded design without RunOrder
    df = pd.DataFrame(result.design)
    return df.drop(columns=["RunOrder"], errors="ignore")


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


class TestDispatcher:
    """Test the augment_design dispatcher."""

    def test_unknown_type_raises(self) -> None:
        """Unknown augmentation_type raises ValueError."""
        df = _full_factorial_df(2)
        with pytest.raises(ValueError, match="Unknown augmentation_type"):
            augment_design(df, augmentation_type="nonexistent")

    def test_all_types_in_registry(self) -> None:
        """All 9 augmentation types are registered."""
        expected = {
            "foldover",
            "semifold",
            "add_center_points",
            "add_axial_points",
            "add_runs_optimal",
            "add_runs_space_filling",
            "upgrade_to_rsm",
            "add_blocks",
            "replicate",
        }
        assert set(_AUGMENT_REGISTRY.keys()) == expected

    def test_drops_runorder_column(self) -> None:
        """RunOrder column should be ignored as a factor."""
        df = _full_factorial_df(2)
        df.insert(0, "RunOrder", range(1, len(df) + 1))
        result = augment_design(df, "add_center_points", n_additional_runs=1)
        aug = pd.DataFrame(result["augmented_design"])
        assert "RunOrder" not in aug.columns
        assert set(aug.columns) == {"A", "B"}


# ---------------------------------------------------------------------------
# Add center points
# ---------------------------------------------------------------------------


class TestAddCenterPoints:
    """Test add_center_points augmentation."""

    def test_adds_correct_count(self) -> None:
        """n_additional_runs=5 adds exactly 5 rows."""
        df = _full_factorial_df(3)
        result = augment_design(df, "add_center_points", n_additional_runs=5)
        assert result["n_runs_after"] == 8 + 5

    def test_center_points_are_zeros(self) -> None:
        """New center point rows are all zeros in coded units."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_center_points", n_additional_runs=3)
        new_runs = pd.DataFrame(result["new_runs"])
        assert (new_runs == 0).all().all()

    def test_default_count(self) -> None:
        """Without n_additional_runs, defaults to 3 center points."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_center_points")
        assert result["n_runs_after"] == 4 + 3

    def test_explanation_mentions_curvature(self) -> None:
        """Explanation should mention curvature."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_center_points")
        assert "curvature" in result["explanation"].lower()

    def test_original_rows_preserved(self) -> None:
        """Original design rows should be unchanged."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_center_points", n_additional_runs=2)
        aug = pd.DataFrame(result["augmented_design"])
        original_part = aug.iloc[:4]
        pd.testing.assert_frame_equal(
            original_part.reset_index(drop=True),
            df.reset_index(drop=True).astype(float),
        )


# ---------------------------------------------------------------------------
# Replicate
# ---------------------------------------------------------------------------


class TestReplicate:
    """Test replicate augmentation."""

    def test_doubles_run_count(self) -> None:
        """Default replication (1 copy) doubles the run count."""
        df = _full_factorial_df(2)
        result = augment_design(df, "replicate")
        assert result["n_runs_after"] == 8

    def test_custom_replicate_count(self) -> None:
        """n_additional_runs=2 triples the design."""
        df = _full_factorial_df(2)
        result = augment_design(df, "replicate", n_additional_runs=2)
        assert result["n_runs_after"] == 12

    def test_rows_match_originals(self) -> None:
        """Replicated rows should match the original design."""
        df = _full_factorial_df(2)
        result = augment_design(df, "replicate")
        aug = pd.DataFrame(result["augmented_design"])
        first_half = aug.iloc[:4].reset_index(drop=True)
        second_half = aug.iloc[4:].reset_index(drop=True)
        pd.testing.assert_frame_equal(first_half, second_half)

    def test_explanation_mentions_replicate(self) -> None:
        """Explanation should mention replication."""
        df = _full_factorial_df(2)
        result = augment_design(df, "replicate")
        assert "replicate" in result["explanation"].lower()


# ---------------------------------------------------------------------------
# Foldover
# ---------------------------------------------------------------------------


class TestFoldover:
    """Test foldover augmentation."""

    def test_doubles_run_count(self) -> None:
        """Foldover doubles the number of runs."""
        df = _full_factorial_df(3)
        result = augment_design(df, "foldover")
        assert result["n_runs_after"] == 16

    def test_negated_signs(self) -> None:
        """Folded half has all signs negated."""
        df = _full_factorial_df(2)
        result = augment_design(df, "foldover")
        aug = pd.DataFrame(result["augmented_design"])
        original = aug.iloc[:4].values
        folded = aug.iloc[4:].values
        np.testing.assert_array_equal(folded, -original)

    def test_with_generators_updates_defining_relation(self) -> None:
        """Foldover with generators should update the defining relation."""
        # 2^(4-1) with D=ABC: I=ABCD (length 4, even)
        # After foldover, even-length words survive
        df = _fractional_factorial_df(["D=ABC"], names="ABCD")
        result = augment_design(df, "foldover", generators=["D=ABC"])
        # ABCD has length 4 (even) - it should survive
        assert result["defining_relation"] is not None
        assert any("ABCD" in w for w in result["defining_relation"])

    def test_res_iii_foldover_clears_odd_words(self) -> None:
        """Resolution III foldover should eliminate odd-length defining words."""
        # 2^(3-1) with C=AB: I=ABC (length 3, odd)
        df = _fractional_factorial_df(["C=AB"], names="ABC")
        result = augment_design(df, "foldover", generators=["C=AB"])
        # ABC has length 3 (odd) - should be eliminated
        explanation = result["explanation"]
        assert "eliminated" in explanation.lower() or "de-alias" in explanation.lower()

    def test_without_generators_still_works(self) -> None:
        """Foldover without generators should still produce valid augmentation."""
        df = _full_factorial_df(3)
        result = augment_design(df, "foldover")
        assert result["n_runs_after"] == 16
        assert result["defining_relation"] is None
        assert "explanation" in result

    def test_explanation_nonempty(self) -> None:
        """Explanation should never be empty."""
        df = _full_factorial_df(2)
        result = augment_design(df, "foldover")
        assert len(result["explanation"]) > 0


# ---------------------------------------------------------------------------
# Semifold
# ---------------------------------------------------------------------------


class TestSemifold:
    """Test semifold augmentation."""

    def test_adds_half_runs(self) -> None:
        """Semifold adds N/2 new runs."""
        df = _full_factorial_df(3)
        result = augment_design(df, "semifold")
        # Half of 8 rows where fold factor = -1 = 4 rows added
        assert result["n_runs_after"] == 12

    def test_explicit_fold_on(self) -> None:
        """Explicit fold_on uses specified factor."""
        df = _full_factorial_df(3)
        result = augment_design(df, "semifold", fold_on="C")
        assert result["fold_on"] == "C"

    def test_auto_selects_fold_factor(self) -> None:
        """Without fold_on, a factor is auto-selected."""
        df = _fractional_factorial_df(["C=AB"], names="ABC")
        result = augment_design(df, "semifold", generators=["C=AB"])
        assert result["fold_on"] in ["A", "B", "C"]

    def test_invalid_fold_factor_raises(self) -> None:
        """fold_on with nonexistent factor raises ValueError."""
        df = _full_factorial_df(2)
        with pytest.raises(ValueError, match="fold_on"):
            augment_design(df, "semifold", fold_on="Z")

    def test_with_generators_reports_dealiasing(self) -> None:
        """Semifold with generators should report de-aliasing."""
        df = _fractional_factorial_df(["D=ABC"], names="ABCD")
        result = augment_design(df, "semifold", generators=["D=ABC"], fold_on="A")
        assert "explanation" in result
        # Should mention fold factor
        assert "A" in result["explanation"]


class TestFoldSigns:
    """The defining words reported after a fold keep their signs (issue #966)."""

    @staticmethod
    def _assert_words_hold(result: dict) -> None:
        """Each reported word, sign included, equals the product of its columns in every run."""
        runs = pd.DataFrame(result["augmented_design"])
        for word in result["defining_relation"]:
            letters = word.removeprefix("I=")
            sign = -1 if letters.startswith("-") else 1
            product = np.prod([runs[f].to_numpy(float) for f in letters.lstrip("-")], axis=0)
            np.testing.assert_array_equal(product, sign, err_msg=word)

    @pytest.mark.parametrize(
        ("generators", "expected"),
        [
            # Box and Draper (2007), sections 5.4 and 5.5, D2: I = -124 = -135 = 236 = -1237.
            (
                ["D=-AB", "E=-AC", "F=BC", "G=-ABC"],
                ["I=-ABCG", "I=-ABEF", "I=-ACDF", "I=-ADEG", "I=BCDE", "I=BDFG", "I=CEFG"],
            ),
            # Box and Draper (2007), exercise 5.27: I = -126 = 135 = -237 = -1234.
            (
                ["D=-ABC", "E=AC", "F=-AB", "G=-BC"],
                ["I=-ABCD", "I=-ABEG", "I=ACFG", "I=ADEF", "I=-BCEF", "I=-BDFG", "I=CDEG"],
            ),
        ],
    )
    def test_foldover_keeps_word_signs(self, generators: list[str], expected: list[str]) -> None:
        """A word of even length keeps its sign through the fold-over."""
        design = _fractional_factorial_df(generators, names="ABCDEFG")
        result = augment_design(design, "foldover", generators=generators)
        assert sorted(result["defining_relation"]) == sorted(expected)
        self._assert_words_hold(result)

    def test_foldover_of_positive_generators_is_unchanged(self) -> None:
        """With only positive generators every surviving word stays positive."""
        generators = ["D=AB", "E=AC", "F=BC", "G=ABC"]
        result = augment_design(
            _fractional_factorial_df(generators, names="ABCDEFG"), "foldover", generators=generators
        )
        assert result["defining_relation"] == ["I=ABCG", "I=ABEF", "I=ACDF", "I=ADEG", "I=BCDE", "I=BDFG", "I=CEFG"]
        self._assert_words_hold(result)

    def test_semifold_keeps_word_signs(self) -> None:
        """A word without the fold factor holds with its sign in the added runs too."""
        generators = ["D=-AB", "E=-AC", "F=BC", "G=-ABC"]
        design = _fractional_factorial_df(generators, names="ABCDEFG")
        result = augment_design(design, "semifold", generators=generators, fold_on="G")
        assert result["defining_relation"] == ["I=-ABD", "I=-ACE", "I=BCF", "I=DEF", "I=-ABEF", "I=-ACDF", "I=BCDE"]
        self._assert_words_hold(result)


#: A resolution III design of seven factors in eight runs: I = ABD = ACE = BCF = ABCG and their products.
_RES_III = ["D=AB", "E=AC", "F=BC", "G=ABC"]


def _words_that_hold(runs: pd.DataFrame, names: str) -> set[str]:
    """Return every word (two or more letters) whose product of columns is constant over *runs*."""
    return {
        "".join(word)
        for size in range(2, len(names) + 1)
        for word in itertools.combinations(names, size)
        if len(np.unique(np.prod(runs[list(word)].to_numpy(float), axis=1))) == 1
    }


class TestFoldOn:
    """A fold-over on chosen factors switches their signs only (issue #1585)."""

    @pytest.mark.parametrize("fold_on", ["A", ["A", "B"], ["B", "D", "G"]])
    def test_a_word_survives_when_it_holds_an_even_number_of_the_folded_factors(self, fold_on: str | list[str]) -> None:
        """Read from the runs: the words that hold in the combined design are those with an even count of them."""
        design = _fractional_factorial_df(_RES_III, names="ABCDEFG")
        result = augment_design(design, "foldover", fold_on=fold_on, generators=_RES_III)
        folded = [fold_on] if isinstance(fold_on, str) else fold_on
        new = pd.DataFrame(result["new_runs"])
        for name in "ABCDEFG":
            sign = -1 if name in folded else 1
            np.testing.assert_array_equal(new[name], sign * design[name], err_msg=name)
        before = _words_that_hold(design, "ABCDEFG")
        after = _words_that_hold(pd.DataFrame(result["augmented_design"]), "ABCDEFG")
        assert after == {w for w in before if sum(f in w for f in folded) % 2 == 0}
        assert sorted(w.removeprefix("I=") for w in result["defining_relation"]) == sorted(after)
        assert result["fold_on"] == folded

    def test_folding_one_factor_separates_it_and_its_interactions(self) -> None:
        """A and every interaction with A are uncorrelated with the other main effects and interactions."""
        design = _fractional_factorial_df(_RES_III, names="ABCDEFG")
        runs = pd.DataFrame(augment_design(design, "foldover", fold_on="A")["augmented_design"])
        effects = {name: runs[name].to_numpy(float) for name in "ABCDEFG"}
        effects |= {f"{a}{b}": effects[a] * effects[b] for a, b in itertools.combinations("ABCDEFG", 2)}
        for with_a, other in itertools.product([e for e in effects if "A" in e], effects):
            if other != with_a:
                assert effects[with_a] @ effects[other] == 0, (with_a, other)

    def test_folding_every_factor_is_the_default(self) -> None:
        design = _fractional_factorial_df(_RES_III, names="ABCDEFG")
        named = augment_design(design, "foldover", fold_on=list("ABCDEFG"), generators=_RES_III)
        default = augment_design(design, "foldover", generators=_RES_III)
        assert named["augmented_design"] == default["augmented_design"]
        assert named["defining_relation"] == default["defining_relation"]

    @pytest.mark.parametrize(
        ("augmentation_type", "fold_on", "match"),
        [
            ("add_center_points", "A", "fold_on is for 'foldover' and 'semifold' only"),
            ("semifold", ["A", "B"], "A semifold folds on one factor"),
            ("foldover", ["A", "A"], "distinct factors"),
            ("foldover", [], "distinct factors"),
            ("foldover", ["A", "Z"], "fold_on='Z' not in factor names"),
        ],
    )
    def test_a_fold_on_that_does_not_apply_is_refused(
        self, augmentation_type: str, fold_on: list[str], match: str
    ) -> None:
        """fold_on was read by semifold alone; foldover and every other augmentation ignored it."""
        with pytest.raises(ValueError, match=match):
            augment_design(_full_factorial_df(3), augmentation_type, fold_on=fold_on)


class TestNewRunsBlock:
    """New runs in a block of their own, and what the blocks are confounded with (issue #1585)."""

    @staticmethod
    def _blocked(design: pd.DataFrame, augmentation_type: str, **kwargs: object) -> tuple[dict, pd.DataFrame]:
        result = augment_design(design, augmentation_type, new_runs_block=True, **kwargs)
        return result, pd.DataFrame(result["augmented_design"])

    @pytest.mark.parametrize(
        ("augmentation_type", "kwargs"),
        [
            ("foldover", {}),
            ("semifold", {}),
            ("replicate", {}),
            ("add_center_points", {"n_additional_runs": 2}),
            ("add_axial_points", {"alpha": "face_centered"}),
            ("add_runs_optimal", {"n_additional_runs": 4}),
            ("upgrade_to_rsm", {}),
        ],
    )
    def test_the_new_runs_are_the_next_block(self, augmentation_type: str, kwargs: dict) -> None:
        design = _full_factorial_df(3).assign(Block=[1, 1, 1, 1, 2, 2, 2, 2])
        result, runs = self._blocked(design, augmentation_type, **kwargs)
        n_new = len(result["new_runs"])
        assert runs["Block"].tolist() == [1] * 4 + [2] * 4 + [3] * n_new
        assert {run["Block"] for run in result["new_runs"]} == {3}
        assert "The new runs are block 3." in result["explanation"]

    def test_center_runs_alone_in_a_block_take_the_curvature_with_them(self) -> None:
        """The block is 1 - A**2 on every run: the curvature is the shift between the blocks."""
        with pytest.warns(UserWarning, match=r"confounded with I\(A \*\* 2\), I\(B \*\* 2\), I\(C \*\* 2\)"):
            _, runs = self._blocked(_full_factorial_df(3), "add_center_points", n_additional_runs=3)
        np.testing.assert_array_equal(runs["Block"] - 1, 1 - runs["A"] ** 2)

    def test_center_runs_beside_center_runs_already_made_are_not_confounded(self) -> None:
        design = pd.concat([_full_factorial_df(3), pd.DataFrame(np.zeros((2, 3)), columns=list("ABC"))])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result, _ = self._blocked(design, "add_center_points", n_additional_runs=3)
        assert "Correlated with the blocks, and so estimated less precisely: I(A ** 2)" in result["explanation"]

    @pytest.mark.parametrize("augmentation_type", ["replicate", "foldover"])
    def test_a_copy_or_a_full_fold_over_blocks_orthogonally(self, augmentation_type: str) -> None:
        """Every main effect and interaction column sums to zero in each block."""
        design = _fractional_factorial_df(_RES_III, names="ABCDEFG")
        result, runs = self._blocked(design, augmentation_type)
        assert "The blocks are orthogonal to every term of the interactions model." in result["explanation"]
        for a, b in itertools.combinations_with_replacement("ABCDEFG", 2):
            column = runs[a] * runs[b] if a != b else runs[a]
            assert (column.groupby(runs["Block"]).sum() == 0).all(), (a, b)

    def test_a_fold_over_block_is_confounded_with_the_words_it_breaks(self) -> None:
        """Each eliminated word changes sign exactly where the block does."""
        result, runs = self._blocked(
            _fractional_factorial_df(_RES_III, names="ABCDEFG"), "foldover", fold_on="A", generators=_RES_III
        )
        assert "the block effect is confounded with ABD, ACE, AFG, ABCG" in result["explanation"]
        for word in ("ABD", "ACE", "AFG", "ABCG"):
            product = np.prod(runs[list(word)].to_numpy(float), axis=1)
            np.testing.assert_array_equal(product, 3 - 2 * runs["Block"].to_numpy(), err_msg=word)

    def test_a_semifold_block_is_correlated_with_the_fold_factor(self) -> None:
        """The added half sets A at one level only, so A's main effect is correlated 0.50 with the block."""
        design = _fractional_factorial_df(_RES_III, names="ABCDEFG")
        result, runs = self._blocked(design, "semifold", fold_on="A")
        assert np.corrcoef(runs["A"], runs["Block"])[0, 1] == pytest.approx(0.5)
        assert "A (|r| = 0.50)" in result["explanation"]

    def test_optimal_runs_are_chosen_for_the_model_with_the_block(self) -> None:
        """With the block effect in the model, the runs chosen for it carry more information about it."""

        def log_det(runs: list[dict]) -> float:
            frame = pd.DataFrame(runs)
            a, b = frame["A"], frame["B"]
            block = (np.arange(len(frame)) >= 4).astype(float)
            x = np.column_stack([np.ones(len(frame)), a, b, a * b, a**2, b**2, block])
            return float(np.linalg.slogdet(x.T @ x)[1])

        design = _full_factorial_df(2)
        blocked, _ = self._blocked(design, "add_runs_optimal", n_additional_runs=4, target_model="quadratic")
        unblocked = augment_design(design, "add_runs_optimal", n_additional_runs=4, target_model="quadratic")
        assert log_det(blocked["augmented_design"]) > log_det(unblocked["augmented_design"]) + 0.5
        assert "chosen with a block effect in the model" in blocked["explanation"]

    def test_upgrade_to_rsm_blocks_its_stages_unless_told_not_to(self) -> None:
        design = _full_factorial_df(3)
        assert "Block" in augment_design(design, "upgrade_to_rsm")["augmented_design"][0]
        result = augment_design(design, "upgrade_to_rsm", new_runs_block=False)
        assert "Block" not in result["augmented_design"][0]
        assert "block orthogonally" not in result["explanation"]

    @pytest.mark.parametrize(
        ("augmentation_type", "factor_names", "match"),
        [("add_blocks", None, "add_blocks adds no runs"), ("replicate", ["A", "Block"], "a factor named 'Block'")],
    )
    def test_a_block_that_cannot_be_added_is_refused(
        self, augmentation_type: str, factor_names: list[str] | None, match: str
    ) -> None:
        design = _full_factorial_df(2).assign(Block=[-1, 1, 1, -1])
        with pytest.raises(ValueError, match=match):
            augment_design(design, augmentation_type, factor_names=factor_names, new_runs_block=True)

    def test_the_tool_takes_fold_on_and_new_runs_block(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        design = _fractional_factorial_df(_RES_III, names="ABCDEFG").to_dict(orient="records")
        out = execute_tool_call(
            "augment_design",
            {"existing_design": design, "augmentation_type": "foldover", "fold_on": ["A", "B"], "new_runs_block": True},
        )
        assert out["fold_on"] == ["A", "B"]
        assert {run["Block"] for run in out["new_runs"]} == {2}


@pytest.mark.parametrize("augmentation_type", ["add_runs_optimal", "add_center_points", "replicate", "add_blocks"])
@pytest.mark.parametrize("n_additional_runs", [0, -2, 1.5])
def test_non_positive_run_count_is_refused(augmentation_type: str, n_additional_runs: float) -> None:
    """add_runs_optimal with 0 or -2 added a run anyway; replicate and center points failed inside pandas or numpy."""
    with pytest.raises(ValueError, match="n_additional_runs must be a positive whole number"):
        augment_design(
            _full_factorial_df(3), augmentation_type, n_additional_runs=n_additional_runs, target_model="interactions"
        )


def test_block_count_that_is_not_a_power_of_two_is_refused() -> None:
    """Three blocks used to become four without a word; it is now refused."""
    with pytest.raises(ValueError, match="2, 4, 8"):
        augment_design(_full_factorial_df(3), "add_blocks", n_additional_runs=3)


def _two_labels_and_three() -> pd.DataFrame:
    """Return a 2 x 2 x 3 full factorial: A numeric, S of the labels s1 and s2, and M of p, q and r."""
    return pd.DataFrame([{"A": a, "S": s, "M": m} for a, s, m in itertools.product([-1, 1], ["s1", "s2"], "pqr")])


class TestCategoricalFactors:
    """A factor whose levels are labels (#1585): copied, balanced over by center runs, and swapped by a fold."""

    @staticmethod
    def _half_fraction(dtype: str = "object") -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the 2^(4-1) design D = ABC, and the same runs with D's -1 and +1 as the labels x and y."""
        coded = _full_factorial_df(3)
        coded["D"] = coded["A"] * coded["B"] * coded["C"]
        return coded, coded.assign(D=coded["D"].map({-1: "x", 1: "y"}).astype(dtype))

    @staticmethod
    def _read_as_numbers(runs: list[dict]) -> pd.DataFrame:
        """Return the runs with D's labels x and y read as -1 and +1."""
        frame = pd.DataFrame(runs)
        return frame.assign(D=frame["D"].astype(str).map({"x": -1, "y": 1}))

    def test_a_categorical_factor_is_found_without_factor_names(self) -> None:
        """It used to be refused as a column that does not look like a factor."""
        _, labelled = self._half_fraction()
        result = augment_design(labelled, "replicate")
        assert result["augmented_design"] == pd.concat([labelled] * 2, ignore_index=True).to_dict(orient="records")

    def test_a_column_that_labels_every_run_is_refused(self) -> None:
        """A label that no run repeats names the run, not a level of a factor."""
        design = _full_factorial_df(2).assign(Run=["r1", "r2", "r3", "r4"])
        with pytest.raises(ValueError, match=r"\['Run'\] do not look like factors"):
            augment_design(design, "replicate")

    @pytest.mark.parametrize("dtype", ["object", "category"])
    @pytest.mark.parametrize(
        ("augmentation_type", "fold_on"),
        [("foldover", None), ("foldover", ["A", "D"]), ("semifold", "D"), ("semifold", "A")],
    )
    def test_a_fold_swaps_a_two_level_factors_labels_where_it_switches_a_sign(
        self, dtype: str, augmentation_type: str, fold_on: str | list[str] | None
    ) -> None:
        """Read with x as -1 and y as +1, the runs, the defining relation and the aliasing are the numeric design's."""
        coded, labelled = self._half_fraction(dtype)
        numeric, labels = (
            augment_design(design, augmentation_type, fold_on=fold_on, generators=["D=ABC"])
            for design in (coded, labelled)
        )
        pd.testing.assert_frame_equal(
            self._read_as_numbers(labels["augmented_design"]), pd.DataFrame(numeric["augmented_design"])
        )
        assert labels["defining_relation"] == numeric["defining_relation"]
        alias_lines = [line for line in numeric["explanation"].splitlines() if line.startswith(("Alias", "  "))]
        assert alias_lines
        assert all(line in labels["explanation"] for line in alias_lines)

    def test_a_three_level_factor_is_not_folded_but_the_other_factors_are(self) -> None:
        """M has no sign to switch, so folding every factor is refused, and folding A leaves M as it was."""
        design = _two_labels_and_three()
        with pytest.raises(ValueError, match=r"M is categorical with 3 levels, so it has no sign to switch.*fold_on"):
            augment_design(design, "foldover")
        new_runs = pd.DataFrame(augment_design(design, "foldover", fold_on=["A", "S"])["new_runs"])
        assert new_runs.equals(design.assign(A=-design["A"], S=design["S"].map({"s1": "s2", "s2": "s1"})))

    @pytest.mark.parametrize(("n_additional_runs", "at_each_label"), [(None, 2), (6, 3)])
    def test_center_runs_are_spread_evenly_over_the_labels(
        self, n_additional_runs: int | None, at_each_label: int
    ) -> None:
        """A label has no midpoint: the numeric factors are at 0, and x and y take as many center runs each."""
        _, labelled = self._half_fraction()
        result = augment_design(labelled, "add_center_points", n_additional_runs=n_additional_runs)
        new_runs = pd.DataFrame(result["new_runs"])
        assert (new_runs[["A", "B", "C"]] == 0).all().all()
        assert new_runs["D"].value_counts().to_dict() == {"x": at_each_label, "y": at_each_label}

    def test_center_runs_take_each_setting_of_several_categorical_factors(self) -> None:
        """S and M take 6 settings together, so the fewest center runs that balance and number 3 or more is 6."""
        new_runs = pd.DataFrame(augment_design(_two_labels_and_three(), "add_center_points")["new_runs"])
        assert (new_runs["A"] == 0).all()
        assert sorted(zip(new_runs["S"], new_runs["M"], strict=True)) == sorted(itertools.product(["s1", "s2"], "pqr"))

    def test_a_center_run_count_that_cannot_be_spread_evenly_is_refused(self) -> None:
        _, labelled = self._half_fraction()
        with pytest.raises(ValueError, match=r"3 center run\(s\) cannot be spread evenly over the 2 settings"):
            augment_design(labelled, "add_center_points", n_additional_runs=3)

    def test_center_runs_need_a_numeric_factor(self) -> None:
        design = pd.DataFrame({"S": ["a", "a", "b", "b"], "T": ["c", "d", "c", "d"]})
        with pytest.raises(ValueError, match="Every factor is categorical, so there is no center to run"):
            augment_design(design, "add_center_points")

    @pytest.mark.parametrize(
        "augmentation_type", ["add_axial_points", "upgrade_to_rsm", "add_runs_optimal", "add_blocks"]
    )
    def test_augmentations_that_need_numeric_factors_refuse_a_label(self, augmentation_type: str) -> None:
        """These place runs between or beyond a factor's levels; they used to fail inside numpy or pandas."""
        _, labelled = self._half_fraction()
        with pytest.raises(ValueError, match=r"needs numeric factors, and \['D'\] are categorical.*fixed_runs"):
            augment_design(labelled, augmentation_type)

    def test_the_block_check_reads_a_two_level_factor_as_minus_and_plus_one(self) -> None:
        """A semifold on A puts A at |r| = 0.50 with the block, and A:D at 0, as for the numeric design.

        Coded 0 and 1, the A:D column would hold half of A's column and look correlated with the block too.
        """
        coded, labelled = self._half_fraction()
        numeric, labels = (
            augment_design(design, "semifold", fold_on="A", generators=["D=ABC"], new_runs_block=True)["explanation"]
            for design in (coded, labelled)
        )
        assert labels.splitlines()[-1] == numeric.splitlines()[-1]
        assert labels.endswith("Correlated with the blocks, and so estimated less precisely: A (|r| = 0.50).")

    def test_the_block_check_effects_codes_a_three_level_factor(self) -> None:
        """With M effects coded, A:M carries none of A, so only A is correlated with the block of a semifold on A."""
        explanation = augment_design(_two_labels_and_three(), "semifold", fold_on="A", new_runs_block=True)[
            "explanation"
        ]
        assert explanation.endswith("Correlated with the blocks, and so estimated less precisely: A (|r| = 0.50).")

    def test_center_runs_in_a_block_of_their_own_take_the_curvature_with_them(self) -> None:
        """As with numeric factors alone, the squares of the numeric factors are confounded with the block."""
        _, labelled = self._half_fraction()
        with pytest.warns(UserWarning, match=r"confounded with I\(A \*\* 2\), I\(B \*\* 2\), I\(C \*\* 2\) of the"):
            augment_design(labelled, "add_center_points", new_runs_block=True)


class TestFactorColumns:
    """A response carried with the design must not be augmented as a factor."""

    @staticmethod
    def _with_response() -> pd.DataFrame:
        design = _full_factorial_df(3).astype(float)
        design["y"] = [10.0, 12, 11, 15, 9, 14, 13, 16]
        return design

    def test_response_column_is_refused_by_default(self) -> None:
        """Axial runs on y and a foldover with y = -10 used to come back without a word."""
        with pytest.raises(ValueError, match=r"Column\(s\) \['y'\] do not look like factors"):
            augment_design(self._with_response(), "add_axial_points")

    @pytest.mark.parametrize("augmentation_type", ["add_axial_points", "foldover", "add_center_points"])
    def test_factor_names_keep_the_response_out(self, augmentation_type: str) -> None:
        """Naming the factors gives 2k = 6 axial runs on A, B and C, as for the design without y."""
        with_y = augment_design(self._with_response(), augmentation_type, factor_names=["A", "B", "C"])
        without_y = augment_design(_full_factorial_df(3).astype(float), augmentation_type)
        assert with_y["new_runs"] == without_y["new_runs"]
        assert set(with_y["augmented_design"][0]) == {"A", "B", "C"}

    def test_factor_held_at_one_level_is_still_a_factor(self) -> None:
        """A factor held at -1 in the first runs is within the coded range, so it is augmented, not refused."""
        design = _full_factorial_df(2).astype(float)
        design["C"] = -1.0
        result = augment_design(design, "add_runs_optimal", n_additional_runs=4, target_model="main_effects")
        assert set(result["new_runs"][0]) == {"A", "B", "C"}

    def test_unknown_factor_name_is_refused(self) -> None:
        with pytest.raises(ValueError, match="factor_names must name distinct columns"):
            augment_design(_full_factorial_df(2), "foldover", factor_names=["A", "Z"])


class TestAliasingExplanation:
    """The explanation must not call an effect independently estimable while it is still aliased."""

    @staticmethod
    def _correlation(design: list[dict], a: str, b: str) -> float:
        frame = pd.DataFrame(design)

        def column(effect: str) -> np.ndarray:
            return np.prod([frame[f].to_numpy(float) for f in effect.split(":")], axis=0)

        return float(np.corrcoef(column(a), column(b))[0, 1])

    def test_foldover_of_resolution_iii_reports_iv_and_the_surviving_chains(self) -> None:
        """2^(5-2) with D=AB, E=AC folds to I=BCDE (Montgomery sec. 8.6): resolution III -> IV.

        Main effects separate from the two-factor interactions; B:C = D:E stays aliased, which the
        explanation used to call 'now independently estimable'.
        """
        design = _fractional_factorial_df(["D=AB", "E=AC"], names="ABCDE")
        result = augment_design(design, "foldover", generators=["D=AB", "E=AC"])
        explanation = result["explanation"]
        assert result["defining_relation"] == ["I=BCDE"]
        assert result["before_metrics"]["resolution"] == 3
        assert result["after_metrics"]["resolution"] == 4
        assert "Resolution changed from III to IV." in explanation
        assert "independently estimable" not in explanation
        assert "Now uncorrelated with every effect they were aliased with: A, B, C, D, E," in explanation
        assert "Still fully aliased: B:C = D:E; B:D = C:E; B:E = C:D." in explanation
        assert abs(self._correlation(result["augmented_design"], "B:C", "D:E")) == pytest.approx(1.0)

    def test_foldover_that_removes_every_word_is_a_full_factorial(self) -> None:
        """Folding 2^(3-1) with C=AB eliminates I=ABC, leaving the full 2^3."""
        result = augment_design(_fractional_factorial_df(["C=AB"], names="ABC"), "foldover", generators=["C=AB"])
        assert result["defining_relation"] is None
        assert "the augmented design is a full factorial" in result["explanation"]

    def test_semifold_reports_partial_aliasing_not_full_resolution(self) -> None:
        """A semifold of 2^(4-1) leaves A:B and C:D correlated at |r| = 1/3 (Mee and Peralta, 2000)."""
        design = _fractional_factorial_df(["D=ABC"], names="ABCD")
        result = augment_design(design, "semifold", generators=["D=ABC"], fold_on="A")
        explanation = result["explanation"]
        assert "full resolution" not in explanation
        assert "independently estimable" not in explanation
        assert "A:B with C:D (|r| = 0.33, variance inflation 1.50)" in explanation
        assert "not a regular fraction" in explanation
        assert abs(self._correlation(result["augmented_design"], "A:B", "C:D")) == pytest.approx(1 / 3)

    def test_upgrade_to_rsm_keeps_two_factor_chains_aliased(self) -> None:
        """Axial and center runs are zero on every interaction column, so A:B = C:D survives."""
        design = _fractional_factorial_df(["D=ABC"], names="ABCD")
        with pytest.warns(UserWarning, match="supports only 12"):
            result = augment_design(design, "upgrade_to_rsm", generators=["D=ABC"])
        assert "Still fully aliased: A:B = C:D; A:C = B:D; A:D = B:C." in result["explanation"]
        assert "independently estimable" not in result["explanation"]

    def test_center_points_leave_the_resolution_unchanged(self) -> None:
        """Adding center runs changes no aliasing."""
        design = _fractional_factorial_df(["D=ABC"], names="ABCD")
        result = augment_design(design, "add_center_points", generators=["D=ABC"], n_additional_runs=3)
        assert result["after_metrics"]["resolution"] == 4
        assert "Resolution unchanged at IV." in result["explanation"]


# ---------------------------------------------------------------------------
# Add axial points
# ---------------------------------------------------------------------------


class TestAddAxialPoints:
    """Test add_axial_points augmentation."""

    def test_adds_2k_points(self) -> None:
        """Adding axial points produces 2k new rows for k factors."""
        df = _full_factorial_df(3)
        result = augment_design(df, "add_axial_points", alpha="face_centered")
        assert result["n_runs_after"] == 8 + 6  # 3 factors * 2

    def test_face_centered_alpha(self) -> None:
        """Face-centered alpha should be 1.0."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_axial_points", alpha="face_centered")
        assert result["alpha"] == pytest.approx(1.0)

    def test_rotatable_alpha(self) -> None:
        """Rotatable alpha should be n_factorial^(1/4)."""
        df = _full_factorial_df(3)  # 8 factorial runs
        result = augment_design(df, "add_axial_points", alpha="rotatable")
        expected = 8**0.25  # ~1.6818
        assert result["alpha"] == pytest.approx(expected, abs=0.01)

    def test_numeric_alpha(self) -> None:
        """Numeric alpha is used directly."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_axial_points", alpha=1.5)
        assert result["alpha"] == pytest.approx(1.5)

    def test_axial_point_structure(self) -> None:
        """Each axial point should have exactly one non-zero factor at +/-alpha."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_axial_points", alpha="face_centered")
        new_runs = pd.DataFrame(result["new_runs"])
        for _, row in new_runs.iterrows():
            nonzero = (row.abs() > 1e-10).sum()
            assert nonzero == 1, f"Axial point should have exactly 1 nonzero: {row.to_dict()}"

    def test_explanation_mentions_quadratic(self) -> None:
        """Explanation should mention quadratic effects."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_axial_points", alpha="face_centered")
        assert "quadratic" in result["explanation"].lower()

    def test_runs_all_as_far_from_the_center_do_not_support_the_quadratic(self) -> None:
        """At alpha = sqrt(k) without center runs every run is on one circle: A**2 + B**2 = 2 on each.

        The explanation claimed the quadratic model was supported here.
        """
        with pytest.warns(UserWarning, match=r"supports only 5: Intercept, I\(A \*\* 2\), I\(B \*\* 2\).*center"):
            result = augment_design(_full_factorial_df(2), "add_axial_points", alpha="rotatable")
        runs = pd.DataFrame(result["augmented_design"])
        np.testing.assert_allclose(runs["A"] ** 2 + runs["B"] ** 2, 2.0)

    def test_a_resolution_iv_cube_keeps_its_interactions_aliased(self) -> None:
        """A:B = C:D in the cube, and both are zero on every axial run."""
        design = _fractional_factorial_df(["D=ABC"], names="ABCD")
        with pytest.warns(UserWarning, match=r"A:B, A:C, A:D, B:C, B:D, C:D .*stay aliased"):
            augment_design(design, "add_axial_points", alpha="face_centered")


class TestHardLimits:
    """Axial runs stay inside the ranges of the factors whose ranges are limits of the process."""

    @pytest.mark.parametrize("augmentation_type", ["add_axial_points", "upgrade_to_rsm"])
    def test_axial_runs_sit_on_the_faces_by_default(self, augmentation_type: str) -> None:
        """Without hard limits these axial runs go out to the rotatable 1.68."""
        result = augment_design(_full_factorial_df(3), augmentation_type, hard_limits=["B"])
        assert result["alpha"] == pytest.approx(1.0)
        # upgrade_to_rsm also returns a Block column, numbered 1 and 2; only the factors are settings
        assert pd.DataFrame(result["new_runs"])[["A", "B", "C"]].abs().max().max() == pytest.approx(1.0)
        assert "the ranges of B are hard limits" in result["explanation"]

    @pytest.mark.parametrize("alpha", ["rotatable", "orthogonal", 1.2])
    def test_axial_runs_past_a_hard_limit_are_refused(self, alpha: str | float) -> None:
        with pytest.raises(ValueError, match="puts axial runs past the hard limits of B"):
            augment_design(_full_factorial_df(3), "upgrade_to_rsm", alpha=alpha, hard_limits=["B"])

    def test_an_axial_distance_inside_the_limits_is_kept(self) -> None:
        result = augment_design(_full_factorial_df(3), "add_axial_points", alpha=0.8, hard_limits=["B"])
        assert result["alpha"] == pytest.approx(0.8)
        assert "hard limits" not in result["explanation"]

    def test_a_hard_limit_on_a_column_that_is_not_a_factor_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"hard_limits names \['Z'\], which are not factors"):
            augment_design(_full_factorial_df(3), "add_axial_points", hard_limits=["Z"])

    def test_the_tool_takes_hard_limits(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        design = _full_factorial_df(2).to_dict(orient="records")
        made = execute_tool_call(
            "augment_design", {"existing_design": design, "augmentation_type": "upgrade_to_rsm", "hard_limits": ["A"]}
        )
        assert made["alpha"] == pytest.approx(1.0)
        refused = execute_tool_call(
            "augment_design",
            {"existing_design": design, "augmentation_type": "add_axial_points", "alpha": 1.5, "hard_limits": ["A"]},
        )
        assert "past the hard limits of A" in refused["error"]


# ---------------------------------------------------------------------------
# Upgrade to RSM
# ---------------------------------------------------------------------------


class TestUpgradeToRSM:
    """Test upgrade_to_rsm augmentation."""

    def test_factorial_to_ccd(self) -> None:
        """2^3 factorial should gain axial + center points."""
        df = _full_factorial_df(3)
        result = augment_design(df, "upgrade_to_rsm")
        # 8 factorial + 6 axial + some center points
        assert result["n_runs_after"] > 14

    def test_quadratic_model_estimable(self) -> None:
        """After RSM upgrade, quadratic model should be estimable."""
        df = _full_factorial_df(3)
        result = augment_design(df, "upgrade_to_rsm", alpha="face_centered")
        aug = pd.DataFrame(result["augmented_design"])
        # Should be able to evaluate with quadratic model without singularity
        metrics = evaluate_design(aug, model="quadratic", metric="d_efficiency")
        assert metrics["d_efficiency"] is not None
        assert metrics["d_efficiency"] > 0

    def test_alpha_parameter_passed(self) -> None:
        """Alpha parameter should be reflected in result."""
        df = _full_factorial_df(2)
        result = augment_design(df, "upgrade_to_rsm", alpha="face_centered")
        assert result["alpha"] == pytest.approx(1.0)

    def test_preserves_existing_center_points(self) -> None:
        """Existing center points should be preserved, not duplicated excessively."""
        df = _full_factorial_df(2)
        # Add 3 center points first
        center = pd.DataFrame({"A": [0.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0]})
        df_with_centers = pd.concat([df, center], ignore_index=True)
        result = augment_design(df_with_centers, "upgrade_to_rsm", alpha="face_centered")
        aug = pd.DataFrame(result["augmented_design"])[["A", "B"]]  # the factors, without the stages' Block
        # Count center points in augmented design
        center_mask = (aug.abs() < 1e-10).all(axis=1)
        n_centers = center_mask.sum()
        # Should have original 3 + some new, but not an unreasonable number
        assert n_centers >= 3
        assert n_centers <= 8

    def test_resolution_iv_cube_warns_that_the_quadratic_is_not_estimable(self) -> None:
        """On a 2^(4-1) IV cube A:B = C:D survives the upgrade: 15 coefficients, rank 12 (MMA sec. 7.4)."""
        design = _fractional_factorial_df(["D=ABC"], names="ABCD")
        with pytest.warns(UserWarning, match="supports only 12") as record:
            result = augment_design(design, "upgrade_to_rsm", generators=["D=ABC"])
        assert record[0].filename == __file__
        assert (result["n_coefficients"], result["n_estimable"]) == (15, 12)
        assert "A:B, A:C, A:D, B:C, B:D, C:D cannot all be estimated" in result["explanation"]
        assert "full quadratic" not in result["explanation"]

    def test_target_model_drives_the_check(self) -> None:
        """The same cube supports a main-effects model, so asking for one does not warn."""
        design = _fractional_factorial_df(["D=ABC"], names="ABCD")
        result = augment_design(design, "upgrade_to_rsm", target_model="main_effects")
        assert result["n_estimable"] == result["n_coefficients"] == 5
        assert "supports the main_effects model" in result["explanation"]

    def test_full_cube_supports_the_quadratic(self) -> None:
        """A 2^3 cube with axial and center runs estimates all 10 quadratic coefficients."""
        result = augment_design(_full_factorial_df(3), "upgrade_to_rsm")
        assert result["n_estimable"] == result["n_coefficients"] == 10

    @pytest.mark.parametrize(("existing", "added"), [(0, 5), (1, 4), (2, 3), (5, 0), (7, 0)])
    def test_centre_runs_are_topped_up_to_five(self, existing: int, added: int) -> None:
        """The total used to fall as existing centers rose: 0 -> 5 total, 1 -> 4, 2 -> 3."""
        design = pd.concat([_full_factorial_df(2), pd.DataFrame({"A": [0.0] * existing, "B": [0.0] * existing})])
        result = augment_design(design.reset_index(drop=True), "upgrade_to_rsm", alpha="face_centered")
        assert result["n_runs_after"] - result["n_runs_before"] == 4 + added

    def test_orthogonal_alpha_counts_the_new_centre_runs(self) -> None:
        """alpha='orthogonal' must make the centered squared columns orthogonal in the final design."""
        result = augment_design(_full_factorial_df(3), "upgrade_to_rsm", alpha="orthogonal")
        squares = pd.DataFrame(result["augmented_design"]).to_numpy(float) ** 2
        centred = squares - squares.mean(axis=0)
        assert centred[:, 0] @ centred[:, 1] == pytest.approx(0.0, abs=1e-9)

    def test_explanation_mentions_ccd(self) -> None:
        """Explanation should mention CCD or Central Composite."""
        df = _full_factorial_df(2)
        result = augment_design(df, "upgrade_to_rsm")
        assert "central composite" in result["explanation"].lower() or "ccd" in result["explanation"].lower()

    def test_davies_composite_design_comes_from_its_factorial(self) -> None:
        """Davies 11.72: a 2^3 completed with one center run and six axial runs at 2, trials 9 to 15 (#796)."""
        cube = pd.DataFrame(list(itertools.product([-1, 1], repeat=3)), columns=["T", "c", "t"])
        result = augment_design(cube, "upgrade_to_rsm", n_additional_runs=1, alpha=2.0)
        assert result["n_runs_after"] == 15
        runs = pd.DataFrame(result["augmented_design"])
        second = {(0, 0, 0), (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)}
        assert set(map(tuple, runs.loc[runs["Block"] == 2, ["T", "c", "t"]].to_numpy())) == second
        assert (runs["Block"] == 1).sum() == 8
        assert {run["Block"] for run in result["new_runs"]} == {2}

    @pytest.mark.parametrize(("existing", "asked"), [(0, 1), (0, 3), (2, 2)])
    def test_n_additional_runs_sets_the_second_stage_centre_runs(self, existing: int, asked: int) -> None:
        """It was ignored: the center runs were always topped up to five."""
        design = pd.concat([_full_factorial_df(2), pd.DataFrame({"A": [0.0] * existing, "B": [0.0] * existing})])
        result = augment_design(
            design.reset_index(drop=True), "upgrade_to_rsm", alpha="face_centered", n_additional_runs=asked
        )
        assert result["n_runs_after"] - result["n_runs_before"] == 4 + asked

    def test_the_stages_block_orthogonally_at_the_blocking_alpha(self) -> None:
        """A 2^2 cube with three center runs, then three more beside the axial runs: sqrt(2) (Montgomery 11.4)."""
        design = pd.concat([_full_factorial_df(2), pd.DataFrame({"A": [0.0] * 3, "B": [0.0] * 3})])
        design = design.reset_index(drop=True)
        result = augment_design(design, "upgrade_to_rsm", alpha=np.sqrt(2), n_additional_runs=3)
        assert result["orthogonal_blocking_alpha"] == pytest.approx(np.sqrt(2))
        assert "the two stages block orthogonally" in result["explanation"]
        rotatable = augment_design(design, "upgrade_to_rsm", alpha=1.5, n_additional_runs=3)
        assert "the block effect is correlated with the estimates of the squared terms" in rotatable["explanation"]

    def test_an_existing_block_column_keeps_its_labels(self) -> None:
        """Runs already in blocks 1 and 2 keep them; the second stage is block 3."""
        design = _full_factorial_df(2).assign(Block=[1, 1, 2, 2])
        result = augment_design(design, "upgrade_to_rsm", alpha="face_centered", n_additional_runs=1)
        assert [run["Block"] for run in result["augmented_design"]] == [1, 1, 2, 2, 3, 3, 3, 3, 3]


# ---------------------------------------------------------------------------
# Add runs optimal
# ---------------------------------------------------------------------------


class TestAddRunsOptimal:
    """Test add_runs_optimal augmentation."""

    def test_adds_correct_number(self) -> None:
        """Should add the requested number of runs."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_runs_optimal", n_additional_runs=3)
        assert result["n_runs_after"] == 7

    def test_requires_n_additional_runs(self) -> None:
        """Missing n_additional_runs should raise ValueError."""
        df = _full_factorial_df(2)
        with pytest.raises(ValueError, match="n_additional_runs"):
            augment_design(df, "add_runs_optimal")

    def test_existing_runs_preserved(self) -> None:
        """Original design rows should appear in the augmented design."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_runs_optimal", n_additional_runs=2)
        aug = pd.DataFrame(result["augmented_design"])
        # Check that all original rows are present
        for _, orig_row in df.iterrows():
            found = False
            for _, aug_row in aug.iterrows():
                if all(abs(orig_row[c] - aug_row[c]) < 1e-8 for c in df.columns):
                    found = True
                    break
            assert found, f"Original row {orig_row.to_dict()} not in augmented design"

    def test_augmented_design_not_singular(self) -> None:
        """Adding D-optimal runs should produce a non-singular design for target model."""
        # Start with a main-effects-only design (too few runs for interactions)
        df = pd.DataFrame({"A": [-1, 1, -1], "B": [-1, -1, 1]})
        result = augment_design(
            df,
            "add_runs_optimal",
            n_additional_runs=3,
            target_model="interactions",
        )
        aug = pd.DataFrame(result["augmented_design"])
        d_after = evaluate_design(aug, model="interactions", metric="d_efficiency")["d_efficiency"]
        assert d_after is not None
        assert d_after > 0

    @staticmethod
    def _half_fraction() -> pd.DataFrame:
        """Return the 2^(4-1) design with D = ABC, which cannot estimate a quadratic model (#637)."""
        base = pd.DataFrame(list(itertools.product([-1.0, 1.0], repeat=3)), columns=list("ABC"))
        base["D"] = base.A * base.B * base.C
        return base

    def test_screening_design_is_augmented_towards_a_quadratic_model(self) -> None:
        """The greedy search used to add 0 runs here, since every candidate scored -inf."""
        result = augment_design(
            self._half_fraction(), "add_runs_optimal", target_model="quadratic", n_additional_runs=8
        )
        assert result["n_runs_after"] == 16
        aug = pd.DataFrame(result["augmented_design"])
        pairs = [aug[a] * aug[b] for a, b in itertools.combinations("ABCD", 2)]
        x = np.column_stack([np.ones(16), aug, *pairs, aug**2])
        assert np.linalg.matrix_rank(x) == 15  # every quadratic coefficient is now estimable

    def test_too_few_runs_are_refused(self) -> None:
        """8 existing runs of rank 8 leave 7 of the 15 quadratic coefficients: 4 new runs are refused, 7 suffice."""
        with pytest.raises(ValueError, match=r"span only 8 of the 15 coefficients.*n_additional_runs=4 is too few"):
            augment_design(self._half_fraction(), "add_runs_optimal", target_model="quadratic", n_additional_runs=4)
        result = augment_design(
            self._half_fraction(), "add_runs_optimal", target_model="quadratic", n_additional_runs=7
        )
        assert result["n_runs_after"] == 15

    def test_random_state_makes_it_reproducible(self) -> None:
        def run(seed: int) -> list:
            return augment_design(
                self._half_fraction(),
                "add_runs_optimal",
                target_model="quadratic",
                n_additional_runs=8,
                random_state=seed,
            )["new_runs"]

        assert run(7) == run(7)

    def test_a_model_the_grid_cannot_support_is_refused(self) -> None:
        """One factor on a 5-level grid cannot estimate a quintic: A**5 is a combination of lower powers there."""
        df = pd.DataFrame({"A": [-1.0, 1.0]})
        quintic = "A + I(A ** 2) + I(A ** 3) + I(A ** 4) + I(A ** 5)"
        with pytest.raises(ValueError, match="cannot support"):
            augment_design(df, "add_runs_optimal", target_model=quintic, n_additional_runs=6)

    def test_custom_formula_still_works(self) -> None:
        result = augment_design(
            _full_factorial_df(2), "add_runs_optimal", target_model="A + B + A:B + I(A ** 2)", n_additional_runs=2
        )
        assert result["n_runs_after"] == 6

    @pytest.mark.slow
    def test_custom_formula_runs_can_be_polished(self) -> None:
        """Under pandas 3 patsy's model rows are read-only, and moving a run in the polish raised ValueError."""
        names = list("ABCDEFGH")
        factors = [Factor(name=n, low=-1, high=1) for n in names]
        dsd = generate_design(factors, design_type="dsd", n_center_points=5).design[names]
        model = "A + B + D + G + H + A:B + I(D ** 2) + I(H ** 2) + A:D + A:G + A:H + B:D + B:G + B:H + D:G + D:H + G:H"
        result = augment_design(dsd, "add_runs_optimal", target_model=model, n_additional_runs=6, random_state=0)
        assert result["n_runs_after"] == 27


# ---------------------------------------------------------------------------
# Add blocks
# ---------------------------------------------------------------------------


class TestAddBlocks:
    """Test add_blocks augmentation."""

    def test_two_blocks(self) -> None:
        """Default should assign 2 blocks."""
        df = _full_factorial_df(3)
        result = augment_design(df, "add_blocks")
        aug = pd.DataFrame(result["augmented_design"])
        assert "Block" in aug.columns
        assert set(aug["Block"].unique()) == {1, 2}

    def test_balanced_block_sizes(self) -> None:
        """Blocks should have equal sizes for a 2^k design split into 2."""
        df = _full_factorial_df(3)
        result = augment_design(df, "add_blocks")
        aug = pd.DataFrame(result["augmented_design"])
        block_sizes = aug["Block"].value_counts()
        assert block_sizes.max() == block_sizes.min()

    def test_confounded_interaction_reported(self) -> None:
        """Explanation should report which interaction is confounded."""
        df = _full_factorial_df(3)
        result = augment_design(df, "add_blocks")
        assert "confounded_with" in result
        assert len(result["confounded_with"]) > 0

    def test_invalid_n_blocks_raises(self) -> None:
        """Number of blocks < 2 should raise ValueError."""
        df = _full_factorial_df(3)
        with pytest.raises(ValueError, match="at least 2"):
            augment_design(df, "add_blocks", n_additional_runs=1)

    def test_four_blocks(self) -> None:
        """4 blocks: two generators and their product, three contrasts, none of them a main effect."""
        df = _full_factorial_df(4)  # 16 runs
        result = augment_design(df, "add_blocks", n_additional_runs=4)
        aug = pd.DataFrame(result["augmented_design"])
        assert len(aug["Block"].unique()) == 4
        assert len(result["confounded_with"]) == 3
        assert all(len(word) >= 2 for word in result["confounded_with"])


# ---------------------------------------------------------------------------
# Explainer
# ---------------------------------------------------------------------------


class TestExplainer:
    """Test the 'what changed' explanation output."""

    def test_before_after_metrics_present(self) -> None:
        """Result should include before_metrics and after_metrics."""
        df = _full_factorial_df(2)
        result = augment_design(df, "add_center_points", n_additional_runs=3)
        assert "before_metrics" in result
        assert "after_metrics" in result

    def test_explanation_nonempty(self) -> None:
        """Explanation should never be empty for any augmentation type."""
        df = _full_factorial_df(3)
        for aug_type in ["add_center_points", "replicate", "foldover", "add_axial_points"]:
            kwargs = {}
            if aug_type == "add_axial_points":
                kwargs["alpha"] = "face_centered"
            result = augment_design(df, aug_type, **kwargs)
            assert len(result["explanation"]) > 0, f"Explanation empty for {aug_type}"

    def test_run_count_in_explanation(self) -> None:
        """Explanation should mention the run count change."""
        df = _full_factorial_df(2)
        result = augment_design(df, "replicate")
        assert "4" in result["explanation"]
        assert "8" in result["explanation"]


# ---------------------------------------------------------------------------
# Alpha computation
# ---------------------------------------------------------------------------


class TestAlphaComputation:
    """Test the _compute_alpha helper."""

    def test_numeric_passthrough(self) -> None:
        """Numeric alpha is returned as-is."""
        df = _full_factorial_df(2)
        assert _compute_alpha(df, ["A", "B"], 2.0) == pytest.approx(2.0)

    def test_face_centered(self) -> None:
        """Face-centered alpha is 1.0."""
        df = _full_factorial_df(2)
        assert _compute_alpha(df, ["A", "B"], "face_centered") == pytest.approx(1.0)

    def test_rotatable_with_center_points(self) -> None:
        """Rotatable alpha should exclude center points from factorial count."""
        df = _full_factorial_df(2)
        center = pd.DataFrame({"A": [0.0, 0.0], "B": [0.0, 0.0]})
        df_with_centers = pd.concat([df, center], ignore_index=True)
        # Should still use n_factorial=4, not 6
        alpha = _compute_alpha(df_with_centers, ["A", "B"], "rotatable")
        expected = 4**0.25  # ~1.414
        assert alpha == pytest.approx(expected, abs=0.01)

    def test_unknown_alpha_raises(self) -> None:
        """Unknown alpha string should raise ValueError."""
        df = _full_factorial_df(2)
        with pytest.raises(ValueError, match="Unknown alpha"):
            _compute_alpha(df, ["A", "B"], "invalid_alpha")


# ---------------------------------------------------------------------------
# Auto fold-factor selection
# ---------------------------------------------------------------------------


class TestAutoSelectFoldFactor:
    """Test the _auto_select_fold_factor helper."""

    def test_selects_factor_in_short_words(self) -> None:
        """Should select a factor that appears in the shortest defining words."""
        ctx = _AugmentContext(
            existing_design=pd.DataFrame(),
            factor_names=["A", "B", "C"],
            augmentation_type="semifold",
            target_model=None,
            n_additional_runs=None,
            fold_on=None,
            alpha=None,
            generators=["C=AB"],  # I=ABC (length 3)
        )
        result = _auto_select_fold_factor(ctx)
        # All factors appear in ABC, so any is valid
        assert result in ["A", "B", "C"]

    def test_no_generators_returns_first(self) -> None:
        """Without generators, returns the first factor."""
        ctx = _AugmentContext(
            existing_design=pd.DataFrame(),
            factor_names=["X", "Y", "Z"],
            augmentation_type="semifold",
            target_model=None,
            n_additional_runs=None,
            fold_on=None,
            alpha=None,
            generators=None,
        )
        assert _auto_select_fold_factor(ctx) == "X"


# ---------------------------------------------------------------------------
# Tool spec wrapper
# ---------------------------------------------------------------------------


class TestToolSpec:
    """Test the LLM tool spec wrapper."""

    def test_basic_round_trip(self) -> None:
        """Tool wrapper returns JSON-serializable output."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "augment_design",
            {
                "existing_design": [
                    {"A": -1, "B": -1},
                    {"A": 1, "B": -1},
                    {"A": -1, "B": 1},
                    {"A": 1, "B": 1},
                ],
                "augmentation_type": "add_center_points",
                "n_additional_runs": 2,
            },
        )
        assert "error" not in result
        assert "augmented_design" in result
        assert result["n_runs_after"] == 6

    def test_foldover_via_tool(self) -> None:
        """Foldover works through the tool wrapper."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "augment_design",
            {
                "existing_design": [
                    {"A": -1, "B": -1, "C": -1},
                    {"A": 1, "B": -1, "C": -1},
                    {"A": -1, "B": 1, "C": -1},
                    {"A": 1, "B": 1, "C": 1},
                ],
                "augmentation_type": "foldover",
            },
        )
        assert "error" not in result
        assert result["n_runs_after"] == 8

    def test_error_handling(self) -> None:
        """Bad augmentation_type is rejected by the pydantic Literal."""
        import pytest

        from process_improve.tool_safety import ToolInputInvalidError
        from process_improve.tool_spec import execute_tool_call

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call(
                "augment_design",
                {"existing_design": [{"A": -1}, {"A": 1}], "augmentation_type": "nonexistent"},
            )


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestIntegration:
    """Integration tests: generate_design -> augment_design -> evaluate_design."""

    def test_generate_then_foldover(self) -> None:
        """Generate a fractional factorial, fold it over, evaluate."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C", "D"]]
        design_result = generate_design(
            factors,
            design_type="fractional_factorial",
            generators=["D=ABC"],
            n_center_points=0,
        )
        df = pd.DataFrame(design_result.design).drop(columns=["RunOrder"])
        result = augment_design(df, "foldover", generators=["D=ABC"])
        aug = pd.DataFrame(result["augmented_design"])
        assert len(aug) == 16
        # Should be evaluable with main effects model
        metrics = evaluate_design(aug, model="main_effects", metric="d_efficiency")
        assert metrics["d_efficiency"] is not None

    def test_generate_then_upgrade_to_rsm(self) -> None:
        """Generate factorial, upgrade to RSM, evaluate quadratic."""
        factors = [Factor(name=n, low=0, high=10) for n in ["A", "B", "C"]]
        design_result = generate_design(
            factors,
            design_type="full_factorial",
            n_center_points=0,
        )
        df = pd.DataFrame(design_result.design).drop(columns=["RunOrder"])
        result = augment_design(df, "upgrade_to_rsm", alpha="face_centered")
        aug = pd.DataFrame(result["augmented_design"])
        # Should support quadratic model
        metrics = evaluate_design(aug, model="quadratic", metric="d_efficiency")
        assert metrics["d_efficiency"] is not None
        assert metrics["d_efficiency"] > 0

    def test_augment_chain(self) -> None:
        """Chain multiple augmentations: add center points then replicate."""
        df = _full_factorial_df(2)
        r1 = augment_design(df, "add_center_points", n_additional_runs=3)
        aug1 = pd.DataFrame(r1["augmented_design"])
        r2 = augment_design(aug1, "replicate")
        assert r2["n_runs_after"] == 14  # (4 + 3) * 2


@pytest.mark.parametrize(
    ("augmentation_type", "options"),
    [
        pytest.param("add_runs_optimal", {"n_additional_runs": 6, "target_model": "quadratic"}, id="optimal-quadratic"),
        pytest.param(
            "add_runs_optimal", {"n_additional_runs": 6, "target_model": "{0} + B + {0}:B + I({0} ** 2)"}, id="formula"
        ),
        pytest.param("upgrade_to_rsm", {}, id="upgrade-to-rsm"),
    ],
)
def test_a_factor_named_i_is_augmented_as_the_same_factor_named_otherwise(
    augmentation_type: str, options: dict
) -> None:
    """A factor named I hides patsy's I() in every square term; the runs are chosen under a stand-in, named I (#986)."""

    def augmented(name: str) -> dict:
        model = options.get("target_model")
        chosen = {**options, **({"target_model": model.format(name)} if model else {})}
        design = _full_factorial_df(3).set_axis([name, "B", "C"], axis=1)
        return augment_design(design, augmentation_type, random_state=1, **chosen)

    named_i, named_x = augmented("I"), augmented("X")
    assert named_i == real_names(named_x, {"I": "X"})  # X read as I wherever it stands as a name
    assert all("I" in run for run in named_i["new_runs"])
