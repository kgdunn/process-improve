"""Tests for mixture-of-mixtures designs: components in groups, each group held to a fixed total.

No published design or table is reproduced here: every number is checked against the
definition of the crossed model (the product of one Scheffé model per group), against
the Kronecker product of the groups' own model matrices, or against a fine lattice.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import (
    Constraint,
    DesignRegion,
    Factor,
    analyze_experiment,
    evaluate_design,
    generate_design,
    optimize_responses,
)
from process_improve.experiments import designs_mixture_of_mixtures as mom
from process_improve.experiments.designs_constrained import ConstrainedOptions
from process_improve.experiments.designs_mixture import _simplex_lattice
from process_improve.experiments.designs_mixture_constrained import scheffe_matrix
from process_improve.experiments.designs_mixture_of_mixtures import (
    blending_products,
    component_groups,
    crossed_scheffe_model,
    group_totals,
    mixture_of_mixtures_design,
    names_crossed_model,
)
from process_improve.experiments.factor import Response
from process_improve.experiments.strategy.engine import _compute_strategy_id
from process_improve.experiments.strategy.models import DOEProblemSpec
from process_improve.tool_spec import execute_tool_call

FAT = ["butter", "palm", "shea"]
SUGAR = ["sucrose", "glucose"]
NAMES = FAT + SUGAR
#: The fat phase is 40% of the formulation, so the sugar phase is the other 60%.
TOTALS = {"fat": 0.4, "sugar": 0.6}
FAT_TOTAL = "0.4 <= butter + palm + shea <= 0.4"
MODEL = "scheffe_quadratic * scheffe_linear"
MODEL_FORMULA = "-1 + (butter + palm + shea + butter:palm + butter:shea + palm:shea):(sucrose + glucose)"


def _components(**changes: dict) -> list[Factor]:
    """Three fats and two sugars, each in its group; ``changes`` gives extra fields by component name."""
    grouped = [(name, "fat") for name in FAT] + [(name, "sugar") for name in SUGAR]
    return [Factor(name=name, type="mixture", group=group, **changes.get(name, {})) for name, group in grouped]


def _group(prefix: str, q: int) -> list[Factor]:
    return [Factor(name=f"{prefix}{i + 1}", type="mixture", group=prefix.upper()) for i in range(q)]


def _columns(blends: np.ndarray, names: list[str] = NAMES) -> dict[str, np.ndarray]:
    return {name: blends[:, j] for j, name in enumerate(names)}


def _lattice_product(sizes: list[int], degrees: list[int], totals: list[float]) -> np.ndarray:
    """Every combination of the blends of one ``{q, m}`` simplex lattice per group, each scaled to its total."""
    lattices = [total * _simplex_lattice(q, m) for q, m, total in zip(sizes, degrees, totals, strict=True)]
    return np.array([np.concatenate(blends) for blends in itertools.product(*lattices)])


def _region_blends(n: int, seed: int = 0) -> np.ndarray:
    """Random blends of the fat and sugar region: each group uniform on its own simplex."""
    rng = np.random.default_rng(seed)
    return np.hstack([0.4 * rng.dirichlet(np.ones(3), size=n), 0.6 * rng.dirichlet(np.ones(2), size=n)])


def _blends(result: object) -> np.ndarray:
    return result.design_actual[NAMES].to_numpy(dtype=float)


class TestFactorGroup:
    def test_a_component_names_its_group(self) -> None:
        assert Factor(name="butter", type="mixture", group="fat").group == "fat"
        assert Factor(name="butter", type="mixture").group is None

    @pytest.mark.parametrize(
        "fields",
        [{"low": 0, "high": 1, "group": "fat"}, {"type": "categorical", "levels": ["a", "b"], "group": "fat"}],
    )
    def test_only_a_mixture_component_has_a_group(self, fields: dict) -> None:
        with pytest.raises(ValueError, match="'group' names the major component a mixture component is part of"):
            Factor(name="T", **fields)

    def test_a_group_has_a_name(self) -> None:
        with pytest.raises(ValueError, match="'group' names the major component"):
            Factor(name="butter", type="mixture", group="  ")

    def test_the_groups_keep_the_order_they_first_appear_in(self) -> None:
        mixed = [
            Factor(name="sucrose", type="mixture", group="sugar"),
            Factor(name="butter", type="mixture", group="fat"),
            Factor(name="glucose", type="mixture", group="sugar"),
            Factor(name="water", type="mixture"),
        ]
        assert component_groups(mixed) == {"sugar": ["sucrose", "glucose"], "fat": ["butter"]}
        assert list(component_groups(mixed)) == ["sugar", "fat"]

    def test_a_region_stores_the_group_and_reads_it_back(self) -> None:
        stored = DesignRegion(_components(), [FAT_TOTAL]).to_dict()
        assert [spec["group"] for spec in stored["factors"]] == ["fat", "fat", "fat", "sugar", "sugar"]
        assert component_groups(DesignRegion.from_dict(stored).factors) == {"fat": FAT, "sugar": SUGAR}

    def test_a_region_without_groups_is_stored_as_before(self) -> None:
        stored = DesignRegion([Factor(name=name, type="mixture") for name in NAMES]).to_dict()
        assert all("group" not in spec for spec in stored["factors"])

    def test_a_strategy_keeps_its_id_and_a_group_changes_it(self) -> None:
        """``0315d9f13440`` is this strategy's ID from before a factor could name a group."""
        plain = [Factor(name=name, type="mixture") for name in NAMES]
        responses = [Response(name="y", goal="maximize")]
        assert _compute_strategy_id(DOEProblemSpec(factors=plain, responses=responses)) == "0315d9f13440"
        assert _compute_strategy_id(DOEProblemSpec(factors=_components(), responses=responses)) != "0315d9f13440"


class TestCrossedModel:
    @pytest.mark.parametrize(
        ("model_type", "n_terms"),
        [
            ("scheffe_linear * scheffe_linear", 3 * 2),
            ("scheffe_quadratic * scheffe_linear", 6 * 2),
            ("scheffe_quadratic * scheffe_quadratic", 6 * 3),
            ("scheffe_special_cubic * scheffe_quadratic", 7 * 3),
            ("scheffe_cubic * scheffe_quadratic", 10 * 3),
        ],
    )
    def test_the_terms_are_the_product_of_the_groups_terms(self, model_type: str, n_terms: int) -> None:
        model = crossed_scheffe_model(_components(), model_type)
        assert model.n_parameters == n_terms
        assert model.name == model_type

    def test_every_term_of_one_group_multiplies_every_term_of_the_other(self) -> None:
        formula = crossed_scheffe_model(_components(), MODEL).formula_rhs()
        fat_terms = ["butter", "palm", "shea", "butter:palm", "butter:shea", "palm:shea"]
        assert formula == "-1 + " + " + ".join(f"{fat}:{sugar}" for fat in fat_terms for sugar in SUGAR)

    def test_the_other_names_of_a_scheffe_model_are_read(self) -> None:
        assert crossed_scheffe_model(_components(), "quadratic*main_effects").name == MODEL

    @pytest.mark.parametrize(
        ("sizes", "degrees", "models"),
        [
            ([3, 2], [1, 1], "scheffe_linear * scheffe_linear"),
            ([3, 2], [2, 1], "scheffe_quadratic * scheffe_linear"),
            ([3, 3], [2, 2], "scheffe_quadratic * scheffe_quadratic"),
            ([3, 2], [3, 2], "scheffe_cubic * scheffe_quadratic"),
            ([3, 3, 2], [2, 2, 1], "scheffe_quadratic * scheffe_quadratic * scheffe_linear"),
            ([4, 3, 3], [3, 2, 2], "scheffe_cubic * scheffe_quadratic * scheffe_quadratic"),
        ],
    )
    def test_the_lattices_product_has_the_kronecker_product_as_its_model_matrix(
        self, sizes: list[int], degrees: list[int], models: str
    ) -> None:
        """One run per term, and the matrix is the Kronecker product of the groups' own, so it has an inverse."""
        totals = [0.5, 0.3, 0.2][: len(sizes)] if len(sizes) == 3 else [0.4, 0.6]
        factors = [f for prefix, q in zip("abc", sizes, strict=False) for f in _group(prefix, q)]
        names = [f.name for f in factors]
        blends = _lattice_product(sizes, degrees, totals)
        assert blends.sum(axis=1) == pytest.approx(1.0)
        model = crossed_scheffe_model(factors, models)
        matrix = model.matrix(_columns(blends, names))
        own = [
            scheffe_matrix(total * _simplex_lattice(q, m), part.strip())
            for q, m, total, part in zip(sizes, degrees, totals, models.split("*"), strict=True)
        ]
        kronecker = own[0]
        for block in own[1:]:
            kronecker = np.kron(kronecker, block)
        assert matrix.shape == (model.n_parameters, model.n_parameters)
        assert matrix == pytest.approx(kronecker, abs=1e-15)
        assert np.linalg.matrix_rank(matrix) == model.n_parameters

    def test_the_products_of_one_component_per_group_sum_to_the_product_of_the_totals(self) -> None:
        """So the crossed model holds the intercept, and takes none."""
        blends = _region_blends(200)
        products = blending_products(_components())
        assert products == [f"{fat}:{sugar}" for fat in FAT for sugar in SUGAR]
        model = crossed_scheffe_model(_components(), "scheffe_linear * scheffe_linear")
        assert model.formula_rhs() == "-1 + " + " + ".join(products)
        assert model.matrix(_columns(blends)).sum(axis=1) == pytest.approx(0.4 * 0.6, abs=1e-15)

    def test_the_model_spans_the_products_of_the_groups_polynomials(self) -> None:
        """A quadratic in the fats times a linear function of the sugars is fitted exactly; a sugar square is not."""
        blends = _region_blends(300)
        matrix = crossed_scheffe_model(_components(), MODEL).matrix(_columns(blends))
        rng = np.random.default_rng(1)
        fats, sugars = blends[:, :3], blends[:, 3:]
        quadratic = rng.normal(size=10) @ np.vstack(
            [
                np.ones(len(blends)),
                fats.T,
                (fats**2).T,
                fats[:, 0] * fats[:, 1],
                fats[:, 0] * fats[:, 2],
                fats[:, 1] * fats[:, 2],
            ]
        )
        linear = rng.normal(size=3) @ np.vstack([np.ones(len(blends)), sugars.T])

        def misfit(response: np.ndarray) -> float:
            fitted = matrix @ np.linalg.lstsq(matrix, response, rcond=None)[0]
            return float(np.abs(fitted - response).max())

        assert misfit(quadratic * linear) < 1e-12
        assert misfit(sugars[:, 0] * sugars[:, 1]) > 1e-3

    def test_a_component_without_a_group_is_refused(self) -> None:
        factors = [*_components(), Factor(name="water", type="mixture")]
        with pytest.raises(
            ValueError, match=r"needs two groups or more and every component in one.*\['water'\] have none"
        ):
            crossed_scheffe_model(factors, MODEL)

    def test_one_group_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"needs two groups or more.*the groups are \['A'\]\."):
            crossed_scheffe_model(_group("a", 3), MODEL)

    def test_a_scheffe_model_per_group_is_needed(self) -> None:
        with pytest.raises(ValueError, match=r"names 3 Scheffé model\(s\) for the 2 groups \['fat', 'sugar'\]"):
            crossed_scheffe_model(_components(), "scheffe_linear * scheffe_linear * scheffe_linear")

    def test_an_unknown_scheffe_model_is_refused(self) -> None:
        with pytest.raises(ValueError, match="Unknown mixture model 'cubicish'"):
            crossed_scheffe_model(_components(), "cubicish * scheffe_linear")


class TestDesign:
    def test_one_run_per_term_gives_the_product_of_the_lattices(self) -> None:
        result = generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, budget=12, random_state=1)
        expected = _lattice_product([3, 2], [2, 1], [0.4, 0.6])
        assert {tuple(row) for row in _blends(result).round(9)} == {tuple(row) for row in expected.round(9)}
        assert result.n_runs == 12

    @pytest.mark.parametrize(
        ("sizes", "degrees", "models"),
        [
            ([3, 2], [1, 1], "scheffe_linear * scheffe_linear"),
            ([3, 2], [2, 1], MODEL),
            ([3, 3], [2, 2], "scheffe_quadratic * scheffe_quadratic"),
        ],
    )
    def test_the_lattices_product_is_d_optimal_over_the_region(
        self, sizes: list[int], degrees: list[int], models: str
    ) -> None:
        """The general equivalence theorem: a design is D-optimal when its variance function never exceeds p.

        The product of the lattices, a run at each of its ``p`` blends, has information
        matrix ``M = F'F / p``. Its variance function ``f(x)' M^-1 f(x)`` is at most ``p``
        at every blend of a lattice in steps of 1/12 per group, and equals ``p`` at the runs.
        """
        factors = [f for prefix, q in zip("ab", sizes, strict=True) for f in _group(prefix, q)]
        names = [f.name for f in factors]
        model = crossed_scheffe_model(factors, models)
        p = model.n_parameters
        design = model.matrix(_columns(_lattice_product(sizes, degrees, [0.4, 0.6]), names))
        inverse = np.linalg.inv(design.T @ design / p)
        fine = model.matrix(_columns(_lattice_product(sizes, [12, 12], [0.4, 0.6]), names))
        variance = np.einsum("ij,jk,ik->i", fine, inverse, fine)
        assert variance.max() == pytest.approx(p, rel=1e-9)
        assert np.einsum("ij,jk,ik->i", design, inverse, design) == pytest.approx(p, rel=1e-9)

    @pytest.mark.parametrize("design_type", [None, "mixture", "d_optimal", "i_optimal", "a_optimal", "g_optimal"])
    def test_the_blends_sum_to_one_and_every_group_keeps_its_total(self, design_type: str | None) -> None:
        chosen = {} if design_type is None else {"design_type": design_type}
        result = generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, random_state=1, **chosen)
        blends = _blends(result)
        assert result.n_runs == 12 + 3
        assert blends.sum(axis=1) == pytest.approx(1.0, abs=1e-12)
        assert blends[:, :3].sum(axis=1) == pytest.approx(0.4, abs=1e-12)
        assert blends.min() >= 0
        criterion = "d_optimal" if design_type in (None, "mixture") else design_type
        assert result.metadata["method"] == f"{criterion}_mixture_of_mixtures"
        assert result.metadata["model_type"] == MODEL
        assert result.metadata["n_parameters"] == 12
        assert result.metadata["component_groups"] == {"fat": FAT, "sugar": SUGAR}
        assert result.metadata["group_totals"] == TOTALS
        assert result.metadata["constraints_enforced"] is True
        model = crossed_scheffe_model(_components(), MODEL)
        assert result.metadata["formula"] == model.formula_rhs()
        assert np.linalg.matrix_rank(model.matrix(_columns(blends))) == 12

    def test_the_same_seed_gives_the_same_design(self) -> None:
        first, second = (
            generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, budget=16, random_state=7)
            for _ in range(2)
        )
        pd.testing.assert_frame_equal(first.design_actual, second.design_actual)

    def test_three_groups_need_blends_no_face_of_the_whole_region_holds(self) -> None:
        """An edge midpoint of each of three groups is the centre of a cube inside the region, not of a face."""
        factors = _group("a", 3) + _group("b", 3) + _group("c", 3)
        totals = ["0.5 <= a1 + a2 + a3 <= 0.5", "0.3 <= b1 + b2 + b3 <= 0.3"]
        models = "scheffe_quadratic * scheffe_quadratic * scheffe_quadratic"
        blends, meta = mixture_of_mixtures_design(
            factors, 6**3, [Constraint(expression=total) for total in totals], ConstrainedOptions(model_type=models), 1
        )
        expected = _lattice_product([3, 3, 3], [2, 2, 2], [0.5, 0.3, 0.2])
        assert {tuple(row) for row in blends.round(9)} == {tuple(row) for row in expected.round(9)}
        assert meta["group_totals"] == {"A": 0.5, "B": 0.3, "C": 0.2}

    def test_bounds_inside_a_group_are_kept(self) -> None:
        bounded = _components(butter={"low": 0.1, "high": 0.3}, sucrose={"low": 0.2})
        result = generate_design(bounded, constraints=[FAT_TOTAL], model_type=MODEL, budget=14, random_state=1)
        blends = result.design_actual
        assert blends["butter"].between(0.1 - 1e-12, 0.3 + 1e-12).all()
        assert (blends["sucrose"] >= 0.2 - 1e-12).all()
        assert blends[FAT].sum(axis=1).to_numpy() == pytest.approx(0.4, abs=1e-12)
        assert DesignRegion(bounded, [FAT_TOTAL]).feasible(blends[NAMES].to_numpy(dtype=float)).all()

    def test_a_limit_across_groups_is_kept(self) -> None:
        across = "butter + sucrose <= 0.7"
        result = generate_design(_components(), constraints=[FAT_TOTAL, across], model_type=MODEL, random_state=1)
        blends = result.design_actual
        assert (blends["butter"] + blends["sucrose"] <= 0.7 + 1e-9).all()
        assert blends[FAT].sum(axis=1).to_numpy() == pytest.approx(0.4, abs=1e-12)
        assert (
            np.linalg.matrix_rank(crossed_scheffe_model(_components(), MODEL).matrix(_columns(_blends(result)))) == 12
        )

    @pytest.mark.parametrize("design_type", ["d_optimal", "i_optimal"])
    def test_a_component_is_left_out_or_used_at_its_minimum(self, design_type: str) -> None:
        optional = _components(shea={"min_when_used": 0.15})
        result = generate_design(
            optional, design_type=design_type, constraints=[FAT_TOTAL], model_type=MODEL, budget=14, random_state=1
        )
        shea = result.design_actual["shea"].to_numpy()
        assert ((shea < 1e-9) | (shea >= 0.15 - 1e-9)).all()
        assert (shea < 1e-9).any()
        assert (shea >= 0.15 - 1e-9).any()

    @pytest.mark.parametrize("design_type", ["d_optimal", "i_optimal"])
    def test_a_limit_on_how_many_components_a_blend_uses_is_kept(self, design_type: str) -> None:
        two_fats = "count_nonzero(butter, palm, shea) <= 2"
        result = generate_design(
            _components(),
            design_type=design_type,
            constraints=[FAT_TOTAL, two_fats],
            model_type=MODEL,
            budget=16,
            random_state=1,
        )
        fats = result.design_actual[FAT].to_numpy()
        assert ((fats > 1e-9).sum(axis=1) <= 2).all()
        assert (
            np.linalg.matrix_rank(crossed_scheffe_model(_components(), MODEL).matrix(_columns(_blends(result)))) == 12
        )

    def test_a_term_no_allowed_blend_can_show_is_refused(self) -> None:
        """With two fats at most in a blend, the product of the three fats is zero in every run."""
        two_fats = "count_nonzero(butter, palm, shea) <= 2"
        with pytest.raises(ValueError, match=r"cannot support the 'scheffe_special_cubic \* scheffe_linear' model"):
            generate_design(
                _components(), constraints=[FAT_TOTAL, two_fats], model_type="scheffe_special_cubic * scheffe_linear"
            )

    def test_more_combinations_than_can_be_searched_are_sampled(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(mom, "MAX_CANDIDATES", 60)
        with caplog.at_level(logging.INFO, logger=mom.__name__):
            result = generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, random_state=1)
        assert result.metadata["n_candidates"] == 60
        assert "too many to search; sampling 60 of them" in caplog.text

    def test_the_default_model_crosses_two_quadratic_models(self) -> None:
        blends, meta = mixture_of_mixtures_design(
            _components(), None, [Constraint(expression=FAT_TOTAL)], random_state=1
        )
        assert meta["model_type"] == "scheffe_quadratic * scheffe_quadratic"
        assert len(blends) == 6 * 3 + 3


class TestRefusals:
    def test_a_total_that_varies_is_refused(self) -> None:
        loose = "0.3 <= butter + palm + shea <= 0.5"
        with pytest.raises(ValueError, match="needs every group held to a fixed total") as refused:
            generate_design(_components(), constraints=[loose], model_type=MODEL)
        assert "'fat' from 0.3 to 0.5" in str(refused.value)
        assert "'sugar' from 0.5 to 0.7" in str(refused.value)

    def test_no_constraint_at_all_lets_every_total_vary(self) -> None:
        with pytest.raises(ValueError, match="'fat' from 0 to 1, 'sugar' from 0 to 1"):
            generate_design(_components(), model_type=MODEL)

    def test_the_scheffe_model_of_all_the_components_fits_a_total_that_varies(self) -> None:
        loose = "0.3 <= butter + palm + shea <= 0.5"
        result = generate_design(_components(), constraints=[loose], model_type="scheffe_quadratic", random_state=1)
        assert result.metadata["model_type"] == "scheffe_quadratic"
        assert "inestimable_columns" not in result.metadata

    def test_a_budget_below_the_model_is_refused(self) -> None:
        with pytest.raises(
            ValueError, match=r"budget=11 run\(s\) cannot estimate the 'scheffe_quadratic \* scheffe_linear'"
        ):
            generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, budget=11)

    def test_a_region_that_cannot_support_the_model_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"cannot support the 'scheffe_quadratic \* scheffe_linear' model"):
            generate_design(_components(), constraints=[FAT_TOTAL, "shea <= 0"], model_type=MODEL)

    def test_blends_that_all_hold_a_trace_are_refused(self) -> None:
        tight = _components(butter={"high": 0.2, "min_when_used": 0.15})
        with pytest.raises(ValueError, match="Every candidate blend has a component between 0 and its min_when_used"):
            generate_design(tight, constraints=[FAT_TOTAL, "0.05 <= butter <= 0.1"], model_type=MODEL)

    def test_an_ungrouped_component_is_refused_by_generate_design(self) -> None:
        plain = [Factor(name=name, type="mixture") for name in NAMES]
        with pytest.raises(ValueError, match="needs two groups or more and every component in one"):
            generate_design(plain, constraints=[FAT_TOTAL], model_type=MODEL)


class TestRunsAlreadyMadeAndCandidates:
    def _design(self, **given: object) -> object:
        return generate_design(
            _components(), design_type="d_optimal", constraints=[FAT_TOTAL], model_type=MODEL, random_state=1, **given
        )

    def test_runs_already_made_are_kept_and_counted_in_the_budget(self) -> None:
        made = _lattice_product([3, 2], [1, 1], [0.4, 0.6])[:4]
        result = self._design(fixed_runs=pd.DataFrame(made, columns=NAMES), budget=15)
        blends = _blends(result)
        assert result.n_runs == 15
        assert all(np.isclose(blends, row).all(axis=1).any() for row in made)
        assert result.metadata["n_fixed_runs"] == 4
        assert "n_fixed_runs_outside_region" not in result.metadata

    def test_a_run_made_outside_the_region_is_kept_with_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        outside = pd.DataFrame([[0.2, 0.2, 0.2, 0.2, 0.2]], columns=NAMES)
        with caplog.at_level(logging.WARNING):
            result = self._design(fixed_runs=outside)
        assert result.metadata["n_fixed_runs_outside_region"] == 1
        assert np.isclose(_blends(result), 0.2).all(axis=1).any()
        assert "1 fixed run(s) lie outside the constrained region" in caplog.text

    def test_a_budget_with_no_run_left_beside_the_runs_already_made_is_refused(self) -> None:
        made = pd.DataFrame(_lattice_product([3, 2], [2, 1], [0.4, 0.6]), columns=NAMES)
        with pytest.raises(ValueError, match="fixed"):
            self._design(fixed_runs=made, budget=len(made))

    def test_the_runs_are_chosen_from_the_candidates_given(self) -> None:
        lattice = _lattice_product([3, 2], [2, 2], [0.4, 0.6])
        outside = [[0.1, 0.1, 0.1, 0.35, 0.35]]
        candidates = pd.DataFrame(np.vstack([lattice, outside]), columns=NAMES)
        result = self._design(candidates=candidates, budget=14)
        blends = _blends(result)
        assert all(np.isclose(lattice, row).all(axis=1).any() for row in blends)
        assert result.metadata["candidate_source"] == "user"
        assert result.metadata["n_candidates_supplied"] == len(candidates)
        assert sum(result.metadata["selected_candidates"].values()) == 14
        assert str(len(lattice)) not in result.metadata["selected_candidates"]

    def test_candidates_given_to_five_decimals_are_all_kept(self) -> None:
        """A fat part of 0.4 / 3, given as 0.13333, totals 0.39999 on the fat equality, and is kept (#1742)."""
        lattice = pd.DataFrame(_lattice_product([3, 2], [3, 2], [0.4, 0.6]), columns=NAMES).round(5)
        result = self._design(candidates=lattice, budget=14)
        assert (result.metadata["n_candidates_supplied"], result.metadata["n_candidates"]) == (30, 30)

    def test_without_a_budget_there_is_room_beside_the_runs_already_made(self) -> None:
        """24 runs that estimate all 12 coefficients: the default budget leaves one run to choose."""
        made = pd.DataFrame(np.tile(_lattice_product([3, 2], [2, 1], [0.4, 0.6]), (2, 1)), columns=NAMES)
        assert self._design(fixed_runs=made).n_runs == 25

    def test_candidates_that_all_hold_a_trace_are_refused(self) -> None:
        traces = pd.DataFrame([[0.1, 0.15, 0.15, 0.3, 0.3], [0.1, 0.3, 0.0, 0.6, 0.0]], columns=NAMES)
        with pytest.raises(ValueError, match="Every candidate blend has a component between 0 and its min_when_used"):
            generate_design(
                _components(butter={"min_when_used": 0.15}),
                design_type="d_optimal",
                constraints=[FAT_TOTAL],
                model_type=MODEL,
                candidates=traces,
            )

    def test_candidates_too_few_for_the_model_are_refused(self) -> None:
        corners = pd.DataFrame(_lattice_product([3, 2], [1, 1], [0.4, 0.6]), columns=NAMES)
        with pytest.raises(ValueError, match="cannot support"):
            self._design(candidates=corners)


class TestRegionSample:
    def test_each_group_is_uniform_on_its_own_simplex(self) -> None:
        """The I-criterion averages over this sample. A group of q components with total c is c times a flat
        Dirichlet draw: mean c/q, variance c^2 (q - 1) / (q^2 (q + 1)), and the groups are independent.
        """
        sample = DesignRegion(_components(), [FAT_TOTAL]).sample(20_000, np.random.default_rng(3))
        assert sample.sum(axis=1) == pytest.approx(1.0, abs=1e-9)
        assert sample[:, :3].sum(axis=1) == pytest.approx(0.4, abs=1e-9)
        assert sample.mean(axis=0) == pytest.approx([0.4 / 3] * 3 + [0.3] * 2, abs=0.01)
        assert sample[:, :3].var(axis=0) == pytest.approx(0.16 * 2 / (9 * 4), rel=0.1)
        assert sample[:, 3:].var(axis=0) == pytest.approx(0.36 * 1 / (4 * 3), rel=0.1)
        between = np.corrcoef(sample.T)[:3, 3:]
        assert np.abs(between).max() < 0.05


class TestEvaluate:
    def _design(self, budget: int = 18) -> object:
        return generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, budget=budget, random_state=1)

    def test_the_design_is_evaluated_for_the_model_it_was_built_for(self) -> None:
        design = self._design()
        recorded = evaluate_design(design, metric="d_efficiency")
        named = evaluate_design(design, model=MODEL, metric="d_efficiency")
        written = evaluate_design(design, model=design.metadata["formula"], metric="d_efficiency")
        assert recorded == named == written
        matrix = crossed_scheffe_model(_components(), MODEL).matrix(_columns(_blends(design)))
        by_definition = 100 * np.linalg.det(matrix.T @ matrix) ** (1 / 12) / 18
        assert recorded["d_efficiency"] == pytest.approx(by_definition, rel=1e-9)

    def test_the_largest_prediction_variance_is_that_of_a_run_made_once(self) -> None:
        found = evaluate_design(self._design(), metric="g_efficiency")
        assert found["max_prediction_variance"] == pytest.approx(1.0, abs=1e-6)
        assert found["g_efficiency"] == pytest.approx(100 * 12 / 18, abs=1e-4)

    def test_the_products_that_hold_the_intercept_are_not_tested_against_zero(self) -> None:
        found = evaluate_design(self._design(), metric="power", effect_size=2.0, sigma=1.0)
        assert set(found["power"]) == {f"{a}:{b}:{sugar}" for a, b in itertools.combinations(FAT, 2) for sugar in SUGAR}
        assert "blending terms are not tested against zero" in found["notes"]["power"]
        assert "alias_exposure" not in found

    def test_a_crossed_model_that_does_not_fit_the_groups_says_so(self) -> None:
        with pytest.raises(ValueError, match=r"names 3 Scheffé model\(s\) for the 2 groups"):
            evaluate_design(self._design(), model=f"{MODEL} * scheffe_linear")

    @pytest.mark.parametrize(
        ("model_type", "crossed"),
        [(MODEL, True), ("quadratic*linear", True), ("scheffe_quadratic", False), ("butter * sucrose", False)],
    )
    def test_scheffe_names_joined_by_a_star_name_a_crossed_model(self, model_type: str, crossed: bool) -> None:
        assert names_crossed_model(model_type) is crossed

    def test_a_formula_with_a_star_is_still_a_formula(self) -> None:
        found = evaluate_design(
            self._design(), model="-1 + (butter + palm + shea) * (sucrose + glucose)", metric="power"
        )
        """Its main effects come first, so they hold the intercept and some products are left out: all are tested."""
        assert set(found["power_curves"]) == {"butter", "palm", "shea", "sucrose", "butter:sucrose", "palm:sucrose"}

    def test_a_model_without_all_the_products_tests_every_term(self) -> None:
        formula = "-1 + butter:sucrose + palm:sucrose + shea:sucrose + butter:glucose + palm:glucose"
        found = evaluate_design(self._design(), model=formula, metric="power", effect_size=2.0, sigma=1.0)
        assert len(found["power"]) == 5

    def test_a_total_that_varies_leaves_no_blending_products(self) -> None:
        loose = "0.3 <= butter + palm + shea <= 0.5"
        design = generate_design(
            _components(), constraints=[loose], model_type="scheffe_quadratic", budget=24, random_state=1
        )
        formula = crossed_scheffe_model(_components(), "scheffe_linear * scheffe_linear").formula_rhs()
        found = evaluate_design(design, model=formula, metric="power", effect_size=2.0, sigma=1.0)
        assert len(found["power"]) == 6

    def test_components_in_one_group_or_none_have_no_blending_products(self) -> None:
        for group in ("all", None):
            factors = [Factor(name=name, type="mixture", group=group) for name in ("x1", "x2", "x3")]
            design = generate_design(factors, model_type="scheffe_quadratic", budget=9, random_state=1)
            found = evaluate_design(
                design, model="-1 + x1 + x2 + x3 + x1:x2", metric="power", effect_size=2.0, sigma=1.0
            )
            assert len(found["power"]) == 4

    def test_a_region_of_other_components_leaves_no_blending_products(self) -> None:
        other = DesignRegion([Factor(name=name, type="mixture", group=name) for name in ("p", "q")])
        found = evaluate_design(self._design(), region=other, model=MODEL_FORMULA, metric="d_efficiency")
        assert found == evaluate_design(self._design(), model=MODEL_FORMULA, metric="d_efficiency")

    def test_a_component_outside_the_groups_leaves_no_blending_products(self) -> None:
        factors = [*_components(), Factor(name="water", type="mixture", high=0.1)]
        limits = ["0.4 <= butter + palm + shea <= 0.4", "0.5 <= sucrose + glucose <= 0.5"]
        design = generate_design(factors, constraints=limits, model_type="scheffe_linear", budget=12, random_state=1)
        formula = crossed_scheffe_model(_components(), "scheffe_linear * scheffe_linear").formula_rhs()
        found = evaluate_design(design, model=formula, metric="power", effect_size=2.0, sigma=1.0)
        assert len(found["power"]) == 6


class TestAnalysisAndOptimum:
    BETA = np.array([6.3, -6.6, 32.0, 5.3, -26.8, 18.1, 65.2, 47.4, -35.2, -63.3, -31.2, 2.1])

    def _surface(self, blends: np.ndarray) -> np.ndarray:
        return crossed_scheffe_model(_components(), MODEL).matrix(_columns(blends)) @ self.BETA

    def test_the_fit_recovers_the_coefficients(self) -> None:
        design = generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, budget=18, random_state=1)
        blends = design.design_actual[NAMES]
        response = pd.Series(self._surface(blends.to_numpy(dtype=float)), index=blends.index, name="y")
        fit = analyze_experiment(
            blends, responses=response, model=design.metadata["formula"], analysis_type="coefficients"
        )
        terms = design.metadata["formula"].split(" + ")[1:]
        found = {row["term"]: row["coefficient"] for row in fit["coefficients"]}
        assert [found[term] for term in terms] == pytest.approx(self.BETA, abs=1e-8)

    def test_the_blending_products_are_tested_together(self) -> None:
        design = generate_design(_components(), constraints=[FAT_TOTAL], model_type=MODEL, budget=18, random_state=1)
        blends = design.design_actual[NAMES]
        noise = np.random.default_rng(0).normal(scale=0.01, size=len(blends))
        response = pd.Series(self._surface(blends.to_numpy(dtype=float)) + noise, index=blends.index, name="y")
        fit = analyze_experiment(blends, responses=response, model=design.metadata["formula"])
        together = fit["anova_table"][0]
        assert (together["source"], together["df"]) == ("Linear mixture", 6 - 1)
        assert fit["model_summary"]["df_residual"] == 18 - 12

    @pytest.mark.parametrize("goal", ["maximize", "minimize"])
    def test_the_best_blend_is_the_best_of_a_fine_lattice(self, goal: str) -> None:
        """Against every blend of the region in steps of 1/60 of each group's total."""
        lattice = _lattice_product([3, 2], [60, 60], [0.4, 0.6])
        surface = self._surface(lattice)
        sign = 1.0 if goal == "maximize" else -1.0
        best = int(np.argmax(sign * surface))
        terms = crossed_scheffe_model(_components(), MODEL).formula_rhs().split(" + ")[1:]
        fitted = {
            "response_name": "y",
            "factor_names": NAMES,
            "coefficients": [
                {"term": term, "coefficient": value} for term, value in zip(terms, self.BETA, strict=True)
            ],
        }
        found = optimize_responses(
            [fitted],
            goals=[
                {"response": "y", "goal": goal, "low": float(surface.min()) - 1.0, "high": float(surface.max()) + 1.0}
            ],
            region=DesignRegion(_components(), [FAT_TOTAL]),
            random_state=0,
        )["desirability"]
        blend = np.array([found["optimal_coded"][name] for name in NAMES])
        # The search accepts a point that holds each limit to 1e-6, and stops within that of the totals.
        assert blend.sum() == pytest.approx(1.0, abs=1e-6)
        assert blend[:3].sum() == pytest.approx(0.4, abs=1e-6)
        assert blend.min() >= -1e-6
        predicted = found["predicted_responses"]["y"]
        assert predicted == pytest.approx(float(self._surface(blend[None, :])[0]), abs=1e-9)
        assert sign * predicted >= sign * surface[best] - 1e-5
        assert predicted == pytest.approx(surface[best], abs=2e-3)


def test_the_tool_takes_a_group_on_a_factor() -> None:
    grouped = [(name, "fat") for name in FAT] + [(name, "sugar") for name in SUGAR]
    result = execute_tool_call(
        "generate_design",
        {
            "factors": [{"name": name, "type": "mixture", "group": group} for name, group in grouped],
            "constraints": [FAT_TOTAL],
            "model_type": MODEL,
            "budget": 12,
        },
    )
    assert "error" not in result
    assert result["n_runs"] == 12
    fats = pd.DataFrame(result["design_actual"])[FAT].sum(axis=1).to_numpy()
    assert fats == pytest.approx(0.4, abs=1e-9)


def test_the_totals_are_read_from_the_blends() -> None:
    blends = _lattice_product([3, 2], [2, 1], [0.4, 0.6])
    assert group_totals(_components(), blends) == {"fat": pytest.approx((0.4, 0.4)), "sugar": pytest.approx((0.6, 0.6))}
    uneven = np.vstack([blends[0], [0.1, 0.1, 0.1, 0.3, 0.4]])
    assert group_totals(_components(), uneven) == {"fat": pytest.approx((0.3, 0.4)), "sugar": pytest.approx((0.6, 0.7))}
