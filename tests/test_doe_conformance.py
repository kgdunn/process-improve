"""Every design family against the property that defines it in the literature.

One class per design family, in the order of the cheat sheet that compares Python DoE
packages. Each test builds the design through the public ``generate_design`` and checks
the defining property directly on the run sheet, so a family that silently returned
some other design would fail here.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from process_improve.experiments import analyze_omars, augment_design, generate_design
from process_improve.experiments.designs_supersaturated import e_s2, e_s2_lower_bound
from process_improve.experiments.factor import Constraint, Factor
from process_improve.experiments.reference_catalogue import reference_designs


def _factors(k: int) -> list[Factor]:
    return [Factor(name=f"x{i}", low=0, high=10) for i in range(k)]


def _coded(result, k: int) -> np.ndarray:
    return result.design[[f"x{i}" for i in range(k)]].to_numpy(dtype=float)


def _corners(x: np.ndarray) -> np.ndarray:
    return x[~np.all(x == 0, axis=1)]


class TestSupersaturated:
    """Lin (1993): a half fraction of a Hadamard matrix, balanced columns, E(s^2) near its bound."""

    @pytest.mark.parametrize(("k", "n"), [(10, 6), (22, 12), (30, 16)])
    def test_balanced_and_e_s2_near_the_bound(self, k: int, n: int) -> None:
        x = _coded(generate_design(_factors(k), "supersaturated", budget=n), k)
        assert x.shape == (n, k)
        assert np.all(x.sum(axis=0) == 0)
        assert e_s2(x) <= 1.25 * e_s2_lower_bound(n, k)

    def test_twelve_runs_reach_the_bound(self) -> None:
        """For N = 12 and k = 22 Lin's design attains the Nguyen / Tang-Wu bound exactly."""
        x = _coded(generate_design(_factors(22), "supersaturated", budget=12), 22)
        assert math.isclose(e_s2(x), e_s2_lower_bound(12, 22))


class TestPlackettBurman:
    """Plackett and Burman (1946): N a multiple of 4, columns orthogonal and balanced."""

    @pytest.mark.parametrize("k", [3, 7, 11, 19, 23, 27, 35, 43])
    def test_columns_orthogonal(self, k: int) -> None:
        x = _corners(_coded(generate_design(_factors(k), "plackett_burman", n_center_points=0), k))
        n = len(x)
        assert n % 4 == 0
        assert n == 4 * (k // 4 + 1)
        np.testing.assert_array_equal(x.T @ x, n * np.eye(k))

    @staticmethod
    def _aberration(x: np.ndarray, k: int) -> dict[tuple[int, ...], tuple[int, ...]]:
        """``N**2`` times (A3, ..., A6) of every set of ``k`` columns: sums of squared J-characteristics."""
        top = min(k, 6)
        j2 = {
            c: round(np.prod(x[:, list(c)], axis=1).sum()) ** 2
            for s in range(3, top + 1)
            for c in itertools.combinations(range(x.shape[1]), s)
        }
        return {
            columns: tuple(sum(j2[c] for c in itertools.combinations(columns, s)) for s in range(3, top + 1))
            for columns in itertools.combinations(range(x.shape[1]), k)
        }

    @pytest.mark.parametrize(("k", "n"), [(4, 8), (6, 12), (6, 20), (8, 16), (12, 16)])
    def test_the_columns_alias_the_effects_least(self, k: int, n: int) -> None:
        """Tang and Deng (1999): least A3, then A4, A5 and A6, of every k columns of the N-run design.

        Not the first k columns: four factors in 8 runs would alias a main effect completely with an
        interaction, where the columns taken give resolution IV.
        """
        every = self._aberration(
            _coded(generate_design(_factors(n - 1), "plackett_burman", n_center_points=0), n - 1), k
        )
        x = _coded(generate_design(_factors(k), "plackett_burman", n_center_points=0, budget=n), k)
        assert list(self._aberration(x, k).values()) == [min(every.values())]


class TestFractionalFactorial:
    """Minimum-aberration fractions (Chen, Sun and Wu 1993): resolution and word-length pattern."""

    @pytest.mark.parametrize(("k", "resolution", "runs"), [(5, 5, 16), (6, 4, 16), (7, 4, 16), (8, 4, 16), (9, 3, 16)])
    def test_resolution_and_run_count(self, k: int, resolution: int, runs: int) -> None:
        result = generate_design(_factors(k), "fractional_factorial", resolution=resolution, n_center_points=0)
        x = _coded(result, k)
        assert len(x) == runs
        assert result.resolution >= resolution
        # The resolution is the length of the shortest word whose column product is constant.
        shortest = min(
            len(w)
            for r in range(1, k + 1)
            for w in itertools.combinations(range(k), r)
            if abs(np.prod(x[:, list(w)], axis=1).sum()) == len(x)
        )
        assert shortest == result.resolution


class TestFullFactorial:
    """Every combination of levels exactly once, two-level and mixed-level."""

    @pytest.mark.parametrize("k", [2, 3, 4, 5])
    def test_two_level(self, k: int) -> None:
        x = _corners(_coded(generate_design(_factors(k), "full_factorial", n_center_points=0), k))
        assert len({tuple(r) for r in x}) == len(x) == 2**k

    def test_mixed_level(self) -> None:
        factors = [
            Factor(name="a", low=0, high=1),
            Factor(name="b", type="categorical", levels=["p", "q", "r"]),
            Factor(name="c", low=0, high=4, levels=[0, 1, 2, 3, 4]),
        ]
        actual = generate_design(factors, "full_factorial", n_center_points=0).design_actual
        assert len({tuple(r) for r in actual[["a", "b", "c"]].to_numpy().tolist()}) == len(actual) == 30


class TestDefinitiveScreening:
    """Jones and Nachtsheim (2011): foldover of a conference matrix plus a center run."""

    @pytest.mark.parametrize("k", [4, 5, 9, 10, 14, 16, 21, 26, 27])
    def test_defining_properties(self, k: int) -> None:
        x = _coded(generate_design(_factors(k), "dsd"), k)
        assert np.all(x.sum(axis=0) == 0)  # foldover
        assert np.all(np.isin(x, (-1, 0, 1)))
        second = np.column_stack([x[:, i] * x[:, j] for i in range(k) for j in range(i, k)])
        assert np.abs(x.T @ second).max() == 0  # main effects clear of all second-order terms
        gram = x.T @ x
        np.testing.assert_array_equal(gram, np.diag(np.diag(gram)))  # main effects orthogonal


class TestOMARS:
    """Nunez Ares and Goos (2020): orthogonal main effects, clear of second-order effects."""

    @pytest.mark.parametrize("k", [3, 4, 6])
    def test_omars_property(self, k: int) -> None:
        x = _coded(generate_design(_factors(k), "omars"), k)
        gram = x.T @ x
        np.testing.assert_array_equal(gram, np.diag(np.diag(gram)))
        second = np.column_stack([x[:, i] * x[:, j] for i in range(k) for j in range(i, k)])
        assert np.abs(x.T @ second).max() == 0


class TestTaguchi:
    """Orthogonal arrays of strength 2: every pair of columns shows every level pair equally often."""

    @pytest.mark.parametrize("k", [3, 5, 7, 11, 15])
    def test_strength_two(self, k: int) -> None:
        x = _coded(generate_design(_factors(k), "taguchi"), k)
        for i, j in itertools.combinations(range(k), 2):
            _, counts = np.unique(x[:, [i, j]], axis=0, return_counts=True)
            assert len(counts) == 4
            assert counts.min() == counts.max()


class TestOptimal:
    """Each criterion beats the others on its own measure, on a constrained quadratic problem."""

    @pytest.fixture(scope="class")
    def designs(self) -> dict:
        factors = [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)]
        constraints = [Constraint(expression="3*T + 5*D <= 600")]
        return {
            c: generate_design(factors, c, budget=10, model_type="quadratic", constraints=constraints)
            for c in ("d_optimal", "a_optimal", "e_optimal", "i_optimal")
        }

    def test_runs_are_feasible(self, designs: dict) -> None:
        for result in designs.values():
            actual = result.design_actual
            assert np.all(3 * actual["T"] + 5 * actual["D"] <= 600 + 1e-9)

    @staticmethod
    def _information(result) -> np.ndarray:
        x = result.design[["T", "D"]].to_numpy(dtype=float)
        model = np.column_stack([np.ones(len(x)), x, x[:, 0] * x[:, 1], x**2])
        return model.T @ model

    def test_each_criterion_wins_on_its_own_measure(self, designs: dict) -> None:
        info = {c: self._information(r) for c, r in designs.items()}
        log_det = {c: np.linalg.slogdet(m)[1] for c, m in info.items()}
        trace_inv = {c: np.trace(np.linalg.inv(m)) for c, m in info.items()}
        lam_min = {c: np.linalg.eigvalsh(m)[0] for c, m in info.items()}
        assert max(log_det, key=log_det.get) == "d_optimal"
        assert min(trace_inv, key=trace_inv.get) == "a_optimal"
        assert max(lam_min, key=lam_min.get) == "e_optimal"


class TestBayesianDOptimal:
    """The designs DuMouchel and Jones (1994) report: four factors at three levels in nine runs, for main effects."""

    @staticmethod
    def _design(potential_terms: str | list[str]) -> np.ndarray:
        factors = [Factor(name=name, low=-1, high=1) for name in "ABCD"]
        candidates = pd.DataFrame(list(itertools.product([-1.0, 0.0, 1.0], repeat=4)), columns=list("ABCD"))
        kwargs = {"budget": 9, "model_type": "main_effects", "potential_terms": potential_terms, "random_state": 1}
        result = generate_design(factors, "d_optimal", candidates=candidates, **kwargs)
        return result.design[list("ABCD")].to_numpy(dtype=float)

    def test_potential_squares_give_the_orthogonal_three_level_array(self) -> None:
        x = self._design(["A^2", "B^2", "C^2", "D^2"])
        assert all(sorted(np.unique(column, return_counts=True)[1]) == [3, 3, 3] for column in x.T)
        assert x.T @ x == pytest.approx(6 * np.eye(4), abs=1e-12)
        for i, j in itertools.combinations(range(4), 2):  # every pair of levels of two factors, once
            assert len({(a, b) for a, b in zip(x[:, i], x[:, j], strict=True)}) == 9

    def test_potential_interactions_give_a_two_level_design(self) -> None:
        assert set(np.unique(self._design("interactions"))) == {-1.0, 1.0}

    def test_potential_interactions_and_squares_give_a_center_run_and_four_foldover_pairs(self) -> None:
        x = self._design("quadratic")
        center = (x == 0).all(axis=1)
        assert center.sum() == 1
        others = {tuple(row) for row in x[~center]}
        assert len(others) == 8
        assert all(tuple(-np.array(row)) in others for row in others)


class TestAliasOptimal:
    """Jones and Nachtsheim (2011): the least aliased design that keeps a fraction of the D-optimal efficiency."""

    @staticmethod
    def _design(k: int, budget: int) -> tuple[np.ndarray, dict]:
        factors = [Factor(name=name, low=-1, high=1) for name in "ABCDEF"[:k]]
        result = generate_design(factors, "alias_optimal", budget=budget, model_type="main_effects", random_state=1)
        return result.design[list("ABCDEF"[:k])].to_numpy(dtype=float), result.metadata

    @staticmethod
    def _main_effect_aliases(x: np.ndarray) -> np.ndarray:
        model = np.column_stack([np.ones(len(x)), x])
        interactions = np.column_stack([x[:, i] * x[:, j] for i, j in itertools.combinations(range(x.shape[1]), 2)])
        return np.linalg.solve(model.T @ model, model.T @ interactions)[1:]

    def test_six_factors_in_twelve_runs_have_main_effects_clear_of_interactions(self) -> None:
        x, meta = self._design(6, 12)
        assert self._main_effect_aliases(x) == pytest.approx(0, abs=1e-12)
        assert meta["d_efficiency_relative_to_d_optimal"] == pytest.approx(0.917829, abs=1e-6)
        assert meta["alias_sum_of_squares"] == pytest.approx(2 / 3, abs=1e-9)
        assert meta["alias_sum_of_squares_of_d_optimal"] == pytest.approx(20 / 3, abs=1e-9)

    def test_four_factors_in_eight_runs_are_the_resolution_four_half_fraction(self) -> None:
        x, meta = self._design(4, 8)
        assert abs(x.prod(axis=1).sum()) == 8
        assert meta["alias_sum_of_squares"] == pytest.approx(0, abs=1e-12)
        assert meta["d_efficiency_relative_to_d_optimal"] == pytest.approx(1, abs=1e-12)


class TestBoxBehnken:
    """Box and Behnken (1960): published run counts, three levels, no corner runs."""

    @pytest.mark.parametrize(("k", "runs"), [(3, 12), (4, 24), (5, 40), (6, 48), (7, 56)])
    def test_published(self, k: int, runs: int) -> None:
        x = _corners(_coded(generate_design(_factors(k), "box_behnken", n_center_points=0), k))
        assert len(x) == runs
        assert not np.any(np.all(np.abs(x) == 1, axis=1))


class TestCentralComposite:
    """Box and Wilson (1951): 2^k cube, 2k axial runs at +/-alpha; rotatable alpha = (2^k)^(1/4)."""

    @pytest.mark.parametrize("k", [2, 3, 4, 5])
    def test_rotatable(self, k: int) -> None:
        result = generate_design(_factors(k), "ccd", alpha="rotatable", n_center_points=0)
        x = _coded(result, k)
        alpha = (2**k) ** 0.25
        assert len(x) == 2**k + 2 * k
        assert math.isclose(np.abs(x).max(), alpha)
        # Rotatability: fourth moments [iiii] = 3 [iijj] (Box and Hunter 1957).
        assert math.isclose((x[:, 0] ** 4).sum(), 3 * (x[:, 0] ** 2 * x[:, 1] ** 2).sum())

    @staticmethod
    def _squares_orthogonal(x: np.ndarray) -> bool:
        """Whether the centered squared columns are mutually orthogonal: quadratic coefficients uncorrelated."""
        q = x**2 - (x**2).mean(axis=0)
        gram = q.T @ q
        return bool(np.allclose(gram - np.diag(np.diag(gram)), 0, atol=1e-9))

    @pytest.mark.parametrize(
        ("k", "cube", "n_center"), [(2, "full", 3), (3, "full", 3), (4, "full", 4), (5, "fractional", 6)]
    )
    def test_orthogonal(self, k: int, cube: str, n_center: int) -> None:
        """alpha='orthogonal' used the orthogonal-blocking distance (1.886 for k=3 with 3 center runs, not 1.353)."""
        result = generate_design(_factors(k), "ccd", alpha="orthogonal", cube=cube, n_center_points=n_center)
        assert self._squares_orthogonal(_coded(result, k))

    def test_orthogonal_axial_runs_added_to_a_factorial(self) -> None:
        names = [f"x{i}" for i in range(3)]
        base = generate_design(_factors(3), "full_factorial", n_center_points=3).design[names]
        result = augment_design(base, "add_axial_points", alpha="orthogonal")
        assert self._squares_orthogonal(pd.DataFrame(result["augmented_design"])[names].to_numpy(dtype=float))


class TestMixture:
    """Simplex lattice and centroid sizes (Scheffe 1958, 1963); extreme vertices inside the bounds."""

    @pytest.mark.parametrize("q", [3, 4, 5])
    def test_simplex_centroid(self, q: int) -> None:
        """A special cubic model needs the pure, binary and ternary blends; the overall centroid is added."""
        factors = [Factor(name=f"x{i}", type="mixture") for i in range(q)]
        actual = generate_design(factors, "mixture", model_type="special_cubic").design_actual
        x = actual[[f"x{i}" for i in range(q)]].to_numpy(dtype=float)
        np.testing.assert_allclose(x.sum(axis=1), 1.0)
        expected = sum(math.comb(q, r) for r in range(1, 4)) + (q > 3)  # the full 2^q - 1 centroid up to q = 4
        assert len({tuple(np.round(r, 9)) for r in x}) == expected

    def test_extreme_vertices_respect_the_bounds(self) -> None:
        factors = [
            Factor(name="a", type="mixture", low=0.1, high=0.6),
            Factor(name="b", type="mixture", low=0.2, high=0.7),
            Factor(name="c", type="mixture", low=0.1, high=0.5),
        ]
        actual = generate_design(factors, "mixture").design_actual
        x = actual[["a", "b", "c"]].to_numpy(dtype=float)
        np.testing.assert_allclose(x.sum(axis=1), 1.0)
        assert np.all(x >= np.array([0.1, 0.2, 0.1]) - 1e-9)
        assert np.all(x <= np.array([0.6, 0.7, 0.5]) + 1e-9)


class TestSpaceFilling:
    """Latin hypercube stratification, maximin distance, discrepancy and Sobol balance."""

    def test_latin_hypercube_one_run_per_slice(self) -> None:
        x = _coded(generate_design(_factors(4), "latin_hypercube", budget=20, random_state=3), 4)
        for j in range(4):
            slices = np.floor((x[:, j] + 1) / 2 * 20).astype(int)
            assert sorted(slices) == list(range(20))

    def test_maximin_spreads_further_than_a_plain_hypercube(self) -> None:
        lhs = _coded(generate_design(_factors(3), "latin_hypercube", budget=20, random_state=3), 3)
        maximin = _coded(generate_design(_factors(3), "maximin", budget=20, random_state=3), 3)

        def min_distance(p: np.ndarray) -> float:
            return min(np.linalg.norm(a - b) for a, b in itertools.combinations(p, 2))

        assert min_distance(maximin) > min_distance(lhs)

    def test_uniform_has_lower_discrepancy_than_a_plain_hypercube(self) -> None:
        lhs = _coded(generate_design(_factors(3), "latin_hypercube", budget=20, random_state=3), 3)
        uniform = _coded(generate_design(_factors(3), "uniform", budget=20, random_state=3), 3)
        assert qmc.discrepancy((uniform + 1) / 2) < qmc.discrepancy((lhs + 1) / 2)

    def test_sobol_points_are_balanced(self) -> None:
        """The first 2^m Sobol points put 2^(m-1) points in each half of every factor's range."""
        x = _coded(generate_design(_factors(3), "sobol", budget=16, random_state=3), 3)
        assert np.all((x > 0).sum(axis=0) == 8)


@pytest.mark.slow
@pytest.mark.parametrize(("k", "budget"), [(4, 13), (4, 17)])
def test_omars_budget_below_the_full_model_size_still_gives_omars(k: int, budget: int) -> None:
    """A foldover estimates the full second-order model only from k^2 + k + 1 runs (21 for 4 factors).

    A smaller budget used to be refused as having no error degrees of freedom; it now
    gets an OMARS design sized for main effects plus pure quadratics.
    """
    result = generate_design(_factors(k), "omars", budget=budget)
    x = _coded(result, k)
    assert result.n_runs == budget
    assert result.metadata["model"] == "main_quadratic"
    second = np.column_stack([x[:, i] * x[:, j] for i in range(k) for j in range(i, k)])
    assert np.abs(x.T @ second).max() < 1e-9


class TestGAndKOptimal:
    """G-optimal: smallest worst-case prediction variance; K-optimal: best-conditioned X'X."""

    @pytest.fixture(scope="class")
    def designs(self) -> dict:
        factors = [Factor(name="T", low=100, high=150), Factor(name="D", low=20, high=60)]
        constraints = [Constraint(expression="3*T + 5*D <= 600")]
        return {
            c: generate_design(factors, c, budget=10, model_type="quadratic", constraints=constraints)
            for c in ("d_optimal", "i_optimal", "a_optimal", "e_optimal", "g_optimal", "k_optimal")
        }

    def test_g_optimal_has_the_best_g_efficiency(self, designs: dict) -> None:
        from process_improve.experiments import evaluate_design

        g = {
            c: evaluate_design(r, model="quadratic", metric="g_efficiency")["g_efficiency"] for c, r in designs.items()
        }
        assert max(g, key=g.get) == "g_optimal"

    def test_k_optimal_has_the_smallest_condition_number(self, designs: dict) -> None:
        def condition(result) -> float:
            x = result.design[["T", "D"]].to_numpy(dtype=float)
            model = np.column_stack([np.ones(len(x)), x, x[:, 0] * x[:, 1], x**2])
            return float(np.linalg.cond(model.T @ model))

        k = {c: condition(r) for c, r in designs.items()}
        assert min(k, key=k.get) == "k_optimal"

    @pytest.mark.parametrize("criterion", ["g_optimal", "k_optimal"])
    def test_constraints_are_honoured(self, designs: dict, criterion: str) -> None:
        result = designs[criterion]
        assert result.metadata["constraints_enforced"] is True
        actual = result.design_actual
        assert (3 * actual["T"] + 5 * actual["D"] <= 600 + 1e-6).all()

    @pytest.mark.parametrize("criterion", ["g_optimal", "k_optimal"])
    def test_fixed_runs_are_kept(self, criterion: str) -> None:
        centre = pd.DataFrame({"x0": [0.0], "x1": [0.0], "x2": [0.0]})
        result = generate_design(_factors(3), criterion, budget=12, model_type="quadratic", fixed_runs=centre)
        assert result.n_runs == 12
        np.testing.assert_allclose(_coded(result, 3)[0], 0.0)

    def test_two_level_factorial_is_g_optimal_for_a_first_order_model(self) -> None:
        """Kiefer-Wolfowitz: the 2^k factorial attains G-efficiency 100% for a first-order model."""
        from process_improve.experiments import evaluate_design

        result = generate_design(_factors(3), "g_optimal", budget=8, model_type="main_effects")
        assert evaluate_design(result, model="main_effects", metric="g_efficiency")["g_efficiency"] == pytest.approx(
            100
        )


class TestMaxPro:
    """Joseph, Gul and Ba (2015): runs spread in every two-factor projection."""

    @staticmethod
    def _smallest_projected_distance(x: np.ndarray) -> float:
        return min(
            np.min(np.linalg.norm(x[:, [i, j]][:, None, :] - x[:, [i, j]][None, :, :], axis=2) + np.eye(len(x)) * 9)
            for i, j in itertools.combinations(range(x.shape[1]), 2)
        )

    def test_projections_beat_latin_hypercube_and_maximin(self) -> None:
        maxpro = _coded(generate_design(_factors(4), "maxpro", budget=20, random_state=1), 4)
        for other in ("latin_hypercube", "maximin_lhs", "maximin"):
            x = _coded(generate_design(_factors(4), other, budget=20, random_state=1), 4)
            assert self._smallest_projected_distance(maxpro) > self._smallest_projected_distance(x), other

    def test_constrained_and_mixture_regions(self) -> None:
        result = generate_design(
            _factors(3), "maxpro", budget=12, constraints=[Constraint(expression="x0 + x1 <= 12")], random_state=1
        )
        actual = result.design_actual
        assert np.all(actual["x0"] + actual["x1"] <= 12 + 1e-9)
        mixture = [Factor(name=c, type="mixture", low=0.1, high=0.7) for c in "abc"]
        blends = generate_design(mixture, "maxpro", budget=10, random_state=1).design_actual[["a", "b", "c"]]
        np.testing.assert_allclose(blends.sum(axis=1), 1.0)


class TestDSDFakeFactors:
    """Jones and Nachtsheim (2017): a budget above the minimal DSD adds fake factors for error degrees of freedom."""

    @pytest.mark.parametrize(("budget", "runs", "fake"), [(None, 13, 0), (16, 13, 0), (17, 17, 2), (24, 21, 4)])
    def test_budget_adds_fake_factors(self, budget: int | None, runs: int, fake: int) -> None:
        result = generate_design(_factors(6), "dsd", budget=budget)
        assert result.n_runs == runs
        assert result.metadata["fake_factors"] == fake
        x = _coded(result, 6)
        second = np.column_stack([x[:, i] * x[:, j] for i in range(6) for j in range(i, 6)])
        assert np.abs(x.T @ second).max() == 0

    def test_budget_below_the_minimal_design_raises(self) -> None:
        with pytest.raises(ValueError, match="needs at least 13 runs"):
            generate_design(_factors(6), "dsd", budget=11)


class TestDSD2011OddFactors:
    """Jones and Nachtsheim (2011), Figure 1: 2k + 1 runs for an odd k, two fewer than a conference matrix allows."""

    @pytest.mark.parametrize(("k", "largest"), [(5, 0.25), (7, 1 / 6), (9, 0.125), (11, 0.3)])
    @pytest.mark.parametrize("spare", [0, 1])
    def test_a_budget_of_2k_plus_1_gives_the_paper_s_design(self, k: int, largest: float, spare: int) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # no error degrees of freedom: tested below
            result = generate_design(_factors(k), "dsd", budget=2 * k + 1 + spare)
        assert result.n_runs == 2 * k + 1
        assert result.metadata["construction"] == "jones_nachtsheim_2011"
        x = _coded(result, k)
        corners = _corners(x)
        assert len(corners) == 2 * k
        assert np.all((corners == 0).sum(axis=1) == 1)  # one factor at its center in each fold-over run
        assert {tuple(-run) for run in corners} == {tuple(run) for run in corners}
        second = np.column_stack([x[:, i] * x[:, j] for i in range(k) for j in range(i, k)])
        assert np.abs(x.T @ second).max() == 0  # main effects orthogonal to every second-order effect
        r = np.corrcoef(x, rowvar=False)[np.triu_indices(k, 1)]
        assert np.abs(r).max() == pytest.approx(largest)
        assert "correlated" in result.metadata["note"]

    @pytest.mark.parametrize("k", [5, 7, 9, 11])
    def test_the_designs_are_the_reference_catalogue_s(self, k: int) -> None:
        """The library's copy of Figure 1 and the catalog's, each read from the paper, are the same runs."""
        entry = next(d for d in reference_designs("jones-nachtsheim-2011") if d["name"].endswith(f"-{k}-factors"))
        printed = np.array([row[1:] for row in entry["runs"]["rows"]], dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = generate_design(_factors(k), "dsd", budget=2 * k + 1, random_state=None)
        assert sorted(map(tuple, _coded(result, k))) == sorted(map(tuple, printed))

    def test_the_design_leaves_no_error_degrees_of_freedom_and_says_so(self) -> None:
        with pytest.warns(UserWarning, match="no degrees of freedom for error"):
            generate_design(_factors(5), "dsd", budget=11)

    def test_a_budget_below_2k_plus_1_names_both_sizes(self) -> None:
        with pytest.raises(ValueError, match=r"needs at least 13 runs \(11 for Jones and Nachtsheim's 2011 design"):
            generate_design(_factors(5), "dsd", budget=10)

    def test_without_a_budget_or_with_enough_the_conference_matrix_design_is_kept(self) -> None:
        for budget in (None, 13):
            result = generate_design(_factors(5), "dsd", budget=budget)
            assert result.n_runs == 13
            assert result.metadata["construction"] != "jones_nachtsheim_2011"

    def test_a_categorical_factor_still_needs_the_conference_matrix_design(self) -> None:
        factors = [*_factors(4), Factor(name="c", type="categorical", levels=["a", "b"])]
        with pytest.raises(ValueError, match="needs at least 14 runs"):
            generate_design(factors, "dsd", budget=11)


class TestNoErrorDegreesOfFreedom:
    """A DSD or OMARS design with nothing left for error warns when built: analyze_omars then has no t-tests."""

    @pytest.mark.parametrize("design_type", ["dsd", "omars"])
    def test_even_factor_default_warns(self, design_type: str) -> None:
        with pytest.warns(UserWarning, match="no degrees of freedom for error.*n_center_points=3"):
            generate_design(_factors(6), design_type)

    @pytest.mark.parametrize(
        ("k", "kwargs"),
        [(5, {}), (4, {}), (4, {"n_center_points": 3}), (6, {"budget": 17}), (4, {"n_replicates": 2})],
        ids=["odd-factor-default", "four-factor-default", "centre-runs", "fake-factors", "replicates"],
    )
    def test_error_degrees_of_freedom_left_do_not_warn(self, k: int, kwargs: dict) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*no degrees of freedom for error")
            generate_design(_factors(k), "dsd", **kwargs)

    @pytest.mark.parametrize(
        ("k", "options", "n_runs"),
        [
            (2, {"model_type": "quadratic"}, 6),
            (3, {"model_type": "interactions"}, 7),
            (3, {"model_type": "interactions", "n_blocks": 2}, 8),
        ],
        ids=["quadratic", "interactions", "blocks"],
    )
    def test_an_optimal_design_of_the_default_size_warns_when_saturated(
        self, k: int, options: dict, n_runs: int
    ) -> None:
        """The intercept, k main effects, the pairs and (quadratic) the squares, and a block effect: as many as runs."""
        with pytest.warns(UserWarning, match=f"no budget was given, and the default is {n_runs} runs for {n_runs} "):
            design = generate_design(_factors(k), "d_optimal", **options)
        assert design.n_runs == n_runs

    def test_an_alias_optimal_design_of_the_default_size_warns_when_saturated(self) -> None:
        with pytest.warns(UserWarning, match="no budget was given, and the default is 7 runs for 7 coefficients"):
            generate_design(_factors(3), "alias_optimal", model_type="interactions", alias_terms="quadratic")

    def test_the_levels_of_a_factor_count_as_the_coefficients_they_take(self) -> None:
        """A factor of 6 levels and one of 2: the intercept and 5 + 1 main effects, more than 2 * 2 + 1 runs."""
        factors = [
            Factor(name=n, type="categorical", levels=list(levels)) for n, levels in (("u", "abcdef"), ("v", "xy"))
        ]
        with pytest.warns(UserWarning, match="the default is 7 runs for 7 coefficients"):
            generate_design(factors, "d_optimal", model_type="main_effects")

    @pytest.mark.parametrize(
        ("k", "options"),
        [
            (3, {"model_type": "main_effects"}),
            (2, {"model_type": "interactions"}),
            (3, {"model_type": "interactions", "n_replicates": 2}),
            (3, {"model_type": "interactions", "budget": 7}),
        ],
        ids=["main-effects", "two-factors", "replicates", "a-budget-given"],
    )
    def test_an_optimal_design_with_runs_for_error_or_a_budget_does_not_warn(self, k: int, options: dict) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*no degrees of freedom for error")
            generate_design(_factors(k), "d_optimal", **options)

    def test_an_optimal_mixture_design_of_the_default_size_does_not_warn(self) -> None:
        """Its default is three runs more than the model has terms."""
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*no degrees of freedom for error")
            generate_design([Factor(name=n, type="mixture") for n in "ABC"], "d_optimal")

    def test_analyze_omars_agrees_with_the_warning(self) -> None:
        with pytest.warns(UserWarning, match="no degrees of freedom for error"):
            design = generate_design(_factors(6), "dsd").design[[f"x{i}" for i in range(6)]]
        result = analyze_omars(design, np.random.default_rng(0).normal(size=len(design)))
        assert result.success
        assert result.initial_error_df == 0
        assert result.details["main_effect_test"].endswith("the design leaves no degrees of freedom for error")
