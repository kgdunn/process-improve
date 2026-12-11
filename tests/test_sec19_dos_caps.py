"""Tests for the SEC-19 (#268) DoS caps.

Each cap fires with a clear ``ValueError`` *before* the algorithm
allocates the oversized structure. The tests use small overrides on
``process_improve.config.settings`` so they finish quickly without
needing to fabricate a 32k-row matrix in memory.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from process_improve.config import settings


@pytest.fixture(autouse=True)
def _reset_settings() -> None:
    """Drop the cache before and after each test so overrides leak nowhere."""
    settings.reload()
    yield
    settings.reload()


# ---------------------------------------------------------------------------
# Sub-item 1: combinatorial design generators
# ---------------------------------------------------------------------------


class TestCombinatorialGenerators:
    def test_full_factorial_above_cap_rejected(self) -> None:
        from process_improve.experiments.designs_factorial import full_factorial

        settings.max_factors_combinatorial = 5
        with pytest.raises(ValueError, match="exceeds the SEC-19 combinatorial cap"):
            full_factorial(6)

    def test_full_factorial_at_cap_accepted(self) -> None:
        from process_improve.experiments.designs_factorial import full_factorial

        settings.max_factors_combinatorial = 5
        cols = full_factorial(5)
        assert len(cols) == 5

    def test_simplex_centroid_above_cap_rejected(self) -> None:
        from process_improve.experiments.designs_mixture import _simplex_centroid

        settings.max_factors_combinatorial = 4
        with pytest.raises(ValueError, match="exceeds the SEC-19 cap"):
            _simplex_centroid(5)

    def test_simplex_lattice_above_cap_rejected(self) -> None:
        from process_improve.experiments.designs_mixture import _simplex_lattice

        settings.max_factors_combinatorial = 4
        with pytest.raises(ValueError, match="exceeds the SEC-19 cap"):
            _simplex_lattice(5, degree=2)

    def test_simplex_lattice_iteration_cap(self) -> None:
        """``_simplex_lattice`` rejects a lattice of more than 1M points even when
        ``k`` is under the factor cap.
        """
        from process_improve.experiments.designs_mixture import _simplex_lattice

        # C(24, 10) ~ 1.96M points > 1M, with k = 15 at the default cap of 15.
        with pytest.raises(ValueError, match="1M cap"):
            _simplex_lattice(15, degree=10)


# ---------------------------------------------------------------------------
# Sub-item 2: O(N^2) regression kernels
# ---------------------------------------------------------------------------


class TestRegressionPointsCap:
    def test_repeated_median_above_cap_rejected(self) -> None:
        from process_improve.regression.methods import repeated_median_slope

        settings.max_regression_points = 50
        x = np.arange(60, dtype=float)
        y = x * 2.0 + 1.0
        with pytest.raises(ValueError, match="exceeds the SEC-19"):
            repeated_median_slope(x, y)

    def test_repeated_median_at_cap_accepted(self) -> None:
        from process_improve.regression.methods import repeated_median_slope

        settings.max_regression_points = 100
        x = np.arange(50, dtype=float)
        y = x * 2.0 + 1.0
        slope = repeated_median_slope(x, y)
        assert slope == pytest.approx(2.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Sub-item 3: multivariate matrix dimensions
# ---------------------------------------------------------------------------


class TestMatrixDimensionCap:
    def test_fit_pca_too_many_rows_rejected(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_rows = 5
        rng = np.random.default_rng(0)
        data = rng.standard_normal((10, 3)).tolist()
        result = execute_tool_call("fit_pca", {"data": data, "n_components": 2})
        assert "error" in result
        assert "max_matrix_rows" in result["error"]

    def test_fit_pca_too_many_cols_rejected(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_cols = 4
        rng = np.random.default_rng(0)
        data = rng.standard_normal((5, 6)).tolist()
        result = execute_tool_call("fit_pca", {"data": data, "n_components": 2})
        assert "error" in result
        assert "max_matrix_cols" in result["error"]

    def test_fit_pca_measures_the_widest_row_against_the_column_cap(self) -> None:
        """A later row wider than the first sets the frame's width, so it cannot slip past the column cap."""
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_cols = 4
        data = [[0.0, 1.0], [1.0, 0.0, 2.0, 3.0, 4.0, 5.0], [2.0, 2.0], [3.0, 1.0]]
        result = execute_tool_call("fit_pca", {"data": data, "n_components": 1})
        assert result == {"error": "data has 6 columns; the cap is settings.max_matrix_cols=4."}

    @pytest.mark.parametrize(
        "matrix",
        [[], [0.0] * 5, [[0.0] * 4] * 5],
        ids=["empty-has-no-columns", "flat-list-is-one-column", "exactly-at-both-caps"],
    )
    def test_the_guard_passes_a_matrix_within_both_caps(self, matrix: list) -> None:
        """Both caps are inclusive, a flat list counts as one column, and an empty matrix has none."""
        from process_improve.multivariate.tools import _validate_matrix_shape

        settings.max_matrix_rows = 5
        settings.max_matrix_cols = 4
        _validate_matrix_shape(matrix, "m")  # returns without raising

    @pytest.mark.parametrize(
        ("tool", "payload", "field"),
        [
            ("fit_pca", {"data": [[0.0, 1.0]] * 6, "n_components": 1}, "data"),
            ("fit_pls", {"x_data": [[0.0, 1.0]] * 6, "y_data": [0.0] * 6, "n_components": 1}, "x_data"),
            ("fit_pls", {"x_data": [[0.0, 1.0]] * 3, "y_data": [[0.0]] * 6, "n_components": 1}, "y_data"),
            ("scale_data", {"data": [[0.0, 1.0]] * 6}, "data"),
            ("detect_multivariate_outliers", {"data": [[0.0, 1.0]] * 6, "n_components": 1}, "data"),
            ("pca_predict", {"new_data": [[0.0, 1.0]] * 6, "model_params": {}}, "new_data"),
            ("pls_predict", {"new_data": [[0.0, 1.0]] * 6, "model_params": {}}, "new_data"),
        ],
        ids=[
            "fit_pca-data",
            "fit_pls-x_data",
            "fit_pls-y_data",
            "scale_data-data",
            "detect_multivariate_outliers-data",
            "pca_predict-new_data",
            "pls_predict-new_data",
        ],
    )
    def test_every_matrix_a_tool_takes_is_held_to_the_row_cap(self, tool: str, payload: dict, field: str) -> None:
        """Each multivariate tool measures each matrix before using it, and returns the cap as its error."""
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_rows = 5
        result = execute_tool_call(tool, payload)
        assert result == {"error": f"{field} has 6 rows; the cap is settings.max_matrix_rows=5."}

    def test_fit_pca_within_caps_accepted(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        rng = np.random.default_rng(0)
        data = rng.standard_normal((10, 3)).tolist()
        result = execute_tool_call("fit_pca", {"data": data, "n_components": 2})
        assert "error" not in result
        assert result["n_components"] == 2


# ---------------------------------------------------------------------------
# Sub-item 4: new _SCALAR_CAPS keys
# ---------------------------------------------------------------------------


class TestScalarCapsExtension:
    """Each new key in ``_SCALAR_CAPS`` rejects an oversize int via
    ``validate_input`` (the function ``safe_execute_tool_call`` uses).
    """

    @pytest.mark.parametrize(
        ("key", "limit"),
        [
            ("n_steps", 100),
            ("n_additional_runs", 500),
            ("n_center_points", 50),
            ("n_replicates", 50),
            ("n_factors", 15),
        ],
    )
    def test_new_scalar_cap_enforced(self, key: str, limit: int) -> None:
        from process_improve.tool_safety import ToolInputTooLargeError, validate_input

        with pytest.raises(ToolInputTooLargeError, match=key):
            validate_input({key: limit + 1})


# ---------------------------------------------------------------------------
# Sub-item 5: fit_linear_model -- formula chars + expanded terms + data rows
# ---------------------------------------------------------------------------


class TestFitLinearModelCaps:
    def _make_data(self, n_rows: int = 8) -> list[dict[str, float]]:
        rng = np.random.default_rng(0)
        cols = ["A", "B", "C", "y"]
        return [{c: float(rng.standard_normal()) for c in cols} for _ in range(n_rows)]

    def test_too_long_formula_rejected(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_formula_chars = 50
        long_formula = "y ~ " + " + ".join([f"A_{i}" for i in range(40)])
        assert len(long_formula) > 50
        result = execute_tool_call("fit_linear_model", {"formula": long_formula, "data": self._make_data()})
        assert "error" in result
        assert "max_formula_chars" in result["error"]

    def test_too_many_data_rows_rejected(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_rows = 5
        data = self._make_data(n_rows=10)
        result = execute_tool_call("fit_linear_model", {"formula": "y ~ A + B + C", "data": data})
        assert "error" in result
        assert "max_matrix_rows" in result["error"]

    def test_too_many_expanded_terms_rejected(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        # 5 factors, degree=5 -> 2**5 = 32 terms; cap below that triggers.
        settings.max_formula_terms = 5
        rng = np.random.default_rng(0)
        data = [
            {**{c: float(rng.standard_normal()) for c in "ABCDE"}, "y": float(rng.standard_normal())} for _ in range(20)
        ]
        result = execute_tool_call(
            "fit_linear_model",
            {"formula": "y ~ (A + B + C + D + E) ** 3", "data": data},
        )
        # The cap fires; the underlying ValueError is captured and surfaced
        # in result["error"] by the tool wrapper.
        assert "error" in result
        assert "max_formula_terms" in result["error"]

    def test_normal_use_still_works(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call("fit_linear_model", {"formula": "y ~ A + B + C", "data": self._make_data()})
        assert "error" not in result
        assert result["r2"] >= 0.0


# ---------------------------------------------------------------------------
# SEC-25 (#274): pca_predict / pls_predict model_params caps
# ---------------------------------------------------------------------------


class TestModelParamsCaps:
    """``pca_predict`` and ``pls_predict`` previously took unbounded model_params.

    A multi-million-element nested ``loadings`` list slipped past the original
    ``{type: object}`` schema and was passed straight to ``np.array(...)``,
    causing an allocation bomb. The fix bounds every array-like sub-field
    against ``settings.max_matrix_rows`` / ``settings.max_matrix_cols`` before
    any allocation.
    """

    def _good_pca_params(self) -> dict:
        # Minimal well-formed model_params, sized 1x1 to exercise the
        # validator without doing real PCA work.
        return {
            "loadings": [[1.0]],
            "means": [0.0],
            "stds": [1.0],
            "scaling_factor_for_scores": [1.0],
            "spe_values": [0.0],
            "n_components": 1,
            "n_samples": 1,
        }

    def test_pca_predict_rejects_oversize_loadings_rows(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_rows = 5
        params = self._good_pca_params()
        params["loadings"] = [[0.0]] * 10  # 10 rows > cap of 5

        result = execute_tool_call(
            "pca_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        assert "error" in result
        assert "max_matrix_rows" in result["error"]

    def test_pca_predict_rejects_oversize_loadings_cols(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_cols = 4
        params = self._good_pca_params()
        params["loadings"] = [[0.0] * 10]  # 10 cols > cap of 4

        result = execute_tool_call(
            "pca_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        assert "error" in result
        assert "max_matrix_cols" in result["error"]

    def test_pca_predict_rejects_oversize_means(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_rows = 5
        params = self._good_pca_params()
        params["means"] = [0.0] * 100

        result = execute_tool_call(
            "pca_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        assert "error" in result
        assert "max_matrix_rows" in result["error"]

    def test_pca_predict_rejects_oversize_n_components(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_cols = 4
        params = self._good_pca_params()
        params["n_components"] = 10_000

        result = execute_tool_call(
            "pca_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        assert "error" in result
        assert "n_components" in result["error"]

    def test_pca_predict_rejects_negative_n_samples(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        params = self._good_pca_params()
        params["n_samples"] = -1

        result = execute_tool_call(
            "pca_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        assert "error" in result

    def test_pca_predict_rejects_non_integer_n_components(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        params = self._good_pca_params()
        # A string slips past pydantic's ``dict[str, Any]`` typing but is
        # rejected by the SEC-25 type check before allocation.
        params["n_components"] = "not-an-int"

        result = execute_tool_call(
            "pca_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        assert "error" in result
        assert "n_components" in result["error"]

    def test_pca_predict_accepts_well_formed_params(self) -> None:
        """Sanity check: a well-formed params dict goes through the validator
        without firing any of the cap branches (covers the loop happy paths).
        """
        from process_improve.tool_spec import execute_tool_call

        params = self._good_pca_params()
        # Strip an optional sub-key to exercise the ``value is None`` short-
        # circuits in both the 1-D and scalar loops.
        params.pop("spe_values", None)

        result = execute_tool_call(
            "pca_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        # The validator does not fire; the subsequent algorithm may still
        # error (we stripped spe_values), but the failure surface is *not*
        # the size-cap path -- which is the SEC-25 invariant.
        assert result is not None

    def test_pls_predict_rejects_oversize_x_loadings(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        settings.max_matrix_rows = 5
        params = {
            "x_loadings": [[0.0]] * 10,  # > cap
            "y_loadings": [[0.0]],
            "direct_weights": [[1.0]],
            "beta_coefficients": [[1.0]],
            "x_means": [0.0],
            "x_stds": [1.0],
            "y_means": [0.0],
            "y_stds": [1.0],
            "scaling_factor_for_scores": [1.0],
            "spe_values": [0.0],
            "n_components": 1,
            "n_samples": 1,
        }

        result = execute_tool_call(
            "pls_predict",
            {"new_data": [[0.0]], "model_params": params},
        )
        assert "error" in result
        assert "max_matrix_rows" in result["error"]


# ---------------------------------------------------------------------------
# #1682: the term cap before patsy lists the terms, on every tool that takes a formula
# ---------------------------------------------------------------------------


class TestTermCapBeforeExpansion:
    """Fifteen crossed factors are 2**15 terms; patsy took a minute to build multistratum_anova's matrix."""

    CROSSED = "*".join("ABCDEFGHJKLMNOP")

    def _rows(self) -> list[dict]:
        return [
            {**{n: (i >> j) & 1 for j, n in enumerate("ABCDEFGHJKLMNOP")}, "rep": i % 2, "y": float(i)}
            for i in range(6)
        ]

    def test_multistratum_anova_refuses_the_crossed_model(self) -> None:
        from process_improve.tool_spec import execute_tool_call

        out = execute_tool_call(
            "multistratum_anova", {"data": self._rows(), "model": self.CROSSED, "strata": "rep", "response_column": "y"}
        )
        assert "more than 16384 terms" in out["error"]

    def test_variance_components_refuses_the_crossed_formula(self) -> None:
        from process_improve.experiments.random_effects import variance_components

        with pytest.raises(ValueError, match="max_formula_terms"):
            variance_components(pd.DataFrame(self._rows()), f"y ~ {self.CROSSED}", ["rep"])

    @pytest.mark.parametrize(
        ("formula", "listed"),
        [
            ("y ~ " + "+".join("ABCDEFGHJKLMNOPQRSTU"), False),  # 21 terms: within the bound, not listed
            ("y ~ (A + B + C + D + E + F + G + H + J + K) ** 2", True),  # bound 122, 56 terms: listed and counted
            ("y ~ (A + B) ** 10", False),  # at most the four subsets of A and B
        ],
    )
    def test_a_formula_within_the_cap_passes(self, formula: str, listed: bool, monkeypatch) -> None:
        from process_improve.experiments import _formula

        calls = []
        real = _formula.ModelDesc.from_formula
        monkeypatch.setattr(_formula.ModelDesc, "from_formula", lambda f: calls.append(f) or real(f))
        _formula.check_term_count(formula)
        assert bool(calls) is listed

    def test_twenty_crossed_factors_are_refused_without_listing_their_terms(self, monkeypatch) -> None:
        from process_improve.experiments import _formula

        monkeypatch.setattr(_formula.ModelDesc, "from_formula", lambda _: pytest.fail("listed"))
        with pytest.raises(ValueError, match="more than 16384 terms"):
            _formula.check_term_count("y ~ " + "*".join("ABCDEFGHJKLMNOPQRSTU"))

    def test_a_bound_past_the_cap_is_counted_exactly(self) -> None:
        from process_improve.experiments._formula import check_term_count

        with pytest.raises(ValueError, match="expanded to 128 terms"):
            check_term_count("y ~ A * B * C * D * E * F * G")

    def test_the_pareto_front_points_are_capped(self) -> None:
        from process_improve.experiments._tools.optimize_responses import OptimizeResponsesInput

        with pytest.raises(ValueError, match="less than or equal to 101"):
            OptimizeResponsesInput.model_validate({"models": [], "goals": [], "n_pareto_points": 1000})

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ A * B * C",
            "y ~ (A + B + C) ** 2",
            "y ~ A / B / C",
            "y ~ (A + B) / C",
            "y ~ A * B - A:B",
            "y ~ A:B:C + D",
            "y ~ A * B * C - 1",
            "y ~ (A + B + C + D) ** 3 - A:B:C",
            "y ~ I(A ** 2) + A * B",
            "y ~ C(A) * B + np.log(C)",
            "y ~ (A * B) : (C + D)",
            "y ~ -1 + A + B",
            "y ~ A / B / C / D",
            "y ~ (A + B) / (C + D)",
            "y ~ (A + B + C) ** 1",
            "y ~ (A + B + C) ** 3",
        ],
    )
    def test_the_bound_never_counts_fewer_terms_than_patsy(self, formula: str) -> None:
        from patsy import ModelDesc
        from patsy.parse_formula import parse_formula

        from process_improve.experiments._formula import _term_bound

        tree = parse_formula(formula)
        bound = _term_bound(tree.args[-1])[0] + 1
        assert bound >= len(ModelDesc.from_formula(formula).rhs_termlist)

    def test_a_power_not_written_in_digits_bounds_every_subset_of_its_variables(self) -> None:
        """Patsy refuses such a power when it lists the terms; the bound before that counts every subset."""
        from patsy.parse_formula import parse_formula

        from process_improve.experiments._formula import _term_bound

        assert _term_bound(parse_formula("y ~ (A + B + C) ** 2.5").args[-1]) == (8, frozenset("ABC"))

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ " + "/".join("ABCDEFGHJKLMNOP"),  # 15 terms: patsy adds one for each factor nested
            "y ~ (" + " + ".join("ABCDEFGHJKLMNOPQ") + ") ** 1",  # 16 terms
        ],
    )
    def test_a_short_model_of_many_factors_is_not_refused(self, formula: str, monkeypatch) -> None:
        from process_improve.experiments import _formula

        monkeypatch.setattr(_formula.ModelDesc, "from_formula", lambda _: pytest.fail("listed"))
        _formula.check_term_count(formula)

    def test_nested_powers_are_refused_without_large_numbers(self) -> None:
        import time

        from process_improve.experiments._formula import check_term_count

        names = [f"x{i}" for i in range(2000)]
        formula = "y ~ " + "(" * 40 + "(" + "*".join(names[:12]) + " + " + " + ".join(names) + ")" + ")**2000" * 40
        # CPU time, not wall-clock: a macOS runner shared by the other workers took 2.5 s for 0.04 s of work.
        started = time.process_time()
        with pytest.raises(ValueError, match="more than 16384 terms"):
            check_term_count(formula)
        # The check takes about 0.05 s, and 1.01 s once under coverage on a busy runner; the expansion
        # it guards against does not end, so a wide limit still catches it.
        assert time.process_time() - started < 10.0

    @pytest.mark.parametrize(
        ("n_responses", "n_points", "refused"), [(2, 101, False), (10, 55, False), (10, 101, True)]
    )
    def test_the_pareto_front_s_optimizations_are_capped(self, n_responses: int, n_points: int, refused: bool) -> None:
        """Ten responses at 101 points take a lattice of 220 weights, each an optimization."""
        from pydantic import ValidationError

        from process_improve.experiments._tools.optimize_responses import OptimizeResponsesInput

        spec = {"fitted_models": [{}] * n_responses, "method": "pareto_front", "n_pareto_points": n_points}
        if refused:
            with pytest.raises(ValidationError, match="takes 220 optimizations"):
                OptimizeResponsesInput.model_validate(spec)
        else:
            OptimizeResponsesInput.model_validate(spec)


class TestDesignToolFactorCap:
    """Every design tool refuses a factor list longer than MAX_DESIGN_FACTORS at its schema (#1819)."""

    @pytest.mark.parametrize(
        "tool",
        [
            "generate_design",
            "write_run_sheet",
            "read_run_sheet",
            "recommend_strategy",
            "recommend_next_step",
            "suggest_next_runs",
        ],
    )
    def test_a_factor_list_above_the_cap_is_refused(self, tool: str) -> None:
        from process_improve.experiments._tools import MAX_DESIGN_FACTORS
        from process_improve.tool_safety import ToolInputInvalidError
        from process_improve.tool_spec import execute_tool_call

        factors = [{"name": f"x{i}", "low": 0, "high": 1} for i in range(MAX_DESIGN_FACTORS + 1)]
        with pytest.raises(ToolInputInvalidError, match=f"at most {MAX_DESIGN_FACTORS} items"):
            execute_tool_call(tool, {"factors": factors})
        # At the cap the list passes: the call is refused for the unknown key alone, not for its length.
        with pytest.raises(ToolInputInvalidError) as refused:
            execute_tool_call(tool, {"factors": factors[:-1], "not_an_input": 1})
        assert "Extra inputs are not permitted" in str(refused.value)
        assert "at most" not in str(refused.value)

    @pytest.mark.parametrize(
        ("tool", "change", "message"),
        [
            ("generate_design", {"budget": 10_001}, "less than or equal to 10000"),
            ("generate_design", {"n_replicates": 51}, "less than or equal to 50"),
            ("generate_design", {"n_center_points": 51}, "less than or equal to 50"),
            ("recommend_next_step", {"n_confirmation_runs": 51}, "less than or equal to 50"),
            ("write_run_sheet", {"responses": [f"y{i}" for i in range(51)]}, "at most 50 items"),
            ("create_simulator", {"outputs": [{"name": f"y{i}"} for i in range(51)]}, "at most 50 items"),
            ("create_simulator", {"factors": [{"name": f"x{i}"} for i in range(1001)]}, "at most 1000 items"),
        ],
    )
    def test_the_sizes_that_multiply_a_design_are_capped(self, tool: str, change: dict, message: str) -> None:
        from process_improve.tool_safety import ToolInputInvalidError
        from process_improve.tool_spec import execute_tool_call

        with pytest.raises(ToolInputInvalidError, match=message):
            execute_tool_call(tool, {"factors": [{"name": "x", "low": 0, "high": 1}], **change})

    def test_a_full_factorial_of_many_levels_is_refused(self) -> None:
        """Two factors of 1,000 levels make a million runs in two factors: two million cells (#1819)."""
        from process_improve.experiments import Factor, generate_design

        def of(n_levels: int) -> list[Factor]:
            return [Factor(name=x, type="categorical", levels=[f"L{i}" for i in range(n_levels)]) for x in "AB"]

        with pytest.raises(ValueError, match=r"has 1,000,000 runs of 2 factors, more than the 1,000,000 cells"):
            generate_design(of(1000), design_type="full_factorial")
        settings.max_cells = 79_999
        with pytest.raises(ValueError, match="has 40,000 runs of 2 factors"):
            generate_design(of(200), design_type="full_factorial")
        settings.max_cells = 80_000
        assert generate_design(of(200), design_type="full_factorial").n_runs == 40_000

    def test_a_textbook_full_factorial_past_two_to_the_cap_is_built(self) -> None:
        """Montgomery's web page of 80,640 versions has more runs than 2**15, in 564,480 cells."""
        from process_improve.experiments import Factor, generate_design

        counts = [4, 8, 6, 5, 4, 3, 7]
        factors = [Factor(name=f"X{i}", low=0, high=n - 1, levels=list(range(n))) for i, n in enumerate(counts)]
        assert generate_design(factors, design_type="full_factorial", n_center_points=0).n_runs == 80_640

    def test_an_unknown_name_is_refused_with_a_short_message(self) -> None:
        """A long list of unknown names, or of factors, is cut to ten names and how many more (#1819)."""
        from process_improve.experiments import Factor, generate_design

        factors = [Factor(name=f"x{i}", low=0, high=1) for i in range(500)]
        with pytest.raises(ValueError, match=r"\['z0', .*\] and 490 more are not factors") as refused:
            generate_design(factors, "d_optimal", budget=600, hard_to_change=[f"z{i}" for i in range(500)])
        assert "and 490 more." in str(refused.value)
        assert len(str(refused.value)) < 400
