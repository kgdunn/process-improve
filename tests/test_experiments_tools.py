"""Tests that exercise the LLM tool wrappers in ``experiments/tools.py``.

The wrappers themselves are thin try/except shells around already-tested
APIs, but they were previously uncovered because no test invoked them
through ``execute_tool_call``. Each test here drives one wrapper end to
end (success path) and, where cheap, also exercises its except-branch.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments import datasets

# execute_tool_call calls discover_tools(), which imports
# process_improve.experiments.tools and triggers all @tool_spec
# registrations - no explicit import is needed here.
from process_improve.tool_safety import ToolInputInvalidError
from process_improve.tool_spec import execute_tool_call

# ---------------------------------------------------------------------------
# create_factorial_design
# ---------------------------------------------------------------------------


class TestCreateFactorialDesign:
    def test_basic_three_factor(self) -> None:
        """Three-factor full factorial should return 8 runs."""
        result = execute_tool_call(
            "create_factorial_design",
            {"n_factors": 3, "factor_names": ["Temperature", "Pressure", "Time"]},
        )
        assert "error" not in result
        assert result["n_runs"] == 8
        assert result["n_factors"] == 3
        assert result["factor_names"] == ["Temperature", "Pressure", "Time"]
        assert set(result["design"][0]) == {"Temperature", "Pressure", "Time"}

    def test_default_factor_names(self) -> None:
        """Without explicit names the wrapper should still succeed."""
        result = execute_tool_call("create_factorial_design", {"n_factors": 2})
        assert "error" not in result
        assert result["n_runs"] == 4
        assert result["factor_names"] == ["A", "B"]
        assert set(result["design"][0]) == {"A", "B"}

    @pytest.mark.parametrize("names", [["T", "P"], ["T", "P", "Q", "R"], ["T", "T", "P"]])
    def test_names_must_match_n_factors(self, names: list[str]) -> None:
        """Two names with n_factors=3 used to give a 2-factor design reported as 3 factors."""
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call("create_factorial_design", {"n_factors": 3, "factor_names": names})

    def test_invalid_n_factors_returns_error(self) -> None:
        """A bad n_factors is rejected by the pydantic Field constraint."""
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call("create_factorial_design", {"n_factors": 0})

    def test_a_design_over_the_factor_cap_is_an_error_envelope(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The SEC-19 cap on 2**k rows comes back as {"error": ...} naming the cap."""
        from process_improve.config import settings

        monkeypatch.setattr(settings, "max_factors_combinatorial", 3)
        result = execute_tool_call("create_factorial_design", {"n_factors": 4})
        assert set(result) == {"error"}
        assert result["error"].startswith("nfactors=4 exceeds the SEC-19 combinatorial cap of 3;")


# ---------------------------------------------------------------------------
# fit_linear_model
# ---------------------------------------------------------------------------


_SAFE_FIT_DATA = [
    {"A": -1, "B": -1, "y": 28.0},
    {"A": 1, "B": -1, "y": 36.0},
    {"A": -1, "B": 1, "y": 18.0},
    {"A": 1, "B": 1, "y": 31.0},
]


class TestFitLinearModel:
    def test_two_factor_factorial_fit(self) -> None:
        """A 2^2 factorial should fit cleanly."""
        result = execute_tool_call(
            "fit_linear_model",
            {
                "formula": "y ~ A*B",
                "data": [
                    {"A": -1, "B": -1, "y": 28.0},
                    {"A": 1, "B": -1, "y": 36.0},
                    {"A": -1, "B": 1, "y": 18.0},
                    {"A": 1, "B": 1, "y": 31.0},
                ],
            },
        )
        assert "error" not in result
        assert "coefficients" in result
        assert "r2" in result
        assert "summary_text" in result
        assert isinstance(result["summary_text"], str)

    def test_main_effects_only(self) -> None:
        """A '+' main-effects formula should still fit."""
        result = execute_tool_call(
            "fit_linear_model",
            {
                "formula": "y ~ A + B",
                "data": [
                    {"A": -1, "B": -1, "y": 28.0},
                    {"A": 1, "B": -1, "y": 36.0},
                    {"A": -1, "B": 1, "y": 18.0},
                    {"A": 1, "B": 1, "y": 31.0},
                ],
            },
        )
        assert "error" not in result
        assert "coefficients" in result

    # ---- SEC-01: patsy-formula code-execution guard -----------------------
    # Patsy evaluates formula terms as Python, so an untrusted formula is an
    # RCE vector. The wrapper now rejects anything that is not a plain
    # Wilkinson formula over the data columns, *before* it reaches patsy, so
    # these never hit patsy's eval (which also avoids the Python 3.13
    # traceback INTERNALERROR seen previously).

    def test_rce_formula_is_rejected_without_side_effect(self, tmp_path) -> None:
        """A malicious formula must return an error and must not execute code."""
        sentinel = tmp_path / "pwned"
        malicious = f"y ~ A + I(__import__('os').system('touch {sentinel}'))"
        result = execute_tool_call(
            "fit_linear_model",
            {"formula": malicious, "data": _SAFE_FIT_DATA},
        )
        assert "error" in result
        assert not sentinel.exists(), "formula was evaluated - RCE guard failed"

    def test_unknown_identifier_is_rejected(self) -> None:
        """A formula referencing a non-column name (e.g. numpy) is rejected."""
        result = execute_tool_call(
            "fit_linear_model",
            {"formula": "y ~ A + np", "data": _SAFE_FIT_DATA},
        )
        assert "error" in result
        assert "unknown name" in result["error"]


# ---------------------------------------------------------------------------
# generate_design
# ---------------------------------------------------------------------------


class TestGenerateDesign:
    def test_full_factorial(self) -> None:
        """A 3-factor full factorial via the tool should give 8 + 3 center pts."""
        result = execute_tool_call(
            "generate_design",
            {
                "factors": [
                    {"name": "A", "low": 0, "high": 10},
                    {"name": "B", "low": 0, "high": 10},
                    {"name": "C", "low": 0, "high": 10},
                ],
                "design_type": "full_factorial",
                "n_center_points": 0,
            },
        )
        assert "error" not in result
        assert result["n_runs"] == 8
        assert result["n_factors"] == 3
        assert "design_coded" in result
        assert "design_actual" in result
        assert "run_order" in result

    def test_fractional_factorial_with_resolution(self) -> None:
        """A 5-factor resolution III fractional factorial fires the optional-metadata
        branches in the wrapper (generators / defining_relation / resolution).
        """
        result = execute_tool_call(
            "generate_design",
            {
                "factors": [{"name": n, "low": 0, "high": 10} for n in "ABCDE"],
                "design_type": "fractional_factorial",
                "resolution": 3,
                "n_center_points": 0,
            },
        )
        assert "error" not in result
        assert result["n_runs"] == 8
        # At least one of the optional-metadata branches should fire.
        assert "generators" in result or "defining_relation" in result or "resolution" in result

    def test_ccd_alpha_branch(self) -> None:
        """A CCD design exercises the alpha-output branch."""
        result = execute_tool_call(
            "generate_design",
            {
                "factors": [
                    {"name": "T", "low": 150, "high": 200, "units": "degC"},
                    {"name": "P", "low": 1, "high": 5, "units": "bar"},
                ],
                "design_type": "ccd",
                "alpha": "rotatable",
                "n_center_points": 0,
            },
        )
        assert "error" not in result
        assert "alpha" in result

    def test_dataclass_metadata_is_returned_as_plain_json(self) -> None:
        """The OMARS search report is a dataclass; the tool hands it back as a JSON-serializable dict."""
        result = execute_tool_call(
            "generate_design",
            {
                "factors": [{"name": name, "low": -1, "high": 1} for name in "ABC"],
                "design_type": "omars_ilp",
                "budget": 13,
            },
        )
        report = result["metadata"]["omars_search"]
        assert isinstance(report, dict)
        assert report["n_factors"] == 3
        json.dumps(result)

    def test_frame_metadata_becomes_records(self) -> None:
        from process_improve.experiments._tools.generate_design import _jsonable

        frame = pd.DataFrame({"run": [1, 2], "block": ["a", "b"]})
        assert _jsonable({"blocks": [frame]}) == {"blocks": [[{"run": 1, "block": "a"}, {"run": 2, "block": "b"}]]}

    def test_invalid_factor_returns_error(self) -> None:
        """A continuous factor without low/high should be reported as an error."""
        result = execute_tool_call(
            "generate_design",
            {"factors": [{"name": "broken"}]},
        )
        assert "error" in result


# ---------------------------------------------------------------------------
# evaluate_design
# ---------------------------------------------------------------------------


class TestEvaluateDesign:
    def test_a_fraction_given_as_runs_has_its_resolution(self) -> None:
        """#1679: resolution and defining_relation were null for a half fraction given as runs, without generators."""
        rows = [{"A": a, "B": b, "C": c, "D": a * b * c} for c, b, a in itertools.product((-1, 1), repeat=3)]
        asked = {"design_matrix": rows, "model": "main_effects", "metric": ["resolution", "defining_relation"]}
        out = execute_tool_call("evaluate_design", asked)
        assert (out["resolution"], out["roman"], out["defining_relation"]) == (4, "IV", ["I=ABCD"])

    def test_each_coefficient_s_standard_error_per_sigma_and_at_sigma(self) -> None:
        """#1679: a plan states each coefficient's standard error; 2^3 runs give sigma / sqrt(8)."""
        rows = [{"A": a, "B": b, "C": c} for c, b, a in itertools.product((-1, 1), repeat=3)]
        asked = {"design_matrix": rows, "model": "main_effects", "metric": "estimation_efficiency"}
        per_sigma = execute_tool_call("evaluate_design", asked)["estimation_efficiency"]["A"]
        at_sigma = execute_tool_call("evaluate_design", asked | {"sigma": 2.0})["estimation_efficiency"]["A"]
        assert per_sigma["relative_standard_error"] == pytest.approx(8**-0.5)
        assert "standard_error" not in per_sigma
        assert at_sigma["standard_error"] == pytest.approx(2 * 8**-0.5)

    def test_the_blocks_enter_the_model_as_the_note_says(self) -> None:
        """#1679: the note asked for a formula with '+ Block', and the tool took only the named models."""
        rows = [
            {"A": a, "B": b, "C": c, "Block": 1 if a * b * c == 1 else 2}
            for c, b, a in itertools.product((-1, 1), repeat=3)
        ]
        asked = {"design_matrix": rows, "model": "main_effects", "metric": "degrees_of_freedom"}
        unblocked = execute_tool_call("evaluate_design", asked)
        note = unblocked["notes"]["blocks"]
        assert note.endswith("Give the model as 'A + B + C + Block' to include them as a categorical factor.")
        blocked = execute_tool_call("evaluate_design", asked | {"model": "A + B + C + Block"})
        assert (unblocked["degrees_of_freedom"]["residual"], blocked["degrees_of_freedom"]["residual"]) == (4, 3)
        assert "notes" not in blocked

    @pytest.mark.parametrize(
        ("model", "refusal"),
        [
            ("interaction", "neither a named model (main_effects, interactions, quadratic"),
            ("A + " * 600 + "B", "no call is shallow enough"),  # patsy's evaluator recursed
            (
                "(" * 250 + "A" + ")" * 250,
                "250 parentheses open at once, and the limit is 199",
            ),  # patsy's tokenizer asserted
            ("A + B + I(A ** 0.5)", "missing values"),  # undefined at A = -1: the runs were dropped unsaid
            ("(A + B + C + Block) ** 2 + " + " + ".join(["A"] * 2000), "max_formula_chars"),
            ("A * B * C * Block * " + " * ".join(f"I(A ** {k})" for k in range(2, 10)), "max_formula_terms"),
        ],
    )
    def test_a_formula_the_server_will_not_build_is_refused(self, model: str, refusal: str) -> None:
        """A formula is refused for an unknown name, its length, its terms, its depth and a run it is not defined at."""
        rows = [
            {"A": a, "B": b, "C": c, "Block": 1 if a * b * c == 1 else 2}
            for c, b, a in itertools.product((-1, 1), repeat=3)
        ]
        result = execute_tool_call("evaluate_design", {"design_matrix": rows, "model": model})
        assert refusal in result["error"]

    def test_an_empty_model_is_refused(self) -> None:
        rows = [{"A": a, "B": b} for a in (-1, 1) for b in (-1, 1)]
        with pytest.raises(ToolInputInvalidError, match="model"):
            execute_tool_call("evaluate_design", {"design_matrix": rows, "model": ""})

    def test_a_model_of_components_in_groups_is_held_to_the_term_cap(self) -> None:
        """A mixture-process model's name counted as one term; 4 + 4 factors made 300 columns past the cap of 100."""
        names = ["x0", "x1", "x2", "x3"]
        rng = np.random.default_rng(0)
        blends = rng.dirichlet(np.ones(4), size=30)
        rows = [
            dict(zip(names, blend, strict=True)) | {f"P{j}": float(rng.choice([-1, 1])) for j in range(4)}
            for blend in blends
        ]
        region = {
            "kind": "mixture_process",
            "factors": [{"name": n, "type": "mixture", "low": 0, "high": 1} for n in names]
            + [{"name": f"P{j}", "low": -1, "high": 1} for j in range(4)],
        }
        asked = {"design_matrix": rows, "region": region, "metric": "degrees_of_freedom"}
        result = execute_tool_call("evaluate_design", asked | {"model": "scheffe_cubic * quadratic"})
        assert "settings.max_formula_terms=100" in result["error"]
        assert "error" not in execute_tool_call("evaluate_design", asked | {"model": "scheffe_linear * main_effects"})

        """Evaluate D-efficiency on a 2^2 factorial via the tool wrapper."""
        result = execute_tool_call(
            "evaluate_design",
            {
                "design_matrix": [
                    {"A": -1, "B": -1},
                    {"A": 1, "B": -1},
                    {"A": -1, "B": 1},
                    {"A": 1, "B": 1},
                ],
                "metric": "d_efficiency",
                "model": "interactions",
            },
        )
        assert "error" not in result
        # d_efficiency should appear somewhere in the result dict.
        flat = str(result)
        assert "d_efficiency" in flat or "D-efficiency" in flat

    def test_column_correlation_with_the_squares_as_alias_terms(self) -> None:
        """The tool passes ``alias_terms`` on, and the matrix comes back as JSON: ``None`` where a term is constant."""
        runs = [{"A": a, "B": b} for a in (-1, 1) for b in (-1, 1)]
        asked = {"design_matrix": runs, "model": "main_effects", "metric": "column_correlation"}
        found = execute_tool_call("evaluate_design", asked | {"alias_terms": "quadratic"})["column_correlation"]
        assert found["alias_terms"] == ["A:B", "I(A ** 2)", "I(B ** 2)"]
        assert found["constant_terms"] == ["I(A ** 2)", "I(B ** 2)"]
        assert found["matrix"][0] == [1.0, 0.0, 0.0, None, None]
        with pytest.raises(ToolInputInvalidError, match="alias_terms"):
            execute_tool_call("evaluate_design", {"design_matrix": runs, "alias_terms": "cubic"})

    def test_invalid_metric_returns_error(self) -> None:
        """An unknown metric name should be reported as an error."""
        result = execute_tool_call(
            "evaluate_design",
            {
                "design_matrix": [
                    {"A": -1, "B": -1},
                    {"A": 1, "B": -1},
                    {"A": -1, "B": 1},
                    {"A": 1, "B": 1},
                ],
                "metric": "definitely_not_a_real_metric_name",
            },
        )
        assert "error" in result

    @pytest.mark.parametrize(("n_factors", "left_out"), [(10, False), (20, True)])
    def test_a_matrix_of_more_terms_than_the_cap_is_left_out(self, n_factors: int, left_out: bool) -> None:
        """20 factors and their interactions (211 terms) returned 930 KB; 10 (56 terms) keep the matrices (#1682)."""
        settings = np.random.default_rng(1).choice([-1, 1], size=(n_factors + 5, n_factors)).tolist()
        rows = [{f"x{j}": value for j, value in enumerate(row)} for row in settings]
        metrics = ["information_matrix", "correlation", "column_correlation", "alias_structure", "confounding"]
        result = execute_tool_call(
            "evaluate_design", {"design_matrix": rows, "model": "interactions", "metric": metrics}
        )
        assert "error" not in result, result
        assert ("matrix" not in result["column_correlation"]) is left_out
        assert ("xtx" not in result["information_matrix"]) is left_out
        assert ("left_out" in result["correlation"]) is left_out
        assert "max_abs_r" in result["column_correlation"]  # the summary stays
        assert (len(json.dumps(result, default=str)) < 20_000) is left_out  # 930 KB before

    def test_the_matrices_of_a_model_the_runs_can_estimate_are_left_out(self) -> None:
        """256 runs estimate 20 factors' interactions: the inverse and the estimates' correlations exist (#1693)."""
        settings = np.random.default_rng(2).choice([-1, 1], size=(256, 20)).tolist()
        rows = [{f"x{j}": value for j, value in enumerate(row)} for row in settings]
        metrics = ["information_matrix", "estimate_correlation"]
        result = execute_tool_call(
            "evaluate_design", {"design_matrix": rows, "model": "interactions", "metric": metrics}
        )
        assert "error" not in result, result
        assert result["information_matrix"]["left_out"].startswith("xtx, inverse, estimate_correlations:")
        assert "matrix" not in result["estimate_correlation"]
        assert "by_pair" in result["estimate_correlation"]

    def test_an_alias_matrix_is_left_out_by_its_longer_side(self) -> None:
        """30 main effects (31 rows) against their 435 interactions (columns): 277 KB before (#1693)."""
        settings = np.random.default_rng(3).choice([-1, 1], size=(40, 30)).tolist()
        rows = [{f"x{j}": value for j, value in enumerate(row)} for row in settings]
        asked = {"design_matrix": rows, "model": "main_effects", "metric": ["alias_matrix", "information_matrix"]}
        result = execute_tool_call("evaluate_design", asked)
        assert "error" not in result, result
        assert "matrix" not in result["alias_matrix"]
        assert result["alias_matrix"]["max_abs"] > 0
        assert "xtx" in result["information_matrix"], "31 terms: within the cap"


# ---------------------------------------------------------------------------
# analyze_experiment
# ---------------------------------------------------------------------------


def _dsd_rows(n_center_points: int | None, sigma: float = 0.5, seed: int = 5) -> list[dict]:
    """Eight-factor DSD runs, coded, with a response in which A, C, F and A:C are active."""
    from process_improve.experiments import Factor, TrueProcess, generate_design

    factors = [Factor(name=name, low=-1, high=1) for name in "ABCDEFGH"]
    kwargs = {} if n_center_points is None else {"n_center_points": n_center_points}
    design = generate_design(factors, design_type="dsd", **kwargs).design.drop(columns="RunOrder")
    truth = TrueProcess({"Intercept": 50, "A": 6, "C": -4, "F": 5, "A:C": 4}, sigma=sigma)
    return design.assign(y=truth.simulate(design, random_state=seed)).to_dict("records")


#: The corners of a 2^2 design, each run twice, with a little noise on each run.
_FOUR_CORNERS_TWICE = [
    (a, b, noise)
    for (a, b), noise in zip(
        [(-1, -1), (1, -1), (-1, 1), (1, 1)] * 2, [0.3, -0.2, 0.1, -0.4, -0.1, 0.2, 0.4, -0.3], strict=True
    )
]


class TestAnalyzeOmars:
    """The staged DSD / OMARS analysis, reachable as a tool."""

    def test_finds_the_active_main_effects_and_interaction_of_a_dsd(self) -> None:
        result = execute_tool_call("analyze_omars", {"design_matrix": _dsd_rows(3), "response_column": "y"})
        assert result["success"] is True
        assert sorted(result["active_main_effects"]) == ["A", "C", "F"]
        assert result["active_interactions"] == ["A:C"]
        assert result["active_quadratics"] == []
        assert result["model_formula"] == "y ~ A + C + F + A:C"

    def test_its_model_formula_fits_and_optimises_through_the_other_tools(self) -> None:
        rows = _dsd_rows(3)
        formula = execute_tool_call("analyze_omars", {"design_matrix": rows, "response_column": "y"})["model_formula"]
        fit = execute_tool_call(
            "analyze_experiment",
            {"design_matrix": rows, "response_column": "y", "model": formula, "analysis_type": "coefficients"},
        )
        best = execute_tool_call(
            "optimize_responses",
            {"fitted_models": [fit], "goals": [{"response": "y", "goal": "maximize", "low": 30, "high": 80}]},
        )
        assert best["desirability"]["optimal_coded"] == pytest.approx({"A": 1, "C": 1, "F": 1}, abs=1e-6)

    def test_a_dsd_without_error_degrees_of_freedom_is_judged_by_the_size_of_its_main_effects(self) -> None:
        """The 17-run DSD of eight factors fills every degree of freedom of the full second-order model."""
        result = execute_tool_call("analyze_omars", {"design_matrix": _dsd_rows(None), "response_column": "y"})
        assert result["success"] is True
        assert result["initial_error_df"] == 0
        assert result["initial_rmse"] is None  # nothing estimates the error before the main effects are judged
        assert result["details"]["found_by_size"] == ["A", "F", "C"]
        assert result["model_formula"] == "y ~ A + C + F + A:C"  # the model the response was made from
        json.dumps(result)

    def test_a_design_without_error_and_without_the_structure_reports_failure(self) -> None:
        """Ten runs of three factors fill the full second-order model, and the main effects are not orthogonal."""
        runs = [(0, 1, -1), (1, 0, -1), (0, 0, -1), (0, -1, 0), (-1, 0, 1)]
        runs += [(-1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, 0, 0), (-1, -1, 0)]
        rows = [{"A": a, "B": b, "C": c, "y": float(i % 4)} for i, (a, b, c) in enumerate(runs)]
        result = execute_tool_call("analyze_omars", {"design_matrix": rows, "response_column": "y"})
        assert result["success"] is False
        assert result["model_formula"] is None

    def test_run_order_and_block_columns_are_not_factors(self) -> None:
        rows = [dict(row, RunOrder=i, Block=1) for i, row in enumerate(_dsd_rows(3))]
        result = execute_tool_call("analyze_omars", {"design_matrix": rows, "response_column": "y"})
        assert result["factor_names"] == list("ABCDEFGH")

    def test_an_unknown_response_column_is_an_error(self) -> None:
        result = execute_tool_call("analyze_omars", {"design_matrix": _dsd_rows(3), "response_column": "z"})
        assert "response_column 'z'" in result["error"]

    def test_an_unknown_factor_name_is_an_error(self) -> None:
        result = execute_tool_call(
            "analyze_omars", {"design_matrix": _dsd_rows(3), "response_column": "y", "factor_names": ["A", "Q"]}
        )
        assert "['Q']" in result["error"]


class TestAnalyzeExperiment:
    def test_the_tool_leaves_out_the_matrix_only_the_python_caller_uses(self) -> None:
        """The coefficients come with the inverse of X'X for feasible_region, which no tool calls."""
        rows = [{"A": a, "B": b, "y": 30.0 + 4 * a - 6 * b + noise} for a, b, noise in _FOUR_CORNERS_TWICE]
        request = {"design_matrix": rows, "response_column": "y", "model": "y ~ A*B", "analysis_type": "coefficients"}
        result = execute_tool_call("analyze_experiment", request)
        assert [row["term"] for row in result["coefficients"]] == ["Intercept", "A", "B", "A:B"]
        assert "estimate_correlations" in result
        assert "unscaled_covariance" not in result

    @pytest.mark.parametrize(
        ("transform", "key", "value"),
        [
            (["power", 0.5], "power_exponent", 0.5),
            (["box_cox", 0, 3], "box_cox_shift", 3.0),
            (["angular", 60], "angular_trials", 60),
        ],
    )
    def test_a_transform_with_its_parameters_is_a_list(self, transform: list, key: str, value: float) -> None:
        # Whole numbers, as counts out of 60 trials must be.
        rows = [{"A": a, "B": b, "y": round(30 + 4 * a - 6 * b + 5 * noise)} for a, b, noise in _FOUR_CORNERS_TWICE]
        request = {"design_matrix": rows, "response_column": "y", "model": "y ~ A + B", "transform": transform}
        assert execute_tool_call("analyze_experiment", request)["model_summary"][key] == value

    def test_shifts_are_searched_with_the_power_and_their_grid_is_left_out(self) -> None:
        rows = [{"A": a, "B": b, "y": 2.0 + 4 * a - 6 * b + noise} for a, b, noise in _FOUR_CORNERS_TWICE]
        request = {"design_matrix": rows, "response_column": "y", "model": "y ~ A + B", "analysis_type": "box_cox"}
        shifted = execute_tool_call("analyze_experiment", {**request, "box_cox_shifts": [9.0, 12.0, 20.0]})
        found = shifted["box_cox"]["shifted"]
        assert set(found) == {"lambda", "shift", "sse", "residual_df", "at_end", "confidence_level", "regions"}
        assert "error" in shifted["box_cox"], "a response below 0 has no power alone, but a shift"
        with pytest.raises(ToolInputInvalidError, match="box_cox_shifts"):
            execute_tool_call("analyze_experiment", {**request, "box_cox_shifts": [9.0]})
        with pytest.raises(ToolInputInvalidError, match="transform"):
            execute_tool_call("analyze_experiment", {**request, "transform": ["box_cox", 0, 1, 2]})
        with pytest.raises(ToolInputInvalidError, match="transform"):
            execute_tool_call("analyze_experiment", {**request, "transform": ["power", True]})
        with pytest.raises(ToolInputInvalidError, match="box_cox_shifts"):
            execute_tool_call("analyze_experiment", {**request, "box_cox_shifts": [False, True]})

    def test_anova_on_factorial(self) -> None:
        """ANOVA on a replicated 2^2 design should succeed."""
        result = execute_tool_call(
            "analyze_experiment",
            {
                "design_matrix": [
                    {"A": -1, "B": -1, "y": 28.0},
                    {"A": 1, "B": -1, "y": 36.0},
                    {"A": -1, "B": 1, "y": 18.0},
                    {"A": 1, "B": 1, "y": 31.0},
                    {"A": -1, "B": -1, "y": 27.5},
                    {"A": 1, "B": -1, "y": 36.5},
                    {"A": -1, "B": 1, "y": 17.5},
                    {"A": 1, "B": 1, "y": 31.5},
                ],
                "response_column": "y",
                "model": "y ~ A*B",
                "analysis_type": "anova",
            },
        )
        assert "error" not in result

    def test_residuals_are_checked_in_the_run_order_the_rows_carry(self) -> None:
        """A RunOrder column reaches residual_diagnostics through the tool, and its result serializes."""
        y = [28.0, 36.0, 18.0, 31.0, 27.5, 36.5, 17.5, 31.5]
        settings = [(-1, -1), (1, -1), (-1, 1), (1, 1)] * 2
        orders = [5, 2, 8, 3, 1, 7, 4, 6]
        rows = [
            {"A": a, "B": b, "RunOrder": order, "y": value}
            for (a, b), order, value in zip(settings, orders, y, strict=True)
        ]
        spec = {"design_matrix": rows, "response_column": "y", "model": "y ~ A*B"}
        result = execute_tool_call("analyze_experiment", {**spec, "analysis_type": "residual_diagnostics"})
        found = json.loads(json.dumps(result))["residual_diagnostics"]["run_order"]
        assert found["known"] is True
        assert found["std_error"] == pytest.approx(8**-0.5)
        assert isinstance(found["serially_dependent"], bool)

    def test_split_plot_with_a_named_whole_plot_column(self) -> None:
        """The tool passes ``whole_plot`` through: BHH's corrosion heats, temperature tested on 3 df."""
        rows = datasets.corrosion().drop(columns="Position").astype({"Temperature": str}).to_dict("records")
        result = execute_tool_call(
            "analyze_experiment",
            {
                "design_matrix": rows,
                "response_column": "Resistance",
                "analysis_type": "split_plot",
                "whole_plot": "Heat",
            },
        )
        tests = {row["source"]: row for row in result["split_plot"]["tests"]}
        assert tests["Temperature"]["df_denominator"] == pytest.approx(3.0)
        assert result["split_plot"]["significant_terms"] == ["Coating", "Temperature:Coating"]

    def test_coded_coefficients_hand_off_to_optimize_responses(self) -> None:
        """Coefficients on actual units are refused; coded ones, the default, give the optimum in actual units."""
        rows = [
            {"T": t, "P": p, "y": y}
            for t, p, y in [
                (150, 1, 10.0),
                (200, 1, 18.0),
                (150, 3, 13.0),
                (200, 3, 25.0),
                (175, 2, 16.0),
                (175, 2, 16.8),
            ]
        ]
        request = {"design_matrix": rows, "response_column": "y", "model": "y ~ T * P", "analysis_type": "coefficients"}
        goal = [{"goal": "maximize", "low": 10, "high": 25}]
        actual = execute_tool_call("analyze_experiment", {**request, "coding": "actual"})
        refused = execute_tool_call("optimize_responses", {"fitted_models": [actual], "goals": goal})
        assert "coding='coded'" in refused["error"]
        for coding in ({}, {"coding": "coded"}):  # the default, "auto", is "coded" here
            coded = execute_tool_call("analyze_experiment", {**request, **coding})
            best = execute_tool_call("optimize_responses", {"fitted_models": [coded], "goals": goal})
            assert best["desirability"]["optimal_actual"] == pytest.approx({"T": 200.0, "P": 3.0})

    def test_invalid_response_column_returns_error(self) -> None:
        """Referencing a missing response column should return an error dict."""
        result = execute_tool_call(
            "analyze_experiment",
            {
                "design_matrix": [{"A": -1, "y": 1.0}, {"A": 1, "y": 2.0}],
                "response_column": "MISSING",
                "analysis_type": "anova",
            },
        )
        assert "error" in result

    def test_end_to_end_on_real_ldpe_dataset(self) -> None:
        """analyze_experiment runs end-to-end via execute_tool_call on the real LDPE data."""
        csv_path = (
            pathlib.Path(__file__).parents[1]
            / "src"
            / "process_improve"
            / "datasets"
            / "multivariate"
            / "LDPE"
            / "LDPE.csv"
        )
        ldpe = pd.read_csv(csv_path, index_col=0)
        factors_and_response = ["Tin", "Tmax1", "z1", "Conv"]
        design_matrix = [
            {key: float(value) for key, value in row.items()}
            for row in ldpe[factors_and_response].to_dict(orient="records")
        ]

        result = execute_tool_call(
            "analyze_experiment",
            {
                "design_matrix": design_matrix,
                "response_column": "Conv",
                "model": "main_effects",
                "analysis_type": ["coefficients", "residual_diagnostics"],
            },
        )

        assert "error" not in result, result
        summary = result["model_summary"]
        assert summary["n_obs"] == len(ldpe)
        assert 0.0 <= summary["r_squared"] <= 1.0
        assert len(result["coefficients"]) > 0


# ---------------------------------------------------------------------------
# optimize_responses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("generate_design", {"random_state": -1}),
        ("augment_design", {"random_state": -1}),
        ("evaluate_design", {"random_state": -1}),
        ("optimize_responses", {"random_state": -1}),
    ],
)
def test_negative_seed_is_rejected_by_the_schema(tool: str, args: dict) -> None:
    """A negative seed reached numpy and came back as 'expected non-negative integer'."""
    base = {
        "generate_design": {"factors": [{"name": "A", "low": 0, "high": 1}, {"name": "B", "low": 0, "high": 1}]},
        "augment_design": {"existing_design": [{"A": -1, "B": -1}, {"A": 1, "B": 1}], "augmentation_type": "foldover"},
        "evaluate_design": {"design_matrix": [{"A": -1, "B": -1}, {"A": 1, "B": 1}]},
        "optimize_responses": {
            "fitted_models": [
                {"factor_names": ["A"], "coefficients": [{"term": "A", "coefficient": 1.0}], "response_name": "y"}
            ],
            "method": "steepest_ascent",
        },
    }[tool]
    with pytest.raises(ToolInputInvalidError):
        execute_tool_call(tool, {**base, **args})


class TestOptimizeResponses:
    def test_steepest_ascent_turns_along_the_region_s_constraint(self) -> None:
        """#798: the tool passes the design's region to the path, which stops crossing its limit."""
        result = execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [
                    {
                        "factor_names": ["T", "D"],
                        "coefficients": [{"term": "T", "coefficient": 2.0}, {"term": "D", "coefficient": 1.0}],
                        "response_name": "y",
                    }
                ],
                "method": "steepest_ascent",
                "n_steps": 4,
                "region": {
                    "factors": [{"name": "T", "low": 100, "high": 150}, {"name": "D", "low": 20, "high": 60}],
                    "constraints": ["3*T + 5*D <= 600"],
                },
            },
        )
        path = result["steepest_path"]
        assert path["legs"][0]["meets"] == ["3*T + 5*D <= 600"]
        assert path["legs"][0]["end"]["actual"] == pytest.approx({"T": 130.0, "D": 42.0})
        assert all(3 * step["actual"]["T"] + 5 * step["actual"]["D"] <= 600 + 1e-9 for step in path["steps"])

    @staticmethod
    def _path_call(**extra: object) -> dict:
        """Climb 2T + D in a region whose center, 3*125 + 5*40 = 575, breaks 3*T + 5*D <= 560."""
        return execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [
                    {
                        "factor_names": ["T", "D"],
                        "coefficients": [{"term": "T", "coefficient": 2.0}, {"term": "D", "coefficient": 1.0}],
                        "response_name": "y",
                    }
                ],
                "method": "steepest_ascent",
                "n_steps": 4,
                "region": {
                    "factors": [{"name": "T", "low": 100, "high": 150}, {"name": "D", "low": 20, "high": 60}],
                    "constraints": ["3*T + 5*D <= 560"],
                },
                **extra,
            },
        )

    def test_steepest_ascent_starts_at_the_base_when_the_center_breaks_a_limit(self) -> None:
        """#798: the path from the center is refused; from a base inside the limit it runs, and meets it."""
        assert self._path_call()["error"].startswith("The base of the path breaks the limit '3*T + 5*D <= 560'")
        assert self._path_call(base={"T": 0.5})["error"].startswith("The base of the path breaks the limit")
        path = self._path_call(base={"T": -0.5})["steepest_path"]
        assert path["steps"][0]["actual"] == pytest.approx({"T": 112.5, "D": 40.0})
        assert path["legs"][0]["meets"] == ["3*T + 5*D <= 560"]
        assert all(3 * step["actual"]["T"] + 5 * step["actual"]["D"] <= 560 + 1e-9 for step in path["steps"])

    @pytest.mark.parametrize(
        "extra",
        [
            {"base": {"X": 0.5}},
            {"base": {"T": float("nan")}},
            {"base": {"T": float("inf")}},
            {"base": {"T": -0.5}, "method": "stationary_point"},
        ],
        ids=["a factor the model lacks", "nan", "infinite", "another method"],
    )
    def test_a_base_the_path_cannot_start_from_is_refused_by_the_schema(self, extra: dict) -> None:
        with pytest.raises(ToolInputInvalidError):
            self._path_call(**extra)

    def test_a_limit_the_path_leaves_out_is_reported_with_the_path(self) -> None:
        """#798: a curved limit made the whole path an error; the path follows the linear one and says what it left."""
        region = {
            "factors": [{"name": "T", "low": 100, "high": 150}, {"name": "D", "low": 20, "high": 60}],
            "constraints": ["3*T + 5*D <= 600", "T * D <= 6000"],
        }
        result = self._path_call(region=region)
        assert result["steepest_path"]["legs"][0]["meets"] == ["3*T + 5*D <= 600"]
        [warning] = result["library_warnings"]
        assert warning["category"] == "UserWarning"
        assert "it leaves out ['T * D <= 6000']" in warning["message"]

    @pytest.mark.parametrize("where", ["factor_ranges", "factor_coding"])
    def test_a_base_on_a_factor_coded_from_no_range_starts_the_path(self, where: str) -> None:
        """A range of equal ends raised ZeroDivisionError, which the tool does not catch; the base is taken as coded."""
        model = {
            "factor_names": ["T", "D"],
            "coefficients": [{"term": "T", "coefficient": 2.0}, {"term": "D", "coefficient": 1.0}],
            "response_name": "y",
        }
        flat = {"T": {"low": 5.0, "high": 5.0}}
        call = {"factor_ranges": flat} if where == "factor_ranges" else {}
        if where == "factor_coding":
            model["factor_coding"] = flat
        result = execute_tool_call(
            "optimize_responses",
            {"fitted_models": [model], "method": "steepest_ascent", "n_steps": 1, "base": {"T": 0.5}, **call},
        )
        assert result["steepest_path"]["steps"][0]["coded"] == {"T": 0.5, "D": 0.0}
        assert result["steepest_path"]["steps"][0]["actual"]["T"] == 5.0

    def test_a_base_for_a_model_without_factor_names_leaves_the_refusal_to_the_model(self) -> None:
        """The schema cannot check a base against names the model lacks; optimize_responses says they are missing."""
        result = execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [{"coefficients": [{"term": "T", "coefficient": 2.0}], "response_name": "y"}],
                "method": "steepest_ascent",
                "base": {"T": 0.5},
            },
        )
        assert "factor_names" in result["error"]

    def test_stationary_point_quadratic(self) -> None:
        """Stationary-point optimization on a small quadratic model."""
        result = execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [
                    {
                        "response_name": "yield",
                        "factor_names": ["A", "B"],
                        "coefficients": [
                            {"term": "Intercept", "coefficient": 40.0},
                            {"term": "A", "coefficient": 5.25},
                            {"term": "B", "coefficient": -2.0},
                            {"term": "I(A ** 2)", "coefficient": -3.0},
                            {"term": "I(B ** 2)", "coefficient": -1.5},
                            {"term": "A:B", "coefficient": 1.5},
                        ],
                    }
                ],
                "method": "stationary_point",
            },
        )
        assert "error" not in result

    @staticmethod
    def _rising_plane_call(**extra: object) -> dict:
        """Maximize a plane rising with A, so the optimum sits at the upper bound."""
        return execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [
                    {
                        "response_name": "y",
                        "factor_names": ["A", "B"],
                        "coefficients": [
                            {"term": "Intercept", "coefficient": 0.0},
                            {"term": "A", "coefficient": 1.0},
                        ],
                    }
                ],
                "goals": [{"response": "y", "goal": "maximize", "low": -5.0, "high": 5.0}],
                "method": "desirability",
                **extra,
            },
        )

    def test_search_bounds_as_a_single_pair(self) -> None:
        """Over the wire the region arrives as a JSON list, not a tuple."""
        result = self._rising_plane_call(search_bounds=[-1.41, 1.41])
        assert "error" not in result
        assert result["desirability"]["optimal_coded"]["A"] == pytest.approx(1.41, abs=1e-4)

    def test_search_bounds_per_factor(self) -> None:
        """A mapping widens one factor and leaves the other at the cube."""
        result = self._rising_plane_call(search_bounds={"A": [-2.0, 2.0]})
        assert "error" not in result
        assert result["desirability"]["optimal_coded"]["A"] == pytest.approx(2.0, abs=1e-4)

    def test_search_bounds_default_is_the_cube(self) -> None:
        """Omitting it leaves the previous behavior in place."""
        result = self._rising_plane_call()
        assert result["desirability"]["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)

    @pytest.mark.parametrize("bounds", [[-1.5], [-1.5, 1.5, 99.0], {"A": [-2.0]}, {"A": [-2.0, 2.0, 3.0]}])
    def test_search_bounds_must_be_a_pair(self, bounds: object) -> None:
        """One number escaped as an IndexError; three had the third silently dropped."""
        with pytest.raises(ToolInputInvalidError):
            self._rising_plane_call(search_bounds=bounds)

    def test_malformed_search_bounds_returns_an_error(self) -> None:
        """A reversed pair is reported, not silently accepted."""
        result = self._rising_plane_call(search_bounds=[1.0, -1.0])
        assert "low < high" in result["error"]

    def test_desirability_weights_is_an_unknown_key(self) -> None:
        """Removed in 2.0.0: the schema refuses it as any key it does not know; response_importance remains."""
        removed = {"desirability_weights": [1.0]}  # a key the schema no longer has, sent as an agent would
        with pytest.raises(ToolInputInvalidError, match="desirability_weights"):
            self._rising_plane_call(**removed)
        assert "error" not in self._rising_plane_call(response_importance=[1.0])

    def test_analyze_experiment_result_feeds_optimize_responses(self) -> None:
        """The documented generate -> analyze -> optimize pipeline, with no hand-editing of the result."""
        design = execute_tool_call(
            "generate_design",
            {
                "factors": [{"name": "T", "low": 150, "high": 200}, {"name": "P", "low": 1, "high": 5}],
                "design_type": "ccd",
            },
        )
        rows = [
            dict(r, y=40 + 5 * r["T"] - 2 * r["P"] - 3 * r["T"] ** 2 - 1.5 * r["P"] ** 2 + 1.5 * r["T"] * r["P"])
            for r in design["design_coded"]
        ]
        fitted = execute_tool_call(
            "analyze_experiment",
            {"design_matrix": rows, "response_column": "y", "model": "quadratic", "analysis_type": ["coefficients"]},
        )
        assert fitted["response_name"] == "y"
        assert fitted["factor_names"] == ["T", "P"]
        result = execute_tool_call("optimize_responses", {"fitted_models": [fitted], "method": "stationary_point"})
        assert result["stationary_point"]["classification"] == "maximum"
        # Solve 2 B x = -b for b = (5, -2), B = [[-3, 0.75], [0.75, -1.5]].
        assert result["stationary_point"]["stationary_point_coded"]["T"] == pytest.approx(16 / 21)

    def test_model_without_factor_names_names_the_key(self) -> None:
        """The error says what is missing, not just the bare key."""
        result = execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [{"coefficients": [{"term": "Intercept", "coefficient": 1.0}]}],
                "method": "stationary_point",
            },
        )
        assert "has no 'factor_names'" in result["error"]

    def test_invalid_method_returns_error(self) -> None:
        """Unknown method is rejected by the pydantic Literal."""
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call(
                "optimize_responses",
                {
                    "fitted_models": [
                        {
                            "response_name": "y",
                            "factor_names": ["A"],
                            "coefficients": [
                                {"term": "Intercept", "coefficient": 1.0},
                                {"term": "A", "coefficient": 2.0},
                            ],
                        }
                    ],
                    "method": "definitely_not_a_method",
                },
            )


# ---------------------------------------------------------------------------
# augment_design
# ---------------------------------------------------------------------------


class TestAugmentDesign:
    def test_add_center_points(self) -> None:
        """Adding center points to a 2^2 design should succeed."""
        result = execute_tool_call(
            "augment_design",
            {
                "existing_design": [
                    {"A": -1.0, "B": -1.0},
                    {"A": 1.0, "B": -1.0},
                    {"A": -1.0, "B": 1.0},
                    {"A": 1.0, "B": 1.0},
                ],
                "augmentation_type": "add_center_points",
                "n_additional_runs": 3,
            },
        )
        assert "error" not in result

    def test_invalid_augmentation_type_returns_error(self) -> None:
        """An unknown augmentation type is rejected by the pydantic Literal."""
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call(
                "augment_design",
                {
                    "existing_design": [
                        {"A": -1.0, "B": -1.0},
                        {"A": 1.0, "B": 1.0},
                    ],
                    "augmentation_type": "not_a_real_type",
                },
            )


# ---------------------------------------------------------------------------
# visualize_doe
# ---------------------------------------------------------------------------


class TestVisualizeDoe:
    def test_pareto_from_effects(self) -> None:
        """A pareto plot from a small effects dict should render."""
        result = execute_tool_call(
            "visualize_doe",
            {
                "plot_type": "pareto",
                "analysis_results": {
                    "effects": {"A": 5.2, "B": -3.1, "A:B": 1.0},
                },
            },
        )
        assert "error" not in result

    def test_invalid_plot_type_returns_error(self) -> None:
        """An unknown plot type is rejected by the pydantic Literal."""
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call(
                "visualize_doe",
                {"plot_type": "definitely_not_a_plot", "analysis_results": {}},
            )


# ---------------------------------------------------------------------------
# doe_knowledge
# ---------------------------------------------------------------------------


class TestDoeKnowledge:
    def test_concept_query(self) -> None:
        """A concept query should return a non-error dict."""
        result = execute_tool_call(
            "doe_knowledge",
            {"query": "What is design resolution?", "topic": "statistical_concepts"},
        )
        assert "error" not in result

    def test_design_selection_with_context(self) -> None:
        """A design-selection query with context should succeed."""
        result = execute_tool_call(
            "doe_knowledge",
            {
                "query": "screening 7 factors 15 runs",
                "topic": "design_selection",
                "context": {
                    "n_factors": 7,
                    "budget": 15,
                    "goal": "screening",
                },
            },
        )
        assert "error" not in result

    def test_a_context_value_of_the_wrong_type_is_an_error_envelope(self) -> None:
        """The number of factors is counted with; text there is reported back instead of raising."""
        result = execute_tool_call(
            "doe_knowledge",
            {"query": "screening", "topic": "design_selection", "context": {"n_factors": "seven"}},
        )
        assert result == {"error": "context['n_factors'] must be a positive whole number; got 'seven'."}


# ---------------------------------------------------------------------------
# recommend_strategy
# ---------------------------------------------------------------------------


class TestRecommendStrategy:
    def test_simple_strategy(self) -> None:
        """A simple strategy request should succeed."""
        result = execute_tool_call(
            "recommend_strategy",
            {
                "factors": [
                    {"name": "Temperature", "low": 150, "high": 200, "units": "degC"},
                    {"name": "Pressure", "low": 1, "high": 5, "units": "bar"},
                    {"name": "Time", "low": 10, "high": 60, "units": "min"},
                ],
                "responses": [{"name": "Yield", "goal": "maximize"}],
                "budget": 30,
                "domain": "general",
            },
        )
        assert "error" not in result

    def test_invalid_factor_returns_error(self) -> None:
        """A continuous factor missing low/high should be reported as an error."""
        result = execute_tool_call(
            "recommend_strategy",
            {"factors": [{"name": "broken"}]},
        )
        assert "error" in result


# ---------------------------------------------------------------------------
# trade_off_table
# ---------------------------------------------------------------------------


class TestTradeOffTable:
    def test_default_table_matches_the_course_notes(self) -> None:
        """The default grid is the trade-off table from the course notes."""
        result = execute_tool_call("trade_off_table", {})
        assert "error" not in result
        assert result["table"]["8"]["7"] == "2^(7-4) III"
        assert result["table"]["16"]["5"] == "2^(5-1) V"
        assert result["table"]["16"]["3"] == "2^3 (twice)"

    def test_cells_carry_the_generators(self) -> None:
        """Each existing cell reports how the design is built."""
        result = execute_tool_call("trade_off_table", {"runs": [8], "factors": [5]})
        (cell,) = result["cells"]
        assert cell["exists"] is True
        assert cell["generators"] == ["D=AB", "E=AC"]
        assert cell["roman"] == "III"
        assert cell["n_generators"] == 2

    def test_impossible_cell_is_blank_with_a_reason(self) -> None:
        """8 runs cannot hold 9 factors; the cell is blank and says why."""
        result = execute_tool_call("trade_off_table", {"runs": [8], "factors": [9]})
        assert result["table"]["8"]["9"] == ""
        (cell,) = result["cells"]
        assert cell["exists"] is False
        assert "cannot accommodate" in cell["reason"]

    def test_every_design_within_the_limits_has_its_generators(self) -> None:
        """12 factors in 32, 64 and 128 runs read '?' (exists: null) before the table of 64 and 128 runs."""
        result = execute_tool_call("trade_off_table", {"runs": [32, 64, 128], "factors": [11, 12]})
        cells = {(c["runs"], c["factors"]): c for c in result["cells"]}
        assert all(cell["exists"] is True for cell in cells.values())
        assert [cells[runs, 12]["label"] for runs in (32, 64, 128)] == ["2^(12-7) IV", "2^(12-6) IV", "2^(12-5) IV"]
        assert cells[64, 11]["label"] == "2^(11-5) IV"

    def test_over_budget_cell_reports_replication(self) -> None:
        """A budget larger than the full factorial is replication, not an error."""
        result = execute_tool_call("trade_off_table", {"runs": [32], "factors": [3]})
        (cell,) = result["cells"]
        assert cell["label"] == "2^3 (4 times)"
        assert cell["n_replicates"] == 4
        assert cell["resolution"] is None

    def test_output_is_json_serialisable(self) -> None:
        """Tool output crosses the MCP boundary, so it must serialize."""
        result = execute_tool_call("trade_off_table", {"runs": [8, 16], "factors": [4, 5]})
        assert json.loads(json.dumps(result)) == result

    def test_non_power_of_two_runs_returns_error(self) -> None:
        result = execute_tool_call("trade_off_table", {"runs": [7], "factors": [5]})
        assert "power of 2" in result["error"]

    def test_up_to_50_factors_are_answered(self) -> None:
        """The limit was 12 factors, for the search behind a cell; every size is now searched or listed."""
        result = execute_tool_call("trade_off_table", {"runs": [16, 32, 64, 128], "factors": [30, 50]})
        cells = {(c["runs"], c["factors"]): c for c in result["cells"]}
        assert [cells[runs, 30]["exists"] for runs in (16, 32, 64, 128)] == [False, True, True, True]
        assert [len(cells[runs, 50]["generators"]) for runs in (64, 128)] == [44, 43]
        assert cells[128, 30]["label"] == "2^(30-23) IV"

    def test_out_of_range_factors_returns_error(self) -> None:
        result = execute_tool_call("trade_off_table", {"runs": [8], "factors": [99]})
        assert "between 2 and 50" in result["error"]

    def test_unknown_key_is_rejected_by_the_schema(self) -> None:
        """``extra="forbid"`` closes the kwarg-injection vector (SEC-15)."""
        with pytest.raises(ToolInputInvalidError):
            execute_tool_call("trade_off_table", {"runs": [8], "bogus": 1})

    def test_registered_in_the_experiments_tool_specs(self) -> None:
        from process_improve.experiments.tools import get_experiments_tool_specs

        specs = {s["name"]: s for s in get_experiments_tool_specs()}
        assert "trade_off_table" in specs
        assert specs["trade_off_table"]["input_schema"]["additionalProperties"] is False


def test_generate_design_tool_offers_every_design_type() -> None:
    """The tool's design_type choices are exactly generate_design's registry (omars was missing)."""
    import typing

    from process_improve.experiments._tools.generate_design import GenerateDesignInput
    from process_improve.experiments.designs import _DESIGN_REGISTRY

    annotation = GenerateDesignInput.model_fields["design_type"].annotation
    literal = next(arg for arg in typing.get_args(annotation) if typing.get_origin(arg) is typing.Literal)
    assert set(typing.get_args(literal)) == set(_DESIGN_REGISTRY)


def test_generate_design_tool_takes_every_argument_of_generate_design() -> None:
    """A tool call reaches every argument; potential_terms, alias_terms and four more were missing (#1653)."""
    import inspect

    from process_improve.experiments._tools.generate_design import GenerateDesignInput
    from process_improve.experiments.designs import generate_design

    deprecated = {"backend"}  # backend="pyoptex" goes in 3.0 (#1494)
    assert set(inspect.signature(generate_design).parameters) - deprecated == set(GenerateDesignInput.model_fields)


@pytest.mark.parametrize(
    ("arguments", "key", "value"),
    [
        ({"design_type": "d_optimal", "budget": 6, "potential_terms": ["A:B"], "tau": 2.0}, "tau", 2.0),
        ({"design_type": "d_optimal", "budget": 6, "potential_terms": "interactions"}, "potential_terms", None),
        ({"design_type": "alias_optimal", "budget": 8, "min_d_efficiency": 0.8}, "min_d_efficiency", 0.8),
        ({"design_type": "alias_optimal", "budget": 8, "alias_terms": ["A:B"]}, "alias_terms", ["A:B"]),
        ({"design_type": "maximum_entropy", "budget": 6, "theta": {"A": 2.0, "B": 0.5, "C": 1.0}}, "theta", None),
        ({"design_type": "full_factorial", "n_blocks": 2, "block_generators": ["AB"]}, "blocking", None),
    ],
)
def test_generate_design_tool_passes_the_design_family_arguments(arguments: dict, key: str, value: object) -> None:
    """Each argument reaches the design: its metadata records it (``value`` None: as given, or present)."""
    from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool

    factors = [{"name": name, "low": -1, "high": 1} for name in "ABC"]
    out = generate_design_tool(GenerateDesignInput(factors=factors, model_type="main_effects", **arguments))
    assert "error" not in out, out
    if value is not None:
        assert out["metadata"][key] == value
    elif key == "blocking":
        assert out["metadata"]["blocking"]["generators"] == ["AB"]
    elif key in arguments and isinstance(arguments[key], dict):
        assert out["metadata"][key] == arguments[key]
    else:
        assert out["metadata"][key]


def test_generate_design_tool_refuses_a_floor_outside_zero_to_one() -> None:
    from pydantic import ValidationError

    from process_improve.experiments._tools.generate_design import GenerateDesignInput

    for floor, bound in ((0.0, "greater_than"), (1.5, "less_than_equal")):
        with pytest.raises(ValidationError) as refused:
            GenerateDesignInput(factors=[{"name": "A"}], design_type="alias_optimal", min_d_efficiency=floor)
        assert [(e["loc"], e["type"]) for e in refused.value.errors()] == [(("min_d_efficiency",), bound)]
    with pytest.raises(ValidationError) as refused:
        GenerateDesignInput(factors=[{"name": "A"}], design_type="d_optimal", potential_terms="interactions", tau=0)
    assert [(e["loc"], e["type"]) for e in refused.value.errors()] == [(("tau",), "greater_than")]


@pytest.mark.parametrize(
    ("arguments", "says"),
    [
        ({"design_type": "d_optimal", "tau": 5.0}, "give potential_terms with it"),
        ({"design_type": "ccd", "min_d_efficiency": 0.2}, "needs design_type='alias_optimal'"),
    ],
)
def test_generate_design_tool_refuses_a_setting_the_design_would_ignore(arguments: dict, says: str) -> None:
    from process_improve.experiments._tools.generate_design import GenerateDesignInput

    with pytest.raises(ValueError, match=says):
        GenerateDesignInput(factors=[{"name": "A"}, {"name": "B"}], **arguments)


def test_generate_design_tool_enforces_constraints_and_returns_the_region() -> None:
    from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool

    spec = GenerateDesignInput(
        factors=[{"name": "T", "low": 100, "high": 150}, {"name": "D", "low": 20, "high": 60}],
        design_type="i_optimal",
        budget=10,
        model_type="quadratic",
        constraints=["3*T + 5*D <= 600"],
    )
    out = generate_design_tool(spec)
    assert "error" not in out, out
    assert all(3 * r["T"] + 5 * r["D"] <= 600 + 1e-9 for r in out["design_actual"])
    assert out["metadata"]["region"]["constraints"][0]["expression"] == "3*T + 5*D <= 600"
    import json

    json.dumps(out)  # JSON-serializable for MCP transport


def test_generate_design_tool_takes_the_orthogonal_array() -> None:
    """An L8 outer array for three noise factors, where the smallest array would be the L4 (#1569)."""
    from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool

    spec = GenerateDesignInput(
        factors=[{"name": n, "low": -1, "high": 1} for n in "EFG"], design_type="taguchi", orthogonal_array="L8"
    )
    out = generate_design_tool(spec)
    assert (out["n_runs"], out["metadata"]["orthogonal_array"], out["metadata"]["columns"]) == (8, "L8(2^7)", [0, 1, 3])


def test_region_round_trips_through_the_tools() -> None:
    """generate_design -> evaluate_design -> optimize_responses, all inside the constrained region."""
    from process_improve.experiments._tools.evaluate_design import EvaluateDesignInput, evaluate_design_tool
    from process_improve.experiments._tools.generate_design import GenerateDesignInput, generate_design_tool
    from process_improve.experiments._tools.optimize_responses import OptimizeResponsesInput, optimize_responses_tool

    factors = [{"name": "T", "low": 100, "high": 150}, {"name": "D", "low": 20, "high": 60}]
    design = generate_design_tool(
        GenerateDesignInput(
            factors=factors,
            design_type="d_optimal",
            budget=10,
            model_type="quadratic",
            constraints=["3*T + 5*D <= 600"],
        )
    )
    region = design["metadata"]["region"]
    coded = [{k: r[k] for k in ("T", "D")} for r in design["design_coded"]]
    inside = evaluate_design_tool(
        EvaluateDesignInput(design_matrix=coded, model="quadratic", metric="g_efficiency", region=region)
    )
    cube = evaluate_design_tool(
        EvaluateDesignInput(design_matrix=coded, model="quadratic", metric="g_efficiency", region="cuboidal")
    )
    assert inside["g_efficiency"] > 10 * cube["g_efficiency"]

    model = {
        "response_name": "y",
        "factor_names": ["T", "D"],
        "coefficients": [
            {"term": "Intercept", "coefficient": 60.0},
            {"term": "T", "coefficient": 8.0},
            {"term": "D", "coefficient": 6.0},
            {"term": "I(T ** 2)", "coefficient": -2.0},
            {"term": "I(D ** 2)", "coefficient": -3.0},
        ],
    }
    best = optimize_responses_tool(
        OptimizeResponsesInput(
            fitted_models=[model],
            goals=[{"response": "y", "goal": "maximize", "low": 40, "high": 75}],
            factor_ranges={"T": {"low": 100, "high": 150}, "D": {"low": 20, "high": 60}},
            region=region,
        )
    )
    optimum = best["desirability"]["optimal_actual"]
    assert best["desirability"]["within_region"]
    assert 3 * optimum["T"] + 5 * optimum["D"] <= 600 + 1e-6


# ---------------------------------------------------------------------------
# yates_table and interaction_components: the textbook tables of a factorial's analysis
# ---------------------------------------------------------------------------

#: Box, Hunter and Hunter's pilot plant (Table 10.5): a 2^3 in temperature T, concentration C and catalyst K.
_PILOT_PLANT = [
    {"T": t, "C": c, "K": k, "y": y}
    for (k, c, t), y in zip(itertools.product((-1, 1), repeat=3), [60, 72, 54, 68, 52, 83, 45, 80], strict=True)
]

#: Box and Draper's textile experiment (Table 7.1): cycles to failure Y of a 3^3 in length, amplitude and load.
_TEXTILE = [
    {"x1": x1, "x2": x2, "x3": x3, "Y": y}
    for (x3, x2, x1), y in zip(
        itertools.product((-1, 0, 1), repeat=3),
        [
            *(674, 1414, 3636, 338, 1022, 1568, 170, 442, 1140, 370, 1198, 3184, 266, 620, 1070, 118, 332, 884),
            *(292, 634, 2000, 210, 438, 566, 90, 220, 360),
        ],
        strict=True,
    )
]

#: Montgomery's tool life (Example 5.5): two runs at each of the nine settings of angle A and speed B.
_TOOL_LIFE = [
    {"A": a, "B": b, "y": y}
    for (a, b), y in zip(
        [(a, b) for a in (15, 20, 25) for b in (125, 125, 150, 150, 175, 175)],
        [-2, -1, -3, 0, 2, 3, 0, 2, 1, 3, 4, 6, -1, 0, 5, 6, 0, -1],
        strict=True,
    )
]


class TestYatesTable:
    """Yates's algorithm as a tool: the pilot plant's Tables 10.5, 10A.1 and 10A.2, and Box and Draper's 7G.1."""

    def test_the_pilot_plant_s_columns_effects_and_checks(self) -> None:
        result = execute_tool_call("yates_table", {"design_matrix": _PILOT_PLANT[::-1], "response_column": "y"})
        table = pd.DataFrame(result["table"])
        assert table["(3)"].tolist() == [514, 92, -20, 6, 6, 40, 0, 2], "in standard order, whatever the runs' order"
        assert table["effect"].tolist() == ["mean", "T", "C", "T:C", "K", "T:K", "C:K", "T:C:K"]
        assert table["estimate"].tolist() == [64.25, 23.0, -5.0, 1.5, 1.5, 10.0, 0.0, 0.5]
        assert result["sum_of_squares"] == {"y": 34342, "(1)": 68684, "(2)": 137368, "(3)": 274736}
        assert (result["factor_names"], result["response_name"], result["levels"]) == (["T", "C", "K"], "y", 2)
        assert "reverse" not in result

    def test_keep_runs_the_algorithm_in_reverse(self) -> None:
        tool_input = {"design_matrix": _PILOT_PLANT, "response_column": "y", "keep": ["T", "C", "T:K"]}
        reverse = execute_tool_call("yates_table", tool_input)["reverse"]
        assert [row["fitted"] for row in reverse["table"]] == [60.25, 73.25, 55.25, 68.25, 50.25, 83.25, 45.25, 78.25]
        assert reverse["sum_of_squares"]["fitted"] == 34332.5
        assert reverse["sum_of_squares"]["residual"] == 9.5

    def test_a_three_level_factorial_is_worked_by_the_three_level_algorithm(self) -> None:
        """Table 7G.1: z'y, its divisor z'z and the orthogonal effect of x1, and no normal score for the mean."""
        result = execute_tool_call("yates_table", {"design_matrix": _TEXTILE, "response_column": "Y"})
        assert result["levels"] == 3
        assert "sum_of_squares" not in result
        first, x1 = result["table"][:2]
        assert [row["(3)"] for row in result["table"][:4]] == [23256, 11880, 4296, -9646]
        assert (x1["effect"], x1["divisor"], x1["estimate"], x1["sum_sq"]) == ("x1", 18, 660.0, 7840800.0)
        assert first["normal_score"] is None
        assert isinstance(x1["normal_score"], float)

    def test_keep_is_for_a_two_level_factorial(self) -> None:
        tool_input = {"design_matrix": _TEXTILE, "response_column": "Y", "keep": ["x1"]}
        assert "two-level" in execute_tool_call("yates_table", tool_input)["error"]

    def test_run_order_and_block_columns_are_not_factors(self) -> None:
        rows = [dict(row, RunOrder=i, Block=1) for i, row in enumerate(_PILOT_PLANT)]
        result = execute_tool_call("yates_table", {"design_matrix": rows, "response_column": "y"})
        assert result["factor_names"] == ["T", "C", "K"]

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            ({"design_matrix": [*_PILOT_PLANT, _PILOT_PLANT[0]]}, "Average replicates first"),
            ({"design_matrix": [dict(r, T=r["T"] / 2) for r in _PILOT_PLANT]}, "coded -1 and \\+1"),
            ({"response_column": "z"}, "response_column 'z'"),
            ({"factor_names": ["T", "Q"]}, "factor_names \\['Q'\\]"),
            ({"keep": ["T", "TK"]}, "has no effect \\['TK'\\]"),
        ],
    )
    def test_what_the_algorithm_cannot_work_is_an_error_envelope(self, change: dict, reason: str) -> None:
        result = execute_tool_call("yates_table", {"design_matrix": _PILOT_PLANT, "response_column": "y", **change})
        assert re.search(reason, result["error"])

    def test_unknown_key_is_rejected_by_the_schema(self) -> None:
        with pytest.raises(ToolInputInvalidError):
            execute_tool_call("yates_table", {"design_matrix": _PILOT_PLANT, "response_column": "y", "bogus": 1})

    def test_output_is_json_serialisable(self) -> None:
        for rows, response in ((_PILOT_PLANT, "y"), (_TEXTILE, "Y")):
            result = execute_tool_call("yates_table", {"design_matrix": rows, "response_column": response})
            assert json.loads(json.dumps(result, allow_nan=False)) == result


class TestInteractionComponents:
    """The components of interaction of three-level factors as a tool: Montgomery's tool life (section 9.2)."""

    def test_the_tool_life_interaction_splits_into_its_two_components(self) -> None:
        tool_input = {"design_matrix": _TOOL_LIFE, "response_column": "y", "factor_names": ["A", "B"]}
        result = execute_tool_call("interaction_components", tool_input)
        rows = {row["component"]: row for row in result["components"]}
        assert list(rows) == ["A", "B", "AB", "AB2"]
        assert (rows["AB"]["yates"], rows["AB2"]["yates"]) == ("J(AB)", "I(AB)")
        assert rows["AB"]["sum_of_squares"] == pytest.approx(392 / 6 - 24**2 / 18)
        assert rows["AB2"]["sum_of_squares"] == pytest.approx(28.0)
        assert {row["df"] for row in result["components"]} == {2}
        assert (result["factor_names"], result["response_name"]) == (["A", "B"], "y")
        assert json.loads(json.dumps(result, allow_nan=False)) == result

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            ({"design_matrix": [dict(r, B=min(r["B"], 150)) for r in _TOOL_LIFE]}, "exactly three settings"),
            ({"response_column": "z"}, "missing \\['z'\\]"),
        ],
    )
    def test_what_has_no_components_is_an_error_envelope(self, change: dict, reason: str) -> None:
        tool_input = {"design_matrix": _TOOL_LIFE, "response_column": "y", "factor_names": ["A", "B"], **change}
        assert re.search(reason, execute_tool_call("interaction_components", tool_input)["error"])

    def test_more_factors_than_the_tool_takes_are_rejected_by_the_schema(self) -> None:
        """Seven factors would make 1093 rows of components; the schema stops at six."""
        rows = [dict(r, **dict.fromkeys("CDEFG", 0)) for r in _TOOL_LIFE]
        tool_input = {"design_matrix": rows, "response_column": "y", "factor_names": list("ABCDEFG")}
        with pytest.raises(ToolInputInvalidError):
            execute_tool_call("interaction_components", tool_input)


def test_the_factorial_table_tools_are_registered_in_the_experiments_tool_specs() -> None:
    from process_improve.experiments.tools import get_experiments_tool_specs

    specs = {s["name"]: s for s in get_experiments_tool_specs()}
    for name in ("yates_table", "interaction_components"):
        assert specs[name]["input_schema"]["additionalProperties"] is False
        assert specs[name]["category"] == "experiments"
