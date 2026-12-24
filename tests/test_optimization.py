"""Tests for the optimize_responses() API (Tool 4)."""

from __future__ import annotations

import itertools
import json
import re
import warnings
from collections.abc import Callable, Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from process_improve.experiments._desirability import (
    composite_desirability,
    desirability_maximize,
    desirability_minimize,
    desirability_target,
    individual_desirability,
)
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.factor import Factor
from process_improve.experiments.optimization import (
    _build_model_evaluator,
    _canonical_analysis,
    _extract_b_and_B,
    _find_stationary_point,
    _parse_term,
    _steepest_path,
    evaluate_model,
    feasible_region,
    optimize_responses,
)
from process_improve.experiments.region import DesignRegion
from process_improve.experiments.sequential import steepest_path
from process_improve.tool_spec import get_tool_specs

# ---------------------------------------------------------------------------
# Fixtures - reusable model coefficient dicts
# ---------------------------------------------------------------------------


def _quadratic_2f_coeffs() -> list[dict]:
    """Two-factor quadratic: y = 40 + 5.25*A - 2*B - 3*A^2 - 1.5*B^2 + 1.5*A:B."""
    return [
        {"term": "Intercept", "coefficient": 40.0},
        {"term": "A", "coefficient": 5.25},
        {"term": "B", "coefficient": -2.0},
        {"term": "I(A ** 2)", "coefficient": -3.0},
        {"term": "I(B ** 2)", "coefficient": -1.5},
        {"term": "A:B", "coefficient": 1.5},
    ]


def _linear_2f_coeffs() -> list[dict]:
    """Two-factor first-order model: y = 30 + 4*A + 3*B."""
    return [
        {"term": "Intercept", "coefficient": 30.0},
        {"term": "A", "coefficient": 4.0},
        {"term": "B", "coefficient": 3.0},
    ]


def _linear_2f_model() -> dict:
    """Return the first-order model y = 30 + 4*A + 3*B, with its factor names."""
    return {"coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}


def _saddle_2f_coeffs() -> list[dict]:
    """Two-factor quadratic with saddle point: y = 50 + 2*A - A^2 + 3*B^2."""
    return [
        {"term": "Intercept", "coefficient": 50.0},
        {"term": "A", "coefficient": 2.0},
        {"term": "B", "coefficient": 0.0},
        {"term": "I(A ** 2)", "coefficient": -1.0},
        {"term": "I(B ** 2)", "coefficient": 3.0},
    ]


def _minimum_2f_coeffs() -> list[dict]:
    """Two-factor quadratic with minimum: y = 10 - 1*A + 2*A^2 + 3*B^2."""
    return [
        {"term": "Intercept", "coefficient": 10.0},
        {"term": "A", "coefficient": -1.0},
        {"term": "B", "coefficient": 0.0},
        {"term": "I(A ** 2)", "coefficient": 2.0},
        {"term": "I(B ** 2)", "coefficient": 3.0},
    ]


FACTOR_NAMES_2F = ["A", "B"]
FACTOR_RANGES_2F = {"A": {"low": 150, "high": 200}, "B": {"low": 1, "high": 5}}


# ---------------------------------------------------------------------------
# Term parser
# ---------------------------------------------------------------------------


class TestParseTerm:
    """Verify _parse_term classifies coefficient term names correctly."""

    def test_intercept(self) -> None:
        """Intercept returns empty tuple."""
        assert _parse_term("Intercept") == ()

    def test_linear(self) -> None:
        """Linear terms return single-element tuple."""
        assert _parse_term("A") == ("A",)
        assert _parse_term("Temperature") == ("Temperature",)

    def test_interaction(self) -> None:
        """Interaction A:B returns two-element tuple."""
        assert _parse_term("A:B") == ("A", "B")

    def test_quadratic(self) -> None:
        """Quadratic I(A ** 2) returns (A, A)."""
        assert _parse_term("I(A ** 2)") == ("A", "A")

    def test_quadratic_np_power_form(self) -> None:
        """``np.power(A, 2)`` / ``power(A, 2)`` (SEC-27 #276) parse identically to ``I(A ** 2)``.

        Newer statsmodels emits the ``np.power`` form. If the regex misses it,
        a quadratic term silently falls through to the linear branch and the
        downstream surface / optimization produces wrong predictions.
        """
        assert _parse_term("np.power(A, 2)") == ("A", "A")
        assert _parse_term("power(A, 2)") == ("A", "A")
        # Whitespace tolerance.
        assert _parse_term("np.power(A,2)") == ("A", "A")

    def test_three_way_interaction(self) -> None:
        """Three-way interaction A:B:C returns three-element tuple."""
        assert _parse_term("A:B:C") == ("A", "B", "C")


# ---------------------------------------------------------------------------
# Model evaluator
# ---------------------------------------------------------------------------


class TestModelEvaluator:
    """Verify polynomial evaluation at known coded points."""

    def test_intercept_only(self) -> None:
        """Intercept-only model returns constant."""
        coeffs = [{"term": "Intercept", "coefficient": 42.0}]
        val = evaluate_model(coeffs, ["A"], {"A": 0.0})
        assert val == pytest.approx(42.0)

    def test_linear_model_at_origin(self) -> None:
        """Linear model at origin returns intercept."""
        coeffs = _linear_2f_coeffs()
        val = evaluate_model(coeffs, FACTOR_NAMES_2F, {"A": 0.0, "B": 0.0})
        assert val == pytest.approx(30.0)

    def test_linear_model_at_plus_one(self) -> None:
        """Linear model at (1,1): y = 30 + 4 + 3 = 37."""
        coeffs = _linear_2f_coeffs()
        val = evaluate_model(coeffs, FACTOR_NAMES_2F, {"A": 1.0, "B": 1.0})
        assert val == pytest.approx(37.0)

    def test_quadratic_model_at_origin(self) -> None:
        """Quadratic at origin returns intercept (all x=0)."""
        coeffs = _quadratic_2f_coeffs()
        val = evaluate_model(coeffs, FACTOR_NAMES_2F, {"A": 0.0, "B": 0.0})
        assert val == pytest.approx(40.0)

    def test_quadratic_model_at_corner(self) -> None:
        """Quadratic at (1,1): 40 + 5.25 - 2 - 3 - 1.5 + 1.5 = 40.25."""
        coeffs = _quadratic_2f_coeffs()
        val = evaluate_model(coeffs, FACTOR_NAMES_2F, {"A": 1.0, "B": 1.0})
        assert val == pytest.approx(40.25)

    def test_build_evaluator_returns_callable(self) -> None:
        """_build_model_evaluator returns a callable accepting numpy array."""
        f = _build_model_evaluator(_linear_2f_coeffs(), FACTOR_NAMES_2F)
        assert callable(f)
        assert f(np.array([0.0, 0.0])) == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Extract b and B
# ---------------------------------------------------------------------------


class TestExtractBandB:
    """Verify extraction of intercept, linear vector b, and quadratic matrix B."""

    def test_linear_model_has_zero_b_matrix(self) -> None:
        """Linear model produces zero B matrix."""
        b0, b, b_mat = _extract_b_and_B(_linear_2f_coeffs(), FACTOR_NAMES_2F)
        assert b0 == pytest.approx(30.0)
        assert b[0] == pytest.approx(4.0)
        assert b[1] == pytest.approx(3.0)
        assert np.allclose(b_mat, 0)

    def test_quadratic_model_b_matrix_is_symmetric(self) -> None:
        """Quadratic B matrix is symmetric."""
        _b0, _b, b_mat = _extract_b_and_B(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert b_mat[0, 1] == pytest.approx(b_mat[1, 0])

    def test_quadratic_diagonals(self) -> None:
        """Diagonal entries of B match quadratic coefficients."""
        _b0, _b, b_mat = _extract_b_and_B(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert b_mat[0, 0] == pytest.approx(-3.0)
        assert b_mat[1, 1] == pytest.approx(-1.5)

    def test_interaction_split(self) -> None:
        """Interaction coeff 1.5 splits to B[0,1]=B[1,0]=0.75."""
        _b0, _b, b_mat = _extract_b_and_B(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert b_mat[0, 1] == pytest.approx(0.75)
        assert b_mat[1, 0] == pytest.approx(0.75)

    @pytest.mark.parametrize("method", ["stationary_point", "canonical_analysis", "ridge_analysis"])
    def test_three_factor_term_is_refused_not_dropped(self, method: str) -> None:
        """A:B:C used to be skipped, so the 'stationary point' was not stationary for the fitted model."""
        coefficients = [
            {"term": "Intercept", "coefficient": 0.0},
            *({"term": f, "coefficient": 1.0} for f in "ABC"),
            *({"term": f"I({f} ** 2)", "coefficient": -1.0} for f in "ABC"),
            {"term": "A:B:C", "coefficient": 5.0},
        ]
        model = {"response_name": "y", "factor_names": ["A", "B", "C"], "coefficients": coefficients}
        with pytest.raises(ValueError, match=r"second-order model.*\['A:B:C'\]"):
            optimize_responses([model], method=method)

    @pytest.mark.parametrize("term", ["I(A ** 0.5)", "C(A)[T.1]", "Z"])
    @pytest.mark.parametrize("method", ["stationary_point", "steepest_ascent"])
    def test_unrecognised_term_names_itself(self, term: str, method: str) -> None:
        """Terms that are not products of the factors used to surface as a bare KeyError."""
        model = {"response_name": "y", "factor_names": FACTOR_NAMES_2F, "coefficients": _quadratic_2f_coeffs()}
        model["coefficients"].append({"term": term, "coefficient": 1.0})
        with pytest.raises(ValueError, match=re.escape(f"[{term!r}]")):
            optimize_responses([model], method=method)

    def test_three_factor_term_is_evaluated_by_desirability(self) -> None:
        """The general evaluator multiplies any number of factors, so desirability keeps working."""
        coefficients = [{"term": "Intercept", "coefficient": 1.0}, {"term": "A:B:C", "coefficient": 2.0}]
        assert evaluate_model(coefficients, ["A", "B", "C"], {"A": 0.5, "B": -1.0, "C": 2.0}) == pytest.approx(-1.0)

    @pytest.mark.parametrize(
        ("term", "value"),
        [
            ("I(A ** 3)", 0.125),
            ("np.power(A, 3)", 0.125),
            ("A:I(B ** 2)", 4.5),
            ("I(A ** 2):B", 0.75),
            ("I(A ** 2):I(B ** 2)", 2.25),
        ],
    )
    def test_a_product_of_powers_is_evaluated_whole(self, term: str, value: float) -> None:
        """I(A ** 2):B was read as I(A ** 2), dropping B; a cubic term was refused."""
        coefficients = [{"term": term, "coefficient": 1.0}]
        assert evaluate_model(coefficients, ["A", "B"], {"A": 0.5, "B": 3.0}) == pytest.approx(value)

    def test_a_cubic_term_is_refused_by_a_second_order_analysis(self) -> None:
        model = {"response_name": "y", "factor_names": FACTOR_NAMES_2F, "coefficients": _quadratic_2f_coeffs()}
        model["coefficients"].append({"term": "I(A ** 3)", "coefficient": 1.0})
        with pytest.raises(ValueError, match=re.escape("second-order model")):
            optimize_responses([model], method="stationary_point")

    def test_desirability_finds_the_maximum_of_a_cubic(self) -> None:
        """The cubic 3A - A^3 on [-1, 1] rises to its greatest value, 2, at A = 1, where its slope is zero."""
        coefficients = [{"term": "A", "coefficient": 3.0}, {"term": "I(A ** 3)", "coefficient": -1.0}]
        model = {"response_name": "y", "factor_names": ["A"], "coefficients": coefficients}
        goals = [{"response": "y", "goal": "maximize", "low": -2.0, "high": 2.0}]
        found = optimize_responses([model], goals=goals, method="desirability")["desirability"]
        assert found["predicted_responses"]["y"] == pytest.approx(2.0, abs=1e-4)


# ---------------------------------------------------------------------------
# Stationary point
# ---------------------------------------------------------------------------


class TestStationaryPoint:
    """Verify stationary point computation and classification."""

    def test_maximum_classification(self) -> None:
        """Quadratic model with all-negative eigenvalues classified as maximum."""
        result = _find_stationary_point(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert result["classification"] == "maximum"

    def test_saddle_classification(self) -> None:
        """Model with mixed-sign eigenvalues classified as saddle point."""
        result = _find_stationary_point(_saddle_2f_coeffs(), FACTOR_NAMES_2F)
        assert result["classification"] == "saddle_point"

    def test_minimum_classification(self) -> None:
        """Model with all-positive eigenvalues classified as minimum."""
        result = _find_stationary_point(_minimum_2f_coeffs(), FACTOR_NAMES_2F)
        assert result["classification"] == "minimum"

    def test_stationary_point_keys(self) -> None:
        """Result contains all expected keys."""
        result = _find_stationary_point(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert "stationary_point_coded" in result
        assert "predicted_response" in result
        assert "classification" in result
        assert "eigenvalues" in result
        assert "inside_design_space" in result

    def test_predicted_response_is_float(self) -> None:
        """Predicted response at stationary point is a Python float."""
        result = _find_stationary_point(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert isinstance(result["predicted_response"], float)

    def test_with_factor_ranges(self) -> None:
        """Factor ranges trigger coded-to-actual conversion."""
        result = _find_stationary_point(_quadratic_2f_coeffs(), FACTOR_NAMES_2F, FACTOR_RANGES_2F)
        assert "stationary_point_actual" in result
        actual = result["stationary_point_actual"]
        assert "A" in actual
        assert "B" in actual

    def test_linear_model_errors(self) -> None:
        """First-order model with no quadratic terms returns error."""
        result = _find_stationary_point(_linear_2f_coeffs(), FACTOR_NAMES_2F)
        assert "error" in result

    def test_eigenvalues_count(self) -> None:
        """Number of eigenvalues matches number of factors."""
        result = _find_stationary_point(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert len(result["eigenvalues"]) == 2

    def test_eigenvalues_come_in_the_order_canonical_analysis_gives_them(self) -> None:
        """Davies 11.73's eigenvalues were (-3.190, -0.069, 0.780) here and (-3.190, 0.780, -0.069) there (#796)."""
        coefficients = [
            {"term": "Intercept", "coefficient": 50.0},
            *({"term": name, "coefficient": 1.0} for name in ("x1", "x2", "x3")),
            {"term": "I(x1 ** 2)", "coefficient": -3.190},
            {"term": "I(x2 ** 2)", "coefficient": 0.780},
            {"term": "I(x3 ** 2)", "coefficient": -0.069},
        ]
        names = ["x1", "x2", "x3"]
        found = _find_stationary_point(coefficients, names)["eigenvalues"]
        assert found == pytest.approx(_canonical_analysis(coefficients, names)["eigenvalues"])
        assert found == pytest.approx([-3.190, 0.780, -0.069])

    @pytest.mark.parametrize("method", ["stationary_point", "canonical_analysis"])
    def test_a_factor_name_no_term_uses_is_refused(self, method: str) -> None:
        """A block column among the names added a zero eigenvalue, and this maximum read as a ridge (#796)."""
        coefficients = [
            {"term": "Intercept", "coefficient": 80.0},
            {"term": "x1", "coefficient": 2.0},
            {"term": "x2", "coefficient": 3.0},
            {"term": "I(x1 ** 2)", "coefficient": -4.0},
            {"term": "I(x2 ** 2)", "coefficient": -3.0},
            {"term": "x1:x2", "coefficient": 1.0},
        ]
        found = optimize_responses(
            [{"response_name": "y", "coefficients": coefficients, "factor_names": ["x1", "x2"]}], method=method
        )["stationary_point"]
        assert found["classification"] == "maximum"
        assert found["eigenvalues"] == pytest.approx([-4.2071, -2.7929], abs=5e-5)
        with pytest.raises(ValueError, match=r"No term of the model uses \['Block'\]"):
            optimize_responses(
                [{"response_name": "y", "coefficients": coefficients, "factor_names": ["x1", "x2", "Block"]}],
                method=method,
            )


# ---------------------------------------------------------------------------
# Canonical analysis
# ---------------------------------------------------------------------------


class TestCanonicalAnalysis:
    """Verify canonical analysis eigenvalue decomposition."""

    def test_maximum_classification(self) -> None:
        """Quadratic with all-negative eigenvalues → maximum."""
        result = _canonical_analysis(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert result["classification"] == "maximum"

    def test_saddle_classification(self) -> None:
        """Mixed-sign eigenvalues → saddle point."""
        result = _canonical_analysis(_saddle_2f_coeffs(), FACTOR_NAMES_2F)
        assert result["classification"] == "saddle_point"

    def test_minimum_classification(self) -> None:
        """All-positive eigenvalues → minimum."""
        result = _canonical_analysis(_minimum_2f_coeffs(), FACTOR_NAMES_2F)
        assert result["classification"] == "minimum"

    def test_eigenvalues_sorted_by_absolute(self) -> None:
        """Eigenvalues are sorted largest-absolute first."""
        result = _canonical_analysis(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        evs = result["eigenvalues"]
        assert abs(evs[0]) >= abs(evs[1])

    def test_eigenvectors_present(self) -> None:
        """Result includes eigenvector list matching factor count."""
        result = _canonical_analysis(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert "eigenvectors" in result
        assert len(result["eigenvectors"]) == 2

    def test_canonical_form_description(self) -> None:
        """Canonical form description has one entry per eigenvalue."""
        result = _canonical_analysis(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert "canonical_form_description" in result
        assert len(result["canonical_form_description"]) == 2

    def test_linear_model_errors(self) -> None:
        """First-order model returns error for canonical analysis."""
        result = _canonical_analysis(_linear_2f_coeffs(), FACTOR_NAMES_2F)
        assert "error" in result


class TestPathInputs:
    """Inputs that used to reverse or empty a path, or ignore the bounds, without a word."""

    @staticmethod
    def _model() -> dict:
        return {"response_name": "y", "factor_names": FACTOR_NAMES_2F, "coefficients": _linear_2f_coeffs()}

    @pytest.mark.parametrize(("step_size", "n_steps"), [(-1.0, 3), (0.0, 3), (float("nan"), 3), (0.5, 0), (0.5, -3)])
    def test_steepest_path_rejects_a_non_positive_step_or_count(self, step_size: float, n_steps: int) -> None:
        """step_size=-1 walked steepest ascent downhill; n_steps=-3 returned an empty path."""
        with pytest.raises(ValueError, match=r"step_size|n_steps"):
            optimize_responses([self._model()], method="steepest_ascent", step_size=step_size, n_steps=n_steps)

    def test_step_size_is_a_euclidean_distance(self) -> None:
        """The documented convention: successive points are step_size apart."""
        steps = optimize_responses([self._model()], method="steepest_ascent", step_size=0.5, n_steps=2)
        coded = [np.array(list(s["coded"].values())) for s in steps["steepest_path"]["steps"]]
        assert np.linalg.norm(coded[2] - coded[1]) == pytest.approx(0.5)

    def test_ridge_flags_points_outside_asymmetric_bounds(self) -> None:
        """The ridge follows spheres; with A bounded to (0, 2) it reaches A = -1.96, which is now flagged."""
        model = {
            "response_name": "y",
            "factor_names": FACTOR_NAMES_2F,
            "coefficients": [
                {"term": "Intercept", "coefficient": 0.0},
                {"term": "A", "coefficient": -1.0},
                {"term": "B", "coefficient": 0.2},
                {"term": "I(A ** 2)", "coefficient": -1.0},
                {"term": "I(B ** 2)", "coefficient": -1.0},
            ],
        }
        bounds = {"A": (0.0, 2.0), "B": (-2.0, 2.0)}
        with pytest.warns(UserWarning, match="cannot follow search_bounds"):
            out = optimize_responses([model], method="ridge_analysis", search_bounds=bounds, n_steps=4)
        path = out["ridge_analysis"]["path"]
        assert path[0]["inside_search_bounds"] is True
        assert path[-1]["coded"]["A"] < 0
        assert path[-1]["inside_search_bounds"] is False

    def test_ridge_with_symmetric_bounds_does_not_warn(self) -> None:
        """The usual case, one symmetric pair for every factor, is traced as before and stays inside."""
        model = {"response_name": "y", "factor_names": FACTOR_NAMES_2F, "coefficients": _quadratic_2f_coeffs()}
        out = optimize_responses([model], method="ridge_analysis", search_bounds=(-1.41, 1.41))
        assert all(entry["inside_search_bounds"] for entry in out["ridge_analysis"]["path"])


class TestRidgeSystems:
    """A zero eigenvalue of B is a ridge, not a saddle (Myers, Montgomery and Anderson-Cook, sec. 6.4)."""

    @staticmethod
    def _model(b_a: float, b_b: float, b_bb: float) -> dict:
        """Build 10 + b_a*A + b_b*B - A^2 + b_bb*B^2, flat along B when b_bb is 0."""
        return {
            "response_name": "y",
            "factor_names": FACTOR_NAMES_2F,
            "coefficients": [
                {"term": "Intercept", "coefficient": 10.0},
                {"term": "A", "coefficient": b_a},
                {"term": "B", "coefficient": b_b},
                {"term": "I(A ** 2)", "coefficient": -1.0},
                {"term": "I(B ** 2)", "coefficient": b_bb},
            ],
        }

    @pytest.mark.parametrize("b_bb", [0.0, 1e-12])
    def test_stationary_ridge_of_maxima(self, b_bb: float) -> None:
        """The surface 10 + 2A - A^2 has a line of maxima at A = 1; it used to be called a saddle."""
        out = optimize_responses([self._model(2.0, 0.0, b_bb)], method="canonical_analysis")
        assert out["canonical_analysis"]["classification"] == "stationary_ridge"
        assert out["canonical_analysis"]["ridge_of"] == "maxima"
        assert out["canonical_analysis"]["canonical_form_description"][1].endswith("(flat)")
        point = out["stationary_point"]
        assert point["classification"] == "stationary_ridge"
        assert point["stationary_point_coded"] == pytest.approx({"A": 1.0, "B": 0.0})
        assert point["predicted_response"] == pytest.approx(11.0)

    def test_rising_ridge_has_no_stationary_point(self) -> None:
        """Adding a linear B term makes the response keep rising along the flat direction."""
        out = optimize_responses([self._model(2.0, 1.0, 0.0)], method="canonical_analysis")
        assert out["canonical_analysis"]["classification"] == "rising_ridge"
        assert out["stationary_point"]["classification"] == "rising_ridge"
        assert "No stationary point" in out["stationary_point"]["error"]

    @staticmethod
    def _saddle_with_a_flat_axis(slope_c: float) -> dict:
        """Build 5 + 2A - A^2 + B^2 + slope_c*C: curved down along A, up along B, flat along C."""
        return {
            "response_name": "y",
            "factor_names": ["A", "B", "C"],
            "coefficients": [
                {"term": "Intercept", "coefficient": 5.0},
                {"term": "A", "coefficient": 2.0},
                {"term": "C", "coefficient": slope_c},
                {"term": "I(A ** 2)", "coefficient": -1.0},
                {"term": "I(B ** 2)", "coefficient": 1.0},
                {"term": "I(C ** 2)", "coefficient": 0.0},
            ],
        }

    def test_a_flat_axis_beside_both_signs_is_a_ridge_of_saddle_centres(self) -> None:
        """Box and Draper's Table 11.1 (E): a line of minimax centers along C, through (1, 0, c)."""
        out = optimize_responses([self._saddle_with_a_flat_axis(0.0)], method="canonical_analysis")
        assert out["canonical_analysis"]["classification"] == "stationary_ridge"
        assert out["canonical_analysis"]["ridge_of"] == "minimax"
        point = out["stationary_point"]
        assert point["stationary_point_coded"] == pytest.approx({"A": 1.0, "B": 0.0, "C": 0.0})
        assert point["predicted_response"] == pytest.approx(6.0)

    def test_a_saddle_that_drifts_along_its_flat_axis_is_still_a_saddle(self) -> None:
        """With a slope along C there is no line of centers, and no stationary point."""
        out = optimize_responses([self._saddle_with_a_flat_axis(1.0)], method="canonical_analysis")
        assert out["canonical_analysis"]["classification"] == "saddle_point"
        assert "ridge_of" not in out["canonical_analysis"]

    def test_curved_surfaces_are_unchanged(self) -> None:
        """A small but real eigenvalue keeps its sign: this is a maximum, not a ridge."""
        out = optimize_responses([self._model(2.0, 0.0, -0.01)], method="stationary_point")["stationary_point"]
        assert out["classification"] == "maximum"
        assert out["stationary_point_coded"] == pytest.approx({"A": 1.0, "B": 0.0})

    def test_a_small_eigenvalue_is_noted_and_read_as_flat_under_a_tolerance(self) -> None:
        """BHH read an eigenvalue of 0.0017 beside -9.02 as zero (#789 B3); -0.001 beside -1 is the same case."""
        model = [self._model(2.0, 0.0, -0.001)]
        default = optimize_responses(model, method="canonical_analysis")
        assert default["canonical_analysis"]["classification"] == "maximum"
        note = default["stationary_point"]["classification_note"]
        assert "-0.001 (0.1% of the largest)" in note
        assert "flat_tolerance=0.05" in note
        tolerant = optimize_responses(model, method="canonical_analysis", flat_tolerance=0.05)
        assert tolerant["canonical_analysis"]["classification"] == "stationary_ridge"
        assert tolerant["canonical_analysis"]["ridge_of"] == "maxima"
        assert "classification_note" not in tolerant["stationary_point"]
        assert tolerant["stationary_point"]["stationary_point_coded"] == pytest.approx({"A": 1.0, "B": 0.0})

    @pytest.mark.parametrize(
        ("b0", "b1", "b2", "expected"),
        [(83.93, 10.23, 5.59, "stationary_ridge"), (82.71, 8.8, 8.19, "rising_ridge")],
    )
    def test_bhh_figure_15_7_c_and_d_under_a_tolerance(self, b0: float, b1: float, b2: float, expected: str) -> None:
        """BHH Figure 15.7: (c) a line of maxima, its slope along the ridge 0.005; (d) a rising ridge, slope 2.97."""
        model = {
            "response_name": "y",
            "factor_names": ["x1", "x2"],
            "coefficients": [
                {"term": "Intercept", "coefficient": b0},
                {"term": "x1", "coefficient": b1},
                {"term": "x2", "coefficient": b2},
                {"term": "I(x1 ** 2)", "coefficient": -6.95},
                {"term": "I(x2 ** 2)", "coefficient": -2.07},
                {"term": "x1:x2", "coefficient": -7.59},
            ],
        }
        default = optimize_responses([model], method="canonical_analysis")["canonical_analysis"]
        assert default["classification"] == "saddle_point"  # the eigenvalue 0.0017 bends up, if only just
        assert default["eigenvalues"] == pytest.approx([-9.0217, 0.0017], abs=5e-5)
        tolerant = optimize_responses([model], method="canonical_analysis", flat_tolerance=0.05)
        assert tolerant["canonical_analysis"]["classification"] == expected
        assert tolerant["stationary_point"]["classification"] == expected

    @pytest.mark.parametrize("flat_tolerance", [-0.1, 1.0])
    def test_flat_tolerance_is_a_share_of_the_largest_eigenvalue(self, flat_tolerance: float) -> None:
        with pytest.raises(ValueError, match="flat_tolerance must be at least 0 and below 1"):
            optimize_responses([self._model(2.0, 0.0, -1.0)], method="stationary_point", flat_tolerance=flat_tolerance)


# ---------------------------------------------------------------------------
# Steepest ascent / descent
# ---------------------------------------------------------------------------


class TestSteepestPath:
    """Verify steepest ascent/descent path generation."""

    def test_ascent_direction(self) -> None:
        """For y=30+4A+3B, ascent direction is positive for both factors."""
        result = _steepest_path(_linear_2f_model(), direction="ascent")
        dv = result["direction_vector"]
        assert dv["A"] > 0
        assert dv["B"] > 0

    def test_descent_direction(self) -> None:
        """Descent direction is negative for both factors."""
        result = _steepest_path(_linear_2f_model(), direction="descent")
        dv = result["direction_vector"]
        assert dv["A"] < 0
        assert dv["B"] < 0

    def test_step_count(self) -> None:
        """Steps list has n_steps+1 entries (including step 0 at center)."""
        result = _steepest_path(_linear_2f_model(), n_steps=5)
        assert len(result["steps"]) == 6

    def test_first_step_is_center(self) -> None:
        """Step 0 is at the design center (all coded values zero)."""
        result = _steepest_path(_linear_2f_model())
        step0 = result["steps"][0]
        assert step0["step"] == 0
        assert step0["coded"]["A"] == pytest.approx(0.0)
        assert step0["coded"]["B"] == pytest.approx(0.0)

    def test_predicted_response_increases_for_ascent(self) -> None:
        """Each ascent step gives a higher predicted response."""
        result = _steepest_path(_linear_2f_model(), direction="ascent")
        responses = [s["predicted_response"] for s in result["steps"]]
        for i in range(1, len(responses)):
            assert responses[i] > responses[i - 1]

    def test_actual_values_with_factor_ranges(self) -> None:
        """Factor ranges trigger actual-unit conversion in step entries."""
        result = _steepest_path(_linear_2f_model(), factor_ranges=FACTOR_RANGES_2F)
        step1 = result["steps"][1]
        assert "actual" in step1
        assert "A" in step1["actual"]
        assert "B" in step1["actual"]

    def test_zero_coefficients_error(self) -> None:
        """All-zero linear coefficients return an error."""
        coeffs = [
            {"term": "Intercept", "coefficient": 10.0},
            {"term": "A", "coefficient": 0.0},
            {"term": "B", "coefficient": 0.0},
        ]
        result = _steepest_path({"coefficients": coeffs, "factor_names": FACTOR_NAMES_2F})
        assert "error" in result

    @staticmethod
    def _region(*constraints: str) -> DesignRegion:
        return DesignRegion(
            [Factor(name=name, low=how["low"], high=how["high"]) for name, how in FACTOR_RANGES_2F.items()],
            list(constraints),
        )

    @pytest.mark.parametrize("method", ["steepest_ascent", "steepest_descent"])
    def test_a_box_region_s_constraints_turn_the_path(self, method: str) -> None:
        """#798: the path meets the region's limit, in actual units, and runs along it; the box is no limit."""
        model = {"coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        limit = "A + 10*B <= 210" if method == "steepest_ascent" else "A + 10*B >= 200"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            path = optimize_responses([model], method=method, n_steps=6, region=self._region(limit))["steepest_path"]
        assert path["legs"][0]["meets"] == [limit]
        assert path["legs"][1]["limits"][0]["limit"] == limit
        # At the center A + 10*B = 205; the path leaves the box (A beyond 150 to 200) but never crosses the limit.
        totals = [step["actual"]["A"] + 10 * step["actual"]["B"] for step in path["steps"]]
        assert totals[0] == pytest.approx(205.0)
        assert all(abs(total - 205.0) <= 5.0 + 1e-9 for total in totals)
        assert totals[-1] == pytest.approx(210.0 if method == "steepest_ascent" else 200.0)
        assert not 150 <= path["steps"][-1]["actual"]["A"] <= 200

    def test_the_region_codes_the_factors_factor_ranges_leaves_out(self) -> None:
        """The region's factors give the actual units, so the limit is read where the region put it."""
        model = {"coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        region = self._region("A + 10*B <= 210")
        alone = optimize_responses([model], method="steepest_ascent", region=region)["steepest_path"]
        both = optimize_responses([model], method="steepest_ascent", region=region, factor_ranges=FACTOR_RANGES_2F)[
            "steepest_path"
        ]
        assert alone["steps"] == both["steps"]
        assert alone["factor_ranges"] == {"A": {"low": 150.0, "high": 200.0}, "B": {"low": 1.0, "high": 5.0}}

    def test_the_limit_is_read_through_the_model_s_coding_not_the_region_s_box(self) -> None:
        """A fit codes each factor from its runs, which need not be the box: the limit stays where the region put it."""
        model = {"coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        fit_coding = {"A": {"low": 160.0, "high": 190.0}, "B": {"low": 2.0, "high": 4.0}}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            path = optimize_responses(
                [model],
                method="steepest_ascent",
                n_steps=6,
                region=self._region("A + 10*B <= 210"),
                factor_ranges=fit_coding,
            )["steepest_path"]
        totals = [step["actual"]["A"] + 10 * step["actual"]["B"] for step in path["steps"]]
        assert totals[0] == pytest.approx(205.0)
        assert max(totals) == pytest.approx(210.0)
        assert path["factor_ranges"] == fit_coding

    def test_a_factor_with_hard_limits_is_held_inside_them(self) -> None:
        """The ends of a factor with hard_limits are limits of the process; the path turns along them."""
        model = {"coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        region = DesignRegion(
            [
                Factor(name="A", low=150, high=200),
                Factor(name="B", low=1, high=5, hard_limits=True),
                Factor(name="C", low=0, high=1, hard_limits=True),  # the model lacks C: no limit on the path
            ]
        )
        path = optimize_responses([model], method="steepest_ascent", n_steps=8, region=region)["steepest_path"]
        assert path["legs"][0]["meets"] == ["B <= 5.0"]
        assert max(step["actual"]["B"] for step in path["steps"]) == pytest.approx(5.0)
        assert path["steps"][-1]["actual"]["A"] > 200  # A has no hard limits: the path leaves the box along it

    def test_a_region_with_rules_on_a_categorical_factor_is_refused(self) -> None:
        """Each level allowed gives its own region; the path takes one."""
        model = {"coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        region = DesignRegion(
            [*self._region().factors, Factor(name="kind", type="categorical", levels=["x", "y"])],
            ["not (kind == 'y' and A > 180)"],
        )
        with pytest.raises(ValueError, match=r"use one of them, as region.given\(kind='x'\)"):
            optimize_responses([model], method="steepest_ascent", region=region)

    def test_a_mixture_region_is_still_ignored_by_the_path(self) -> None:
        """The path steps off the simplex, so a mixture region's limits are not ones it can follow."""
        model = {"coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        region = DesignRegion([Factor(name=name, type="mixture", low=0.0, high=1.0) for name in FACTOR_NAMES_2F])
        with pytest.warns(UserWarning, match=r"it is ignored by 'steepest_ascent'\.$"):
            path = optimize_responses([model], method="steepest_ascent", region=region)["steepest_path"]
        assert path["legs"][0]["meets"] == []

    def test_a_limit_that_is_not_linear_is_left_out_with_a_warning(self) -> None:
        """#798: a count_nonzero rule or a curved limit made the whole path raise; the path follows the linear one."""
        region = DesignRegion(
            [Factor(name="A", low=0, high=200), Factor(name="B", low=0, high=5)],
            ["count_nonzero(A, B) <= 1", "A + 10*B <= 160", "A * B <= 1000"],
        )
        left_out = re.escape("leaves out ['count_nonzero(A, B) <= 1', 'A * B <= 1000']")
        with pytest.warns(UserWarning, match=left_out):
            path = optimize_responses([_linear_2f_model()], method="steepest_ascent", n_steps=8, region=region)[
                "steepest_path"
            ]
        assert path["legs"][0]["meets"] == ["A + 10*B <= 160"]
        totals = [step["actual"]["A"] + 10 * step["actual"]["B"] for step in path["steps"]]
        assert max(totals) == pytest.approx(160.0)
        assert all(total <= 160.0 + 1e-9 for total in totals)

    def test_a_center_that_breaks_a_limit_is_refused_and_a_base_inside_starts_the_path(self) -> None:
        """#798: the center, A + 10*B = 205, breaks A + 10*B <= 200; the path starts from a base that keeps it."""
        region = self._region("A + 10*B <= 200")
        with pytest.raises(ValueError, match=re.escape("The base of the path breaks the limit 'A + 10*B <= 200'")):
            optimize_responses([_linear_2f_model()], method="steepest_ascent", region=region)
        with pytest.raises(ValueError, match=re.escape("The base of the path breaks the limit 'A + 10*B <= 200'")):
            optimize_responses([_linear_2f_model()], method="steepest_ascent", region=region, base={"A": 0.5})
        path = optimize_responses(
            [_linear_2f_model()], method="steepest_ascent", n_steps=4, region=region, base={"A": -0.5}
        )["steepest_path"]
        assert path["steps"][0]["coded"] == pytest.approx({"A": -0.5, "B": 0.0})
        assert path["steps"][0]["actual"] == pytest.approx({"A": 162.5, "B": 3.0})
        assert path["legs"][0]["meets"] == ["A + 10*B <= 200"]
        totals = [step["actual"]["A"] + 10 * step["actual"]["B"] for step in path["steps"]]
        assert totals[0] == pytest.approx(192.5)
        assert max(totals) == pytest.approx(200.0)

    def test_a_base_on_a_limit_runs_along_it_from_the_first_step(self) -> None:
        """A = 170 and B = 3 sit on A + 10*B >= 200, which the descent would cross: the first leg runs along it."""
        path = optimize_responses(
            [_linear_2f_model()],
            method="steepest_descent",
            n_steps=4,
            region=self._region("A + 10*B >= 200"),
            base={"A": -0.2},
        )["steepest_path"]
        assert path["legs"][0]["limits"][0]["limit"] == "A + 10*B >= 200"
        totals = [step["actual"]["A"] + 10 * step["actual"]["B"] for step in path["steps"]]
        assert totals == pytest.approx([200.0] * 5)
        assert path["steps"][-1]["predicted_response"] < path["steps"][0]["predicted_response"]

    def test_the_path_leaves_the_base_along_the_gradient_there(self) -> None:
        """On a curved surface the slopes at the base, not the linear coefficients, set the first step."""
        model = {"coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        path = optimize_responses([model], method="steepest_ascent", n_steps=2, base={"A": 0.5})["steepest_path"]
        # dy/dA = 5.25 - 6A + 1.5B and dy/dB = -2 - 3B + 1.5A, at A = 0.5 and B = 0.
        assert path["gradient"] == pytest.approx({"A": 2.25, "B": -1.25})
        assert path["steps"][0]["coded"] == pytest.approx({"A": 0.5, "B": 0.0})

    def test_the_default_base_is_the_center(self) -> None:
        """A base at the center, or naming no factor, gives the path without one."""
        default = optimize_responses([_linear_2f_model()], method="steepest_ascent", factor_ranges=FACTOR_RANGES_2F)
        for base in ({}, {"A": 0.0, "B": 0.0}):
            given = optimize_responses(
                [_linear_2f_model()], method="steepest_ascent", factor_ranges=FACTOR_RANGES_2F, base=base
            )
            assert given["steepest_path"] == default["steepest_path"]

    def test_a_model_flat_at_the_base_reports_the_base(self) -> None:
        """10 + 2A + 2B - A^2 - B^2 tops out at A = B = 1: its slopes there are zero, its linear coefficients not."""
        model = {
            "factor_names": FACTOR_NAMES_2F,
            "coefficients": [
                {"term": "Intercept", "coefficient": 10.0},
                {"term": "A", "coefficient": 2.0},
                {"term": "B", "coefficient": 2.0},
                {"term": "I(A ** 2)", "coefficient": -1.0},
                {"term": "I(B ** 2)", "coefficient": -1.0},
            ],
        }
        result = optimize_responses([model], method="steepest_ascent", base={"A": 1.0, "B": 1.0})["steepest_path"]
        assert set(result) == {"error"}
        assert result["error"].startswith("The fitted model is flat at the base of the path")

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"base": {"C": 0.5}}, r"base must give finite coded values for factors among \['A', 'B'\]"),
            ({"base": {"A": float("nan")}}, "base must give finite coded values"),
            ({"base": {"A": float("inf")}}, "base must give finite coded values"),
            (
                {"base": {"A": 0.5}, "method": "stationary_point"},
                "base goes with method='steepest_ascent' or 'steepest_descent'; got method='stationary_point'",
            ),
        ],
    )
    def test_a_base_the_path_cannot_start_from_is_refused(self, options: dict, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            optimize_responses([_linear_2f_model()], **{"method": "steepest_ascent", **options})

    @staticmethod
    def _coded_path(*constraints: str) -> dict:
        """Climb 30 + 4A + 3B, A and B from -1 to +1, in a region of these constraints."""
        region = DesignRegion([Factor(name="A", low=-1, high=1), Factor(name="B", low=-1, high=1)], list(constraints))
        return optimize_responses([_linear_2f_model()], method="steepest_ascent", n_steps=6, region=region)[
            "steepest_path"
        ]

    @pytest.mark.parametrize("written", [["A <= B <= 0.8"], ["(A <= B) and (B <= 0.8)"], ["B >= A and not (B > 0.8)"]])
    def test_a_chain_or_an_and_of_linear_limits_is_followed_piece_by_piece(self, written: list[str]) -> None:
        """The region reads these as no linear form; the path left them out and stepped past both limits."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            path = self._coded_path(*written)
        assert path["steps"] == self._coded_path("A <= B", "B <= 0.8")["steps"]
        assert all(s["coded"]["A"] <= s["coded"]["B"] + 1e-9 <= 0.8 + 2e-9 for s in path["steps"])
        assert path["end"]["coded"] == pytest.approx({"A": 0.8, "B": 0.8})

    def test_an_and_with_a_curved_clause_leaves_out_that_clause_only(self) -> None:
        with pytest.warns(UserWarning, match=re.escape("leaves out ['A * B <= 0.5']")):
            path = self._coded_path("A <= B and A * B <= 0.5")
        assert path["legs"][0]["limits"][0]["limit"] == "A <= B"

    def test_a_factor_s_min_when_used_is_named_among_the_limits_left_out(self) -> None:
        """A is 0 or at least 40; the path down A steps to 25, inside the gap, so the warning names it."""
        model = {"factor_names": FACTOR_NAMES_2F, "coefficients": [{"term": "A", "coefficient": -4.0}]}
        region = DesignRegion([Factor(name="A", low=0, high=100, min_when_used=40), Factor(name="B", low=0, high=10)])
        with pytest.warns(UserWarning, match=re.escape("leaves out ['A == 0 or A >= 40']")):
            path = optimize_responses([model], method="steepest_ascent", n_steps=2, region=region)["steepest_path"]
        assert [step["actual"]["A"] for step in path["steps"]] == pytest.approx([50.0, 25.0, 0.0])

    def test_a_base_where_the_limits_stop_the_path_is_refused(self) -> None:
        """At the corner of two factors with hard_limits no direction within them climbs 30 + 4A + 3B."""
        region = DesignRegion(
            [
                Factor(name=name, low=how["low"], high=how["high"], hard_limits=True)
                for name, how in FACTOR_RANGES_2F.items()
            ]
        )
        with pytest.raises(ValueError, match="The base is where the limits stop the path"):
            optimize_responses([_linear_2f_model()], method="steepest_ascent", region=region, base={"A": 1.0, "B": 1.0})

    @pytest.mark.parametrize(
        ("ends", "actual"), [((5.0, 5.0), 5.0), ((1e12, 1e12 + 1), 1e12 + 0.65)], ids=["no width", "far from 0"]
    )
    def test_the_base_is_taken_as_coded(self, ends: tuple[float, float], actual: float) -> None:
        """A coding of equal ends divided by zero on the way to actual units and back; one far from 0 lost digits."""
        ranges = {"A": {"low": ends[0], "high": ends[1]}}
        path = optimize_responses(
            [_linear_2f_model()], method="steepest_ascent", n_steps=1, factor_ranges=ranges, base={"A": 0.3}
        )["steepest_path"]
        assert path["steps"][0]["coded"] == {"A": 0.3, "B": 0.0}
        assert path["steps"][0]["actual"]["A"] == pytest.approx(actual, abs=1e-3)


# ---------------------------------------------------------------------------
# Desirability functions
# ---------------------------------------------------------------------------


class TestDesirabilityMaximize:
    """Verify one-sided maximize desirability function."""

    def test_below_low(self) -> None:
        """Value below low bound gives d=0."""
        assert desirability_maximize(5.0, 10.0, 20.0) == 0.0

    def test_above_high(self) -> None:
        """Value above high bound gives d=1."""
        assert desirability_maximize(25.0, 10.0, 20.0) == 1.0

    def test_at_midpoint(self) -> None:
        """Midpoint gives d=0.5 with linear weight."""
        assert desirability_maximize(15.0, 10.0, 20.0) == pytest.approx(0.5)

    def test_weight_effect(self) -> None:
        """Weight < 1 (concave) gives higher d at midpoint than linear."""
        d_linear = desirability_maximize(15.0, 10.0, 20.0, weight=1.0)
        d_concave = desirability_maximize(15.0, 10.0, 20.0, weight=0.5)
        assert d_concave > d_linear


class TestDesirabilityMinimize:
    """Verify one-sided minimize desirability function."""

    def test_below_low(self) -> None:
        """Value below low bound gives d=1."""
        assert desirability_minimize(5.0, 10.0, 20.0) == 1.0

    def test_above_high(self) -> None:
        """Value above high bound gives d=0."""
        assert desirability_minimize(25.0, 10.0, 20.0) == 0.0

    def test_at_midpoint(self) -> None:
        """Midpoint gives d=0.5 with linear weight."""
        assert desirability_minimize(15.0, 10.0, 20.0) == pytest.approx(0.5)


class TestDesirabilityTarget:
    """Verify two-sided target desirability function."""

    def test_at_target(self) -> None:
        """At target value, d=1."""
        assert desirability_target(15.0, 10.0, 15.0, 20.0) == pytest.approx(1.0)

    def test_below_low(self) -> None:
        """Below low bound, d=0."""
        assert desirability_target(5.0, 10.0, 15.0, 20.0) == 0.0

    def test_above_high(self) -> None:
        """Above high bound, d=0."""
        assert desirability_target(25.0, 10.0, 15.0, 20.0) == 0.0

    def test_between_low_and_target(self) -> None:
        """Between low and target, 0 < d < 1."""
        d = desirability_target(12.5, 10.0, 15.0, 20.0)
        assert 0.0 < d < 1.0

    def test_between_target_and_high(self) -> None:
        """Between target and high, 0 < d < 1."""
        d = desirability_target(17.5, 10.0, 15.0, 20.0)
        assert 0.0 < d < 1.0


class TestIndividualDesirability:
    """Verify individual_desirability dispatch to correct function."""

    def test_maximize_goal(self) -> None:
        """Maximize goal above high gives d=1."""
        goal = {"goal": "maximize", "low": 10.0, "high": 20.0}
        assert individual_desirability(25.0, goal) == 1.0

    def test_minimize_goal(self) -> None:
        """Minimize goal below low gives d=1."""
        goal = {"goal": "minimize", "low": 10.0, "high": 20.0}
        assert individual_desirability(5.0, goal) == 1.0

    def test_target_goal(self) -> None:
        """Target goal at target gives d=1."""
        goal = {"goal": "target", "low": 10.0, "high": 20.0, "target": 15.0}
        assert individual_desirability(15.0, goal) == pytest.approx(1.0)

    def test_unknown_goal_raises(self) -> None:
        """Unknown goal type raises ValueError."""
        goal = {"goal": "unknown", "low": 10.0, "high": 20.0}
        with pytest.raises(ValueError, match="Unknown goal"):
            individual_desirability(15.0, goal)

    @pytest.mark.parametrize(
        ("goal", "match"),
        [
            ({"goal": "maximize", "low": 80.0, "high": 60.0}, "low < high"),
            ({"goal": "maximize", "low": 1.0, "high": 1.0}, "low < high"),
            ({"goal": "maximize", "low": 0.0, "high": float("inf")}, "finite"),
            ({"goal": "maximize", "high": 1.0}, "needs both 'low' and 'high'"),
            ({"goal": "target", "low": 0.0, "high": 50.0, "target": 100.0}, "strictly between"),
            ({"goal": "target", "low": 0.0, "high": 50.0, "target": 0.0}, "strictly between"),
            ({"goal": "maximize", "low": 0.0, "high": 1.0, "weight": -1.0}, "positive 'weight'"),
            ({"goal": "maximize", "low": 0.0, "high": 1.0, "weight": 0.0}, "positive 'weight'"),
            ({"goal": "target", "low": 0.0, "high": 2.0, "target": 1.0, "weight_high": -2.0}, "positive 'weight_high'"),
        ],
    )
    def test_malformed_goal_raises(self, goal: dict, match: str) -> None:
        """Derringer-Suich ramps need low < target < high and positive exponents."""
        with pytest.raises(ValueError, match=match):
            individual_desirability(0.5, goal)

    def test_error_names_the_response(self) -> None:
        """A bad goal in a multi-response problem says which response it belongs to."""
        with pytest.raises(ValueError, match="'purity'"):
            individual_desirability(0.5, {"response": "purity", "goal": "minimize", "low": 2.0, "high": 1.0})


class TestCompositeDesirability:
    """Verify weighted geometric mean composite desirability."""

    def test_all_ones(self) -> None:
        """All d=1 gives composite D=1."""
        assert composite_desirability([1.0, 1.0, 1.0]) == pytest.approx(1.0)

    def test_any_zero_gives_zero(self) -> None:
        """Any d=0 makes composite D=0."""
        assert composite_desirability([1.0, 0.0, 1.0]) == 0.0

    def test_geometric_mean(self) -> None:
        """Unweighted: D = sqrt(0.5 * 0.8) = sqrt(0.4)."""
        d = composite_desirability([0.5, 0.8])
        assert d == pytest.approx(np.sqrt(0.4))

    def test_weighted(self) -> None:
        """Weighted geometric mean with importances [2, 1]."""
        d = composite_desirability([0.5, 0.8], importances=[2.0, 1.0])
        expected = np.exp((2.0 * np.log(0.5) + 1.0 * np.log(0.8)) / 3.0)
        assert d == pytest.approx(expected)

    def test_empty_list(self) -> None:
        """Empty list returns 0."""
        assert composite_desirability([]) == 0.0

    @pytest.mark.parametrize(
        ("importances", "match"),
        [
            ([2.0, -1.0], "non-negative"),
            ([0.0, 0.0], "at least one positive"),
            ([1.0], "one per response"),
        ],
    )
    def test_bad_importances_raise(self, importances: list[float], match: str) -> None:
        """A negative importance can push D above 1; a short list used to fail inside zip()."""
        with pytest.raises(ValueError, match=match):
            composite_desirability([0.5, 0.8], importances=importances)

    def test_importance_length_checked_before_optimising(self) -> None:
        """optimize_responses names the length mismatch rather than surfacing a zip() error."""
        model = {
            "response_name": "y",
            "factor_names": ["A"],
            "coefficients": [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": 1.0}],
        }
        goals = [{"response": n, "goal": "maximize", "low": 0.0, "high": 1.0} for n in ("y", "z")]
        with pytest.raises(ValueError, match="1 importance\\(s\\) for 2 response"):
            optimize_responses(
                [model, dict(model, response_name="z")],
                goals=goals,
                method="desirability",
                response_importance=[1.0],
            )


# ---------------------------------------------------------------------------
# Desirability optimization (end-to-end)
# ---------------------------------------------------------------------------


class TestOptimizeDesirability:
    """Verify end-to-end desirability optimization via scipy."""

    def test_single_response_maximize(self) -> None:
        """Single-response maximize yields positive composite desirability."""
        model = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        goals = [{"response": "yield", "goal": "maximize", "low": 30.0, "high": 50.0}]
        result = optimize_responses([model], goals=goals, method="desirability")
        d_result = result["desirability"]
        assert "optimal_coded" in d_result
        assert "composite_desirability" in d_result
        assert d_result["composite_desirability"] > 0.0

    def test_two_response_desirability(self) -> None:
        """Two-response optimization returns predictions for both responses."""
        model1 = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        model2 = {
            "response_name": "purity",
            "coefficients": [
                {"term": "Intercept", "coefficient": 80.0},
                {"term": "A", "coefficient": -3.0},
                {"term": "B", "coefficient": 2.0},
                {"term": "I(A ** 2)", "coefficient": -1.0},
                {"term": "I(B ** 2)", "coefficient": -2.0},
                {"term": "A:B", "coefficient": 0.5},
            ],
            "factor_names": FACTOR_NAMES_2F,
        }
        goals = [
            {"response": "yield", "goal": "maximize", "low": 30.0, "high": 50.0},
            {"response": "purity", "goal": "maximize", "low": 70.0, "high": 90.0},
        ]
        result = optimize_responses([model1, model2], goals=goals, method="desirability")
        d_result = result["desirability"]
        assert "predicted_responses" in d_result
        assert "yield" in d_result["predicted_responses"]
        assert "purity" in d_result["predicted_responses"]

    def test_with_factor_ranges(self) -> None:
        """Factor ranges produce actual-unit optimal settings."""
        model = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        goals = [{"response": "yield", "goal": "maximize", "low": 30.0, "high": 50.0}]
        result = optimize_responses([model], goals=goals, method="desirability", factor_ranges=FACTOR_RANGES_2F)
        d_result = result["desirability"]
        assert "optimal_actual" in d_result

    def test_result_values_are_plain_python_floats(self) -> None:
        """Settings print as 189.47, not np.float64(189.47), and serialize without conversion."""
        model = {"response_name": "yield", "coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        goals = [{"response": "yield", "goal": "maximize", "low": 30.0, "high": 50.0}]
        out = optimize_responses([model], goals=goals, method="desirability", factor_ranges=FACTOR_RANGES_2F)
        d_result = out["desirability"]
        for key in ("optimal_actual", "optimal_coded", "predicted_responses", "individual_desirability"):
            assert all(type(v) is float for v in d_result[key].values()), key
        assert type(d_result["composite_desirability"]) is float
        assert "np.float64" not in repr(d_result["optimal_actual"])

        stationary = optimize_responses([model], method="stationary_point", factor_ranges=FACTOR_RANGES_2F)
        assert all(type(v) is float for v in stationary["stationary_point"]["stationary_point_actual"].values())
        path = optimize_responses([model], method="steepest_ascent", factor_ranges=FACTOR_RANGES_2F)
        assert all(type(v) is float for v in path["steepest_path"]["steps"][1]["actual"].values())

    def test_random_state_is_configurable(self) -> None:
        """SEC-33 (#282) sub-item 5: ``random_state`` is now a public kwarg.

        The previous implementation hard-coded ``np.random.default_rng(42)``
        inside the multi-start loop, which meant callers could not get
        reproducible *or* truly-random behavior from a different seed.
        The fix moves the seed onto the public ``optimize_responses`` /
        ``_grid_search_desirability`` signature.
        """
        from process_improve.experiments.optimization import _optimize_desirability

        model = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        goals = [{"response": "yield", "goal": "maximize", "low": 30.0, "high": 50.0}]
        out_a = _optimize_desirability([model], goals=goals, factor_names=FACTOR_NAMES_2F, random_state=1)
        out_b = _optimize_desirability([model], goals=goals, factor_names=FACTOR_NAMES_2F, random_state=1)
        out_c = _optimize_desirability([model], goals=goals, factor_names=FACTOR_NAMES_2F, random_state=2)

        # Same seed -> bit-identical optimum.
        assert out_a["optimal_coded"] == pytest.approx(out_b["optimal_coded"])
        # Different seed -> the multi-start may pick a different (still
        # optimal) point, so the *value* of the composite desirability is
        # what's reproducible; both should be high.
        assert out_a["composite_desirability"] > 0.5
        assert out_c["composite_desirability"] > 0.5

    @pytest.mark.parametrize("method", ["desirability", "pareto_front"])
    def test_random_state_reaches_the_multistart(self, method: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """optimize_responses passes its random_state to the multistart search (reproducibility.rst rule 1)."""
        from process_improve.experiments import optimization

        seen: list[object] = []

        def spy(random_state: object) -> np.random.Generator:
            seen.append(random_state)
            return np.random.default_rng(0)

        monkeypatch.setattr(optimization, "check_random_state", spy)
        model = {"response_name": "y", "coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        models = [model, dict(model, response_name="z")]
        goals = [{"response": n, "goal": "maximize", "low": 30.0, "high": 50.0} for n in ("y", "z")]
        rng = np.random.default_rng(7)
        optimize_responses(models, goals=goals, method=method, random_state=rng)
        assert seen == [rng]


# ---------------------------------------------------------------------------
# Where the optimum actually lands
# ---------------------------------------------------------------------------


class TestDesirabilityOptimumLocation:
    """Pin down where the optimizer lands, not just that it produced a number.

    The other desirability tests assert only that keys are present and that the
    composite is above zero, which a badly wrong optimum would also satisfy.
    """

    @staticmethod
    def _plane(name: str, intercept: float, slope_a: float, slope_b: float) -> dict:
        """Build a plane in A and B, so the optimum is known without solving anything."""
        return {
            "response_name": name,
            "coefficients": [
                {"term": "Intercept", "coefficient": intercept},
                {"term": "A", "coefficient": slope_a},
                {"term": "B", "coefficient": slope_b},
            ],
            "factor_names": ["A", "B"],
        }

    def test_single_response_lands_on_the_known_corner(self) -> None:
        """Maximizing a plane drives both factors to the corner that maximizes it."""
        model = self._plane("y", intercept=0.0, slope_a=1.0, slope_b=-1.0)
        goals = [{"response": "y", "goal": "maximize", "low": -2.0, "high": 2.0}]
        out = optimize_responses([model], goals=goals, method="desirability")["desirability"]
        assert out["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)
        assert out["optimal_coded"]["B"] == pytest.approx(-1.0, abs=1e-4)
        assert out["predicted_responses"]["y"] == pytest.approx(2.0, abs=1e-4)
        assert out["composite_desirability"] == pytest.approx(1.0, abs=1e-4)

    def test_tight_limits_are_found_when_every_random_start_scores_zero(self) -> None:
        """Limits [1.9, 2.0] on y = A + B: only the corner (1, 1) meets them.

        Every random start lands where d = 0 and the gradient is 0, so the search
        used to stay there and report D = 0 with optimizer_success=True.
        """
        model = self._plane("y", intercept=0.0, slope_a=1.0, slope_b=1.0)
        goals = [{"response": "y", "goal": "maximize", "low": 1.9, "high": 2.0}]
        out = optimize_responses([model], goals=goals, method="desirability")["desirability"]
        assert out["composite_desirability"] == pytest.approx(1.0, abs=1e-6)
        assert out["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)
        assert out["optimal_coded"]["B"] == pytest.approx(1.0, abs=1e-4)

    def test_narrow_target_window_between_two_responses_is_found(self) -> None:
        """Two responses whose acceptable windows overlap only in a thin sliver of the box."""
        y1 = self._plane("y1", intercept=0.0, slope_a=1.0, slope_b=1.0)
        y2 = self._plane("y2", intercept=0.0, slope_a=1.0, slope_b=-1.0)
        goals = [
            {"response": "y1", "goal": "target", "low": 1.2, "target": 1.3, "high": 1.4},
            {"response": "y2", "goal": "target", "low": 0.5, "target": 0.6, "high": 0.7},
        ]
        out = optimize_responses([y1, y2], goals=goals, method="desirability")["desirability"]
        assert out["composite_desirability"] == pytest.approx(1.0, abs=1e-4)
        assert out["optimal_coded"]["A"] == pytest.approx(0.95, abs=1e-3)
        assert out["optimal_coded"]["B"] == pytest.approx(0.35, abs=1e-3)

    def test_unreachable_limits_warn_and_report_the_closest_setting(self) -> None:
        """When no setting in the box gives D > 0, say so, and report the nearest miss rather than the center."""
        model = self._plane("y", intercept=0.0, slope_a=1.0, slope_b=1.0)
        goals = [{"response": "y", "goal": "maximize", "low": 5.0, "high": 6.0}]
        with pytest.warns(UserWarning, match="composite desirability is 0") as record:
            out = optimize_responses([model], goals=goals, method="desirability")["desirability"]
        assert record[0].filename == __file__
        assert out["composite_desirability"] == 0.0
        assert out["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)
        assert out["optimal_coded"]["B"] == pytest.approx(1.0, abs=1e-4)

    def test_two_responses_compromise_between_their_optima(self) -> None:
        """Conflicting responses settle strictly between their individual optima.

        y1 wants A at +1, y2 wants A at -1, and both are indifferent to B. The
        compromise must therefore sit strictly inside the A range.
        """
        y1 = self._plane("y1", intercept=0.0, slope_a=1.0, slope_b=0.0)
        y2 = self._plane("y2", intercept=0.0, slope_a=-1.0, slope_b=0.0)
        goals = [
            {"response": "y1", "goal": "maximize", "low": -1.0, "high": 1.0},
            {"response": "y2", "goal": "maximize", "low": -1.0, "high": 1.0},
        ]
        out = optimize_responses([y1, y2], goals=goals, method="desirability")["desirability"]
        assert out["optimal_coded"]["A"] == pytest.approx(0.0, abs=1e-3)

    def test_importance_pulls_the_optimum_toward_the_favoured_response(self) -> None:
        """Raising one response's importance moves the compromise its way."""
        y1 = self._plane("y1", intercept=0.0, slope_a=1.0, slope_b=0.0)
        y2 = self._plane("y2", intercept=0.0, slope_a=-1.0, slope_b=0.0)
        goals = [
            {"response": "y1", "goal": "maximize", "low": -1.0, "high": 1.0},
            {"response": "y2", "goal": "maximize", "low": -1.0, "high": 1.0},
        ]
        balanced = optimize_responses([y1, y2], goals=goals, method="desirability")["desirability"]
        favoured = optimize_responses([y1, y2], goals=goals, method="desirability", response_importance=[5.0, 1.0])[
            "desirability"
        ]
        assert favoured["optimal_coded"]["A"] > balanced["optimal_coded"]["A"]


class TestGoalMatching:
    """Goals should follow their response name, not their list position."""

    @staticmethod
    def _models() -> list[dict]:
        return [
            {
                "response_name": "yield",
                "coefficients": [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": 1.0}],
                "factor_names": ["A", "B"],
            },
            {
                "response_name": "cost",
                "coefficients": [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": -1.0}],
                "factor_names": ["A", "B"],
            },
        ]

    def test_goal_order_does_not_change_the_answer(self) -> None:
        """Reordering goals relative to models used to silently invert the problem."""
        yield_goal = {"response": "yield", "goal": "maximize", "low": -1.0, "high": 1.0}
        cost_goal = {"response": "cost", "goal": "minimize", "low": -1.0, "high": 1.0}

        in_order = optimize_responses(self._models(), goals=[yield_goal, cost_goal], method="desirability")[
            "desirability"
        ]
        reversed_order = optimize_responses(self._models(), goals=[cost_goal, yield_goal], method="desirability")[
            "desirability"
        ]

        assert in_order["optimal_coded"]["A"] == pytest.approx(reversed_order["optimal_coded"]["A"], abs=1e-6)
        # Both goals push A to +1: yield rises with A, and cost falls with A.
        assert in_order["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)

    def test_mismatched_length_is_rejected(self) -> None:
        """One goal per model, or the pairing is undefined."""
        goals = [{"response": "yield", "goal": "maximize", "low": -1.0, "high": 1.0}]
        with pytest.raises(ValueError, match="correspond one to one"):
            optimize_responses(self._models(), goals=goals, method="desirability")

    def test_unnamed_goals_fall_back_to_position(self) -> None:
        """Without names on both sides, position is the only reading available."""
        goals = [
            {"goal": "maximize", "low": -1.0, "high": 1.0},
            {"goal": "minimize", "low": -1.0, "high": 1.0},
        ]
        with pytest.warns(UserWarning, match="by position") as record:
            out = optimize_responses(self._models(), goals=goals, method="desirability")
        assert len([w for w in record if "by position" in str(w.message)]) == 1
        assert record[0].filename == __file__
        assert out["desirability"]["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)

    @pytest.mark.parametrize("method", ["desirability", "pareto_front"])
    def test_mismatched_names_raise_instead_of_pairing_by_position(self, method: str) -> None:
        """'Yield' is not 'yield': pairing by position would minimize yield and maximize cost."""
        goals = [
            {"response": "Cost", "goal": "minimize", "low": -1.0, "high": 1.0},
            {"response": "yield", "goal": "maximize", "low": -1.0, "high": 1.0},
        ]
        with pytest.raises(ValueError, match=r"\['Cost'\] match no model.*\['cost'\] match no goal"):
            optimize_responses(self._models(), goals=goals, method=method)

    def test_duplicate_goal_names_raise(self) -> None:
        """Two goals for one response leave the other response without one."""
        goals = [
            {"response": "yield", "goal": "maximize", "low": -1.0, "high": 1.0},
            {"response": "yield", "goal": "minimize", "low": -1.0, "high": 1.0},
        ]
        with pytest.raises(ValueError, match="one to one"):
            optimize_responses(self._models(), goals=goals, method="desirability")

    def test_one_unnamed_model_and_goal_pair_without_a_warning(self, recwarn: pytest.WarningsRecorder) -> None:
        """A single model and a single goal can only go together, so pairing them by position is not flagged."""
        unnamed = {key: value for key, value in self._models()[0].items() if key != "response_name"}
        goals = [{"goal": "maximize", "low": -1.0, "high": 1.0}]
        out = optimize_responses([unnamed], goals=goals, method="desirability")
        assert out["desirability"]["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)
        assert not [w for w in recwarn if "by position" in str(w.message)]


class TestNoConvergedStart:
    """When every SLSQP start fails, the desirability search says so instead of returning a setting."""

    @pytest.mark.parametrize(
        ("region", "message"),
        [
            pytest.param(None, "optimization produced no result", id="search-box"),
            pytest.param(
                DesignRegion([Factor(name="A", low=-1, high=1), Factor(name="B", low=-1, high=1)]),
                "no start converged inside the region",
                id="design-region",
            ),
        ],
    )
    def test_no_start_converging_raises(
        self, monkeypatch: pytest.MonkeyPatch, region: DesignRegion | None, message: str
    ) -> None:
        from process_improve.experiments import optimization

        monkeypatch.setattr(optimization, "_closest_to_specification", lambda *_args: None)
        monkeypatch.setattr(optimization, "_multistart_results", lambda *_args, **_kwargs: [])
        model = {"response_name": "y", "coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        goals = [{"response": "y", "goal": "maximize", "low": 30.0, "high": 45.0}]
        with pytest.raises(RuntimeError, match=f"^{message}$"):
            optimize_responses([model], goals=goals, method="desirability", region=region)

    def test_a_counted_factor_with_no_minimum_is_named_when_no_start_converges(self) -> None:
        """A trace of a counted factor counts as used, so the search can end with none; the error says how (#1259)."""
        names = ["A", "B", "C"]
        region = DesignRegion([Factor(name=n, low=0.0, high=10.0) for n in names], ["count_nonzero(A, B, C) >= 2"])
        terms = {"Intercept": 0.0, "A": 1.0, "B": -1.0, "C": -1.0}
        coefficients = [{"term": term, "coefficient": value} for term, value in terms.items()]
        model = {"response_name": "y", "factor_names": names, "coefficients": coefficients}
        goals = [{"response": "y", "goal": "maximize", "low": -3.0, "high": 3.0}]
        message = r"^no start converged inside the region\. \['A', 'B', 'C'\] are counted by a count_nonzero limit"
        with pytest.raises(RuntimeError, match=message) as raised:
            optimize_responses([model], goals=goals, region=region)
        assert str(raised.value).endswith("Give each a min_when_used, the least amount at which it is used.")


class TestResponseImportanceNaming:
    """The importances are ``response_importance``; the old name, which said 'weights', is gone."""

    @staticmethod
    def _model() -> dict:
        return {
            "response_name": "y",
            "coefficients": [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": 1.0}],
            "factor_names": ["A", "B"],
        }

    def test_desirability_weights_is_an_unexpected_keyword(self) -> None:
        """Removed in 2.0.0, after its deprecation in 1.62.0."""
        goals = [{"response": "y", "goal": "maximize", "low": -1.0, "high": 1.0}]
        # Passed through a dict: a literal keyword the signature lacks fails static analysis (CodeQL).
        removed = {"desirability_weights": [1.0]}
        with pytest.raises(TypeError, match="unexpected keyword argument 'desirability_weights'"):
            optimize_responses([self._model()], goals=goals, method="desirability", **removed)

    def test_result_carries_responses_for_the_overlay_plot(self) -> None:
        """The desirability result is directly consumable by the overlay plot."""
        goals = [{"response": "y", "goal": "maximize", "low": -1.0, "high": 1.0}]
        out = optimize_responses([self._model()], goals=goals, method="desirability")["desirability"]
        assert out["responses"][0]["name"] == "y"
        assert out["responses"][0]["low"] == -1.0
        assert out["responses"][0]["high"] == 1.0
        assert out["responses"][0]["coefficients"]


class TestIntervalsAtOptimum:
    """Uncertainty at the optimum, when the fitted model objects are supplied."""

    @staticmethod
    def _fit() -> tuple[dict, object]:
        """Fit a small two-factor model on coded factors and return both forms."""
        import pandas as pd
        import statsmodels.formula.api as smf

        design = pd.DataFrame(
            {
                "A": [-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                "B": [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        design["y"] = 40.0 + 5.0 * design["A"] - 2.0 * design["B"] + [0.3, -0.2, 0.1, -0.1, 0.2, -0.3, 0.1, 0.0]
        ols_result = smf.ols("y ~ A + B", data=design).fit()
        model = {
            "response_name": "y",
            "coefficients": [{"term": term, "coefficient": float(value)} for term, value in ols_result.params.items()],
            "factor_names": ["A", "B"],
        }
        return model, ols_result

    def test_no_intervals_without_fitted_results(self) -> None:
        """Behavior is unchanged when the fitted objects are not supplied."""
        model, _ = self._fit()
        goals = [{"response": "y", "goal": "maximize", "low": 30.0, "high": 50.0}]
        out = optimize_responses([model], goals=goals, method="desirability")["desirability"]
        assert "response_intervals" not in out

    def test_intervals_are_reported_and_ordered(self) -> None:
        """The prediction interval contains the confidence interval, which contains the fit."""
        model, fitted = self._fit()
        goals = [{"response": "y", "goal": "maximize", "low": 30.0, "high": 50.0}]
        out = optimize_responses([model], goals=goals, method="desirability", fitted_results=[fitted])["desirability"]

        interval = out["response_intervals"]["y"]
        ci_low, ci_high = interval["confidence_interval"]
        pi_low, pi_high = interval["prediction_interval"]
        predicted = interval["predicted"]

        assert ci_low < predicted < ci_high
        assert pi_low < ci_low
        assert pi_high > ci_high
        assert interval["confidence_level"] == pytest.approx(0.95)
        # The optimizer and the fitted model must agree on the predicted value.
        assert predicted == pytest.approx(out["predicted_responses"]["y"], abs=1e-6)

    def test_significance_level_widens_the_interval(self) -> None:
        """A smaller alpha gives a wider interval."""
        model, fitted = self._fit()
        goals = [{"response": "y", "goal": "maximize", "low": 30.0, "high": 50.0}]

        def width(alpha: float) -> float:
            out = optimize_responses(
                [model],
                goals=goals,
                method="desirability",
                fitted_results=[fitted],
                significance_level=alpha,
            )["desirability"]
            low, high = out["response_intervals"]["y"]["confidence_interval"]
            return high - low

        assert width(0.01) > width(0.05) > width(0.20)

    def test_mismatched_fitted_results_length_is_rejected(self) -> None:
        """One fitted result per model, in the same order."""
        model, fitted = self._fit()
        goals = [{"response": "y", "goal": "maximize", "low": 30.0, "high": 50.0}]
        with pytest.raises(ValueError, match="correspond one to one"):
            optimize_responses([model], goals=goals, method="desirability", fitted_results=[fitted, fitted])

    def test_a_result_that_cannot_predict_is_reported_for_its_response(self, caplog: pytest.LogCaptureFixture) -> None:
        """An object that is not a fitted model gives that response an error entry, and a logged warning."""
        model, _ = self._fit()
        goals = [{"response": "y", "goal": "maximize", "low": 30.0, "high": 50.0}]
        with caplog.at_level("WARNING", logger="process_improve.experiments.optimization"):
            out = optimize_responses([model], goals=goals, method="desirability", fitted_results=[object()])
        assert set(out["desirability"]["response_intervals"]["y"]) == {"error"}
        assert "Could not compute intervals for response 'y'" in caplog.text


class TestSearchBounds:
    """The searched region defaults to the cube, but need not be the cube.

    A two-level design covers the factorial cube, so (-1, 1) is right for it.
    A central composite design reaches further: its axial runs sit at plus or
    minus alpha. Searching only the cube there refuses to consider settings the
    experiment actually covered.
    """

    @staticmethod
    def _rising_plane() -> dict:
        """Return a plane rising with A, so the optimum sits at the upper bound."""
        return {
            "response_name": "y",
            "coefficients": [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": 1.0}],
            "factor_names": ["A", "B"],
        }

    @staticmethod
    def _goals() -> list[dict]:
        return [{"response": "y", "goal": "maximize", "low": -2.0, "high": 2.0}]

    def test_default_is_the_factorial_cube(self) -> None:
        """Unchanged behavior when nothing is passed."""
        out = optimize_responses([self._rising_plane()], goals=self._goals(), method="desirability")
        assert out["desirability"]["optimal_coded"]["A"] == pytest.approx(1.0, abs=1e-4)

    def test_widening_the_region_moves_the_optimum_out(self) -> None:
        """A central composite design's axial reach is searchable."""
        out = optimize_responses(
            [self._rising_plane()],
            goals=self._goals(),
            method="desirability",
            search_bounds=(-1.41, 1.41),
        )
        assert out["desirability"]["optimal_coded"]["A"] == pytest.approx(1.41, abs=1e-4)

    def test_per_factor_bounds(self) -> None:
        """One factor can be widened without widening the others."""
        model = {
            "response_name": "y",
            "coefficients": [
                {"term": "Intercept", "coefficient": 0.0},
                {"term": "A", "coefficient": 1.0},
                {"term": "B", "coefficient": 1.0},
            ],
            "factor_names": ["A", "B"],
        }
        # The ramp is deliberately wider than the region can reach, so the
        # desirability never saturates and the optimum stays unique.
        goals = [{"response": "y", "goal": "maximize", "low": -5.0, "high": 5.0}]
        out = optimize_responses([model], goals=goals, method="desirability", search_bounds={"A": (-1.41, 1.41)})
        coded = out["desirability"]["optimal_coded"]
        assert coded["A"] == pytest.approx(1.41, abs=1e-4)
        assert coded["B"] == pytest.approx(1.0, abs=1e-4)

    def test_stationary_point_region_test_respects_the_bounds(self) -> None:
        """A point outside the cube can still be inside a composite design's region.

        The quadratic below has its maximum at A = 1.2, which is outside the
        factorial cube but well within the axial reach of a rotatable
        two-factor central composite design.
        """
        model = {
            "response_name": "y",
            "coefficients": [
                {"term": "Intercept", "coefficient": 0.0},
                {"term": "A", "coefficient": 2.4},
                {"term": "B", "coefficient": 0.0},
                {"term": "I(A ** 2)", "coefficient": -1.0},
                {"term": "I(B ** 2)", "coefficient": -1.0},
            ],
            "factor_names": ["A", "B"],
        }
        cube = optimize_responses([model], method="stationary_point")["stationary_point"]
        assert cube["stationary_point_coded"]["A"] == pytest.approx(1.2, abs=1e-6)
        assert cube["inside_design_space"] is False

        composite = optimize_responses([model], method="stationary_point", search_bounds=(-1.41, 1.41))[
            "stationary_point"
        ]
        assert composite["inside_design_space"] is True

    @pytest.mark.parametrize(
        ("bad", "match"),
        [
            ((1.0, -1.0), "low < high"),
            ((0.0, 0.0), "low < high"),
            ((float("-inf"), 1.0), "finite"),
            ((1.0,), "pair of numbers"),
            ("wide", "pair of numbers"),
        ],
    )
    def test_malformed_bounds_are_rejected(self, bad: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            optimize_responses([self._rising_plane()], goals=self._goals(), method="desirability", search_bounds=bad)

    def test_unknown_factor_in_bounds_is_rejected(self) -> None:
        """A typo in a factor name would otherwise be silently ignored."""
        with pytest.raises(ValueError, match="unknown factor"):
            optimize_responses(
                [self._rising_plane()],
                goals=self._goals(),
                method="desirability",
                search_bounds={"Temperature": (-2.0, 2.0)},
            )


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class TestFormerStubs:
    """Both methods were stubs returning ``status: "stub"`` until #208.

    The behavior they now have is covered in
    ``tests/test_optimization_ridge_pareto.py``; these only pin that the stub
    reply is gone, so nothing downstream is still branching on it.
    """

    def test_ridge_analysis_traces_a_path(self) -> None:
        model = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        result = optimize_responses([model], method="ridge_analysis", n_steps=5)["ridge_analysis"]
        assert "status" not in result
        assert len(result["path"]) == 6
        assert result["path"][0]["radius"] == 0.0

    def test_pareto_front_returns_a_front(self) -> None:
        models = [
            {"response_name": "yield", "coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F},
            {"response_name": "cost", "coefficients": _linear_2f_coeffs(), "factor_names": FACTOR_NAMES_2F},
        ]
        goals = [
            {"response": "yield", "goal": "maximize", "low": 30.0, "high": 50.0},
            {"response": "cost", "goal": "minimize", "low": 10.0, "high": 40.0},
        ]
        result = optimize_responses(models, goals=goals, method="pareto_front", n_pareto_points=9)["pareto_front"]
        assert "status" not in result
        assert len(result["front"]) >= 2

    def test_pareto_front_still_refuses_a_single_response(self) -> None:
        """One response has nothing to trade off against."""
        model = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        goals = [{"response": "yield", "goal": "maximize", "low": 30.0, "high": 50.0}]
        with pytest.raises(ValueError, match="at least two responses"):
            optimize_responses([model], goals=goals, method="pareto_front")


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------


class TestDispatcher:
    """Verify optimize_responses routes to the correct method."""

    def test_a_model_that_is_not_a_dict_is_rejected(self) -> None:
        """A string where a model dict belongs is named by position and type."""
        with pytest.raises(TypeError, match=r"^fitted_models\[0\] must be a dict; got str\.$"):
            optimize_responses(["y ~ A + B"], method="stationary_point")  # type: ignore[list-item]

    def test_factors_without_a_range_stay_in_coded_units(self) -> None:
        """Only the factors given a range are converted; the others are reported as coded values."""
        model = {"response_name": "yield", "coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        result = optimize_responses([model], method="stationary_point", factor_ranges={"A": {"low": 150, "high": 200}})
        coded = result["stationary_point"]["stationary_point_coded"]
        actual = result["stationary_point"]["stationary_point_actual"]
        assert actual["B"] == coded["B"]
        assert actual["A"] == pytest.approx(175.0 + 25.0 * coded["A"])

    def test_stationary_point_via_dispatcher(self) -> None:
        """Stationary point method produces stationary_point key."""
        model = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        result = optimize_responses([model], method="stationary_point")
        assert result["method"] == "stationary_point"
        assert "stationary_point" in result

    def test_canonical_via_dispatcher(self) -> None:
        """Canonical analysis also includes stationary point for context."""
        model = {
            "response_name": "yield",
            "coefficients": _quadratic_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        result = optimize_responses([model], method="canonical_analysis")
        assert "canonical_analysis" in result
        assert "stationary_point" in result

    def test_steepest_ascent_via_dispatcher(self) -> None:
        """Steepest ascent produces steepest_path key."""
        model = {
            "response_name": "yield",
            "coefficients": _linear_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        result = optimize_responses([model], method="steepest_ascent", step_size=0.5, n_steps=5)
        assert "steepest_path" in result

    def test_steepest_descent_via_dispatcher(self) -> None:
        """Steepest descent sets direction to descent."""
        model = {
            "response_name": "yield",
            "coefficients": _linear_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        result = optimize_responses([model], method="steepest_descent")
        assert "steepest_path" in result
        assert result["steepest_path"]["direction"] == "descent"

    def test_unknown_method_raises(self) -> None:
        """Unknown method name raises ValueError."""
        model = {
            "response_name": "y",
            "coefficients": _linear_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        with pytest.raises(ValueError, match="Unknown method"):
            optimize_responses([model], method="bogus")

    def test_empty_models_raises(self) -> None:
        """Empty fitted_models list raises ValueError."""
        with pytest.raises(ValueError, match="At least one"):
            optimize_responses([], method="stationary_point")

    @pytest.mark.parametrize(
        "method", ["stationary_point", "canonical_analysis", "steepest_ascent", "steepest_descent", "ridge_analysis"]
    )
    def test_single_response_method_refuses_several_models(self, method: str) -> None:
        """These methods analyzed fitted_models[0] and silently ignored the rest."""
        models = [
            {"response_name": name, "coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
            for name in ("y1", "y2")
        ]
        with pytest.raises(ValueError, match=f"method='{method}' analyzes one response; got 2 models"):
            optimize_responses(models, method=method)

    @pytest.mark.parametrize("missing", ["factor_names", "coefficients"])
    def test_missing_model_key_is_named(self, missing: str) -> None:
        """A model without factor_names used to fail with KeyError('factor_names')."""
        model = {"response_name": "y", "coefficients": _quadratic_2f_coeffs(), "factor_names": FACTOR_NAMES_2F}
        del model[missing]
        with pytest.raises(ValueError, match=f"fitted_models\\[0\\] has no '{missing}'"):
            optimize_responses([model], method="stationary_point")

    def test_desirability_without_goals_raises(self) -> None:
        """Desirability method without goals raises ValueError."""
        model = {
            "response_name": "y",
            "coefficients": _linear_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        with pytest.raises(ValueError, match="Goals are required"):
            optimize_responses([model], method="desirability")

    def test_factor_names_in_result(self) -> None:
        """Result always includes factor_names."""
        model = {
            "response_name": "y",
            "coefficients": _linear_2f_coeffs(),
            "factor_names": FACTOR_NAMES_2F,
        }
        result = optimize_responses([model], method="steepest_ascent")
        assert result["factor_names"] == FACTOR_NAMES_2F


# ---------------------------------------------------------------------------
# Tool wrapper (JSON round-trip)
# ---------------------------------------------------------------------------


class TestToolWrapper:
    """Verify the @tool_spec wrapper for optimize_responses."""

    def test_tool_returns_dict(self) -> None:
        """Tool wrapper returns a JSON-serializable dict."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [
                    {
                        "response_name": "yield",
                        "coefficients": _quadratic_2f_coeffs(),
                        "factor_names": FACTOR_NAMES_2F,
                    }
                ],
                "method": "stationary_point",
            },
        )
        assert isinstance(result, dict)
        assert "method" in result

    def test_tool_error_handling(self) -> None:
        """Missing required args returns error dict instead of raising."""
        from process_improve.tool_spec import execute_tool_call

        result = execute_tool_call(
            "optimize_responses",
            {
                "fitted_models": [
                    {
                        "coefficients": _linear_2f_coeffs(),
                        "factor_names": FACTOR_NAMES_2F,
                    }
                ],
                "method": "desirability",
            },
        )
        assert "error" in result

    def test_tool_registered(self) -> None:
        """optimize_responses appears in the experiments tool registry."""
        specs = get_tool_specs(category="experiments")
        names = [s["name"] for s in specs]
        assert "optimize_responses" in names


# ---------------------------------------------------------------------------
# analyze_experiment -> optimize_responses: the coefficients' scale (#513)
# ---------------------------------------------------------------------------


class TestCodedHandoff:
    """The optimizer evaluates models at coded settings, so it needs coded coefficients."""

    MAXIMISE = ({"goal": "maximize", "low": 10, "high": 25},)

    @staticmethod
    def _fit(coding: object = "coded", y: list[float] | None = None) -> dict:
        from process_improve.experiments.analysis import analyze_experiment

        data = pd.DataFrame(
            {"T": [150, 200, 150, 200, 175, 175], "P": [1, 1, 3, 3, 2, 2], "y": y or [10, 18, 13, 25, 16, 16.8]}
        )
        return analyze_experiment(
            data, response_column="y", model="y ~ T * P", analysis_type="coefficients", coding=coding
        )

    def test_a_coded_fit_finds_the_best_run_in_actual_units(self) -> None:
        """Before, actual-unit coefficients were searched from -1 to +1 degC, and gave P = 1 with y = -5."""
        best = optimize_responses([self._fit()], list(self.MAXIMISE))["desirability"]
        assert best["optimal_actual"] == pytest.approx({"T": 200.0, "P": 3.0})
        assert best["predicted_responses"]["y"] == pytest.approx(25.0, abs=0.1)

    def test_an_actual_unit_fit_is_refused(self) -> None:
        with pytest.raises(ValueError, match=r"in actual units \(T from 150.0 to 200.0.*coding='coded'"):
            optimize_responses([self._fit("actual")], list(self.MAXIMISE))

    def test_factor_ranges_must_agree_with_the_coding(self) -> None:
        with pytest.raises(ValueError, match="factor_ranges gives T from 140 to 210"):
            optimize_responses([self._fit()], list(self.MAXIMISE), factor_ranges={"T": {"low": 140, "high": 210}})
        agreeing = {"T": {"low": 150, "high": 200}, "P": {"low": 1, "high": 3}}
        best = optimize_responses([self._fit()], list(self.MAXIMISE), factor_ranges=agreeing)["desirability"]
        assert best["optimal_actual"] == pytest.approx({"T": 200.0, "P": 3.0})

    def test_models_coded_from_different_ranges_are_refused(self) -> None:
        """A response missing its T = 200 runs is coded from 150 to 175; a shared range fixes that."""
        partial = [10, np.nan, 13, np.nan, 16, 16.8]
        goals = [{"goal": "maximize", "low": 10, "high": 25}] * 2
        with pytest.raises(ValueError, match="code T from different ranges"):
            optimize_responses([self._fit(), self._fit(y=partial)], goals)
        ranges = {"T": {"low": 150, "high": 200}, "P": {"low": 1, "high": 3}}
        optimize_responses([self._fit(ranges), self._fit(ranges, y=partial)], goals)

    def test_a_ranged_fit_matches_one_on_hand_coded_data(self) -> None:
        """Coding by ranges and passing nothing else gives what fitting coded data with factor_ranges gave."""
        from process_improve.experiments.analysis import analyze_experiment

        x = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414], [0, 0]])
        y = 60 + 4 * x[:, 0] + 2 * x[:, 1] - 3 * x[:, 0] ** 2 - x[:, 1] ** 2 + x[:, 0] * x[:, 1]
        coded = pd.DataFrame({"T": x[:, 0], "P": x[:, 1], "y": y + np.linspace(-0.2, 0.2, 9)})
        actual = coded.assign(T=175 + 25 * coded["T"], P=2 + coded["P"])
        cube = {"T": {"low": 150, "high": 200}, "P": {"low": 1, "high": 3}}
        kwargs = {"response_column": "y", "model": "quadratic", "analysis_type": "coefficients"}
        by_hand = optimize_responses(
            [analyze_experiment(coded, **kwargs)], method="stationary_point", factor_ranges=cube
        )["stationary_point"]
        ranged = optimize_responses([analyze_experiment(actual, coding=cube, **kwargs)], method="stationary_point")[
            "stationary_point"
        ]
        assert ranged["stationary_point_actual"] == pytest.approx(by_hand["stationary_point_actual"])

    def test_a_two_level_categorical_factor_stays_coded(self) -> None:
        """Its coded range has no actual units, so its optimum is reported as -1 or +1."""
        from process_improve.experiments.analysis import analyze_experiment

        data = pd.DataFrame(
            {"T": [150.0, 200.0] * 4, "S": ["Dry"] * 4 + ["Wet"] * 4, "y": [10, 18, 11, 19, 14, 22, 15, 23.0]}
        )
        fit = analyze_experiment(
            data, response_column="y", model="main_effects", analysis_type="coefficients", coding="coded"
        )
        assert fit["factor_coding"]["S"] == {"low": "Dry", "high": "Wet"}
        best = optimize_responses([fit], [{"goal": "maximize", "low": 10, "high": 23}])["desirability"]
        assert best["optimal_actual"] == pytest.approx({"T": 200.0, "S": 1.0})
        assert best["levels"] == {"S": "Wet"}


class TestCategoricalFactorsTakeTheirLevels:
    """A two-level categorical factor is at -1 or +1, and every other method says why it cannot move (EX7A-05)."""

    GRID = np.linspace(-1.0, 1.0, 201)

    @staticmethod
    def _model(name: str, terms: dict[str, float], labels: Sequence[str] = ("S",)) -> dict:
        return {
            "response_name": name,
            "factor_names": ["A", *labels],
            "coefficients": [{"term": term, "coefficient": value} for term, value in terms.items()],
            "factor_coding": {label: {"low": "Dry", "high": "Wet"} for label in labels},
        }

    @classmethod
    def _enumerated(cls, response: Callable[..., np.ndarray], n: int = 1) -> dict[tuple[float, ...], np.ndarray]:
        """Return the response over the grid of A at each combination of the levels, worked in this test."""
        return {at: response(cls.GRID, *at) for at in itertools.product((-1.0, 1.0), repeat=n)}

    def test_the_best_level_is_taken_where_the_target_lies_between_the_levels(self) -> None:
        """The target is met at S = 0.02, which is no setting: the best is at a level and scores 0.3."""
        model = self._model("y", {"Intercept": 49.98, "A": 0.98, "S": 8.0})
        goal = {"goal": "target", "low": 40.0, "target": 50.0, "high": 60.0}
        found = optimize_responses([model], [goal])["desirability"]
        y = self._enumerated(lambda a, s: 49.98 + 0.98 * a + 8.0 * s)
        best = {at: float((1 - np.abs(values - 50.0) / 10.0).max()) for at, values in y.items()}
        assert found["composite_desirability"] == pytest.approx(max(best.values()))
        assert (found["optimal_coded"]["S"],) == max(best, key=best.get)
        assert found["levels"] == {"S": "Wet"}
        assert found["proven_optimal"]

    @pytest.mark.parametrize("seed", range(6))
    def test_curved_models_over_two_categorical_factors_match_the_enumeration(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        terms = ("Intercept", "A", "S", "U", "I(A ** 2)", "A:S", "A:U", "S:U")
        rows = [dict(zip(terms, rng.normal(size=len(terms)), strict=True)) for _ in range(2)]
        models = [self._model(f"y{i}", row, ("S", "U")) for i, row in enumerate(rows)]
        goals = [
            {"response": "y0", "goal": "target", "low": -2.0, "target": 0.1, "high": 2.0},
            {"response": "y1", "goal": "maximize", "low": -4.0, "high": 6.0},
        ]

        def composite(a: np.ndarray, s: float, u: float) -> np.ndarray:
            y0, y1 = (
                c["Intercept"] + c["A"] * a + c["S"] * s + c["U"] * u + c["I(A ** 2)"] * a**2
                + c["A:S"] * a * s + c["A:U"] * a * u + c["S:U"] * s * u
                for c in rows
            )  # fmt: skip
            d0 = np.clip(np.where(y0 < 0.1, (y0 + 2) / 2.1, (2 - y0) / 1.9), 0, 1)
            return np.sqrt(d0 * np.clip((y1 + 4) / 10, 0, 1))

        found = optimize_responses(models, goals, n_alternatives=1)["desirability"]
        best = max(float(values.max()) for values in self._enumerated(composite, 2).values())
        assert found["composite_desirability"] >= best - 1e-9
        for point in (found, *found["alternatives"]):
            at = point["optimal_coded"]
            assert {abs(at["S"]), abs(at["U"])} == {1.0}
            assert point["composite_desirability"] == pytest.approx(float(composite(at["A"], at["S"], at["U"])))
            assert point["levels"] == {name: "Wet" if at[name] > 0 else "Dry" for name in ("S", "U")}

    def test_every_front_point_is_at_a_level_and_undominated(self) -> None:
        rows = ({"Intercept": 5.0, "A": 1.0, "S": 0.4, "A:S": 0.5}, {"Intercept": 5.0, "A": -1.0, "S": 0.3})
        models = [self._model(f"y{i}", row) for i, row in enumerate(rows)]
        goals = [{"response": f"y{i}", "goal": "maximize"} for i in range(2)]
        front = optimize_responses(models, goals, method="pareto_front")["pareto_front"]["front"]
        grid = np.hstack(
            list(self._enumerated(lambda a, s: np.array([5 + a + 0.4 * s + 0.5 * a * s, 5 - a + 0.3 * s])).values())
        )
        assert len(front) > 5
        for entry in front:
            assert entry["levels"] == {"S": "Wet" if entry["coded"]["S"] > 0 else "Dry"}
            assert abs(entry["coded"]["S"]) == 1.0
            y = np.array(list(entry["responses"].values()))[:, None]
            assert not ((grid >= y - 1e-9).all(axis=0) & (grid > y + 1e-6).any(axis=0)).any()

    def test_search_bounds_hold_a_factor_at_one_level(self) -> None:
        model = self._model("y", {"Intercept": 5.0, "A": 1.0, "S": 2.0})
        goal = {"goal": "maximize", "low": 0.0, "high": 10.0}
        found = optimize_responses([model], [goal], search_bounds={"S": (-1.41, 0.0)})["desirability"]
        assert (found["levels"], found["predicted_responses"]["y"]) == ({"S": "Dry"}, pytest.approx(4.0))
        with pytest.raises(ValueError, match=r"'S' is categorical, at -1 or \+1, and its search_bounds"):
            optimize_responses([model], [goal], search_bounds={"S": (-0.5, 0.5)})

    def test_labels_that_read_as_numbers_are_labels(self) -> None:
        """Lots 1 and 2, given as categories: no lot 1.5. The model lists them under ``factor_levels``."""
        runs = pd.DataFrame({"A": [-1.0, 1.0] * 4, "lot": pd.Categorical([1] * 4 + [2] * 4)})
        runs["y"] = 10 + 0.5 * runs["A"] + 4 * runs["lot"].astype(float)
        fit = analyze_experiment(runs, response_column="y", model="main_effects", analysis_type="coefficients")
        found = optimize_responses([fit], [{"goal": "target", "low": 10, "target": 16, "high": 22}])["desirability"]
        assert found["levels"]["lot"] in (1, 2)
        assert found["optimal_actual"]["lot"] == found["levels"]["lot"]

    @pytest.mark.slow
    def test_six_categorical_factors_leave_no_point_of_a_front_beaten(self) -> None:
        """64 combinations, each a saddle or a valley of its own, against every one over a grid of A and B.

        With one start for each combination, chosen before the search, a point of this front was beaten by 10%
        of the range.
        """
        rng = np.random.default_rng(466)
        labels = [f"S{i}" for i in range(6)]
        rows: list[dict[str, float]] = []
        for _ in range(2):
            row = {"Intercept": 50.0}
            for name in ("A", "B"):
                row |= {name: rng.normal(0, 0.6), f"I({name} ** 2)": rng.normal(1.5, 3)}
            row["A:B"] = rng.normal(0, 4)
            for label in labels:
                row |= {label: rng.normal(0, 0.6), f"A:{label}": rng.normal(0, 1.2), f"B:{label}": rng.normal(0, 1.2)}
            rows.append(row)
        models = [
            self._model(f"y{i}", row, labels) | {"factor_names": ["A", "B", *labels]} for i, row in enumerate(rows)
        ]
        goals = [{"response": f"y{i}", "goal": "maximize"} for i in range(2)]
        front = optimize_responses(models, goals, method="pareto_front", n_pareto_points=5)["pareto_front"]["front"]
        a, b = (side.ravel() for side in np.meshgrid(self.GRID[::5], self.GRID[::5]))
        grid = []
        for at in itertools.product((-1.0, 1.0), repeat=6):
            s = dict(zip(labels, at, strict=True))
            grid.append(
                [
                    50 + c["A:B"] * a * b + sum(c[label] * v for label, v in s.items())
                    + sum(
                        x * (c[name] + sum(c[f"{name}:{label}"] * v for label, v in s.items()))
                        + c[f"I({name} ** 2)"] * x**2
                        for name, x in (("A", a), ("B", b))
                    )
                    for c in rows
                ]
            )  # fmt: skip
        on_grid = np.hstack(grid)
        size = np.ptp(on_grid, axis=1)[:, None]
        assert len(front) == 5
        for entry in front:
            y = np.array(list(entry["responses"].values()))[:, None]
            assert ((on_grid - y) / size).min(axis=0).max() < 1e-6

    def test_true_and_false_are_labels(self) -> None:
        """The labels come back as Python's own True and False, not NumPy's."""
        runs = pd.DataFrame({"A": [-1.0, 1.0] * 4, "S": [False] * 4 + [True] * 4})
        runs["y"] = 10 + 0.5 * runs["A"] + 4 * runs["S"]
        fit = analyze_experiment(runs, response_column="y", model="main_effects", analysis_type="coefficients")
        found = optimize_responses([fit], [{"goal": "maximize", "low": 10, "high": 22}])["desirability"]
        assert found["levels"]["S"] is True

    @pytest.mark.parametrize(
        ("method", "way_out"),
        [
            ("stationary_point", r"method='canonical_analysis' with restrictions=\['S == 1'\] does for 'Wet'"),
            ("canonical_analysis", r"method='canonical_analysis' with restrictions=\['S == 1'\]"),
            ("ridge_analysis", r"method='ridge_analysis' with restrictions=\['S == 1'\]"),
            ("steepest_ascent", "Fit the runs of one level on their own"),
            ("steepest_descent", "Fit the runs of one level on their own"),
        ],
    )
    def test_a_method_that_moves_every_factor_refuses_it(self, method: str, way_out: str) -> None:
        model = self._model("y", {"Intercept": 5.0, "A": 1.0, "S": 2.0, "I(A ** 2)": -1.0, "A:S": 0.5})
        with pytest.raises(ValueError, match=rf"'S' is 'Dry' at -1 and 'Wet' at \+1, .*{way_out}"):
            optimize_responses([model], method=method)

    def test_the_steepest_paths_of_one_response_and_of_several_refuse_it(self) -> None:
        model = self._model("y", {"Intercept": 5.0, "A": 1.0, "S": 2.0})
        for given in (model, {"y": model, "z": {**model, "response_name": "z"}}):
            with pytest.raises(ValueError, match="with no setting between them, and 'steepest_path' moves"):
                steepest_path(given, 0.5)

    def test_a_path_leaves_alone_a_categorical_factor_that_no_term_uses(self) -> None:
        model = self._model("y", {"Intercept": 5.0, "A": 1.0})
        path = optimize_responses([model], method="steepest_ascent")["steepest_path"]
        assert {step["coded"]["S"] for step in path["steps"]} == {0.0}

    @pytest.mark.parametrize("level", [-1, 1])
    def test_restrictions_hold_it_at_a_level(self, level: int) -> None:
        """At a level y = c + (1 + s/2) A - A^2, whose stationary point is A = (1 + s/2) / 2."""
        model = self._model("y", {"Intercept": 5.0, "A": 1.0, "S": 2.0, "I(A ** 2)": -1.0, "A:S": 0.5})
        held = {"restrictions": [f"S == {level}"]}
        point = optimize_responses([model], method="canonical_analysis", **held)["stationary_point"]
        assert point["stationary_point_coded"] == pytest.approx({"A": (1 + level / 2) / 2, "S": level})
        path = optimize_responses([model], method="ridge_analysis", **held)["ridge_analysis"]["path"]
        assert {round(entry["coded"]["S"], 9) for entry in path} == {level}
        with pytest.raises(ValueError, match="with no setting between them"):
            optimize_responses([model], method="ridge_analysis", restrictions=["S == 0.5"])

    def test_models_that_label_the_levels_differently_are_refused(self) -> None:
        one = self._model("y", {"Intercept": 5.0, "A": 1.0, "S": 2.0})
        other = {**one, "response_name": "z", "factor_coding": {"S": {"low": "Wet", "high": "Dry"}}}
        goals = [{"response": name, "goal": "maximize", "low": 0, "high": 9} for name in "yz"]
        with pytest.raises(ValueError, match="code the labels of S differently"):
            optimize_responses([one, other], goals)

    def test_more_combinations_than_are_searched_are_refused_with_a_way_out(self) -> None:
        labels = [f"S{i}" for i in range(7)]
        model = self._model("y", {"Intercept": 5.0, "A:S0": 1.0, **dict.fromkeys(labels, 0.5)}, labels)
        goal = {"goal": "maximize", "low": 0.0, "high": 20.0}
        # Every model first-order: the exact search takes all the levels at once.
        slopes = dict(zip(labels, (3.0, -2.0, 1.5, 0.4, -0.3, 2.5, -1.0), strict=True))
        straight = self._model("y", {"Intercept": 5.0, "A": 1.0, **slopes}, labels)
        found = optimize_responses([straight], [{"goal": "maximize", "low": 0.0, "high": 30.0}])["desirability"]
        corners = np.array(list(itertools.product((-1, 1), repeat=7))) @ list(slopes.values())
        assert found["predicted_responses"]["y"] == pytest.approx(6.0 + corners.max())
        assert found["proven_optimal"] is True
        assert json.loads(json.dumps(found)) == found
        with pytest.raises(ValueError, match=r"128 combinations of levels, and at most 64 .*\{'S0': \(0, 1\)\}"):
            optimize_responses([model], [goal])
        found = optimize_responses([model], [goal], search_bounds={"S0": (0, 1)})["desirability"]
        assert found["predicted_responses"]["y"] == pytest.approx(5 + 1 + 7 * 0.5)


class TestCanonicalForms:
    """Box and Draper's B form and their ridge form re-express the quadratic exactly; the ridge form keeps its slope."""

    @staticmethod
    def _bhh() -> list[dict]:
        """Box, Hunter and Hunter's equation 15.19: a ridge with eigenvalues -5.12 and -0.15."""
        return [
            {"term": "Intercept", "coefficient": 87.36},
            {"term": "A", "coefficient": -1.39},
            {"term": "B", "coefficient": 0.37},
            {"term": "I(A ** 2)", "coefficient": -2.15},
            {"term": "I(B ** 2)", "coefficient": -3.12},
            {"term": "A:B", "coefficient": -4.88},
        ]

    @staticmethod
    def _predict(coefficients: list[dict], x: np.ndarray) -> float:
        c = {entry["term"]: entry["coefficient"] for entry in coefficients}
        a, b = x
        linear = c["Intercept"] + c["A"] * a + c["B"] * b
        return linear + c["I(A ** 2)"] * a**2 + c["I(B ** 2)"] * b**2 + c.get("A:B", 0.0) * a * b

    @pytest.mark.parametrize("coefficients", [_quadratic_2f_coeffs(), _saddle_2f_coeffs(), _bhh()])
    def test_the_ridge_form_reproduces_the_model(self, coefficients: list[dict]) -> None:
        result = _canonical_analysis(coefficients, FACTOR_NAMES_2F)
        form, vectors = result["ridge_form"], np.array(result["eigenvectors"])
        origin = np.array(list(form["origin"].values()))
        for x in np.random.default_rng(1).uniform(-2, 2, size=(5, 2)):
            axes = vectors @ (x - origin)
            ridge = form["ridge_axis"]
            value = form["origin_response"] + form["linear"] * axes[ridge] + np.sum(result["eigenvalues"] * axes**2)
            assert value == pytest.approx(self._predict(coefficients, x))
        assert np.allclose(vectors @ origin, -np.array(form["offsets"]))
        assert form["slopes"][:-1] == [None]
        assert form["slopes"][-1] == form["linear"]
        assert form["origin_distance"] == pytest.approx(np.linalg.norm(origin))

    def test_small_eigenvalues_read_as_zero_give_the_limiting_form(self) -> None:
        """#971 K2: Box and Draper's Example 11.3, with lambda2 and lambda3 taken as zero (Eqs. 11.2.3, 11.3.11).

        The ridge form is centered only along the curved axis, at R on the plane of centres nearest the design
        centre, and keeps a slope along both flat axes, so it is still exact.
        """
        terms = [("Intercept", 59.16), ("x1", 2.01), ("x2", 1.0), ("x3", 0.67), ("I(x1 ** 2)", -2.01)]
        terms += [("I(x2 ** 2)", -0.72), ("I(x3 ** 2)", -1.01), ("x1:x2", -2.78), ("x1:x3", -2.18), ("x2:x3", -1.16)]
        coefficients = [{"term": term, "coefficient": coefficient} for term, coefficient in terms]
        names = ["x1", "x2", "x3"]
        exact = _canonical_analysis(coefficients, names)
        limiting = _canonical_analysis(coefficients, names, flat_tolerance=0.2)
        assert (exact["classification"], exact["n_flat_axes"]) == ("saddle_point", 0)
        assert (limiting["classification"], limiting["n_flat_axes"]) == ("stationary_ridge", 2)
        form, vectors = limiting["ridge_form"], np.array(limiting["eigenvectors"])
        assert form["origin_distance"] == pytest.approx(0.328, abs=5e-4)  # the book's OR = 0.3
        assert form["origin_response"] == pytest.approx(59.538, abs=5e-4)  # the book's 60
        assert form["slopes"][0] is None
        assert None not in form["slopes"][1:]
        origin = np.array(list(form["origin"].values()))
        c = dict(terms)
        for x in np.random.default_rng(3).uniform(-2, 2, size=(5, 3)):
            axes = vectors @ (x - origin)
            linear = sum(slope * axis for slope, axis in zip(form["slopes"], axes, strict=True) if slope is not None)
            value = form["origin_response"] + linear + np.sum(limiting["eigenvalues"] * axes**2)
            fitted = c["Intercept"] + sum(c[n] * v for n, v in zip(names, x, strict=True))
            fitted += sum(c[f"I({n} ** 2)"] * v**2 for n, v in zip(names, x, strict=True))
            fitted += c["x1:x2"] * x[0] * x[1] + c["x1:x3"] * x[0] * x[2] + c["x2:x3"] * x[1] * x[2]
            assert value == pytest.approx(fitted)

    def test_the_ridge_form_of_a_ridge(self) -> None:
        """BHH's ridge: the origin nearest the center, 87.38, and a slope of 1.31 along the ridge."""
        form = _canonical_analysis(self._bhh(), FACTOR_NAMES_2F)["ridge_form"]
        assert form["origin_response"] == pytest.approx(87.377, abs=5e-4)
        assert abs(form["linear"]) == pytest.approx(1.309, abs=5e-4)
        assert abs(form["offsets"][0]) == pytest.approx(0.058, abs=5e-4)

    def test_a_maximum_has_no_slope_along_its_smallest_axis_after_centring(self) -> None:
        """Where a stationary point exists, the canonical axes are centered on it: y = y_s + sum lambda W^2."""
        coefficients = _quadratic_2f_coeffs()
        result = _canonical_analysis(coefficients, FACTOR_NAMES_2F)
        point = optimize_responses(
            [{"response_name": "y", "factor_names": FACTOR_NAMES_2F, "coefficients": coefficients}],
            method="stationary_point",
        )["stationary_point"]
        x = np.array([0.3, -0.7])
        w = [axis["constant"] + np.dot(list(axis["coefficients"].values()), x) for axis in result["canonical_axes"]]
        value = point["predicted_response"] + np.sum(np.array(result["eigenvalues"]) * np.square(w))
        assert value == pytest.approx(self._predict(coefficients, x))

    def test_a_rising_ridge_has_no_canonical_axes(self) -> None:
        coefficients = [
            {"term": "Intercept", "coefficient": 10.0},
            {"term": "A", "coefficient": 2.0},
            {"term": "B", "coefficient": 1.0},
            {"term": "I(A ** 2)", "coefficient": -1.0},
            {"term": "I(B ** 2)", "coefficient": 0.0},
            {"term": "A:B", "coefficient": 0.0},
        ]
        result = _canonical_analysis(coefficients, FACTOR_NAMES_2F)
        assert "canonical_axes" not in result
        assert result["ridge_form"]["linear"] == pytest.approx(1.0)  # the ridge keeps rising, at slope 1

    @staticmethod
    def _two_flat_axes(slope_x3: float) -> list[dict]:
        """Box and Draper's Table 11.1 (F), and (G) with a slope along X3: eigenvalues -2, 0 and 0."""
        terms = [("Intercept", 0.0), ("X1", 0.0), ("X2", 0.0), ("X3", slope_x3)]
        terms += [("I(X1 ** 2)", -2.0), ("I(X2 ** 2)", 0.0), ("I(X3 ** 2)", 0.0)]
        return [{"term": term, "coefficient": coefficient} for term, coefficient in terms]

    @pytest.mark.parametrize(("slope_x3", "classification"), [(0.0, "stationary_ridge"), (1.0, "rising_ridge")])
    def test_two_zero_eigenvalues_give_a_finite_origin(self, slope_x3: float, classification: str) -> None:
        """#965: the origin leaves out every flat axis, so two zero eigenvalues no longer divide by zero."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = _canonical_analysis(self._two_flat_axes(slope_x3), ["X1", "X2", "X3"])
        form = result["ridge_form"]
        assert result["classification"] == classification
        assert form["origin"] == pytest.approx({"X1": 0.0, "X2": 0.0, "X3": 0.0})
        assert form["origin_response"] == pytest.approx(0.0)
        assert form["offsets"] == pytest.approx([0.0, 0.0, 0.0])
        assert result["n_flat_axes"] == 2
        assert form["slopes"][0] is None  # the rise along the plane is kept, whichever of its axes carries it
        assert np.hypot(*form["slopes"][1:]) == pytest.approx(slope_x3)

    @pytest.mark.parametrize("coefficients", [_quadratic_2f_coeffs(), _saddle_2f_coeffs(), _bhh()])
    def test_the_rotated_form_reproduces_the_model(self, coefficients: list[dict]) -> None:
        """Box and Draper's A form: y = b0 + sum theta_i X_i + sum lambda_i X_i^2, the axes through the center."""
        result = _canonical_analysis(coefficients, FACTOR_NAMES_2F)
        form, vectors = result["rotated_form"], np.array(result["eigenvectors"])
        b0 = coefficients[0]["coefficient"]
        for x in np.random.default_rng(2).uniform(-2, 2, size=(5, 2)):
            axes = vectors @ x
            value = b0 + np.dot(form["linear"], axes) + np.dot(result["eigenvalues"], axes**2)
            assert value == pytest.approx(self._predict(coefficients, x))
        if "canonical_axes" in result:  # X_iS is minus the constant of the axis centered on the stationary point
            constants = [axis["constant"] for axis in result["canonical_axes"]]
            assert form["stationary_point"] == pytest.approx([-c for c in constants])
            assert form["stationary_point_distance"] == pytest.approx(np.linalg.norm(constants))

    def test_the_rotated_form_of_box_and_drapers_constructed_example(self) -> None:
        """Eqs. (10.3.17) and (10.3.18): theta = (4.16, 0.28) and X_S = (0.52, 0.14), the axes signed as printed."""
        coefficients = [
            {"term": "Intercept", "coefficient": 78.8988},
            {"term": "A", "coefficient": 2.272},
            {"term": "B", "coefficient": 3.496},
            {"term": "I(A ** 2)", "coefficient": -2.08},
            {"term": "I(B ** 2)", "coefficient": -2.92},
            {"term": "A:B", "coefficient": -2.88},
        ]
        result = _canonical_analysis(coefficients, FACTOR_NAMES_2F)
        signs = np.sign([vector[1] for vector in result["eigenvectors"]])  # the book: m1 = (0.6, 0.8), m2 = (-0.8, 0.6)
        form = result["rotated_form"]
        assert signs * np.array(form["linear"]) == pytest.approx([4.16, 0.28], abs=5e-3)
        assert signs * np.array(form["stationary_point"]) == pytest.approx([0.52, 0.14], abs=5e-3)
        # Section 11.2's summary: r = (3 theta^2 + lambda^2)^(1/2) = (8.24, 1.11) and D = |x_S| = 0.539
        assert form["unit_change"] == pytest.approx([8.24, 1.11], abs=5e-3)
        assert form["stationary_point_distance"] == pytest.approx(np.hypot(0.52, 0.14), abs=5e-3)

    def test_a_flat_axis_has_a_slope_but_no_stationary_point(self) -> None:
        """A rising ridge keeps its slope along the flat axis; X_S there does not exist."""
        result = _canonical_analysis(self._two_flat_axes(1.0), ["X1", "X2", "X3"])
        form = result["rotated_form"]
        assert form["linear"][0] == pytest.approx(0.0)
        assert np.linalg.norm(form["linear"][1:]) == pytest.approx(1.0)  # any basis of the flat plane
        assert form["stationary_point"][0] == pytest.approx(0.0)
        assert form["stationary_point"][1:] == [None, None]
        assert form["stationary_point_distance"] is None

    def test_axis_angles_and_determinant_of_hoerls_surface(self) -> None:
        """Box and Draper Section 12.3: the axis of mu = 0.652 lies at 42.1 degrees to x1, and |B| = mu1 mu2."""
        coefficients = [
            {"term": "Intercept", "coefficient": 80.0},
            {"term": "A", "coefficient": 0.1},
            {"term": "B", "coefficient": 0.2},
            {"term": "I(A ** 2)", "coefficient": 0.2},
            {"term": "I(B ** 2)", "coefficient": 0.1},
            {"term": "A:B", "coefficient": 1.0},
        ]
        result = _canonical_analysis(coefficients, FACTOR_NAMES_2F)
        first, second = result["axis_angles"]
        assert first["A"] == pytest.approx(np.degrees(np.arctan(0.4525 / 0.5)), abs=1e-2)
        assert first["A"] + first["B"] == pytest.approx(90.0)  # two axes in a plane are at right angles
        assert second == pytest.approx({"A": first["B"], "B": first["A"]})
        assert result["determinant"] == pytest.approx(0.2 * 0.1 - 0.5**2)

    def test_an_axis_along_a_factor_is_at_zero_degrees_to_it(self) -> None:
        """A surface with no interaction keeps its axes on the factors': 0 degrees to one, 90 to the other."""
        coefficients = [c for c in _quadratic_2f_coeffs() if c["term"] != "A:B"]
        result = _canonical_analysis(coefficients, FACTOR_NAMES_2F)
        assert result["axis_angles"] == [pytest.approx({"A": 0.0, "B": 90.0}), pytest.approx({"A": 90.0, "B": 0.0})]
        assert result["determinant"] == pytest.approx(-3.0 * -1.5)


def _bures() -> dict:
    """Box and Draper (2007) Section 20.5: a Scheffe quadratic in three ingredients, the equation of Exercise 19.4."""
    terms = {"x1": -0.00658, "x2": -0.00243, "x3": 0.00367, "x1:x2": 0.34265, "x1:x3": 0.47074, "x2:x3": 0.14115}
    return {
        "response_name": "shrinkage",
        "factor_names": ["x1", "x2", "x3"],
        "coefficients": [{"term": term, "coefficient": value} for term, value in terms.items()],
    }


def _cake() -> dict:
    """Box and Draper (2007) Section 20.6: a Scheffe quadratic in five ingredients, b and B as printed."""
    linear = [-1605003, 4487, 559, -7418, -13347]
    upper = {
        (1, 2): 1731252, (1, 3): 1674333, (1, 4): 1427295, (1, 5): 1904909, (2, 3): -6202,
        (2, 4): 912, (2, 5): 7783, (3, 4): 15718, (3, 5): 4486, (4, 5): 41439,
    }  # fmt: skip
    coefficients = [{"term": f"x{i}", "coefficient": float(v)} for i, v in enumerate(linear, start=1)]
    coefficients += [{"term": f"x{i}:x{j}", "coefficient": 2.0 * v} for (i, j), v in upper.items()]
    return {"response_name": "quality", "factor_names": [f"x{i}" for i in range(1, 6)], "coefficients": coefficients}


def _three_factor(**terms: float) -> dict:
    """Return a second-order model in A, B and C with the given terms, ``A_B`` for ``A:B``."""
    coefficients = [{"term": term.replace("_", ":"), "coefficient": value} for term, value in terms.items()]
    return {"response_name": "y", "factor_names": ["A", "B", "C"], "coefficients": coefficients}


class TestCanonicalAnalysisUnderRestrictions:
    """Box and Draper (2007) Section 20.4: the canonical reduction in the directions T that keep A x = c (#971 K6)."""

    @staticmethod
    def _restricted(fitted: dict, restrictions: list[str], **options: object) -> dict:
        return optimize_responses([fitted], method="canonical_analysis", restrictions=restrictions, **options)

    def test_section_20_5(self) -> None:
        """v_S, the eigenvalues of T B T', M, the W equations, the boundaries and the centroid, as printed."""
        out = self._restricted(_bures(), ["x1 + x2 + x3 == 1"])
        found, point = out["canonical_analysis"], out["stationary_point"]
        form = found["restricted_form"]
        assert form["origin"] == pytest.approx(dict.fromkeys(["x1", "x2", "x3"], 1 / 3))
        assert np.array([list(row.values()) for row in form["basis"]]) == pytest.approx(
            np.array([[-0.707107, 0, 0.707107], [0.408248, -0.816497, 0.408248]]), abs=1e-6
        )
        assert form["stationary_point"] == pytest.approx([0.0104, 0.3882], abs=5e-5)
        assert found["eigenvalues"] == pytest.approx([-0.2550, -0.0632], abs=5e-5)
        assert found["classification"] == "maximum"
        # M = [0.9474 0.3200; -0.3200 0.9474], each column's sign the book's.
        m = np.array(found["eigenvectors"]).T * np.sign([found["eigenvectors"][0][0], found["eigenvectors"][1][1]])
        assert m == pytest.approx(np.array([[0.9474, 0.3200], [-0.3200, 0.9474]]), abs=5e-5)
        # W1 = -0.801 x1 + 0.261 x2 + 0.539 x3 + 0.114, printed with a positive coefficient on x3.
        first = found["canonical_axes"][0]
        sign = np.sign(first["coefficients"]["x3"])
        assert [sign * c for c in first["coefficients"].values()] == pytest.approx([-0.801, 0.261, 0.539], abs=5e-4)
        assert sign * first["constant"] == pytest.approx(0.114, abs=5e-4)  # the centroid's W1
        # W1 = 0, the second axis, meets x2 = 0 at (0.49, 0, 0.51); the axes' lengths are in the ratio 1 : 2.
        crossing = found["canonical_axes"][1]["zero_crossings"]["x2"]
        assert list(crossing.values()) == pytest.approx([0.49, 0.0, 0.51], abs=5e-3)
        assert np.sqrt(found["eigenvalues"][0] / found["eigenvalues"][1]) == pytest.approx(2.0, abs=0.05)
        # x_S = (0.484, 0.016, 0.499), and y_S 0.1163 on the equation's scale (the book's 11.62 is in percent).
        assert list(point["stationary_point_coded"].values()) == pytest.approx([0.484, 0.016, 0.499], abs=5e-4)
        assert point["predicted_response"] == pytest.approx(0.1163, abs=5e-5)
        assert point["eigenvalues"] == pytest.approx(found["eigenvalues"])
        assert point["inside_design_space"]

    @pytest.mark.parametrize("restriction", ["A + B + C == 1", "C == 0.8"])
    def test_the_distance_or_is_from_the_restrictions_point_nearest_the_center(self, restriction: str) -> None:
        """Under restrictions OR is measured from their point nearest the design center, as the forms are."""
        fitted = _three_factor(Intercept=10, A=1, B=2, C=-1, A_A=-2, B_B=-1, C_C=-0.5, A_B=0.3, A_C=0.2, B_C=-0.4)
        found = self._restricted(fitted, [restriction])["canonical_analysis"]
        start = np.array(list(found["restricted_form"]["origin"].values()))
        origin = np.array(list(found["ridge_form"]["origin"].values()))
        assert found["ridge_form"]["origin_distance"] == pytest.approx(np.linalg.norm(origin - start), rel=1e-9)
        assert np.linalg.norm(origin - start) < np.linalg.norm(origin)

    def test_section_20_6(self) -> None:
        """Five ingredients: T is Appendix 19A's, and the stationary point lies far outside the mixture region."""
        names = [f"x{i}" for i in range(1, 6)]
        out = self._restricted(_cake(), [" + ".join(names) + " == 1"])
        basis = np.array([list(row.values()) for row in out["canonical_analysis"]["restricted_form"]["basis"]])
        assert basis == pytest.approx(
            np.array(
                [
                    [-0.632456, -0.316228, 0, 0.316228, 0.632456],
                    [0.534522, -0.267261, -0.534522, -0.267261, 0.534522],
                    [-0.316228, 0.632456, 0, -0.632456, 0.316228],
                    [0.119523, -0.478091, 0.717137, -0.478091, 0.119523],
                ]
            ),
            abs=1e-6,
        )
        point = out["stationary_point"]
        assert list(point["stationary_point_coded"].values()) == pytest.approx(
            [0.335, -1.872, 9.084, -3.783, -2.763], abs=5e-4
        )
        assert not point["inside_design_space"]  # three components are negative

    @pytest.mark.parametrize(("model", "total"), [(_bures(), 1.0), (_cake(), 1.0), (_bures(), 0.9)])
    def test_under_the_mixture_row_the_w_coefficients_sum_to_zero_and_the_b_form_is_exact(
        self, model: dict, total: float
    ) -> None:
        """W = M'T(x - x_S) moves no total, and y = y_S + sum of lambda_i W_i^2 everywhere on the restriction."""
        names = model["factor_names"]
        out = self._restricted(model, [f"{' + '.join(names)} == {total}"])
        found, y_s = out["canonical_analysis"], out["stationary_point"]["predicted_response"]
        coefficients = np.array([list(axis["coefficients"].values()) for axis in found["canonical_axes"]])
        constants = np.array([axis["constant"] for axis in found["canonical_axes"]])
        assert coefficients.sum(axis=1) == pytest.approx(np.zeros(len(coefficients)), abs=1e-12)
        basis = np.array([list(row.values()) for row in found["restricted_form"]["basis"]])
        v_s = np.array(found["restricted_form"]["stationary_point"])
        b0, b, big_b = _extract_b_and_B(model["coefficients"], names)
        for blend in np.random.default_rng(3).dirichlet(np.ones(len(names)), size=5) * total:
            w = coefficients @ blend + constants
            assert w == pytest.approx(np.array(found["eigenvectors"]) @ (basis @ blend - v_s))  # M'(v - v_S), v = T x
            assert y_s + np.sum(np.array(found["eigenvalues"]) * w**2) == pytest.approx(
                b0 + b @ blend + blend @ big_b @ blend, rel=1e-9, abs=1e-12
            )

    def test_a_restriction_that_fixes_one_factor_is_the_analysis_of_the_other_two(self) -> None:
        """C held at 0.5: the same eigenvalues and stationary point as the model with C = 0.5 put in, and W has no C."""
        terms = {"Intercept": 50.0, "A": 2.0, "B": -1.0, "C": 1.0, "A_B": 1.0, "A_C": 0.5, "B_C": -1.0}
        squares = {"I(A ** 2)": -3.0, "I(B ** 2)": -2.0, "I(C ** 2)": -1.0}
        held = self._restricted(_three_factor(**terms, **squares), ["C == 0.5"])
        put_in = optimize_responses(
            [
                {
                    "response_name": "y",
                    "factor_names": ["A", "B"],
                    "coefficients": [
                        {"term": "Intercept", "coefficient": 50.0 + 0.5 - 0.25},
                        {"term": "A", "coefficient": 2.0 + 0.25},
                        {"term": "B", "coefficient": -1.0 - 0.5},
                        {"term": "I(A ** 2)", "coefficient": -3.0},
                        {"term": "I(B ** 2)", "coefficient": -2.0},
                        {"term": "A:B", "coefficient": 1.0},
                    ],
                }
            ],
            method="canonical_analysis",
        )
        assert held["canonical_analysis"]["eigenvalues"] == pytest.approx(put_in["canonical_analysis"]["eigenvalues"])
        point = held["stationary_point"]["stationary_point_coded"]
        assert point == pytest.approx({**put_in["stationary_point"]["stationary_point_coded"], "C": 0.5})
        assert held["stationary_point"]["predicted_response"] == pytest.approx(
            put_in["stationary_point"]["predicted_response"]
        )
        for axis in held["canonical_analysis"]["canonical_axes"]:
            assert axis["coefficients"]["C"] == pytest.approx(0.0, abs=1e-12)
            assert axis["zero_crossings"]["C"] is None  # the axis runs in C = 0.5, parallel to C = 0
        assert held["canonical_analysis"]["restricted_form"]["origin"] == pytest.approx({"A": 0, "B": 0, "C": 0.5})

    def test_one_restriction_on_two_factors_leaves_one_axis(self) -> None:
        """A + B = 1 in a two-factor model: one eigenvalue, the curvature along (1, -1) / sqrt(2)."""
        fitted = {"response_name": "y", "factor_names": FACTOR_NAMES_2F, "coefficients": _quadratic_2f_coeffs()}
        out = self._restricted(fitted, ["A + B == 1"])
        found = out["canonical_analysis"]
        direction = np.array([1.0, -1.0]) / np.sqrt(2)
        _, _, big_b = _extract_b_and_B(_quadratic_2f_coeffs(), FACTOR_NAMES_2F)
        assert found["eigenvalues"] == pytest.approx([direction @ big_b @ direction])
        assert np.abs(found["eigenvectors"]) == pytest.approx(np.ones((1, 1)))
        (axis,) = found["canonical_axes"]
        assert np.abs(list(axis["coefficients"].values())) == pytest.approx(np.abs(direction))
        point = out["stationary_point"]["stationary_point_coded"]
        assert point["A"] + point["B"] == pytest.approx(1.0)
        assert found["restricted_form"]["origin"] == pytest.approx({"A": 0.5, "B": 0.5})

    def test_a_flat_direction_on_the_restrictions_is_a_ridge(self) -> None:
        """On A + B + C = 0 the curvature (A - B)^2 / 2 leaves (1, 1, -2) flat: a stationary ridge, or a rising one."""
        squares = {"I(A ** 2)": 0.5, "I(B ** 2)": 0.5, "A_B": -1.0}
        still = self._restricted(_three_factor(Intercept=1.0, A=1.0, B=-1.0, C=0.0, **squares), ["A + B + C == 0"])
        found = still["canonical_analysis"]
        assert found["classification"] == "stationary_ridge"
        assert found["ridge_of"] == "minima"
        assert found["eigenvalues"] == pytest.approx([1.0, 0.0], abs=1e-12)
        assert still["stationary_point"]["classification"] == "stationary_ridge"
        assert sum(still["stationary_point"]["stationary_point_coded"].values()) == pytest.approx(0.0, abs=1e-12)

        rising = self._restricted(_three_factor(Intercept=1.0, A=1.0, B=0.0, C=-1.0, **squares), ["A + B + C == 0"])
        assert rising["canonical_analysis"]["classification"] == "rising_ridge"
        assert "canonical_axes" not in rising["canonical_analysis"]
        assert rising["canonical_analysis"]["restricted_form"]["stationary_point"] is None
        assert "No stationary point" in rising["stationary_point"]["error"]
        assert "'ridge_analysis' with the same restrictions" in rising["stationary_point"]["error"]  # not steepest

    def test_no_curvature_in_the_directions_left_is_reported(self) -> None:
        """A B has no curvature once A is held: there is nothing to reduce."""
        out = self._restricted(_three_factor(Intercept=1.0, A=1.0, B=1.0, C=1.0, A_B=1.0), ["A == 0.5", "C == 0"])
        assert "no curvature in the directions the restrictions leave" in out["canonical_analysis"]["error"]
        assert "no curvature in the directions the restrictions leave" in out["stationary_point"]["error"]

    @pytest.mark.parametrize(
        ("restrictions", "match"),
        [
            (["x1 == 0.2", "x2 == 0.3", "x3 == 0.5"], "fix every factor"),
            (["x1 + x2 + x3 == 1", "x1 + x2 + x3 == 0.9"], "cannot all hold at once"),
            (["x1 + x2 + x3 <= 1"], "must be one equality"),
            (["x3 == 0.2"], "the restrictions do not hold the components' total"),
            (["x1 + x2 == 0.6"], "the restrictions do not hold the components' total"),
            (["x1 + x2 + x3 == 0"], "at 0, but the components of a blend take a positive total"),
            (["x1 + x2 + x3 == -1"], "at -1, but the components of a blend take a positive total"),
        ],
    )
    @pytest.mark.parametrize("method", ["canonical_analysis", "ridge_analysis"])
    def test_bad_restrictions_are_refused(self, restrictions: list[str], match: str, method: str) -> None:
        with pytest.raises(ValueError, match=match):
            optimize_responses([_bures()], method=method, restrictions=restrictions)

    def test_the_mixture_region_still_decides_inside_under_restrictions(self) -> None:
        """x1 at most 0.3: the stationary blend (0.484, 0.016, 0.499) is outside, with or without the restriction."""
        bounds = {"x1": (0.0, 0.3), "x2": (0.0, 1.0), "x3": (0.0, 1.0)}
        region = DesignRegion([Factor(name=n, type="mixture", low=lo, high=hi) for n, (lo, hi) in bounds.items()])
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the region is used, so no warning that it is ignored
            free = optimize_responses([_bures()], method="canonical_analysis", region=region)
            held = self._restricted(_bures(), ["x1 + x2 + x3 == 1"], region=region)
        assert free["stationary_point"]["inside_design_space"] is False
        assert held["stationary_point"]["inside_design_space"] is False
        assert held["stationary_point"]["stationary_point_coded"] == pytest.approx(
            free["stationary_point"]["stationary_point_coded"]
        )
        assert held["canonical_analysis"]["eigenvalues"] == pytest.approx([-0.2550, -0.0632], abs=5e-5)
        with pytest.raises(ValueError, match=r"at 0\.9, but a mixture region's proportions sum to 1"):
            self._restricted(_bures(), ["x1 + x2 + x3 == 0.9"], region=region)

    def test_a_factor_no_term_uses_is_taken_when_no_direction_left_moves_it_alone(self) -> None:
        """C fixed, or tied to A, leaves no flat direction along C alone; left free, it is refused."""
        model = _three_factor(Intercept=1.0, A=1.0, B=-1.0, A_B=0.5, **{"I(A ** 2)": -2.0, "I(B ** 2)": -1.0})
        fixed = self._restricted(model, ["C == 0.5"])
        assert fixed["canonical_analysis"]["classification"] == "maximum"
        assert fixed["stationary_point"]["stationary_point_coded"]["C"] == pytest.approx(0.5)
        tied = self._restricted(model, ["A + C == 1"])
        assert tied["canonical_analysis"]["classification"] == "maximum"
        for restrictions in (None, ["A + B == 0"]):
            with pytest.raises(ValueError, match=r"No term of the model uses \['C'\]"):
                optimize_responses([model], method="canonical_analysis", restrictions=restrictions)

    def test_a_blend_without_restrictions_is_told_to_give_them(self) -> None:
        found = optimize_responses([_bures()], method="canonical_analysis")["canonical_analysis"]
        assert "Give restrictions that hold the components' total" in found["error"]

    def test_the_tool_takes_restrictions_and_caps_them(self) -> None:
        from process_improve.experiments._tools.optimize_responses import (
            OptimizeResponsesInput,
            optimize_responses_tool,
        )

        asked = {"fitted_models": [_bures()], "method": "canonical_analysis", "restrictions": ["x1 + x2 + x3 == 1"]}
        found = optimize_responses_tool(OptimizeResponsesInput.model_validate(asked))
        assert found["canonical_analysis"]["eigenvalues"] == pytest.approx([-0.2550, -0.0632], abs=5e-5)
        refused = optimize_responses_tool(OptimizeResponsesInput.model_validate({**asked, "restrictions": ["x3 == 1"]}))
        assert "the restrictions do not hold the components' total" in refused["error"]
        for bad in (["x1 + x2 + x3 == 1"] * 51, ["x1 == " + "1" * 600], []):
            with pytest.raises(ValueError, match="restrictions"):
                OptimizeResponsesInput.model_validate({**asked, "restrictions": bad})


class TestFeasibleRegion:
    """The settings at which every response is predicted inside its window, and how surely a new run is."""

    #: y = 50 + 10 A, as the optimizer takes a model. A test that changes it works on a copy.
    LINE = MappingProxyType(
        {
            "response_name": "y",
            "coefficients": [{"term": "Intercept", "coefficient": 50.0}, {"term": "A", "coefficient": 10.0}],
            "factor_names": ["A"],
        }
    )
    ALONG_A = pd.DataFrame({"A": [-1.0, -0.5, 0.0, 0.5, 1.0]})

    @staticmethod
    def _fitted(replicates: int = 1) -> tuple[dict, object, pd.DataFrame]:
        """Fit a quadratic in two coded factors, and return it as a model with its scatter, and as statsmodels' fit."""
        import statsmodels.formula.api as smf

        corners = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
        design = pd.DataFrame([*corners, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)] * replicates, columns=["A", "B"])
        noise = np.random.default_rng(7).normal(0.0, 0.4, len(design))
        design["y"] = 40 + 5 * design["A"] - 2 * design["B"] - 3 * design["A"] ** 2 + design["A"] * design["B"] + noise
        fit = smf.ols("y ~ A + B + A:B + I(A ** 2)", data=design).fit()
        model = {
            "response_name": "y",
            "coefficients": [{"term": term, "coefficient": float(value)} for term, value in fit.params.items()],
            "factor_names": ["A", "B"],
            "mse_residual": float(fit.mse_resid),
            "df_residual": float(fit.df_resid),
            "unscaled_covariance": fit.normalized_cov_params.to_numpy(),
        }
        return model, fit, design

    @staticmethod
    def _grid(points: int = 21) -> pd.DataFrame:
        axis = np.linspace(-1, 1, points)
        a, b = np.meshgrid(axis, axis)
        return pd.DataFrame({"A": a.ravel(), "B": b.ravel()})

    def test_a_linear_response_is_inside_its_window_exactly_where_its_line_is(self) -> None:
        """The line y = 50 + 10 A is between 45 and 55 from A = -0.5 to 0.5, the ends counted as inside."""
        region = feasible_region([self.LINE], {"y": (45, 55)}, self.ALONG_A)
        assert region["y"].tolist() == [40.0, 45.0, 50.0, 55.0, 60.0]
        assert region["feasible"].tolist() == [False, True, True, True, False]
        assert region.index.equals(self.ALONG_A.index)

    @pytest.mark.parametrize(
        ("window", "inside"),
        [((None, 50), [True, True, True, False, False]), ((50, None), [False, False, True, True, True])],
    )
    def test_an_end_of_none_is_open(self, window: tuple, inside: list[bool]) -> None:
        assert feasible_region([self.LINE], {"y": window}, self.ALONG_A)["feasible"].tolist() == inside

    def test_every_response_must_be_inside_its_window(self) -> None:
        falling = {**self.LINE, "response_name": "z", "coefficients": [{"term": "A", "coefficient": -4.0}]}
        region = feasible_region([self.LINE, falling], {"y": (45, 60), "z": (None, 0)}, self.ALONG_A)
        assert region["z"].tolist() == [4.0, 2.0, 0.0, -2.0, -4.0]
        assert region["feasible"].tolist() == [False, False, True, True, True], "y from -0.5 up, and z from 0 up"

    def test_the_probability_is_the_share_of_a_new_run_s_distribution_inside_the_window(self) -> None:
        """A new run is Student's t about its prediction, by the standard error of an observation."""
        from scipy import stats

        model, fit, _ = self._fitted()
        points = self._grid(5)
        region = feasible_region([model], {"y": (36, 43)}, points)
        predicted = fit.get_prediction(points)
        scatter = np.sqrt(predicted.var_pred_mean + fit.mse_resid)
        np.testing.assert_allclose(region["y"], predicted.predicted_mean, atol=1e-10)
        expected = stats.t.cdf((43 - predicted.predicted_mean) / scatter, fit.df_resid) - stats.t.cdf(
            (36 - predicted.predicted_mean) / scatter, fit.df_resid
        )
        np.testing.assert_allclose(region["probability"], expected, atol=1e-10)
        one_sided = feasible_region([model], {"y": (None, 43)}, points)["probability"]
        np.testing.assert_allclose(
            one_sided, stats.t.cdf((43 - predicted.predicted_mean) / scatter, fit.df_resid), atol=1e-10
        )

    def test_a_prediction_on_the_window_s_end_has_an_even_chance(self) -> None:
        """Half of a new run's distribution lies each side of its prediction, when the other end is far away."""
        model, _, _ = self._fitted()
        at = pd.DataFrame({"A": [0.25], "B": [-0.5]})
        predicted = float(feasible_region([model], {"y": (None, None)}, at)["y"].iloc[0])
        region = feasible_region([model], {"y": (predicted, predicted + 1000)}, at)
        assert region["probability"].iloc[0] == pytest.approx(0.5, abs=1e-9)
        assert bool(region["feasible"].iloc[0])

    def test_the_responses_probabilities_multiply(self) -> None:
        model, _, _ = self._fitted()
        other = {**model, "response_name": "z"}
        points = self._grid(5)
        alone = feasible_region([model], {"y": (36, 43)}, points)["probability"]
        also = feasible_region([other], {"z": (38, None)}, points)["probability"]
        both = feasible_region([model, other], {"y": (36, 43), "z": (38, None)}, points)["probability"]
        np.testing.assert_allclose(both, alone * also, atol=1e-12)

    @staticmethod
    def _sure(name: str, slope: float, df: float = 1e7) -> dict:
        """Return a line in A with a scatter of 1 about it, known so well that a new run is all but normal."""
        coefficients = [{"term": "Intercept", "coefficient": 0.0}, {"term": "A", "coefficient": slope}]
        scatter = {"mse_residual": 1.0, "df_residual": df, "unscaled_covariance": np.zeros((2, 2))}
        return {"response_name": name, "coefficients": coefficients, "factor_names": ["A"], **scatter}

    @pytest.mark.parametrize("correlation", [0.6, -0.8, 0.0])
    def test_two_correlated_responses_meet_their_windows_as_a_bivariate_normal_does(self, correlation: float) -> None:
        from scipy import stats

        models = [self._sure("y", 1.0), self._sure("z", -0.5)]
        windows = {"y": (-1.0, 1.5), "z": (None, 0.4)}
        r = [[1.0, correlation], [correlation, 1.0]]
        region = feasible_region(models, windows, self.ALONG_A, residual_correlation=r)
        both = stats.multivariate_normal(cov=r)
        for (a,), found in zip(self.ALONG_A.to_numpy(), region["probability"], strict=True):
            # The errors of y and z about their predictions, a and -a / 2: in (-1 - a, 1.5 - a), and below 0.4 + a / 2.
            expected = both.cdf([1.5 - a, 0.4 + a / 2]) - both.cdf([-1.0 - a, 0.4 + a / 2])
            assert found == pytest.approx(expected, abs=2e-4)

    def test_three_correlated_responses_meet_their_windows_as_a_trivariate_normal_does(self) -> None:
        from scipy import stats

        models = [self._sure("y", 1.0), self._sure("z", -0.5), self._sure("w", 0.3)]
        windows = {"y": (-1.0, 1.5), "z": (None, 0.4), "w": (-0.8, None)}
        r = np.array([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]])
        region = feasible_region(models, windows, self.ALONG_A, residual_correlation=r)
        for (a,), found in zip(self.ALONG_A.to_numpy(), region["probability"], strict=True):
            low, high = [-1.0 - a, -np.inf, -0.8 - 0.3 * a], [1.5 - a, 0.4 + a / 2, np.inf]
            expected = stats.multivariate_normal(cov=r).cdf(high, lower_limit=low)
            assert found == pytest.approx(expected, abs=3e-3)

    def test_an_estimated_correlation_s_doubt_is_averaged_over_as_its_posterior_holds_it(self) -> None:
        """Three responses and five degrees of freedom: the chance is averaged over the correlation's posterior.

        The chance is that of a trivariate normal averaged over the correlations the inverse Wishart posterior allows,
        worked here by plain Monte Carlo. Taking the estimate as known gives a lower chance.
        """
        from scipy import stats

        models = [self._sure("y", 1.0), self._sure("z", 1.0), self._sure("w", 1.0)]
        z = stats.norm.ppf(0.9)
        windows = dict.fromkeys(("y", "z", "w"), (-z, z))
        r = np.full((3, 3), -0.3) + 1.3 * np.eye(3)
        at = pd.DataFrame({"A": [0.0]})
        known = feasible_region(models, windows, at, residual_correlation=r)["probability"].iloc[0]
        doubted = feasible_region(
            models, windows, at, residual_correlation=r, correlation_degrees_of_freedom=5, random_state=0
        )["probability"].iloc[0]
        rng = np.random.default_rng(1)
        covariances = stats.invwishart.rvs(df=5, scale=r, size=400, random_state=rng)
        errors = rng.standard_normal((100_000, 3))
        inside = []
        for covariance in covariances:
            spread = np.sqrt(np.diag(covariance))
            drawn = errors @ np.linalg.cholesky(covariance / np.outer(spread, spread)).T
            inside.append(np.mean(np.all(np.abs(drawn) < z, axis=1)))
        assert doubted == pytest.approx(np.mean(inside), abs=0.01)
        assert known == pytest.approx(stats.multivariate_normal(cov=r).cdf([z] * 3, lower_limit=[-z] * 3), abs=3e-3)
        assert doubted > known + 0.02, "an estimate taken as known understates the chance here"

    def test_the_doubt_in_a_correlation_fades_with_its_degrees_of_freedom_and_its_draws_are_seeded(self) -> None:
        models = [self._sure("y", 1.0), self._sure("z", -0.5)]
        windows = {"y": (-1.0, 1.5), "z": (None, 0.4)}
        r = [[1.0, 0.6], [0.6, 1.0]]

        def chance(df: float | None, seed: int = 0) -> np.ndarray:
            region = feasible_region(
                models,
                windows,
                self.ALONG_A,
                residual_correlation=r,
                correlation_degrees_of_freedom=df,
                random_state=seed,
            )
            return region["probability"].to_numpy()

        np.testing.assert_allclose(chance(1e6), chance(None), atol=2e-3)
        np.testing.assert_array_equal(chance(5), chance(5))  # the same seed, the same chances
        assert not np.array_equal(chance(5, seed=0), chance(5, seed=1))

    @pytest.mark.parametrize(("correlation", "df"), [(None, 5.0), ([[1.0, 0.2], [0.2, 1.0]], 1.0)])
    def test_degrees_of_freedom_of_a_correlation_go_with_one_and_are_more_than_the_responses_less_one(
        self, correlation: list | None, df: float
    ) -> None:
        models = [self._sure("y", 1.0), self._sure("z", 1.0)]
        with pytest.raises(ValueError, match="correlation_degrees_of_freedom goes with a residual_correlation"):
            feasible_region(
                models,
                {"y": (0.0, None), "z": (0.0, None)},
                self.ALONG_A,
                residual_correlation=correlation,
                correlation_degrees_of_freedom=df,
            )

    def test_uncorrelated_responses_multiply_and_each_keeps_its_own_distribution(self) -> None:
        """With few degrees of freedom a response is Student's t, not normal: joined to another, it stays so."""
        model, _, _ = self._fitted()
        other = {**self._sure("z", 2.0), "df_residual": 3.0}
        points, windows = self._grid(5), {"y": (36, 43), "z": (-1.0, None)}
        product = feasible_region([model, other], windows, points)["probability"]
        joined = feasible_region([model, other], windows, points, residual_correlation=np.eye(2))["probability"]
        np.testing.assert_allclose(joined, product, atol=1e-12)
        alone = feasible_region([model], {"y": (36, 43)}, points, residual_correlation=[[1.0]])["probability"]
        np.testing.assert_allclose(alone, feasible_region([model], {"y": (36, 43)}, points)["probability"], atol=1e-12)

    def test_errors_that_move_together_make_two_windows_likelier_to_be_met_together(self) -> None:
        model, _, _ = self._fitted()
        twin = {**model, "response_name": "z"}
        points, windows = self._grid(5), {"y": (36, 43), "z": (36, 43)}

        def chance(r: float) -> pd.Series:
            return feasible_region([model, twin], windows, points, residual_correlation=[[1, r], [r, 1]])["probability"]

        alone = feasible_region([model], {"y": (36, 43)}, points)["probability"]
        assert (chance(0.7) >= chance(0.0) - 1e-12).all()
        assert (chance(0.7) > chance(0.0) + 1e-3).any()
        np.testing.assert_allclose(chance(1.0), alone, atol=2e-3)  # the same response twice: one window to meet

    def test_errors_that_move_apart_make_two_one_sided_windows_less_likely_to_be_met_together(self) -> None:
        models = [self._sure("y", 1.0), self._sure("z", 1.0)]
        windows = {"y": (0.0, None), "z": (0.0, None)}

        def chance(r: float) -> pd.Series:
            return feasible_region(models, windows, self.ALONG_A, residual_correlation=[[1, r], [r, 1]])["probability"]

        assert (chance(-0.7) < chance(0.0)).all()
        assert (chance(0.0) < chance(0.7)).all()

    def test_an_analysis_is_taken_as_it_is(self) -> None:
        """analyze_experiment's result holds what the scatter of a new run is worked from, coded as its coefficients."""
        from process_improve.experiments.analysis import analyze_experiment

        model, fit, design = self._fitted()
        formula = "y ~ A + B + A:B + I(A ** 2)"
        analysis = analyze_experiment(design, response_column="y", model=formula, analysis_type="coefficients")
        np.testing.assert_allclose(analysis["unscaled_covariance"], fit.normalized_cov_params.to_numpy(), atol=1e-12)
        assert isinstance(analysis["unscaled_covariance"][0], list), "rows of numbers: a tool can send them"
        points = self._grid(5)
        np.testing.assert_allclose(
            feasible_region([analysis], {"y": (36, 43)}, points)["probability"],
            feasible_region([model], {"y": (36, 43)}, points)["probability"],
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "correlation",
        [[[1.0, 0.5]], [[1.0, 0.5], [0.4, 1.0]], [[2.0, 0.5], [0.5, 2.0]], [[1.0, 1.2], [1.2, 1.0]]],
        ids=["not square", "not symmetric", "not 1 on its diagonal", "a negative eigenvalue"],
    )
    def test_a_correlation_that_is_not_one_of_the_responses_is_refused(self, correlation: list) -> None:
        model, _, _ = self._fitted()
        with pytest.raises(ValueError, match="residual_correlation must be the 2 by 2 correlation matrix"):
            feasible_region(
                [model, {**model, "response_name": "z"}],
                {"y": (36, 43), "z": (36, 43)},
                self._grid(3),
                residual_correlation=correlation,
            )

    def test_no_chance_is_given_with_a_correlation_when_a_model_has_no_scatter(self) -> None:
        model, _, _ = self._fitted()
        bare = {key: value for key, value in model.items() if key != "mse_residual"} | {"response_name": "z"}
        region = feasible_region(
            [model, bare], {"y": (36, 43), "z": (36, 43)}, self._grid(3), residual_correlation=np.eye(2)
        )
        assert region["probability"].isna().all()
        assert region["feasible"].any()

    def test_more_runs_widen_the_settings_that_meet_the_window_with_a_high_probability(self) -> None:
        """Four times the runs: the fit is surer, so more of the settings meet the window nine times in ten."""
        window, points = {"y": (37, 44)}, self._grid()
        few, _, _ = self._fitted()
        many = {**few, "unscaled_covariance": few["unscaled_covariance"] / 4, "df_residual": 4 * 11 - 5}
        sure_few = feasible_region([few], window, points)["probability"] >= 0.9
        sure_many = feasible_region([many], window, points)["probability"] >= 0.9
        inside = feasible_region([few], window, points)["feasible"]
        assert 0 < sure_few.sum() < sure_many.sum() < inside.sum()
        assert (sure_few <= sure_many).all(), "every setting that was sure stays sure"
        assert (sure_many <= inside).all(), "and none is sure where the prediction itself is outside"

    def test_a_window_narrower_than_the_noise_is_met_with_a_low_probability_everywhere(self) -> None:
        model, _, _ = self._fitted()
        region = feasible_region([model], {"y": (40.0, 40.1)}, self._grid())
        assert region["feasible"].any()
        assert region["probability"].max() < 0.2

    @pytest.mark.parametrize("without", ["mse_residual", "df_residual", "unscaled_covariance"])
    def test_a_model_without_its_scatter_gives_the_region_and_no_probability(self, without: str) -> None:
        model, _, _ = self._fitted()
        bare = {key: value for key, value in model.items() if key != without}
        region = feasible_region([bare], {"y": (36, 43)}, self._grid(5))
        assert region["feasible"].any()
        assert region["probability"].isna().all()

    def test_a_fit_with_no_degrees_of_freedom_left_gives_no_probability(self) -> None:
        model, _, _ = self._fitted()
        assert (
            feasible_region([{**model, "df_residual": 0}], {"y": (36, 43)}, self._grid(5))["probability"].isna().all()
        )

    def test_a_prior_sigma_scales_a_new_run_and_the_normal_distribution_judges_it(self) -> None:
        """A known sigma replaces the residual mean square, and has no degrees of freedom to pay for."""
        from scipy import stats

        model, fit, _ = self._fitted()
        points = self._grid(5)
        region = feasible_region([{**model, "prior_sigma": 0.7}], {"y": (36, 43)}, points)
        predicted = fit.get_prediction(points)
        scatter = 0.7 * np.sqrt(1 + predicted.var_pred_mean / fit.mse_resid)
        expected = stats.norm.cdf((43 - predicted.predicted_mean) / scatter) - stats.norm.cdf(
            (36 - predicted.predicted_mean) / scatter
        )
        np.testing.assert_allclose(region["probability"], expected, atol=1e-10)

    def test_a_prior_sigma_gives_a_saturated_fit_its_probability(self) -> None:
        model, _, _ = self._fitted()
        saturated = {**model, "df_residual": 0, "mse_residual": float("nan"), "model_summary": {"prior_sigma": 0.7}}
        assert feasible_region([saturated], {"y": (36, 43)}, self._grid(5))["probability"].notna().all()

    def test_a_model_of_the_intercept_alone_is_the_same_at_every_setting(self) -> None:
        flat = {**self.LINE, "coefficients": [{"term": "Intercept", "coefficient": 3.0}]}
        region = feasible_region([flat], {"y": (2, 4)}, self.ALONG_A)
        assert region["y"].tolist() == [3.0] * 5
        assert region["feasible"].all()

    def test_no_settings_give_an_empty_region(self) -> None:
        region = feasible_region([self.LINE], {"y": (45, 55)}, self.ALONG_A.iloc[:0])
        assert list(region.columns) == ["y", "feasible", "probability"]
        assert len(region) == 0

    def test_the_windows_must_name_the_models_responses(self) -> None:
        with pytest.raises(ValueError, match=r"The windows name the responses \['z'\], and the models \['y'\]"):
            feasible_region([self.LINE], {"z": (45, 55)}, self.ALONG_A)
        with pytest.raises(ValueError, match="give one window for each model"):
            feasible_region([self.LINE, self.LINE], {"y": (45, 55)}, self.ALONG_A)

    def test_a_window_upside_down_is_refused(self) -> None:
        with pytest.raises(ValueError, match="The window of 'y' runs from 55 down to 45: give its low end first"):
            feasible_region([self.LINE], {"y": (55, 45)}, self.ALONG_A)

    def test_the_points_must_hold_every_factor_of_a_model(self) -> None:
        with pytest.raises(ValueError, match=r"no column for the factor\(s\) \['A'\] of the model of 'y'"):
            feasible_region([self.LINE], {"y": (45, 55)}, pd.DataFrame({"B": [0.0]}))

    def test_a_term_that_is_not_of_the_factors_is_refused(self) -> None:
        odd = {**self.LINE, "coefficients": [{"term": "C(A)[T.1]", "coefficient": 1.0}]}
        with pytest.raises(ValueError, match="Cannot evaluate the model term"):
            feasible_region([odd], {"y": (45, 55)}, self.ALONG_A)

    def test_it_is_exported_with_the_optimiser(self) -> None:
        from process_improve import experiments

        assert experiments.feasible_region is feasible_region
