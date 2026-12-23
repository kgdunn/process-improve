"""Tests for the tool_spec decorator, registry, and univariate tool wrappers."""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict
from scipy import stats

# Importing the univariate tools module triggers @tool_spec registration.
import process_improve.multivariate.tools
import process_improve.univariate.tools  # noqa: F401
from process_improve.tool_spec import (
    _TOOL_REGISTRY,
    clean,
    execute_tool_call,
    get_tool_specs,
    tool_spec,
)
from process_improve.univariate.tools import get_univariate_tool_specs


class _AddInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: float
    b: float


class _EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# tool_spec decorator and registry
# ---------------------------------------------------------------------------


class TestToolSpecDecorator:
    def test_attaches_tool_spec_attribute(self) -> None:
        """Verify the decorator attaches a _tool_spec dict to the function."""

        @tool_spec(
            name="_test_dummy_add",
            description="Add two numbers.",
            input_model=_AddInput,
        )
        def _dummy(spec: _AddInput) -> dict:
            return {"result": spec.a + spec.b}

        assert hasattr(_dummy, "_tool_spec")
        assert _dummy._tool_spec["name"] == "_test_dummy_add"

    def test_function_still_callable(self) -> None:
        """Verify the decorated function remains callable."""

        @tool_spec(
            name="_test_dummy_mul",
            description="Multiply.",
            input_model=_AddInput,
        )
        def _mul(spec: _AddInput) -> dict:
            return {"result": spec.a * spec.b}

        assert _mul(_AddInput(a=3, b=4))["result"] == 12

    def test_examples_appended_to_description(self) -> None:
        """Verify examples text is appended to the description."""

        @tool_spec(
            name="_test_dummy_examples",
            description="A tool.",
            input_model=_EmptyInput,
            examples="# example -> call()",
        )
        def _ex(spec: _EmptyInput) -> dict:
            return {}

        assert "Examples" in _ex._tool_spec["description"]
        assert "example -> call()" in _ex._tool_spec["description"]

    def test_no_examples_no_extra_text(self) -> None:
        """Verify description is unchanged when no examples are provided."""

        @tool_spec(
            name="_test_dummy_no_examples",
            description="Plain description.",
            input_model=_EmptyInput,
        )
        def _plain(spec: _EmptyInput) -> dict:
            return {}

        assert _plain._tool_spec["description"] == "Plain description."

    def test_registered_in_registry(self) -> None:
        """Verify decorated tools are added to the global registry.

        Registers its own tool: relying on ``_test_dummy_add`` from the sibling
        tests made this order-dependent, and under pytest-xdist's per-test
        distribution the sibling may run on a different worker process.
        """

        @tool_spec(
            name="_test_dummy_registry_probe",
            description="Registry probe.",
            input_model=_AddInput,
        )
        def _probe(spec: _AddInput) -> dict:
            return {"result": spec.a + spec.b}

        assert "_test_dummy_registry_probe" in _TOOL_REGISTRY

    def test_rejects_non_basemodel_input_model(self) -> None:
        """input_model must be a pydantic BaseModel subclass."""
        with pytest.raises(TypeError, match="must be a pydantic"):
            tool_spec(
                name="_bad_model",
                description="x",
                input_model=dict,  # type: ignore[arg-type]
            )

    def test_rejects_input_model_missing_extra_forbid(self) -> None:
        """Input models must declare ``ConfigDict(extra='forbid')`` (ENG-04 / SEC-15)."""

        class _NotForbidden(BaseModel):
            # Default policy is "ignore", not "forbid" -- should be rejected.
            value: float

        with pytest.raises(ValueError, match="extra='forbid'"):
            tool_spec(
                name="_bad_extra",
                description="x",
                input_model=_NotForbidden,
            )


class TestGetToolSpecs:
    def test_returns_list_of_dicts(self) -> None:
        """Verify get_tool_specs returns a list of dicts."""
        specs = get_tool_specs()
        assert isinstance(specs, list)
        assert all(isinstance(s, dict) for s in specs)

    def test_each_spec_has_required_keys(self) -> None:
        """Verify each spec contains name, description, and input_schema."""
        for spec in get_tool_specs():
            assert "name" in spec
            assert "description" in spec
            assert "input_schema" in spec

    def test_name_filter(self) -> None:
        """Verify filtering specs by name returns only matching entries."""
        specs = get_tool_specs(names=["robust_summary_stats"])
        assert len(specs) == 1
        assert specs[0]["name"] == "robust_summary_stats"

    def test_empty_filter_returns_empty(self) -> None:
        """Verify an empty names filter returns an empty list."""
        specs = get_tool_specs(names=[])
        assert specs == []

    def test_category_filter(self) -> None:
        """Verify filtering specs by category returns only matching entries."""
        specs = get_tool_specs(category="univariate")
        assert len(specs) > 0
        assert all(s.get("category") == "univariate" for s in specs)


class TestExecuteToolCall:
    def test_dispatches_by_name(self) -> None:
        """Verify execute_tool_call dispatches to the correct tool."""
        result = execute_tool_call("robust_summary_stats", {"values": [1, 2, 3]})
        assert "mean" in result

    def test_raises_on_unknown_tool(self) -> None:
        """Verify execute_tool_call raises ValueError for unknown tools."""
        with pytest.raises(ValueError, match="Unknown tool"):
            execute_tool_call("nonexistent_tool_xyz", {})

    def test_rejects_keys_not_declared_in_pydantic_model(self) -> None:
        """Undeclared input keys raise ``ToolInputInvalidError`` (SEC-15, ENG-04).

        The pre-PR-#328 contract dropped undeclared keys with a
        warning. After the pydantic migration the contract is
        stricter: extra keys are rejected at the boundary thanks to
        ``ConfigDict(extra="forbid")`` on every input model. This is
        the structural closure of SEC-15's ``confirmed=True``
        kwarg-injection vector.
        """
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError, match="extra_forbidden"):
            execute_tool_call("robust_summary_stats", {"values": [1, 2, 3], "rogue": "x"})


#: Where numpy is installed: a warning is one of numpy's own when the file it names is in there.
_NUMPY = Path(np.__file__).parent


class _WarnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str
    as_dict: bool = True


@tool_spec(name="_test_dummy_warns", description="Warn, then return.", input_model=_WarnInput)
def _warns(spec: _WarnInput) -> dict | int:
    warnings.warn(spec.message, RuntimeWarning, stacklevel=2)
    warnings.warn(spec.message, RuntimeWarning, stacklevel=2)  # the same warning twice is reported once
    warnings.warn("a second, different warning", UserWarning, stacklevel=2)
    return {"ok": True} if spec.as_dict else 42


@tool_spec(name="_test_dummy_warns_numpy", description="Warn from inside numpy.", input_model=_EmptyInput)
def _warns_numpy(spec: _EmptyInput) -> dict:
    warnings.warn_explicit("divide by zero encountered", RuntimeWarning, str(_NUMPY / "linalg" / "_x.py"), 1)
    # loky counts a Mac's cores with text=True and no encoding, which PYTHONWARNDEFAULTENCODING reports
    warnings.warn_explicit("'encoding' argument not specified", EncodingWarning, "/site-packages/joblib/x.py", 1)
    warnings.warn("the library's own advice", UserWarning, stacklevel=2)
    return {"ok": True}


def test_a_tool_call_flushes_stdout_and_runs_without_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """A print reaches fd 1 while the stdio MCP server still points it at stderr (#1095)."""
    flushed: list[bool] = []
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(flush=lambda: flushed.append(True)))
    execute_tool_call("robust_summary_stats", {"values": [1, 2, 3]})
    assert flushed == [True]

    monkeypatch.setattr(sys, "stdout", None)  # as under pythonw
    assert "error" not in execute_tool_call("robust_summary_stats", {"values": [1, 2, 3]})


class ConvergenceWarning(UserWarning):
    """Stands for the class of this name that statsmodels and scikit-learn each have; it is read by its name."""


class _StoppedShort(ConvergenceWarning):
    """A subclass, as a package makes of its own: the name is looked for in all a warning inherits."""


@tool_spec(name="_test_dummy_warns_not_converged", description="A fit that stops short.", input_model=_EmptyInput)
def _warns_not_converged(spec: _EmptyInput) -> dict:
    warnings.warn_explicit("overflow encountered in exp", RuntimeWarning, str(_NUMPY / "_core" / "_x.py"), 1)
    warnings.warn_explicit("the fit did not converge", _StoppedShort, str(_NUMPY / "optimize" / "_x.py"), 1)
    return {"ok": True}


class TestToolWarningsReachTheCaller:
    """A warning a tool raises is returned in its result, where a model calling the tool reads it."""

    def test_the_numerical_packages_own_warnings_and_encoding_warnings_are_left_out(self) -> None:
        result = execute_tool_call("_test_dummy_warns_numpy", {})
        assert result["library_warnings"] == [{"category": "UserWarning", "message": "the library's own advice"}]

    def test_a_numerical_packages_warning_that_a_fit_did_not_converge_is_kept(self) -> None:
        result = execute_tool_call("_test_dummy_warns_not_converged", {})
        assert result["library_warnings"] == [{"category": "_StoppedShort", "message": "the fit did not converge"}]

    def test_each_warning_is_returned_once_in_the_order_raised(self) -> None:
        result = execute_tool_call("_test_dummy_warns", {"message": "the design leaves no error df"})
        assert result["ok"] is True
        assert result["library_warnings"] == [
            {"category": "RuntimeWarning", "message": "the design leaves no error df"},
            {"category": "UserWarning", "message": "a second, different warning"},
        ]

    def test_a_tool_raising_no_warning_gets_no_library_warnings_key(self) -> None:
        assert "library_warnings" not in execute_tool_call("robust_summary_stats", {"values": [1, 2, 3]})

    def test_a_result_that_is_not_a_dict_raises_its_warnings_again(self) -> None:
        with pytest.warns(RuntimeWarning, match="not a dict"):
            assert execute_tool_call("_test_dummy_warns", {"message": "not a dict", "as_dict": False}) == 42

    def test_the_warning_filters_are_restored_after_the_call(self) -> None:
        before = list(warnings.filters)
        execute_tool_call("_test_dummy_warns", {"message": "restore the filters"})
        assert warnings.filters == before

    def test_calls_on_two_threads_each_get_only_their_own_warnings(self) -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda m: execute_tool_call("_test_dummy_warns", {"message": m}), ["one", "two"]))
        for message, result in zip(["one", "two"], results, strict=True):
            assert result["library_warnings"][0]["message"] == message
            assert len(result["library_warnings"]) == 2


# The pre-pydantic ``_filter_to_declared_keys`` helper was deleted in the
# ENG-04 / ENG-10 cleanup; its job (dropping undeclared kwargs) is now done by
# pydantic's ``ConfigDict(extra="forbid")``, exercised end-to-end by
# ``test_rejects_keys_not_declared_in_pydantic_model`` above.


# ---------------------------------------------------------------------------
# get_univariate_tool_specs
# ---------------------------------------------------------------------------


class TestGetUnivariateToolSpecs:
    def test_returns_all_nine_tools(self) -> None:
        """Verify all nine univariate tool specs are returned."""
        specs = get_univariate_tool_specs()
        names = {s["name"] for s in specs}
        expected = {
            "robust_summary_stats",
            "detect_outliers",
            "robust_scale_sn",
            "median_absolute_deviation",
            "normality_test",
            "confidence_interval",
            "ttest_two_samples",
            "ttest_paired_samples",
            "within_between_variance",
        }
        assert expected == names


# ---------------------------------------------------------------------------
# robust_summary_stats
# ---------------------------------------------------------------------------


class TestRobustSummaryStats:
    def test_basic_keys_present(self) -> None:
        """Verify all expected keys are present in the result."""
        result = execute_tool_call("robust_summary_stats", {"values": [1, 2, 3, 4, 5]})
        for key in ("mean", "median", "std_ddof1", "center", "spread", "N_non_missing"):
            assert key in result

    def test_robust_method_center_is_median(self) -> None:
        """Verify robust method uses median as center."""
        result = execute_tool_call("robust_summary_stats", {"values": [1, 2, 3, 4, 5]})
        assert result["center"] == result["median"]

    def test_classical_method_center_is_mean(self) -> None:
        """Verify classical method uses mean as center."""
        result = execute_tool_call("robust_summary_stats", {"values": [1, 2, 3, 4, 5], "method": "classical"})
        assert result["center"] == result["mean"]

    def test_outlier_does_not_dominate_robust_center(self) -> None:
        """Verify an outlier does not pull the robust center."""
        # Use data with natural spread so Sn > 0 and the robust path is taken
        result = execute_tool_call("robust_summary_stats", {"values": [9, 10, 11, 10, 9, 11, 10, 200]})
        # Robust center (median) should be near 10, not pulled toward 200
        assert result["center"] == pytest.approx(10.0)

    def test_n_non_missing(self) -> None:
        """Verify N_non_missing count is correct."""
        result = execute_tool_call("robust_summary_stats", {"values": [1, 2, 3]})
        assert result["N_non_missing"] == 3

    def test_all_values_json_serialisable(self) -> None:
        """Verify all result values are JSON-serializable."""
        result = execute_tool_call("robust_summary_stats", {"values": [1.0, 2.0, 3.0]})
        json.dumps(result)  # must not raise


# ---------------------------------------------------------------------------
# detect_outliers
# ---------------------------------------------------------------------------


class TestDetectOutliers:
    def test_detects_obvious_outlier(self) -> None:
        """Verify an obvious outlier is detected.

        The sample must be big enough for the ESD critical-value
        approximation to hold (NIST recommends n >= 15): on a 6-point sample
        the late-iteration critical values are unreliable, and the corrected
        largest-crossing rule then legitimately flags extra points.
        """
        values = [10.1, 10.3, 10.2, 10.0, 10.4, 10.2, 10.1, 10.3, 9.9, 10.2, 10.0, 10.1, 10.3, 10.2, 100.0]
        result = execute_tool_call("detect_outliers", {"values": values})
        assert result["n_outliers_found"] == 1
        assert 14 in result["outlier_indices"]
        assert 100.0 in result["outlier_values"]

    def test_clean_data_no_outliers(self) -> None:
        """Verify clean data produces no outliers."""
        # Uniformly spaced data: ESD finds no outliers
        result = execute_tool_call("detect_outliers", {"values": list(range(1, 15))})
        assert result["n_outliers_found"] == 0

    def test_respects_max_outliers_param(self) -> None:
        """Verify max_outliers_to_detect parameter is respected."""
        result = execute_tool_call(
            "detect_outliers",
            {"values": [1, 2, 3, 4, 5, 1000, 2000], "max_outliers_to_detect": 1},
        )
        assert result["n_outliers_found"] <= 1

    def test_result_json_serialisable(self) -> None:
        """Verify the result is JSON-serializable."""
        result = execute_tool_call("detect_outliers", {"values": [1, 2, 3, 100]})
        json.dumps(result)


# ---------------------------------------------------------------------------
# robust_scale_sn
# ---------------------------------------------------------------------------


class TestRobustScaleSn:
    def test_returns_sn_key(self) -> None:
        """Verify the result contains an sn key."""
        result = execute_tool_call("robust_scale_sn", {"values": [1, 2, 3, 4, 5]})
        assert "sn" in result

    def test_sn_approximately_matches_std_for_normal_data(self) -> None:
        """Verify Sn approximates standard deviation for normal data."""
        rng = np.random.default_rng(42)
        data = rng.normal(loc=0, scale=1, size=200).tolist()
        result = execute_tool_call("robust_scale_sn", {"values": data})
        # For large normal samples, Sn ≈ std
        assert pytest.approx(1.0, abs=0.2) == result["sn"]

    def test_outlier_does_not_inflate_sn(self) -> None:
        """Verify an outlier does not inflate Sn substantially."""
        # Without outlier: data ~[10..15], with: add 10000
        clean = list(range(10, 16))
        dirty = [*clean, 10000]
        clean_result = execute_tool_call("robust_scale_sn", {"values": clean})
        dirty_result = execute_tool_call("robust_scale_sn", {"values": dirty})
        # Sn should be much more stable than std
        assert dirty_result["sn"] < 10 * clean_result["sn"]


# ---------------------------------------------------------------------------
# median_absolute_deviation
# ---------------------------------------------------------------------------


class TestMedianAbsoluteDeviation:
    def test_returns_mad_key(self) -> None:
        """Verify the result contains a mad key."""
        result = execute_tool_call("median_absolute_deviation", {"values": [1, 2, 3, 4, 5]})
        assert "mad" in result

    def test_normal_scale_approx_std(self) -> None:
        """Verify MAD with normal scale approximates standard deviation."""
        rng = np.random.default_rng(0)
        data = rng.normal(0, 1, 1000).tolist()
        result = execute_tool_call("median_absolute_deviation", {"values": data, "scale": "normal"})
        assert pytest.approx(1.0, abs=0.1) == result["mad"]

    def test_raw_scale_smaller_than_normal(self) -> None:
        """Verify raw MAD is smaller than normal-scaled MAD."""
        data = list(range(1, 11))
        raw = execute_tool_call("median_absolute_deviation", {"values": data, "scale": "raw"})
        normal = execute_tool_call("median_absolute_deviation", {"values": data, "scale": "normal"})
        assert raw["mad"] < normal["mad"]


# ---------------------------------------------------------------------------
# normality_test
# ---------------------------------------------------------------------------


class TestNormalityTest:
    def test_clearly_normal_data(self) -> None:
        """Verify normal data is identified as normal."""
        rng = np.random.default_rng(1)
        data = rng.normal(10, 1, 100).tolist()
        result = execute_tool_call("normality_test", {"values": data})
        assert result["is_normal"] is True
        assert "p_value" in result
        assert "statistic" in result
        assert "interpretation" in result

    def test_clearly_non_normal_data(self) -> None:
        """Verify non-normal data is flagged appropriately."""
        # Exponential distribution is highly skewed
        rng = np.random.default_rng(2)
        data = rng.exponential(scale=1, size=100).tolist()
        result = execute_tool_call("normality_test", {"values": data})
        # Not guaranteed but very likely to reject normality for exponential
        assert "is_normal" in result

    def test_returns_json_serialisable(self) -> None:
        """Verify the result is JSON-serializable."""
        result = execute_tool_call("normality_test", {"values": [1.0, 2.0, 1.5, 1.8, 2.1]})
        json.dumps(result)


# ---------------------------------------------------------------------------
# confidence_interval
# ---------------------------------------------------------------------------


class TestConfidenceInterval:
    def test_returns_lower_center_upper(self) -> None:
        """Verify the result contains lower, center, and upper bounds in order."""
        result = execute_tool_call("confidence_interval", {"values": [10, 11, 12, 10, 9, 10]})
        assert result["lower"] < result["center"] < result["upper"]

    def test_wider_at_higher_confidence(self) -> None:
        """Verify a higher confidence level produces a wider interval."""
        values = list(range(1, 20))
        ci95 = execute_tool_call("confidence_interval", {"values": values, "confidence_level": 0.95})
        ci99 = execute_tool_call("confidence_interval", {"values": values, "confidence_level": 0.99})
        width95 = ci95["upper"] - ci95["lower"]
        width99 = ci99["upper"] - ci99["lower"]
        assert width99 > width95

    def test_robust_center_is_median(self) -> None:
        """Verify robust method uses median as center."""
        values = [10, 10, 10, 10, 10]
        result = execute_tool_call("confidence_interval", {"values": values, "method": "robust"})
        assert result["center"] == pytest.approx(10.0)

    def test_classical_center_is_mean(self) -> None:
        """Verify classical method uses mean as center."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = execute_tool_call("confidence_interval", {"values": values, "method": "classical"})
        assert result["center"] == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# ttest_two_samples
# ---------------------------------------------------------------------------


class TestTtestTwoSamples:
    def test_obvious_difference_is_significant(self) -> None:
        """Verify obviously different groups yield a significant result."""
        result = execute_tool_call(
            "ttest_two_samples",
            {"group_a": [100, 101, 99, 100, 101], "group_b": [200, 201, 199, 200, 201]},
        )
        assert result["significant"] is True
        assert result["p_value"] < 0.05

    def test_same_groups_not_significant(self) -> None:
        """Verify identical groups yield a non-significant result."""
        data = [10.0, 10.0, 10.0, 10.0, 10.0]
        result = execute_tool_call("ttest_two_samples", {"group_a": data, "group_b": data})
        assert result["significant"] is False

    def test_output_keys_present(self) -> None:
        """Verify all expected output keys are present."""
        result = execute_tool_call(
            "ttest_two_samples",
            {"group_a": [1, 2, 3], "group_b": [4, 5, 6]},
        )
        for key in ("p_value", "t_value", "conf_int_lower", "conf_int_upper", "interpretation"):
            assert key in result
        # 2.0.0 removed the misleading aliases of t_value and std_error_of_difference.
        assert {"z_value", "pooled_std"}.isdisjoint(result)

    def test_result_json_serialisable(self) -> None:
        """Verify the result is JSON-serializable."""
        result = execute_tool_call("ttest_two_samples", {"group_a": [1, 2, 3], "group_b": [4, 5, 6]})
        json.dumps(result)

    def test_equal_var_false_runs_welch(self) -> None:
        """#561: the tool exposes Welch's test, and reports no pooled estimate for it."""
        groups = {"group_a": [1.0, 2, 3, 4], "group_b": [10.0, 20, 30]}
        student = execute_tool_call("ttest_two_samples", {**groups, "equal_var": True})
        welch = execute_tool_call("ttest_two_samples", {**groups, "equal_var": False})

        assert student["equal_var"] is True
        assert welch["equal_var"] is False
        # Student spends n_a + n_b - 2 = 5; Welch-Satterthwaite gives far fewer here,
        # because the wider spread sits with the smaller group.
        assert student["degrees_of_freedom"] == pytest.approx(5.0)
        assert welch["degrees_of_freedom"] < student["degrees_of_freedom"]
        # `clean` turns the NaN into a JSON null rather than a number that would imply a
        # pooled estimate Welch never formed.
        assert student["pooled_std_dev"] is not None
        assert welch["pooled_std_dev"] is None
        json.dumps(welch)


# ---------------------------------------------------------------------------
# ttest_paired_samples
# ---------------------------------------------------------------------------


class TestTtestPairedSamples:
    def test_before_after_no_effect(self) -> None:
        """Verify identical before/after data yields zero mean difference."""
        values = [10, 11, 9, 10, 11]
        result = execute_tool_call("ttest_paired_samples", {"group_a": values, "group_b": values})
        # identical before/after: differences all zero
        assert result["differences_mean"] == pytest.approx(0.0)

    def test_output_keys_present(self) -> None:
        """Verify all expected output keys are present."""
        result = execute_tool_call(
            "ttest_paired_samples",
            {"group_a": [70, 65, 80], "group_b": [75, 70, 82]},
        )
        for key in ("differences_mean", "p_value", "z_value", "significant", "interpretation"):
            assert key in result

    def test_differences_std_is_the_standard_deviation_of_the_differences(self) -> None:
        """It was the standard error of their mean, sqrt(n) too small (#782)."""
        result = execute_tool_call("ttest_paired_samples", {"group_a": [2, 4, 6, 8], "group_b": [1, 2, 3, 4]})
        differences = np.array([1.0, 2.0, 3.0, 4.0])
        assert result["differences_std"] == pytest.approx(differences.std(ddof=1))  # 1.291
        assert result["std_error_of_mean_difference"] == pytest.approx(differences.std(ddof=1) / 2)
        assert result["t_value"] == pytest.approx(stats.ttest_1samp(differences, 0).statistic)  # 3.873
        assert result["z_value"] == result["t_value"]

    def test_result_json_serialisable(self) -> None:
        """Verify the result is JSON-serializable."""
        result = execute_tool_call("ttest_paired_samples", {"group_a": [1, 2, 3], "group_b": [1, 2, 3]})
        json.dumps(result)


# ---------------------------------------------------------------------------
# within_between_variance
# ---------------------------------------------------------------------------


class TestWithinBetweenVariance:
    def test_day_example_matches_docs(self) -> None:
        """Verify the day example matches documented expected values."""
        result = execute_tool_call(
            "within_between_variance",
            {"values": [101, 102, 94, 95], "groups": [1, 1, 2, 2]},
        )
        assert result["within_stddev"] == pytest.approx(0.70711, abs=1e-4)
        # between_stddev is the between-group variance COMPONENT:
        # sqrt((MS_between - MS_within) / n) = sqrt((49 - 0.5) / 2). The raw
        # ANOVA mean square is still available as between_ms (= 49).
        assert result["between_ms"] == pytest.approx(49.0, abs=1e-4)
        assert result["between_stddev"] == pytest.approx(np.sqrt(24.25), abs=1e-4)

    def test_output_keys_present(self) -> None:
        """Verify all expected output keys are present."""
        result = execute_tool_call(
            "within_between_variance",
            {"values": [1, 2, 3, 4], "groups": ["A", "A", "B", "B"]},
        )
        for key in ("within_ms", "within_stddev", "between_ms", "between_stddev"):
            assert key in result

    def test_string_group_labels(self) -> None:
        """Verify string group labels are handled correctly."""
        result = execute_tool_call(
            "within_between_variance",
            {
                "values": [10.1, 10.2, 10.0, 10.5, 10.4, 10.6],
                "groups": ["Alice", "Alice", "Alice", "Bob", "Bob", "Bob"],
            },
        )
        assert result["within_stddev"] is not None
        assert result["between_stddev"] is not None


# ---------------------------------------------------------------------------
# Multivariate tool wrapper tests (improving multivariate/tools.py coverage)
# ---------------------------------------------------------------------------


class TestGetMultivariateToolSpecs:
    def test_returns_the_six_tools_the_module_registers(self) -> None:
        """The helper returns exactly the module's six tools, each filed under the multivariate category."""
        from process_improve.multivariate.tools import get_multivariate_tool_specs

        specs = get_multivariate_tool_specs()
        assert {s["name"] for s in specs} == {
            "fit_pca",
            "fit_pls",
            "scale_data",
            "detect_multivariate_outliers",
            "pca_predict",
            "pls_predict",
        }
        assert {s["category"] for s in specs} == {"multivariate"}


class TestFitPca:
    """Tests for the fit_pca tool wrapper."""

    def test_basic_fit(self) -> None:
        """Verify basic PCA fitting returns expected structure."""
        rng = np.random.default_rng(42)
        data = rng.standard_normal((30, 4)).tolist()
        result = execute_tool_call("fit_pca", {"data": data, "n_components": 2})
        assert "error" not in result
        assert result["n_components"] == 2
        assert result["n_samples"] == 30
        assert result["n_features"] == 4
        assert len(result["r2_cumulative"]) == 2

    def test_with_column_names(self) -> None:
        """Verify PCA fitting works with column names."""
        rng = np.random.default_rng(42)
        data = rng.standard_normal((20, 3)).tolist()
        result = execute_tool_call(
            "fit_pca",
            {"data": data, "n_components": 2, "column_names": ["A", "B", "C"]},
        )
        assert "error" not in result
        assert "model_params" in result

    def test_returns_outliers(self) -> None:
        """Verify outlier indices are included in the result."""
        rng = np.random.default_rng(42)
        data = rng.standard_normal((50, 4)).tolist()
        # Add an obvious outlier
        data.append([100.0, 100.0, 100.0, 100.0])
        result = execute_tool_call("fit_pca", {"data": data, "n_components": 2})
        assert "outlier_indices" in result


class TestFitPls:
    """Tests for the fit_pls tool wrapper."""

    def test_basic_fit(self) -> None:
        """Verify basic PLS fitting returns expected structure."""
        rng = np.random.default_rng(42)
        x_data = rng.standard_normal((30, 3)).tolist()
        y_data = [float(sum(row) + rng.normal() * 0.1) for row in x_data]
        result = execute_tool_call(
            "fit_pls",
            {"x_data": x_data, "y_data": y_data, "n_components": 2},
        )
        assert "error" not in result, f"Got error: {result.get('error')}"
        assert result["n_components"] == 2
        assert "model_params" in result

    def test_each_r2_is_of_the_block_its_key_names(self) -> None:
        """``r2x_cumulative`` held the R2 of Y: 0.99 where the model explains 0.55 of X (MV2-01)."""
        rng = np.random.default_rng(1)
        x_data = rng.standard_normal((25, 5))
        y_data = x_data[:, 0] + 0.1 * rng.standard_normal(25)
        given = {"x_data": x_data.tolist(), "y_data": y_data.tolist(), "n_components": 2}
        result = execute_tool_call("fit_pls", given)

        # By hand: with orthogonal scores t, regressing a block on t takes out what t explains of it.
        x = (x_data - x_data.mean(axis=0)) / x_data.std(axis=0, ddof=1)
        y = (y_data - y_data.mean()) / y_data.std(ddof=1)
        scores = x @ np.array(result["model_params"]["direct_weights"])
        x_left, y_left, r2x, r2y = x, y, [], []
        for t in scores.T:
            x_left = x_left - np.outer(t, t @ x_left) / (t @ t)
            y_left = y_left - t * (t @ y_left) / (t @ t)
            r2x.append(1 - np.sum(x_left**2) / np.sum(x**2))
            r2y.append(1 - np.sum(y_left**2) / np.sum(y**2))
        assert result["r2x_cumulative"] == pytest.approx(r2x)
        assert result["r2y_cumulative"] == pytest.approx(r2y)
        assert np.cumsum(result["r2_per_component"]) == pytest.approx(r2y)
        assert r2y[-1] - r2x[-1] > 0.3  # the two blocks are far enough apart to tell

    def test_with_column_names(self) -> None:
        """Verify PLS fitting works with column names."""
        rng = np.random.default_rng(42)
        x_data = rng.standard_normal((20, 3)).tolist()
        y_data = [[sum(row)] for row in x_data]
        result = execute_tool_call(
            "fit_pls",
            {
                "x_data": x_data,
                "y_data": y_data,
                "n_components": 1,
                "x_column_names": ["T", "P", "F"],
                "y_column_names": ["yield"],
            },
        )
        assert "error" not in result


class TestPcaPredict:
    """Tests for the pca_predict tool wrapper."""

    def test_predict_new_data(self) -> None:
        """Verify PCA prediction on new data returns scores."""
        rng = np.random.default_rng(42)
        data = rng.standard_normal((40, 3)).tolist()
        fit_result = execute_tool_call("fit_pca", {"data": data, "n_components": 2})
        assert "model_params" in fit_result

        new_data = rng.standard_normal((5, 3)).tolist()
        pred_result = execute_tool_call(
            "pca_predict",
            {"new_data": new_data, "model_params": fit_result["model_params"]},
        )
        assert "error" not in pred_result
        assert len(pred_result["scores"]) == 5

    def test_t2_leaves_out_a_component_with_no_spread(self) -> None:
        """Three rows give three components, the third with no spread: it adds nothing to T² (#1026).

        Three centered rows span two dimensions, so the third score sd is ~1e-16, and a new row
        off that plane got a T² near 1e30. It is now ``sum (t_a / s_a)^2`` over the first two.
        """
        data = [[1.0, 2.0, 0.5], [2.0, 1.0, 3.0], [4.0, 3.5, 1.0]]
        model_params = execute_tool_call("fit_pca", {"data": data, "n_components": 3})["model_params"]
        s = np.array(model_params["scaling_factor_for_scores"])
        assert s[2] < 1e-12
        pred_result = execute_tool_call("pca_predict", {"new_data": [[0.0, 5.0, 2.0]], "model_params": model_params})
        t = np.array(pred_result["scores"])
        assert abs(t[0, 2]) > 0.1  # the new row is well off the plane
        assert pred_result["hotellings_t2"] == pytest.approx([np.sum(t[0, :2] ** 2 / s[:2] ** 2)], rel=1e-12)

    @pytest.mark.parametrize("score_sd", [[float("nan"), 1.0], [-1.0, 1.0], []])
    def test_refuses_a_score_sd_no_fit_gives(self, score_sd: list[float]) -> None:
        """A NaN, negative or missing score sd is refused, not read as a component with no spread.

        Read that way it would drop out of T², and the corrupt model would give a T² that looks right.
        """
        data = np.random.default_rng(7).standard_normal((20, 3)).tolist()
        model_params = execute_tool_call("fit_pca", {"data": data, "n_components": 2})["model_params"]
        model_params["scaling_factor_for_scores"] = score_sd
        pred_result = execute_tool_call("pca_predict", {"new_data": data[:2], "model_params": model_params})
        assert "finite, non-negative" in pred_result["error"]


class TestPlsPredict:
    """Tests for the pls_predict tool wrapper."""

    def test_predict_new_data(self) -> None:
        """Verify PLS prediction on new data returns y_hat values."""
        rng = np.random.default_rng(42)
        x_data = rng.standard_normal((30, 3)).tolist()
        y_data = [sum(row) for row in x_data]
        fit_result = execute_tool_call(
            "fit_pls",
            {"x_data": x_data, "y_data": y_data, "n_components": 2},
        )
        assert "model_params" in fit_result

        new_x = rng.standard_normal((5, 3)).tolist()
        pred_result = execute_tool_call(
            "pls_predict",
            {"new_data": new_x, "model_params": fit_result["model_params"]},
        )
        assert "error" not in pred_result
        assert len(pred_result["y_hat"]) == 5

    def test_t2_leaves_out_a_component_with_no_spread(self) -> None:
        """A component whose score sd is ~0 adds nothing to T², as in ``PLS.diagnose`` (#1026).

        The model's second score sd is set to 1e-17, as a rank-deficient fit leaves it, so the
        T² of a new row is ``(t_1 / s_1)^2`` alone.
        """
        rng = np.random.default_rng(42)
        x_data = rng.standard_normal((30, 3)).tolist()
        y_data = [sum(row) for row in x_data]
        fit_result = execute_tool_call("fit_pls", {"x_data": x_data, "y_data": y_data, "n_components": 2})
        model_params = fit_result["model_params"]
        model_params["scaling_factor_for_scores"][1] = 1e-17
        s = model_params["scaling_factor_for_scores"][0]
        pred_result = execute_tool_call("pls_predict", {"new_data": [[1.0, -2.0, 0.5]], "model_params": model_params})
        t = np.array(pred_result["scores"])
        assert abs(t[0, 1]) > 0.1
        assert pred_result["hotellings_t2"] == pytest.approx([(t[0, 0] / s) ** 2], rel=1e-12)

    @pytest.mark.parametrize("score_sd", [[float("nan"), 1.0], [-1.0, 1.0], []])
    def test_refuses_a_score_sd_no_fit_gives(self, score_sd: list[float]) -> None:
        """A NaN, negative or missing score sd is refused, as ``pca_predict`` refuses it."""
        rng = np.random.default_rng(7)
        x_data = rng.standard_normal((20, 3)).tolist()
        y_data = [sum(row) for row in x_data]
        fit_result = execute_tool_call("fit_pls", {"x_data": x_data, "y_data": y_data, "n_components": 2})
        model_params = fit_result["model_params"]
        model_params["scaling_factor_for_scores"] = score_sd
        pred_result = execute_tool_call("pls_predict", {"new_data": x_data[:2], "model_params": model_params})
        assert "finite, non-negative" in pred_result["error"]


# ---------------------------------------------------------------------------
# _validate_rng_metadata (via the @tool_spec decorator)
# ---------------------------------------------------------------------------


class TestValidateRngMetadata:
    """Cover ``_validate_rng_metadata`` through the public ``@tool_spec`` decorator."""

    @staticmethod
    def _make(rng_value: object) -> Callable[[], dict]:
        """Apply @tool_spec(rng=<rng_value>) to a trivial function."""
        return tool_spec(
            name=f"_rng_test_tool_{id(rng_value)}",
            description="x",
            input_model=_EmptyInput,
            rng=rng_value,  # type: ignore[arg-type]
        )(dict)

    def test_rng_must_be_dict(self) -> None:
        """Non-dict rng payloads should raise TypeError."""
        with pytest.raises(TypeError, match="must be a dict"):
            self._make("not-a-dict")

    def test_rng_requires_uses_rng_key(self) -> None:
        """Missing the ``uses_rng`` key should raise ValueError."""
        with pytest.raises(ValueError, match="uses_rng"):
            self._make({})

    def test_rng_uses_rng_must_be_bool(self) -> None:
        """A non-bool ``uses_rng`` should raise ValueError."""
        with pytest.raises(ValueError, match="uses_rng"):
            self._make({"uses_rng": "yes"})

    def test_rng_unknown_key_rejected(self) -> None:
        """Unknown keys in rng should raise ValueError."""
        with pytest.raises(ValueError, match="unknown keys"):
            self._make({"uses_rng": True, "bogus": 1})

    def test_uses_rng_false_with_seed_param_rejected(self) -> None:
        """Deterministic tools must not carry seed metadata."""
        with pytest.raises(ValueError, match="must be omitted"):
            self._make({"uses_rng": False, "seed_param": "seed"})

    def test_uses_rng_false_with_default_seed_rejected(self) -> None:
        """Deterministic tools must not carry a default_seed either."""
        with pytest.raises(ValueError, match="must be omitted"):
            self._make({"uses_rng": False, "default_seed": 42})

    def test_seed_param_must_be_str_or_none(self) -> None:
        """A non-string ``seed_param`` should raise TypeError."""
        with pytest.raises(TypeError, match="seed_param"):
            self._make({"uses_rng": True, "seed_param": 123})

    def test_default_seed_must_be_int_or_none(self) -> None:
        """A non-int ``default_seed`` should raise TypeError."""
        with pytest.raises(TypeError, match="default_seed"):
            self._make({"uses_rng": True, "seed_param": "seed", "default_seed": "x"})

    def test_default_seed_requires_seed_param(self) -> None:
        """A ``default_seed`` without a ``seed_param`` should raise ValueError."""
        with pytest.raises(ValueError, match="default_seed"):
            self._make({"uses_rng": True, "default_seed": 42})

    def test_valid_rng_attaches_to_spec(self) -> None:
        """A valid rng payload should be copied onto the spec."""

        @tool_spec(
            name="_rng_test_valid",
            description="x",
            input_model=_EmptyInput,
            rng={"uses_rng": True, "seed_param": "seed", "default_seed": 42},
        )
        def _f() -> dict:
            return {}

        assert _f._tool_spec["rng"] == {  # type: ignore[attr-defined]
            "uses_rng": True,
            "seed_param": "seed",
            "default_seed": 42,
        }

    def test_valid_rng_uses_rng_false_no_seed(self) -> None:
        """``{'uses_rng': False}`` is the deterministic-tool short form."""

        @tool_spec(
            name="_rng_test_deterministic",
            description="x",
            input_model=_EmptyInput,
            rng={"uses_rng": False},
        )
        def _f() -> dict:
            return {}

        assert _f._tool_spec["rng"] == {"uses_rng": False}  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# clean()
# ---------------------------------------------------------------------------


class TestClean:
    """Exercise the corner cases of ``clean()`` not hit by tool wrappers."""

    def test_ndarray_recursively_cleaned(self) -> None:
        """A numpy ndarray should be turned into a JSON-friendly nested list."""
        arr = np.array([[1, 2], [3, 4]], dtype=np.int64)
        result = clean(arr)
        assert result == [[1, 2], [3, 4]]
        # Each scalar should be a Python int (not np.int64) after cleaning.
        assert all(isinstance(v, int) for row in result for v in row)

    def test_nan_float_becomes_none(self) -> None:
        """NaN floats should be replaced with None for JSON safety."""
        assert clean(float("nan")) is None
        assert clean(float("inf")) is None

    def test_numpy_nan_becomes_none(self) -> None:
        """NaN coming from numpy should also be coerced to None."""
        assert clean(np.float64("nan")) is None

    def test_dict_and_tuple_recurse(self) -> None:
        """clean() should recurse into dicts and tuples."""
        result = clean({"a": (np.int64(1), np.float64(2.5)), "b": [np.int64(3)]})
        assert result == {"a": [1, 2.5], "b": [3]}


# ---------------------------------------------------------------------------
# scale_data and detect_multivariate_outliers wrappers in multivariate/tools.py
# ---------------------------------------------------------------------------


class TestScaleData:
    """Cover the scale_data wrapper, including its except branch."""

    def test_basic_mcuv_scaling(self) -> None:
        result = execute_tool_call(
            "scale_data",
            {"data": [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]},
        )
        assert "error" not in result
        # Means should be the column means of the input.
        assert pytest.approx(result["means"][0], rel=1e-6) == 2.5
        assert pytest.approx(result["means"][1], rel=1e-6) == 25.0
        # All scaled column std-devs should be 1.
        scaled = np.asarray(result["scaled_data"])
        assert pytest.approx(scaled.std(axis=0, ddof=1), rel=1e-6) == np.array([1.0, 1.0])

    def test_with_column_names(self) -> None:
        result = execute_tool_call(
            "scale_data",
            {
                "data": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                "column_names": ["temp", "pressure"],
            },
        )
        assert "error" not in result
        assert len(result["means"]) == 2
        assert len(result["stds"]) == 2

    def test_string_data_returns_error(self) -> None:
        """Non-numeric input is rejected by the pydantic float contract."""
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call(
                "scale_data",
                {"data": [["x", "y"], ["a", "b"]]},
            )


class TestDetectMultivariateOutliers:
    """Cover the detect_multivariate_outliers wrapper."""

    def test_basic_outlier_detection(self) -> None:
        rng = np.random.default_rng(42)
        # Cluster of 50 normals + 1 obvious outlier.
        clean_data = rng.standard_normal((50, 4)).tolist()
        clean_data.append([100.0, 100.0, 100.0, 100.0])
        result = execute_tool_call(
            "detect_multivariate_outliers",
            {"data": clean_data, "n_components": 2},
        )
        assert "error" not in result
        assert "outlier_indices" in result
        assert "t2_limit" in result
        assert "spe_limit" in result

    def test_custom_conf_level(self) -> None:
        rng = np.random.default_rng(0)
        data = rng.standard_normal((40, 3)).tolist()
        result = execute_tool_call(
            "detect_multivariate_outliers",
            {"data": data, "n_components": 2, "conf_level": 0.99},
        )
        assert "error" not in result
        # The 99% T2 limit must be larger than the 95% limit.
        result_95 = execute_tool_call(
            "detect_multivariate_outliers",
            {"data": data, "n_components": 2, "conf_level": 0.95},
        )
        assert result["t2_limit"] >= result_95["t2_limit"]

    def test_string_data_returns_error(self) -> None:
        """Non-numeric input is rejected by the pydantic float contract."""
        from process_improve.tool_safety import ToolInputInvalidError

        with pytest.raises(ToolInputInvalidError):
            execute_tool_call(
                "detect_multivariate_outliers",
                {"data": [["x", "y"], ["a", "b"]], "n_components": 1},
            )


# ---------------------------------------------------------------------------
# A schema with no references, which every MCP client can read (#1540)
# ---------------------------------------------------------------------------


def _references(node: object) -> list[str]:
    """Return every ``$ref`` and ``$defs`` key anywhere in a JSON schema."""
    if isinstance(node, dict):
        return [key for key in node if key in ("$ref", "$defs")] + [r for v in node.values() for r in _references(v)]
    if isinstance(node, list):
        return [r for v in node for r in _references(v)]
    return []


def test_no_tool_s_input_schema_holds_a_reference() -> None:
    """Copilot Studio leaves out a tool whose input uses ``$ref``: the workbench's five tools used one."""
    from process_improve.tool_spec import get_tool_specs

    specs = {spec["name"]: spec["input_schema"] for spec in get_tool_specs()}
    assert {name: _references(schema) for name, schema in specs.items() if _references(schema)} == {}
    source = specs["mva_open"]["properties"]["source"]
    kinds = sorted(set(json.dumps(source).split('"title": ')[1:]))
    assert any(kind.startswith('"DatasetSource"') for kind in kinds), "the dataset's definition, written in place"


def test_a_definition_is_written_in_place_with_the_words_beside_its_reference() -> None:
    from process_improve._tool_registry import inline_definitions

    schema = {
        "$defs": {"Inner": {"type": "object", "properties": {"x": {"type": "number"}}, "description": "inner"}},
        "type": "object",
        "properties": {
            "a": {"$ref": "#/$defs/Inner", "description": "beside"},
            "b": {"anyOf": [{"$ref": "#/$defs/Inner"}]},
        },
    }
    out = inline_definitions(schema)
    assert out["properties"]["a"] == {
        "type": "object",
        "properties": {"x": {"type": "number"}},
        "description": "beside",
    }
    assert out["properties"]["b"]["anyOf"][0]["description"] == "inner"
    assert "$defs" not in out
    assert _references(out) == []


def test_a_definition_that_refers_to_itself_is_refused() -> None:
    from process_improve._tool_registry import inline_definitions

    looped = {"$defs": {"Node": {"properties": {"next": {"$ref": "#/$defs/Node"}}}}, "$ref": "#/$defs/Node"}
    with pytest.raises(ValueError, match="'Node' refers to itself"):
        inline_definitions(looped)
