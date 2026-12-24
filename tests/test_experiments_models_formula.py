"""Unit tests for the SEC-01 formula guard in ``experiments/models.py``.

``validate_formula_is_safe`` is the boundary that stops an untrusted model
formula from reaching patsy, which evaluates formula terms as arbitrary
Python expressions.
"""

from __future__ import annotations

import contextlib
import inspect
import itertools
import json
import keyword
import re
import timeit
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from patsy import ModelDesc, PatsyError
from patsy.parse_formula import parse_formula

from process_improve.config import settings
from process_improve.experiments._expression_text import CallTooDeepError, nesting, one_line, refuse_unreadable
from process_improve.experiments._formula import _count_terms, check_term_count
from process_improve.experiments._lm import (
    real_names,
    stand_ins_for,
    suggest_identifier,
    validate_contrast_levels,
    validate_identifiers_are_safe,
    with_stand_ins,
)
from process_improve.experiments.across_blocks import fit_across_blocks
from process_improve.experiments.analysis import analyze_experiment
from process_improve.experiments.augment import augment_design
from process_improve.experiments.evaluate import evaluate_design
from process_improve.experiments.layouts import tukey_nonadditivity
from process_improve.experiments.least_squares_means import least_squares_means
from process_improve.experiments.model_comparison import group_test
from process_improve.experiments.models import (
    Model,
    UnsafeFormulaError,
    lm,
    predict,
    summary,
    validate_formula_is_safe,
    validate_identifier_is_safe,
)
from process_improve.experiments.multistratum import multistratum_anova
from process_improve.experiments.random_effects import variance_components
from process_improve.experiments.robust import robust_fit
from process_improve.multivariate import ASCA
from process_improve.tool_spec import execute_tool_call

_COLUMNS = ["A", "B", "C", "y", "d"]
#: No column C beside a formula that calls C(): patsy would find the column first (see TestColumnNamedLikeACall).
_CATEGORICAL_COLUMNS = ["A", "B", "y", "d"]


class TestValidateFormulaIsSafe:
    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ A*B*C",
            "y ~ A + B + C",
            "y ~ A*B",
            "y ~ A:B + C",
            "y ~ (A + B)**2",
            "y ~ A + B - 1",
            "  y ~ A + B  ",
        ],
    )
    def test_legitimate_wilkinson_formulas_pass(self, formula: str) -> None:
        # Should not raise.
        validate_formula_is_safe(formula, _COLUMNS)

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ I(__import__('os').system('id'))",  # classic RCE payload
            "y ~ A + __import__('os')",  # dunder
            "y ~ A + np.sin(B)",  # attribute access + unknown name
            "y ~ A + open('secret')",  # string literal + unknown call
            "y ~ A + eval('1')",  # eval
            "y ~ A; import os",  # statement injection char ';'
            "y ~ A + B == C",  # '=' not permitted
        ],
    )
    def test_malicious_formulas_are_rejected(self, formula: str) -> None:
        with pytest.raises(UnsafeFormulaError):
            validate_formula_is_safe(formula, _COLUMNS)

    def test_unknown_column_is_rejected(self) -> None:
        with pytest.raises(UnsafeFormulaError, match="unknown name"):
            validate_formula_is_safe("y ~ A + Z", _COLUMNS)

    def test_non_string_is_rejected(self) -> None:
        with pytest.raises(UnsafeFormulaError, match="must be a string"):
            validate_formula_is_safe(["y ~ A"], _COLUMNS)  # type: ignore[arg-type]

    def test_dunder_is_rejected_first(self) -> None:
        with pytest.raises(UnsafeFormulaError, match="dunder"):
            validate_formula_is_safe("y ~ A.__class__", _COLUMNS)


#: A square written as in Python, or a term crossed with itself. Patsy reads each as the term, with no square.
_SELF_CROSSINGS = [
    "y ~ A + B + A**2",
    "y ~ B + A ** 3",
    "y ~ A:A",
    "y ~ A*A",
    "y ~ A:B:A",
    "y ~ A*A:B",
    "y ~ (A + B)*A",
    "y ~ (A)**2",
    "y ~ (A - B)**2",
    "y ~ (A + 1)**2",
    "y ~ (A:B)**2",
    "y ~ (B**2 + A)**2",
    "y**2 ~ A",
]


class TestSelfCrossing:
    """INF-27: ``A**2`` is ``A`` in a formula, so the square a caller meant was dropped without notice."""

    @pytest.mark.parametrize("formula", _SELF_CROSSINGS)
    def test_refused_with_what_to_write(self, formula: str) -> None:
        with pytest.raises(UnsafeFormulaError, match=r"put the power in a column of the data"):
            validate_formula_is_safe(formula, _COLUMNS)
        with pytest.raises(UnsafeFormulaError, match=r"Write I\(.* \*\* [23]\) for the power"):
            validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True)

    @pytest.mark.parametrize("formula", ["y ~ A/A", "y ~ np.log(A)**2", "y ~ C(d):C(d)", "y ~ I(A ** 2)*I(A ** 2)"])
    def test_refused_for_a_transform_and_for_nesting(self, formula: str) -> None:
        with pytest.raises(UnsafeFormulaError, match="crosses a term with itself"):
            validate_formula_is_safe(formula, _CATEGORICAL_COLUMNS, allow_transforms=True, allow_numpy=True)

    @pytest.mark.parametrize(
        "formula",
        ["y ~ (A + B + C)**2", "y ~ (A + B)*(A + C)", "y ~ A**1", "y ~ A*B - A:B", "y ~ A + A:B", "y ~ 0 + A*B*C"],
    )
    def test_a_crossing_of_groups_passes(self, formula: str) -> None:
        validate_formula_is_safe(formula, _COLUMNS)
        validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True)

    @pytest.mark.parametrize("formula", ["y ~ B + A^2", "y ~ (A + B)^2", "y ~ I(A ^ 2)"])
    def test_a_caret_is_refused(self, formula: str) -> None:
        """Patsy hands ``A^2`` to Python, which works out the bitwise exclusive or of integers."""
        with pytest.raises(UnsafeFormulaError, match=r"'\^' is not a power"):
            validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True)
        if "I(" not in formula:
            with pytest.raises(UnsafeFormulaError, match=r"'\^' is not a power"):
                validate_formula_is_safe(formula, _COLUMNS)

    @pytest.mark.parametrize(
        "formula",
        [
            *(f for f in _SELF_CROSSINGS if "~" in f),
            *("y ~ A^2", "y ~ B + A^2", "y ~ (A + B)^2", "y ~ I(A ^ 2)", "y ~ A^2.5", "y ~ A ** 0.5", "y ~ A ** -1"),
            *(
                "y ~ A ** B",
                "y ~ (A + B) ** 0.5",
                "y ~ C(d)**2",
                "y ~ C(d):C(d)",
                "y ~ C(d, Sum)*C(d, Sum)",
                "y ~ d**2",
            ),
            *("y ~ A/A", "y ~ np.log(A)**2", "y ~ C(d)^2 + A^2"),
        ],
    )
    def test_what_the_refusal_says_to_write_is_accepted(self, formula: str) -> None:
        """Follow each message as a reader would: every way out that it names ends in a fit."""
        runs = pd.DataFrame({"A": [1.0, 2, 3, 4, 5, 6, 7, 8], "B": [1.0, 3, 2, 5, 4, 1, 2, 6], "d": list("uvwuvwuv")})
        runs["y"] = [3.0, 5, 4, 8, 9, 7, 12, 11]
        waiting, fitted = [formula], 0
        while waiting:
            written = waiting.pop()
            try:
                lm(written, runs)
            except UnsafeFormulaError as error:
                told = str(error)
            else:
                fitted += 1
                continue
            if told.endswith("Write '**' in its place."):
                waiting.append(written.replace("^", "**"))
                continue
            if told.startswith("'^'"):
                written, told = written.replace("^", "**"), told.partition("instead: ")[2]
            refused = re.match(r"'(.*?)'(?: crosses|: only)", told).group(1)
            assert refused in written
            waiting.append(written.replace(refused, re.search(r"name (.*) once\.$", told).group(1)))
            power = re.search(r"Write (I\(.*\)) for the power of a number", told)
            assert (power is None) == ("C(d" in refused)
            if power and "d" not in refused:
                waiting.append(written.replace(refused, power.group(1)))
        assert fitted

    def test_the_message_gives_a_column_its_own_name(self) -> None:
        """A column named I is fitted as I_, a name the reader has never seen."""
        runs = pd.DataFrame({"I": [1.0, 2, 3, 4, 5, 6], "P": [1.0, 3, 2, 5, 4, 1], "y": [3.0, 5, 4, 8, 9, 7]})
        coded = pd.DataFrame({"I": [-1.0, 0, 1], "P": [1.0, 0, -1]})
        for call in (
            lambda: lm("y ~ I**2 + I(P ** 2)", runs),
            lambda: analyze_experiment(runs, response_column="y", model="I**2 + I(P ** 2)"),
            lambda: augment_design(coded, "add_runs_optimal", target_model="I**2 + I(P ** 2)", n_additional_runs=2),
        ):
            with pytest.raises(UnsafeFormulaError, match=r"Write I\(I \*\* 2\) for"):
                call()
        for fit in (
            lambda: lm("y ~ I((I - 2) ** 0.5)", runs),
            lambda: analyze_experiment(
                runs, response_column="y", model="I((I - 2) ** 0.5)", analysis_type="coefficients", coding="actual"
            ),
        ):
            with pytest.warns(UserWarning, match=r"I\(\(I - 2\) \*\* 0\.5\) has no value there"):
                fit()

    def test_every_entry_point_refuses_it(self) -> None:
        runs = pd.DataFrame({"A": [1, 1, 1, 2, 2, 2, 3, 3, 3], "B": [1, 2, 3] * 3})
        runs["y"] = 10 + 2 * runs["A"] + runs["B"] - 5 * runs["A"] ** 2
        fitted, coded = lm("y ~ A + B + I(A ** 2)", runs), runs[["A", "B"]] - 2
        calls: list[Callable[[], object]] = [
            lambda: lm("y ~ A + B + A**2", runs),
            lambda: analyze_experiment(runs, response_column="y", model="A + B + A**2"),
            lambda: evaluate_design(runs[["A", "B"]], model="A + B + A**2"),
            lambda: augment_design(coded, "add_runs_optimal", target_model="A + A**2", n_additional_runs=2),
            lambda: tukey_nonadditivity(runs, "y ~ A + A**2"),
            lambda: group_test(fitted, "A**2"),
            lambda: ASCA(model="A + A**2").fit(runs[["y"]], runs[["A", "B"]]),
        ]
        for call in calls:
            with pytest.raises(UnsafeFormulaError, match="crosses a term with itself"):
                call()
        records = runs.to_dict("records")
        for tool, inputs in (
            ("analyze_experiment", {"design_matrix": records, "response_column": "y", "model": "A + B + A**2"}),
            ("evaluate_design", {"design_matrix": runs[["A", "B"]].to_dict("records"), "model": "A + B + A**2"}),
            ("fit_linear_model", {"data": records, "formula": "y ~ A + B + A**2"}),
        ):
            assert "crosses a term with itself" in execute_tool_call(tool, inputs)["error"]

    @pytest.mark.parametrize("model", ["interactions", "quadratic"])
    def test_a_named_model_of_one_factor_still_fits(self, model: str) -> None:
        """The names were written ``(A) ** 2``, which is now refused, so they are written ``A``."""
        runs = pd.DataFrame({"A": [-1.0, -1, 0, 0, 1, 1], "y": [1.0, 1.2, 2, 2.1, 5, 5.3]})
        found = analyze_experiment(runs, response_column="y", model=model, analysis_type="coefficients")
        terms = ["Intercept", "A", *(["I(A ** 2)"] if model == "quadratic" else [])]
        assert [row["term"] for row in found["coefficients"]] == terms
        assert "error" not in evaluate_design(runs[["A"]], model=model)
        assert len(augment_design(runs[["A"]], "add_runs_optimal", target_model=model, n_additional_runs=2)) > 0


#: Pieces of formulas, sound and not: numbers Python cannot read, white space of every kind, half a call.
_PIECES = ["A", "B", "d", "y", "_", "0B", "1_", "0x", "1", "0", "2", "**", "*", ":", "+", "-", "^", "/", "(", ")", " "]
_PIECES += [
    "\n",
    "\r",
    "\f",
    "\t",
    "~",
    ".",
    "np.log(",
    "I(",
    "C(",
    "'",
    ",",
    "#",
    "\\",
    "é",
    "if",
    ";",
    "[",
    "{",
    "\0",
]

_RUNS = [
    {"A": a, "B": b, "_": a * b, "d": "xz"[(a + b) % 2], "y": a + b + 0.1 * a * b + 0.01 * a * a * b}
    for a in (1, 2, 3)
    for b in (1, 2, 3)
]
_SETTINGS = [{"A": run["A"], "B": run["B"]} for run in _RUNS]

#: Every tool that takes a formula, or a term of one, and a call of it with the formula left open.
_FORMULA_TOOLS: dict[str, Callable[[str], dict[str, object]]] = {
    "fit_linear_model": lambda f: {"formula": f, "data": _RUNS},
    "analyze_experiment": lambda f: {
        "design_matrix": _RUNS,
        "response_column": "y",
        "model": f,
        "analysis_type": "coefficients",
    },
    "evaluate_design": lambda f: {"design_matrix": _SETTINGS, "model": f},
    "variance_components": lambda f: {"data": _RUNS, "formula": f, "random": ["d"]},
    "multistratum_anova": lambda f: {"data": _RUNS, "model": f, "strata": "d", "response_column": "y"},
    "visualize_doe": lambda f: {"plot_type": "correlation_map", "design_data": _SETTINGS, "model": f},
    "recommend_next_step": lambda f: {
        "factors": [{"name": name, "low": 1, "high": 3} for name in "AB"],
        "runs": _RUNS,
        "response_column": "y",
        "model_terms": [f],
    },
}


@pytest.mark.filterwarnings("ignore")
class TestMalformedFormulas:
    """A tool answers a formula it cannot read with an error of its own, and raises nothing."""

    @pytest.mark.parametrize("tool", _FORMULA_TOOLS)
    @pytest.mark.parametrize(
        "text",
        [
            "A + 0B",
            "A + 1_",
            "A\r\r\rB1",
            "A + \\\n B",
            "(A",
            "A)",
            "A +",
            "A B",
            "A ** ",
            "'A",
            "A # B",
            "A ~ B ~ d",
        ],
    )
    def test_a_formula_that_cannot_be_read(self, tool: str, text: str) -> None:
        for formula in (text, f"y ~ {text}"):
            assert execute_tool_call(tool, _FORMULA_TOOLS[tool](formula))["error"]

    @pytest.mark.parametrize("tool", _FORMULA_TOOLS)
    def test_random_text(self, tool: str) -> None:
        rng = np.random.default_rng(1973)
        for i in range(150):
            text = "".join(rng.choice(_PIECES, size=rng.integers(1, 7)))
            formula = ("y ~ " if i % 2 else "") + ("A + " if i % 3 else "") + text
            output = execute_tool_call(tool, _FORMULA_TOOLS[tool](formula))  # a refusal is returned, never raised
            assert output.get("error", "fitted"), formula

    def test_no_text_makes_the_checks_raise_anything_but_their_refusal(self) -> None:
        rng = np.random.default_rng(1973)
        for _ in range(4000):
            formula = "y ~ " + "".join(rng.choice(_PIECES, size=rng.integers(1, 8)))
            for modes in ({}, {"allow_transforms": True, "allow_numpy": True}):
                with contextlib.suppress(UnsafeFormulaError):
                    validate_formula_is_safe(formula, ["A", "B", "y", "_"], **modes)

    def test_a_response_in_the_model_of_a_tool_that_takes_it_apart(self) -> None:
        output = execute_tool_call("multistratum_anova", _FORMULA_TOOLS["multistratum_anova"]("y ~ A"))
        assert output["error"] == "formula may contain at most one '~'."

    @pytest.mark.parametrize("formula", ["A", "A + B", "~ A", " ~ A"])
    def test_a_formula_without_a_response(self, formula: str) -> None:
        with pytest.raises(ValueError, match="must name the response"):
            lm(formula, pd.DataFrame(_RUNS))


class TestWhiteSpace:
    """A line end, a tab or a no-break space in a formula means what a space does, in every tool."""

    @pytest.mark.parametrize(
        "written",
        [
            "A\r + B",
            "A +\r\n B",
            "(A +\r\n B)",
            "\r\nA\r\n  + B\r\n",
            "A +\n\tB",
            "A\t+\tB",
            "A\u00a0+\u00a0B",  # a no-break space, as a word processor or a web page puts beside an operator
            "A\u2009+\u3000B",
            "A\x0b+\x0cB",
        ],
    )
    @pytest.mark.parametrize("tool", [name for name in _FORMULA_TOOLS if name != "recommend_next_step"])
    def test_the_result_is_that_of_the_formula_on_one_line(self, tool: str, written: str) -> None:
        response = "y ~ " if tool in {"fit_linear_model", "analyze_experiment", "variance_components"} else ""
        plain, output = (execute_tool_call(tool, _FORMULA_TOOLS[tool](response + text)) for text in ("A + B", written))
        assert "error" not in plain
        assert "error" not in output, output
        same = [
            {k: v for k, v in found.items() if k not in {"model_summary", "summary_text"}} for found in (plain, output)
        ]
        assert _as_text(same[0]) == _as_text(same[1])

    @pytest.mark.parametrize(
        ("written", "plain"),
        [
            ("y ~ I(A **\r\n 2)", "y ~ I(A ** 2)"),
            ("y\r\n~ A\r\n+ I(A\t** 2)", "y ~ A + I(A ** 2)"),
            ("y ~ A +\r\n    B +\r\n    A:B\r\n", "y ~ A + B + A:B"),
        ],
    )
    def test_a_transform_and_three_lines(self, written: str, plain: str) -> None:
        runs = pd.DataFrame(_RUNS)
        assert dict(lm(written, runs)._OLS.params) == pytest.approx(dict(lm(plain, runs)._OLS.params))
        found = [
            execute_tool_call("analyze_experiment", _FORMULA_TOOLS["analyze_experiment"](f)) for f in (written, plain)
        ]
        assert [row["term"] for row in found[0]["coefficients"]] == [row["term"] for row in found[1]["coefficients"]]

    def test_the_functions_without_a_tool(self) -> None:
        runs = pd.DataFrame(_RUNS)
        blocks = pd.concat([runs.assign(day="a"), runs.assign(day="b", y=runs["y"] + 1)])[["A", "B", "day", "y"]]
        coded = runs[["A", "B"]] - 2
        for over_lines in (True, False):
            plus = " +\r\n " if over_lines else " + "
            tukey_nonadditivity(runs, f"y ~ (C(A){plus}C(B))")
            robust_fit(runs[["A", "B", "y"]], "y", f"(A{plus}B)")
            fit_across_blocks(blocks, ["y"], {"both": f"(A{plus}B)"}, block="day")
            least_squares_means(runs[["A", "B", "y"]], f"y ~ (C(A){plus}B)", "A")
            augment_design(coded, "add_runs_optimal", target_model=f"(A{plus}B)", n_additional_runs=2)
            ASCA(model=f"(C(A){plus}C(B))").fit(runs[["y"]], runs[["A", "B"]])
            group_test(lm(f"y ~ (A{plus}I(B ** 2))", runs), "I(B **\r\n 2)" if over_lines else "I(B ** 2)")

    def test_white_space_in_a_quoted_label_is_kept(self) -> None:
        """The label of a level is data: two spaces, or a no-break space, in it are part of its name."""
        runs = pd.DataFrame({"y": [1.0, 2, 4, 5, 3, 6], "d": ["low  a", "low a", "low\u00a0a"] * 2})
        for label in ("low  a", "low a", "low\u00a0a"):
            fitted = lm(f"y ~ C(d,\r\n Treatment('{label}'))", runs)
            assert fitted._OLS.params["Intercept"] == pytest.approx(runs.loc[runs["d"] == label, "y"].mean())

    @pytest.mark.parametrize("character", ["\u200b", "\u2060", "\ufeff", "\u180e", "\0", "\u3164"])
    def test_a_character_that_only_looks_like_white_space_is_refused(self, character: str) -> None:
        for modes in ({}, {"allow_transforms": True, "allow_numpy": True}):
            for formula in (f"y ~ A{character}+ B", f"y ~ A{character}"):
                with pytest.raises(UnsafeFormulaError):
                    validate_formula_is_safe(formula, _COLUMNS, **modes)

    @pytest.mark.parametrize(
        "formula", ["y ~ A\nB", "y ~ (A\r\nB)", "y ~ A *\n* 2", "y ~ np.\u00a0load(A)", "y ~ A\n**2"]
    )
    def test_a_line_end_hides_nothing_from_the_checks(self, formula: str) -> None:
        with pytest.raises(UnsafeFormulaError):
            validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True, allow_numpy=True)


#: Text of n characters on which a pattern that gives an open quote up starts again at each quote after it. The
#: pattern that did took 9.6 to 19 s for 40,000 characters of each.
_HOSTILE: dict[str, Callable[[int], str]] = {
    "single quotes": lambda n: "A + '" + "\\'" * (n // 2),
    "double quotes": lambda n: 'A + "' + '\\"' * (n // 2),
    "both quotes": lambda n: "A + '" + "\\'\\\"" * (n // 4),
    "quotes and line ends": lambda n: "A + '" + "\\'\r\n" * (n // 4),
}


def _at_depth(frames: int, call: Callable[[], object]) -> object:
    """Return ``call()`` made from ``frames`` nested calls below this one."""
    return call() if frames == 0 else _at_depth(frames - 1, call)


#: Main effects, then two-factor interactions, of forty factors: 820 terms.
_FORTY = [f"x{i}" for i in range(40)]
_ALL_PAIRS = [*_FORTY, *(f"{a}:{b}" for a, b in itertools.combinations(_FORTY, 2))]


class TestLongText:
    """A long formula costs a time in proportion to its length, and one too deep to read is refused."""

    @pytest.mark.parametrize("shape", _HOSTILE)
    def test_one_line_does_not_start_over_at_each_quote(self, shape: str) -> None:
        """It takes a millisecond, and at most 0.04 s on a machine at three times its load; before, 8 to 12 s.

        One run, so that the pattern before fails in seconds and not in minutes.
        """
        text = _HOSTILE[shape](40_000)
        assert timeit.timeit(lambda: one_line(text), number=1) < 1.0

    def test_an_open_quote_runs_to_the_end_of_the_text(self) -> None:
        """What makes the reading linear: the text after an open quote is one piece, kept as it is."""
        for text in ("a  +  'b\\'  c", "a  +  'b  c", 'a  +  "b  \\'):
            assert one_line(text) == "a + " + text[6:]

    @pytest.mark.slow
    @pytest.mark.filterwarnings("ignore")
    @pytest.mark.parametrize("tool", _FORMULA_TOOLS)
    def test_a_tool_refuses_text_that_is_too_long_to_read(self, tool: str) -> None:
        """Flat and nested, each operator, up to the 100,000 characters that the safe mode lets through."""
        texts = [
            *("A" + f"{operator}B" * n for operator in ("+", "-", "*", ":", "/", "**", "^") for n in (440, 700, 3000)),
            *("-" * n + "A" for n in (900, 3000)),
            *("I(" + "A+" * n + "B)" for n in (900, 3000)),
            *(f"I({'-' * n}A)" for n in (900, 3000)),
            *("(" * n + "A" + ")" * n for n in (150, 250, 3000)),
            *("np.log(" * n + "A" + ")" * n for n in (90, 250)),
            *("A^" * n + "2" for n in (900, 3000)),
            *("A^" + "-" * n + "A" for n in (900, 3000)),
            *("A" + "+B" * 49_000, "A" + "^B" * 49_000, "[" * 99_000),
            *(text(99_000) for text in _HOSTILE.values()),
        ]
        for text in texts:
            for formula in (text, f"y ~ {text}"):
                output = execute_tool_call(tool, _FORMULA_TOOLS[tool](formula))  # a refusal is returned, never raised
                assert output.get("error", "fitted"), formula[:40]

    @pytest.mark.parametrize("modes", [{}, {"allow_transforms": True, "allow_numpy": True}])
    def test_a_text_past_a_limit_is_told_the_number_and_the_limit_at_any_depth(self, modes: dict[str, bool]) -> None:
        for text, told in (
            (
                "A**" * 1000 + "A",
                r"within the limits, but reading it needs about 2,0\d\d frames, .* no call is shallow enough",
            ),
            ("A**" * 3000 + "A", r"nests 3,000 levels deep.* the limit is 1,000.*\(x1 \+ \.\.\. \+ x40\)\*\*2"),
            ("A^" * 3000 + "A", "nests 3,000 levels deep.* the limit is 1,000"),
            ("A + " * 1001 + "B", "nests 1,001 levels deep.* the limit is 1,000"),
            ("(" * 200 + "A" + ")" * 200, "has 200 parentheses open at once, and the limit is 199"),
            ("(" * 3000 + "A" + ")" * 3000, "has 3,000 parentheses open at once"),
        ):
            for frames in (0, 500):
                with pytest.raises(UnsafeFormulaError, match=told):
                    _at_depth(frames, lambda text=text: validate_formula_is_safe(text, _COLUMNS, **modes))
        validate_formula_is_safe("(" * 199 + "A" + ")" * 199, _COLUMNS, **modes)

    def test_the_cap_on_terms_is_told_at_any_depth(self) -> None:
        runs = pd.DataFrame(np.eye(40), columns=_FORTY).assign(y=1.0)
        for terms in (100, 380, 820):
            formula = "y ~ " + " + ".join(_ALL_PAIRS[:terms])
            for frames in (0, 500, 700):
                for call in (
                    lambda f=formula: lm(f, runs),
                    lambda f=formula: check_term_count(f),
                    lambda f=formula: analyze_experiment(runs, response_column="y", model=f),
                ):
                    with pytest.raises(ValueError, match=rf"expanded to {terms + 1} terms; .*max_formula_terms=100"):
                        _at_depth(frames, call)

    def test_the_cap_is_told_where_pythons_parser_runs_out_of_stack(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """As Python 3.11's does, on 820 terms from 700 frames deep; the parser of 3.13 does not use that stack."""

        def runs_out(formula: str) -> None:
            raise CallTooDeepError("This call is too deep")

        monkeypatch.setattr("process_improve.experiments._formula._parsed_formula", runs_out)
        with pytest.raises(ValueError, match="expanded to 381 terms"):
            check_term_count("y ~ " + " + ".join(_ALL_PAIRS[:380]))
        for within_the_cap in ("y ~ A + B", "y ~ A + 0B"):
            with pytest.raises(CallTooDeepError):
                check_term_count(within_the_cap)

    def test_ninety_nine_terms_fit_from_a_caller_seven_hundred_frames_deep(self) -> None:
        runs = pd.DataFrame(np.random.default_rng(0).choice([-1.0, 1.0], (120, 40)), columns=_FORTY)
        runs["y"] = 3 * runs["x0"]
        used = len(inspect.stack(0))
        formula = "y ~ " + " + ".join(_ALL_PAIRS[:99])
        assert _at_depth(700 - used, lambda: lm(formula, runs))._OLS.params["x0"] == pytest.approx(3)

    @pytest.mark.slow
    @pytest.mark.filterwarnings("ignore")
    def test_a_sum_within_the_limits_fits_or_is_told_that_the_call_is_too_deep(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Never that the text is at fault, which fits elsewhere, and never a RecursionError."""
        monkeypatch.setitem(settings._cache, "max_formula_terms", 2000)
        runs = pd.DataFrame(np.random.default_rng(0).choice([-1.0, 1.0], (60, 40)), columns=_FORTY)
        runs["y"] = 3 * runs["x0"]
        fits = {}
        for terms, frames in itertools.product((200, 240, 380, 450, 475), (0, 200, 500, 700)):
            formula = "y ~ " + " + ".join(_ALL_PAIRS[:terms])
            try:
                _at_depth(frames, lambda formula=formula: lm(formula, runs, alias_threshold=None))
                fits[terms, frames] = True
            except UnsafeFormulaError as error:
                fits[terms, frames] = False
                told = re.search(
                    r"too deep to read the text, which is itself within the limits. The call is ([\d,]+) frames deep, "
                    r"reading the text needs about ([\d,]+) more, .* leaves ([\d,]+)\. Call from a shallower stack, or "
                    r"write .*\(x1 \+ \.\.\. \+ x40\)\*\*2",
                    str(error),
                )
                used, needed, free = (int(number.replace(",", "")) for number in told.groups())
                assert used >= frames
                assert needed > free
        assert all(fits[terms, 0] for terms in (200, 240, 380))
        assert fits[200, 200]
        assert not any(fits[terms, 700] for terms in (200, 240, 380, 450, 475))

    def test_a_text_that_needs_more_than_the_whole_limit_is_not_sent_to_a_shallower_call(self) -> None:
        """A sum of 600 terms needs some 1,240 frames of the 1,000 that Python has: no caller is shallow enough."""
        runs = pd.DataFrame({"A": [-1.0, 1.0, -1.0, 1.0], "B": [-1.0, -1.0, 1.0, 1.0], "y": [1.0, 2.0, 3.0, 5.0]})
        told = r"within the limits, but reading it needs about 1,2\d\d frames, .* is 1,000: no call is shallow enough"
        with pytest.raises(CallTooDeepError, match=told) as refused:
            lm("y ~ " + "A + " * 600 + "B", runs)
        assert "shallower" not in str(refused.value)
        assert "(x1 + ... + x40)**2" in str(refused.value)

    @pytest.mark.parametrize("error", [ValueError, UnsafeFormulaError])
    @pytest.mark.parametrize(
        ("text", "ran_out", "told"),
        [
            ("A + B", RecursionError, "call is too deep"),
            ("A" + "+B" * 1200, RecursionError, "nests 1,200 levels"),
            ("A + B", MemoryError, "too deep for Python's parser"),
        ],
        ids=["the call is deep", "the text is deep", "the parser gives up"],
    )
    def test_the_walk_of_a_deep_expression_that_runs_out_of_stack(
        self, error: type[Exception], text: str, ran_out: type[BaseException], told: str
    ) -> None:
        """What recurses without being measured first says the same: the call is too deep, and not the text."""
        with pytest.raises(error, match=told), refuse_unreadable(text, error):
            raise ran_out

    @pytest.mark.parametrize(
        ("text", "parentheses", "levels"),
        [
            ("A", 0, 0),
            ("A + B - C", 0, 2),
            ("A + B:C + D", 0, 3),
            ("A*B:C", 0, 2),
            ("(A + B)**2", 1, 3),
            ("I(A, (B + C))", 2, 4),
            ("C(d, Treatment('((((+')) + A", 2, 4),
            ("((A", 2, 2),
            ("A))", 0, 0),
            ("not not A", 0, 2),
        ],
    )
    def test_nesting(self, text: str, parentheses: int, levels: int) -> None:
        assert nesting(text) == (parentheses, levels)

    @given(st.integers(0, 2**32 - 1))
    def test_the_terms_are_counted_as_patsy_lists_them(self, seed: int) -> None:
        rng = np.random.default_rng(seed)

        def part(depth: int) -> str:
            if depth == 0 or rng.random() < 0.2:
                return str(rng.choice(["A", "B", "C", "D", "1", "0", "I(A ** 2)"]))
            operator = str(rng.choice(["+", "+", "-", "*", ":", "/", "**", "sign"]))
            if operator == "**":
                return f"({part(depth - 1)})**{rng.integers(1, 4)}"
            if operator == "sign":
                return f"({rng.choice(['+', '-'])}{part(depth - 1)})"
            return f"({part(depth - 1)} {operator} {part(depth - 1)})"

        formula = f"y ~ {part(3)}"
        try:
            listed = len(ModelDesc.from_formula(formula).rhs_termlist)
        except PatsyError:  # an intercept that is crossed
            return
        assert _count_terms(parse_formula(formula).args[-1]) == listed

    @pytest.mark.slow
    def test_every_interaction_of_forty_factors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Written ``(x0 + ...)**2`` it fits. Written out, its 820 terms need more stack than Python gives a call."""
        monkeypatch.setitem(settings._cache, "max_formula_terms", 1000)
        runs = pd.DataFrame(np.random.default_rng(0).choice([-1.0, 1.0], (900, 40)), columns=_FORTY)
        runs["y"] = 3 * runs["x0"] - 2 * runs["x3"] * runs["x39"]
        fitted = lm(f"y ~ ({' + '.join(_FORTY)})**2", runs)._OLS.params
        assert len(fitted) == 821
        assert (fitted["x0"], fitted["x3:x39"]) == pytest.approx((3, -2))
        with pytest.raises(UnsafeFormulaError, match=r"no call is shallow enough.* \(x1 \+ \.\.\. \+ x40\)\*\*2"):
            lm(f"y ~ {' + '.join(_ALL_PAIRS)}", runs)

    def test_a_text_that_is_no_string(self) -> None:
        """Every function that takes a formula refuses it alike; some gave a bare TypeError or AttributeError."""
        runs = pd.DataFrame({"A": [1.0, 2, 3, 4], "B": [1.0, 2, 1, 2], "y": [1.0, 2, 2, 5]})
        for call in (
            lambda: lm(5, runs),
            lambda: analyze_experiment(runs, response_column="y", model=5),
            lambda: evaluate_design(runs[["A", "B"]], model=5),
            lambda: robust_fit(runs, "y", 5),
            lambda: augment_design(runs[["A", "B"]] - 2, "add_runs_optimal", target_model=5, n_additional_runs=2),
            lambda: tukey_nonadditivity(runs, 5),
            lambda: fit_across_blocks(runs, ["y"], {"a": 5}, block="B"),
            lambda: least_squares_means(runs, 5, "A"),
            lambda: variance_components(runs, 5, ["B"]),
            lambda: multistratum_anova(runs, 5, "B"),
            lambda: ASCA(model=5).fit(runs[["y"]], runs[["A", "B"]]),
            lambda: group_test(lm("y ~ A", runs), [5]),
        ):
            with pytest.raises(UnsafeFormulaError, match="must be a string, got int"):
                call()


def _as_text(result: object) -> str:
    """Write a tool's result as text to compare: numbers to eight digits, the formula as given left out."""
    text = re.sub(r'"model": "[^"]*"', "", json.dumps(result, default=str))
    return re.sub(r"-?\d+\.\d+(?:e[-+]\d+)?", lambda found: f"{float(found.group()):.8g}", text)


class TestRunsLeftOut:
    """INF-28: a run a term has no value at was left out of the fit without notice."""

    RUNS = pd.DataFrame({"A": [1, 1, 1, 2, 2, 2, 3, 3, 3], "B": [1, 2, 3] * 3, "y": np.arange(9.0) ** 2})

    @pytest.mark.parametrize("term", ["np.log(A - 1.5)", "np.sqrt(A - 2)", "I((A - 2) ** 0.5)"])
    def test_a_warning_names_the_term_and_the_runs(self, term: str) -> None:
        told = rf"^3 run\(s\), labelled \[0, 1, 2\], were left out of the fit: {re.escape(term)} has no value there"
        with pytest.warns(UserWarning, match=told), np.errstate(invalid="ignore"):
            assert lm(f"y ~ {term} + B", self.RUNS)._OLS.nobs == 6
        output = execute_tool_call(
            "analyze_experiment",
            {
                "design_matrix": self.RUNS.to_dict("records"),
                "response_column": "y",
                "model": f"y ~ {term} + B",
                "analysis_type": "coefficients",
            },
        )
        assert output["model_summary"]["n_obs"] == 6
        assert any(re.match(told, record["message"]) for record in output["library_warnings"])

    def test_a_transformed_response_with_no_value(self) -> None:
        with (
            pytest.warns(UserWarning, match=r"1 run\(s\), labelled \[0\].*np.log\(y - 0.5\) has no value there"),
            np.errstate(invalid="ignore"),
        ):
            lm("np.log(y - 0.5) ~ A", self.RUNS)

    def test_a_term_with_no_value_at_any_run_is_refused(self) -> None:
        for fit in (
            lambda: lm("np.log(1.5 - y) ~ np.log(A - 1.5)", self.RUNS),  # each side has values, never at one run
            lambda: lm("y ~ np.log(A - 5) + B", self.RUNS),
            lambda: analyze_experiment(self.RUNS, response_column="y", model="np.log(A - 5) + B"),
        ):
            with pytest.raises(ValueError, match=r"No run has a value for every term .*np.log\(A - [15.]+\)"):
                fit()

    def test_the_runs_that_either_side_leaves_out_are_counted_once(self) -> None:
        told = r"^4 run\(s\), labelled \[0, 1, 2, 3\].*: np.log\(y - 9.5\) or np.log\(A - 1.5\) has no value there"
        with pytest.warns(UserWarning, match=told) as caught, np.errstate(invalid="ignore"):
            assert lm("np.log(y - 9.5) ~ np.log(A - 1.5)", self.RUNS)._OLS.nobs == 5
        assert sum("left out" in str(w.message) for w in caught) == 1

    def test_a_run_with_a_missing_value_is_counted(self) -> None:
        runs = self.RUNS.assign(y=self.RUNS["y"].where(self.RUNS.index != 4))
        output = execute_tool_call(
            "fit_linear_model",
            {"formula": "y ~ A + B", "data": runs.astype(object).where(runs.notna(), None).to_dict("records")},
        )
        assert [r["message"][:8] for r in output["library_warnings"]] == ["1 run(s)"]


class TestValidateFormulaAllowTransforms:
    """SEC-14: ``allow_transforms`` permits I()/Q() of column arithmetic only."""

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ A + I(A ** 2)",
            "y ~ I(1 / A)",
            "(A + B) ** 2 + I(A ** 2) + I(B ** 2)",  # the 'quadratic' shorthand RHS
            "y ~ Q(A) + B",
            "y ~ A*B*C",  # plain Wilkinson still fine
        ],
    )
    def test_transforms_pass(self, formula: str) -> None:
        validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True)

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ A + np.log(A)",  # numpy is off in this mode
            "y ~ I(__import__('os').system('id'))",
            "y ~ I(os.system(A))",  # attribute call on a non-np name
            "y ~ I('x')",  # string literal argument
            "y ~ I(A); import os",  # statement injection
            "y ~ open(A)",  # disallowed call
            "y ~ A + Z",  # unknown column
        ],
    )
    def test_unsafe_transforms_rejected(self, formula: str) -> None:
        with pytest.raises(UnsafeFormulaError):
            validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True)


class TestValidateFormulaAllowNumpy:
    """SEC-14: ``allow_numpy`` permits a curated allowlist of np.<func> calls."""

    @pytest.mark.parametrize(
        "formula",
        [
            "np.log10(y) ~ C",  # transform on the response (LHS) side
            "y ~ d + I(np.power(d, 2))",
            "y ~ d + I(1 / np.sqrt(d))",
            "y ~ np.log(A) + np.exp(B)",
        ],
    )
    def test_numpy_transforms_pass(self, formula: str) -> None:
        validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True, allow_numpy=True)

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ np.load(A)",  # not in the curated allowlist (deserializes pickles)
            "y ~ np.fromfile(A)",
            "y ~ np.__class__",  # dunder via attribute
            "y ~ os.system(A)",  # non-np module
            "y ~ np.log('A')",  # string literal argument
            "y ~ np.sqrt(A, A)",  # a ufunc's second argument is where it writes its result
            "y ~ np.log()",
            "y ~ np.power(A)",
        ],
    )
    def test_unsafe_numpy_rejected(self, formula: str) -> None:
        with pytest.raises(UnsafeFormulaError):
            validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True, allow_numpy=True)

    def test_too_many_tildes_rejected(self) -> None:
        with pytest.raises(UnsafeFormulaError, match="at most one"):
            validate_formula_is_safe("y ~ A ~ B", _COLUMNS, allow_transforms=True)


class TestValidateIdentifierIsSafe:
    """SEC-14: column / response names must be plain identifiers."""

    @pytest.mark.parametrize("name", ["A", "foo_1", "Temperature", "_x"])
    def test_valid_identifiers_pass(self, name: str) -> None:
        validate_identifier_is_safe(name)

    @pytest.mark.parametrize(
        "name",
        [
            "A); import os; (",
            "__import__",
            "1bad",
            "a b",
            "np.x",
            "A-B",
        ],
    )
    def test_unsafe_identifiers_rejected(self, name: str) -> None:
        with pytest.raises(UnsafeFormulaError):
            validate_identifier_is_safe(name)

    def test_non_string_rejected(self) -> None:
        with pytest.raises(UnsafeFormulaError, match="must be a string"):
            validate_identifier_is_safe(123)  # type: ignore[arg-type]

    def test_refusal_suggests_a_name(self) -> None:
        with pytest.raises(UnsafeFormulaError, match=r"Try 'Water_pct'\.$"):
            validate_identifier_is_safe("Water %")


class TestSuggestIdentifier:
    """A refused name comes with a name close to it that the guard and Python both accept."""

    @pytest.mark.parametrize(
        ("name", "suggestion"),
        [
            ("Water %", "Water_pct"),
            ("Yield (%)", "Yield_pct"),
            ("Temp (°C)", "Temp_deg_C"),
            ("Run #", "Run_num"),
            ("Conc. [g/L]", "Conc_g_L"),
            ("2nd stage", "x2nd_stage"),
            ("  Yield  ", "Yield"),
            ("a__b", "a_b"),
            ("__import__", "import_"),
            ("lambda", "lambda_"),
            ("Été", "xÉté"),
            ("x²", "x"),
            ("", "x"),
            (0, "x0"),
        ],
    )
    def test_suggestion(self, name: object, suggestion: str) -> None:
        assert suggest_identifier(name) == suggestion

    @given(st.text())
    def test_every_suggestion_is_accepted(self, name: str) -> None:
        suggestion = suggest_identifier(name)
        validate_identifier_is_safe(suggestion)
        assert suggestion.isidentifier()
        assert not keyword.iskeyword(suggestion)


class TestValidateIdentifiersAreSafe:
    """Every refused name is in one error, with a rename map whose names are all distinct."""

    def test_safe_names_pass(self) -> None:
        validate_identifiers_are_safe(["A", "Temp_2", "_x"])

    def test_every_refused_name_in_one_error(self) -> None:
        with pytest.raises(UnsafeFormulaError, match=re.escape("{'Water %': 'Water_pct', 'Temp (°C)': 'Temp_deg_C'}")):
            validate_identifiers_are_safe(["Water %", "A", "Temp (°C)"])

    def test_suggestions_do_not_take_a_name_already_used(self) -> None:
        """'Water %' and 'Water (%)' both suggest 'Water_pct', which a third column already is."""
        renames = "{'Water %': 'Water_pct_2', 'Water (%)': 'Water_pct_3'}"
        with pytest.raises(UnsafeFormulaError, match=re.escape(renames)):
            validate_identifiers_are_safe(["Water %", "Water (%)", "Water_pct"])


class TestColumnNamedLikeACall:
    """Patsy finds a column before its own function of the same name, so the formula would call the column."""

    @pytest.mark.parametrize(
        ("formula", "columns", "renames"),
        [
            pytest.param("y ~ (I + P) ** 2 + I(I ** 2) + I(P ** 2)", ["y", "I", "P"], {"I": "I_"}, id="I-squares"),
            pytest.param("y ~ A + I(P ** 2)", ["y", "A", "P", "I", "I_"], {"I": "I_2"}, id="I_-already-a-column"),
            pytest.param("y ~ C(A, Sum)", ["y", "A", "C"], {"C": "C_"}, id="C-contrast"),
            pytest.param("y ~ C(A, Sum)", ["y", "A", "Sum"], {"Sum": "Sum_"}, id="Sum-contrast"),
            pytest.param("y ~ np.log(A)", ["y", "A", "np"], {"np": "np_"}, id="np-module"),
        ],
    )
    def test_column_named_like_a_call_is_refused(self, formula: str, columns: list[str], renames: dict) -> None:
        with pytest.raises(UnsafeFormulaError, match=re.escape(f".rename(columns={renames!r})")):
            validate_formula_is_safe(formula, columns, allow_transforms=True, allow_numpy=True)

    @pytest.mark.parametrize(
        ("formula", "columns"),
        [
            pytest.param("y ~ I + P + I:P", ["y", "I", "P"], id="I-named-not-called"),
            pytest.param("y ~ C(Sum)", ["y", "Sum"], id="Sum-is-the-data-C-codes"),
            pytest.param("y ~ A + B + C", ["y", "A", "B", "C"], id="C-named-not-called"),
        ],
    )
    def test_column_the_formula_only_names_is_accepted(self, formula: str, columns: list[str]) -> None:
        validate_formula_is_safe(formula, columns, allow_transforms=True)


class TestStandInNames:
    """A column named like a function the formula calls is fitted under a stand-in, and reported as itself (#986)."""

    @pytest.mark.parametrize(
        ("formula", "columns", "fitted"),
        [
            pytest.param(
                "y ~ (I + P) ** 2 + I(I ** 2) + I(P ** 2)",
                ["y", "I", "P"],
                "y ~ (I_ + P) ** 2 + I(I_ ** 2) + I(P ** 2)",
                id="I-squares",
            ),
            pytest.param(
                "y ~ A + I(P ** 2)", ["y", "A", "P", "I", "I_"], "y ~ A + I(P ** 2)", id="I_-already-a-column"
            ),
            pytest.param("C(C, Sum) + C(B, Sum)", ["B", "C"], "C(C_, Sum) + C(B, Sum)", id="C-contrast"),
            pytest.param("y ~ C(A, Sum) + Sum", ["y", "A", "Sum"], "y ~ C(A, Sum) + Sum_", id="Sum-contrast"),
            pytest.param("y ~ np.log(np)", ["y", "np"], "y ~ np.log(np_)", id="np-module"),
            pytest.param("I ~ A + I(A ** 2)", ["I", "A"], "I_ ~ A + I(A ** 2)", id="I-response"),
            pytest.param(
                "y ~ (I:P +\n  I(I ** 2))", ["y", "I", "P"], "y ~ (I_:P +\n  I(I_ ** 2))", id="over-two-lines"
            ),
            pytest.param("y ~ I + P + I:P", ["y", "I", "P"], "y ~ I + P + I:P", id="I-named-not-called"),
            pytest.param(
                "y ~ C(A, Treatment('I')) + I(I ** 2)",
                ["y", "A", "I"],
                "y ~ C(A, Treatment('I')) + I(I_ ** 2)",
                id="a-level-I-is-not-the-column",
            ),
        ],
    )
    def test_the_formula_is_written_with_each_hidden_column_under_its_stand_in(
        self, formula: str, columns: list[str], fitted: str
    ) -> None:
        stand_ins = stand_ins_for(formula, columns)
        assert with_stand_ins(formula, stand_ins) == fitted
        assert real_names(fitted, stand_ins) == formula
        validate_formula_is_safe(
            fitted, [stand_ins.get(c, c) for c in columns], allow_transforms=True, allow_numpy=True
        )

    def test_a_formula_that_does_not_parse_has_no_stand_ins(self) -> None:
        assert stand_ins_for("y ~ I(I ** 2) +", ["y", "I"]) == {}
        assert stand_ins_for(["y ~ I(I ** 2)"], ["y", "I"]) == {}  # type: ignore[arg-type]
        # A side that does not parse is left as written; the one that does still takes the stand-in.
        assert with_stand_ins("y ~ I(I ** 2) +", {"I": "I_"}) == "y ~ I(I ** 2) +"
        assert with_stand_ins("I + ~ I(I ** 2)", {"I": "I_"}) == "I + ~ I(I_ ** 2)"

    def test_the_results_are_read_under_the_real_names(self) -> None:
        """A column named ``I_`` keeps its name beside a column ``I`` fitted as ``I_2``, as does a level ``I_2``."""
        results = {"I_2": ["I(I_2 ** 2)", ("I_2:I_", "I_"), "P[T.I_2]", 1.5], "note": "I_2 is I_"}
        assert real_names(results, {"I": "I_2"}) == {
            "I": ["I(I ** 2)", ("I:I_", "I_"), "P[T.I_2]", 1.5],
            "note": "I is I_",
        }


class TestLinearModelOfAFactorNamedLikeAFunction:
    """``lm`` fits a factor named I in a model with squares, and names every term with I (#986)."""

    @staticmethod
    def _fit(name: str) -> Model:
        axial = 2**0.5
        x = np.array([-1, 1, -1, 1, 0, 0, 0, -axial, axial, 0, 0])
        z = np.array([-1, -1, 1, 1, 0, 0, 0, 0, 0, -axial, axial])
        noise = np.random.default_rng(0).normal(0, 0.1, len(x))
        data = pd.DataFrame({name: x, "P": z, "y": 5 + x - x**2 + z + noise})
        return lm(f"y ~ {name} * P + I({name} ** 2)", data)

    def test_the_fit_is_that_of_the_same_factor_named_otherwise(self) -> None:
        named_i, named_x = self._fit("I"), self._fit("X")
        expected = named_x.get_parameters(drop_intercept=False).rename(lambda term: term.replace("X", "I"))
        pd.testing.assert_series_equal(named_i.get_parameters(drop_intercept=False), expected)
        assert named_i.get_factor_names(1) == ["I", "P", "I(I ** 2)"]
        assert predict(named_i, I=0.5, P=0.1).iloc[0] == pytest.approx(predict(named_x, X=0.5, P=0.1).iloc[0])
        assert "I(I ** 2)" in str(summary(named_i, show=False))
        assert "I_" not in str(summary(named_i, show=False))

    def test_aliases_are_named_with_the_real_name(self) -> None:
        """Two runs at I = P alias I with P; the alias reads I, not the stand-in."""
        data = pd.DataFrame({"I": [-1.0, 1.0, -1.0, 1.0, 0.0], "y": [1.0, 3.0, 1.2, 2.9, 2.5]})
        data["P"] = data["I"]
        fitted = lm("y ~ I + P + I(I ** 2)", data)
        assert fitted.aliasing == {("I",): [["+", "P"]], ("P",): [["+", "I"]]}
        assert list(fitted.get_parameters().index) == ["I", "I(I ** 2)"]


class TestCategoricalContrasts:
    """Patsy categorical-contrast helpers (C, Treatment, Sum, ...) are allowed."""

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ C(A)",
            "y ~ C(A, Sum)",
            "y ~ C(A, Treatment)",
            "y ~ C(A, Treatment(reference=0))",
            "y ~ C(A, Diff) + C(B, Helmert)",
            "y ~ B + C(A) + C(A):B",
            "y ~ C(A, Poly)",
        ],
    )
    def test_categorical_contrasts_allowed(self, formula: str) -> None:
        validate_formula_is_safe(formula, _CATEGORICAL_COLUMNS, allow_transforms=True)

    @pytest.mark.parametrize(
        "formula",
        [
            "y ~ C(A, os.system)",  # contrast arg is not a helper/literal/column
            "y ~ C(A, evil())",  # nested non-contrast call
            "y ~ Contrast(A)",  # not an allowlisted contrast helper
            "y ~ C(A, __import__)",  # dunder name as contrast
        ],
    )
    def test_unsafe_categorical_calls_rejected(self, formula: str) -> None:
        with pytest.raises(UnsafeFormulaError):
            validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True, allow_numpy=True)

    @pytest.mark.parametrize(
        "formula",
        [
            pytest.param("y ~ C(A, Treatment('lo'))", id="positional-string-reference-level"),
            pytest.param("y ~ C(A, levels=['lo', 'hi'])", id="keyword-list-of-levels"),
        ],
    )
    def test_literal_contrast_arguments_allowed(self, formula: str) -> None:
        """A reference level or level list given as literals is a legitimate contrast specification."""
        validate_formula_is_safe(formula, _CATEGORICAL_COLUMNS, allow_transforms=True, allow_numpy=True)


_BLOCKED = pd.DataFrame({"Block": [1, 1, 2, 2] * 2, "A": [-1.0, 1.0] * 4, "y": [1.0, 2.1, 3.0, 4.2] * 2})
_TWO_WAY = pd.DataFrame({"block": np.repeat([1, 2, 3], 3), "treatment": np.tile([1, 2, 3], 3)})
_TWO_WAY["y"] = 5.0 + _TWO_WAY.block + 2.0 * _TWO_WAY.treatment + np.linspace(-0.1, 0.1, 9)


class TestContrastLevels:
    """A contrast's level is checked against its column's levels before patsy reads it (follow-up to #1043)."""

    @pytest.mark.parametrize(
        "formula",
        [
            pytest.param("y ~ C(Block, Treatment(2))", id="a-level"),
            pytest.param("y ~ C(Block, Treatment(reference=1))", id="a-level-by-keyword"),
            pytest.param("y ~ C(Block, Treatment(0))", id="an-integer-patsy-reads-as-a-position"),
            pytest.param("y ~ C(Block, Sum(-1))", id="a-negative-position"),
            pytest.param("y ~ C(A, Treatment(-1))", id="a-negative-level"),
            pytest.param("y ~ C(Block, Sum) + C(Block, Treatment())", id="no-level"),
            pytest.param("y ~ C(Block, Treatment(3), levels=[1, 2, 3])", id="the-levels-given"),
            pytest.param("y ~ C(Block, Treatment(A))", id="not-a-literal"),  # validate_formula_is_safe refuses it
        ],
    )
    def test_a_level_patsy_can_read_passes(self, formula: str) -> None:
        validate_contrast_levels(formula, _BLOCKED)

    def test_an_integer_whose_position_is_the_label_spelled_the_same_passes(self) -> None:
        labels = _BLOCKED.assign(Block=(_BLOCKED.Block - 1).astype(str))  # '0' and '1': position 1 is '1'
        validate_contrast_levels("y ~ C(Block, Treatment(1))", labels)

    def test_an_integer_patsy_would_read_as_another_labels_position_is_refused(self) -> None:
        # #1094: of the labels '1' and '2', patsy reads Treatment(1) as the position of '2'.
        message = (
            "C(Block, Treatment(1)) asks for the level 1, which column 'Block' does not have: its levels are "
            "['1', '2']; patsy would read 1 as a position, the level '2'. Write the level as the column holds it, "
            "as in C(Block, Treatment('1'))."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            validate_contrast_levels("y ~ C(Block, Treatment(1))", _BLOCKED.astype({"Block": str}))

    @pytest.mark.parametrize(
        ("formula", "message"),
        [
            pytest.param(
                "y ~ A + C(Block, Treatment('1'))",
                "C(Block, Treatment('1')) asks for the level '1', which column 'Block' does not have: its levels "
                "are [1, 2]. Write the level as the column holds it, as in C(Block, Treatment(1)).",
                id="a-string-on-integer-levels",
            ),
            pytest.param(
                "y ~ C(Block, contrast=Sum(omit='2'))",
                "C(Block, contrast=Sum(omit='2')) asks for the level '2', which column 'Block' does not have: its "
                "levels are [1, 2]. Write the level as the column holds it, as in C(Block, Sum(2)).",
                id="the-omitted-level-by-keyword",
            ),
            pytest.param(
                "y ~ C(Block, Treatment(3))",
                "C(Block, Treatment(3)) asks for the level 3, which column 'Block' does not have: its levels "
                "are [1, 2]. Write the level as the column holds it, as in C(Block, Treatment(1)).",
                id="an-integer-past-the-last-position",
            ),
        ],
    )
    def test_a_level_the_column_does_not_have_is_named_with_the_levels(self, formula: str, message: str) -> None:
        with pytest.raises(ValueError, match=re.escape(message)):
            validate_contrast_levels(formula, _BLOCKED)

    @pytest.mark.parametrize(
        "fit",
        [
            pytest.param(lambda: lm("y ~ A + C(Block, Treatment('1'))", _BLOCKED), id="lm"),
            pytest.param(
                lambda: tukey_nonadditivity(_TWO_WAY, "y ~ C(block, Treatment('1')) + C(treatment)"),
                id="tukey_nonadditivity",
            ),
            pytest.param(
                lambda: evaluate_design(_BLOCKED[["A", "Block"]], "A + C(Block, Treatment(3))"), id="evaluate_design"
            ),
            pytest.param(
                lambda: augment_design(
                    _BLOCKED[["A", "Block"]],
                    "add_runs_optimal",
                    target_model="A + C(Block, Treatment('1'))",
                    n_additional_runs=2,
                    factor_names=["A", "Block"],
                ),
                id="augment_design",
            ),
            pytest.param(
                lambda: ASCA(model="C(block, Treatment('1')) + C(treatment, Sum)").fit(
                    _TWO_WAY[["y"]], design=_TWO_WAY[["block", "treatment"]]
                ),
                id="ASCA",
            ),
        ],
    )
    def test_every_entry_point_names_the_levels(self, fit: Callable[[], object]) -> None:
        with pytest.raises(ValueError, match=r"which column '[Bb]lock' does not have: its levels are"):
            fit()


_TWELVE_BLOCKS = pd.DataFrame(
    np.tile([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], (12, 1)), columns=["A", "B"]
)
_TWELVE_BLOCKS["Block"] = np.repeat(np.arange(1, 13), 4)


class TestBlocksInNumericOrder:
    """Numbered blocks are coded in numeric order, block 10 after block 9, not after block 1 (#1129)."""

    def test_evaluate_design_codes_the_blocks_in_numeric_order(self) -> None:
        vif = evaluate_design(_TWELVE_BLOCKS, "A + B + Block", metric="vif")["vif"]
        assert [name for name in vif if name.startswith("Block")] == [f"Block[S.{k}]" for k in range(1, 12)]

    def test_evaluate_design_reads_a_block_number_in_a_contrast_as_that_block(self) -> None:
        vif = evaluate_design(_TWELVE_BLOCKS, "A + B + C(Block, Treatment(1))", metric="vif")["vif"]
        assert [name for name in vif if name.startswith("C(")] == [
            f"C(Block, Treatment(1))[T.{k}]" for k in range(2, 13)
        ]

    def test_a_block_named_as_text_still_reads_with_a_deprecation_warning(self) -> None:
        metrics = ["d_efficiency", "a_optimality", "vif"]
        with pytest.warns(DeprecationWarning, match="deprecated since 2.5.0") as caught:
            old = evaluate_design(_TWELVE_BLOCKS, "A + B + C(Block, Treatment('1'))", metric=metrics)
        (warning,) = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert str(warning.message) == (
            "process_improve.experiments.evaluate_design(model=...C(Block,Treatment('1'))...) is deprecated since "
            "2.5.0 and will be removed in 3.0; use C(Block, Treatment(1)) instead: the blocks are read as numbers."
        )
        assert warning.filename == __file__
        new = evaluate_design(_TWELVE_BLOCKS, "A + B + C(Block, Treatment(1))", metric=metrics)
        assert old["d_efficiency"] == new["d_efficiency"]
        assert old["a_optimality"] == new["a_optimality"]
        assert old["vif"] == {name.replace("(1)", "('1')"): value for name, value in new["vif"].items()}

    def test_a_block_named_as_text_on_up_to_nine_blocks_gives_the_numbers_it_gave(self) -> None:
        """Text and numeric order agree up to block 9, so the old spelling's results do not change there."""
        four = _TWELVE_BLOCKS[_TWELVE_BLOCKS.Block <= 4]
        with pytest.warns(DeprecationWarning, match="deprecated since 2.5.0"):
            old = evaluate_design(
                four, "A + B + C(Block, Treatment('1'))", metric=["vif", "a_optimality", "d_efficiency"]
            )
        block = "C(Block, Treatment('1'))"
        assert old["vif"] == pytest.approx(
            {f"{block}[T.2]": 1.5, f"{block}[T.3]": 1.5, f"{block}[T.4]": 1.5, "A": 1, "B": 1}
        )
        assert old["a_optimality"] == pytest.approx(1.875, rel=1e-12)  # as 2.4.0 gave them
        assert old["d_efficiency"] == pytest.approx(39.685026299204985, rel=1e-12)

    def test_analyze_experiment_codes_the_blocks_in_numeric_order(self) -> None:
        # Block k adds k to the response; the A:B pattern is noise that none of the terms can take up.
        runs = _TWELVE_BLOCKS.assign(
            y=_TWELVE_BLOCKS.A + _TWELVE_BLOCKS.Block + np.tile([0.01, -0.01, -0.01, 0.01], 12)
        )
        result = analyze_experiment(
            runs,
            response_column="y",
            model="main_effects",
            analysis_type=["coefficients", "prediction"],
            new_points=pd.DataFrame({"A": [1.0], "B": [0.0], "Block": [10]}),
        )
        blocks = {row["term"]: row["coefficient"] for row in result["coefficients"] if row["term"].startswith("Block")}
        assert blocks == pytest.approx({f"Block{k}": k - 6.5 for k in range(1, 12)})  # Block10 was block 6
        assert result["predictions"][0]["predicted"] == pytest.approx(11.0)


class TestValidateFormulaRejectionMessages:
    """Each construct the AST check refuses is named in the error, so a caller knows what to change."""

    @pytest.mark.parametrize(
        ("formula", "message"),
        [
            pytest.param("y ~ A % B", "operator Mod is not allowed in a formula.", id="modulo-operator"),
            pytest.param("y ~ not A", "unary operator Not is not allowed in a formula.", id="unary-not"),
            pytest.param("y ~ I(A, x=1)", "keyword arguments are not allowed in a formula call.", id="transform-kwarg"),
            pytest.param("y ~ I(*A)", "starred arguments are not allowed in a formula call.", id="transform-starred"),
            pytest.param("y ~ C(*A)", "starred arguments are not allowed in a formula call.", id="contrast-starred"),
            pytest.param("y ~ C(A, **B)", "**kwargs are not allowed in a formula call.", id="contrast-double-star"),
            pytest.param(
                "y ~ C(A, Treatment(reference=B))",
                "categorical-contrast arguments must be column names, contrast helpers, or literals.",
                id="contrast-keyword-names-a-column",
            ),
            pytest.param(
                "y ~ C(A, levels=[True])",
                "categorical-contrast arguments must be column names, contrast helpers, or literals.",
                id="contrast-boolean-level",
            ),
        ],
    )
    def test_rejected_construct_is_named(self, formula: str, message: str) -> None:
        """The error message names the refused construct exactly."""
        with pytest.raises(UnsafeFormulaError, match=f"^{re.escape(message)}$"):
            validate_formula_is_safe(formula, _COLUMNS, allow_transforms=True, allow_numpy=True)
