"""What the page tells a reader whose request it refuses.

Every refusal is a sentence the page shows as it is, so it must say what is wrong in the
reader's terms: which factor, which value, what to do instead. ``REFUSALS`` asks for each one
the way a reader (or a workbook) could, and the last test reads ``web/bootstrap.py`` for every
message it can refuse with, so a new refusal cannot ship without a case here.
"""

from __future__ import annotations

import ast
import base64
import io
import json
import re
import zipfile
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from tests.web._support import FACTORS, WEB, edit_workbook, factors_named, fill_workbook, quadratic, workbook_of

if TYPE_CHECKING:
    from collections.abc import Callable

#: The worked example, as the page holds it, for the cases that send runs back.
Example = dict[str, Any]


def _make(**change: object) -> Callable[[Example], dict]:
    """Build a design request: the worked example's Box-Behnken design, changed."""
    return lambda _: {"design_type": "box_behnken", "factors": FACTORS, **change}


def _cube_and_axial() -> dict:
    """Return a study of a cube's corners in one block and the axial runs on its faces in another."""
    corners = [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    faces = [[side if i == j else 0 for i in range(3)] for j in range(3) for side in (-1, 1)]
    runs = [[1 + (i >= 8), *run, None] for i, run in enumerate([*corners, *faces])]
    return {
        "spec": {
            "design_type": "given",
            "factors": factors_named(*"ABC"),
            "response": "y",
            "response_info": {"goal": "maximize"},
            "model": "quadratic",
            "options": {"n_blocks": 2},
        },
        "columns": ["Std order", "Run order", "Block", *"ABC", "y"],
        "rows": [[i, i, *run] for i, run in enumerate(runs, 1)],
        "responses": [50.0 + (3 * i) % 7 for i in range(len(runs))],
    }


def _runs(**change: object) -> Callable[[Example], dict]:
    """Build a request about the runs the page holds, with the simulated results, changed."""
    return lambda ex: {**ex["held"], "responses": ex["simulated"]["responses"], **change}


def _aimed_at(target: object, **change: object) -> Callable[[Example], dict]:
    """Build a request for the settings that give the worked example's response a target, changed."""
    return lambda ex: {**_runs(**change)(ex), "targets": {ex["held"]["spec"]["response"]: target}}


#: The settings the worked example's what-if panel opens at: the center of its ranges.
CENTER = {"T": 175, "P": 2, "F": 15}


def _windowed(window: object, **change: object) -> Callable[[Example], dict]:
    """Build a request for the settings that meet a window on the worked example's response, changed."""
    return lambda ex: {**_runs()(ex), "at": CENTER, **change, "windows": {ex["held"]["spec"]["response"]: window}}


def _zipped(size: int) -> str:
    """Return a zip file of one part of ``size`` zero bytes, in base64: small as sent, whatever it unpacks to."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr("xl/sharedStrings.xml", b"\0" * size)
    return base64.b64encode(held.getvalue()).decode()


def _spec(**change: object) -> Callable[[Example], dict]:
    """Build a request whose design specification, sent back by the page, has been changed."""
    return lambda ex: {**ex["held"], "spec": {**ex["held"]["spec"], **change}}


#: A pass and fail response of 20 units a run, as the response card describes it.
PASSED = {"label": "Passed", "kind": "pass_fail", "trials": 20}


def _orders(ex: Example) -> list[int]:
    """Return the run order of each of the worked example's runs, in the order the page holds them."""
    at = ex["held"]["columns"].index("Run order")
    return [row[at] for row in ex["held"]["rows"]]


def _by_temperature(ex: Example, low: float, middle: float, high: float) -> list[float]:
    """Return a result for each run by its first factor's setting: at its low value, its middle, or its high."""
    at = ex["held"]["columns"].index("T")
    ends = {FACTORS[0]["low"]: low, FACTORS[0]["high"]: high}
    return [ends.get(row[at], middle) for row in ex["held"]["rows"]]


def _measured(ex: Example) -> list[str]:
    """Name the response the worked example measures, as the specification it holds names it."""
    return [ex["held"]["spec"]["response"]]


def _workbook(edit: Callable[[dict], object], **request: object) -> Callable[[Example], dict]:
    """Build an upload of the worked example's workbook, filled in and then changed as a reader could in Excel."""

    def payload(ex: Example) -> dict:
        filled = fill_workbook(ex["workbook"], quadratic)
        return {"xlsx_base64": edit_workbook(filled, edit), **request}

    return payload


def _stored(**change: object) -> Callable[[dict], None]:
    """Change the specification a workbook stores on its hidden sheet."""

    def edit(sheets: dict) -> None:
        stored = json.loads(sheets["_pi_design"]["spec"].iloc[0])
        sheets["_pi_design"]["spec"] = [json.dumps({**stored, **change})]

    return edit


def _blank(rows: int) -> Callable[[dict], None]:
    """Clear the results of the first ``rows`` runs, as runs still to do."""

    def edit(sheets: dict) -> None:
        sheets["Runs"].loc[: rows - 1, "Yield"] = None

    return edit


def _renamed(factors: list[dict]) -> Callable[[Example], dict]:
    """Build a request to rename the factors of the worked example's run sheet, giving them ``factors``."""
    return lambda ex: {"design": ex["held"], "factors": factors}


def _foreign_file(_: Example) -> dict:
    return {"xlsx_base64": base64.b64encode(b"not a workbook").decode()}


def _many(k: int) -> list[dict]:
    """Return ``k`` factors, X1 to Xk, each from 0 to 1."""
    return [{"name": f"X{i + 1}", "low": 0, "high": 1, "units": ""} for i in range(k)]


def _screening(k: int, **request: object) -> dict:
    """Return 16 two-level runs in ``k`` factors as the page holds a screening design, a result each, and more."""
    spec = {"version": 1, "design_type": "plackett_burman", "factors": _many(k), "response": "y"}
    rows = [[run, run, *((run >> j % 4) & 1 for j in range(k)), None] for run in range(16)]
    columns = ["Std order", "Run order", *(f["name"] for f in _many(k)), "y"]
    return {"spec": spec, "columns": columns, "rows": rows, "responses": [float(r % 5) for r in range(16)], **request}


#: A 2^2 factorial in a temperature and a supplier, A or B, as the page holds its runs.
SUPPLIED = {
    "spec": {
        "design_type": "full_factorial",
        "factors": [FACTORS[0], {"name": "S", "low": "A", "high": "B", "units": ""}],
        "response": "y",
        "model": "interactions",
        "options": {},
    },
    "columns": ["Std order", "Run order", "T", "S", "y"],
    "rows": [[1, 1, 150, "A", None], [2, 2, 200, "A", None], [3, 3, 150, "B", None], [4, 4, 200, "B", None]],
    "responses": [10.0, 12.5, 11.0, 14.0],
}


#: A 2^2 factorial in a supplier and a shift, replicated: no factor has a range.
LEVELS_ALONE = {
    "spec": {
        "design_type": "full_factorial",
        "factors": [
            {"name": "S", "low": "A", "high": "B", "units": ""},
            {"name": "Shift", "low": "day", "high": "night", "units": ""},
        ],
        "response": "y",
        "model": "main_effects",
        "options": {},
    },
    "columns": ["Std order", "Run order", "S", "Shift", "y"],
    "rows": [[i + 1, i + 1, "AB"[i % 2], ("day", "night")[i // 2 % 2], None] for i in range(8)],
    "responses": [10.0, 12.5, 11.0, 14.0, 10.4, 12.1, 11.3, 13.6],
}


#: A half fraction in A, B and C (I = ABC), as the page holds runs as given, inside a limit its fold-over breaks: the
#: other half holds the run with every factor low, which the limit rules out.
HALF_FRACTION = {
    "spec": {
        "design_type": "given",
        "factors": factors_named("A", "B", "C"),
        "response": "y",
        "model": "main_effects",
        "options": {},
        "constraints": [{"expression": "A + B + C >= -2"}],
    },
    "columns": ["Std order", "Run order", "A", "B", "C", "y"],
    "rows": [[1, 1, -1, -1, 1, None], [2, 2, 1, -1, -1, None], [3, 3, -1, 1, -1, None], [4, 4, 1, 1, 1, None]],
}

#: Four runs in two whole plots, A set once for each, as the page holds a design with a factor that is hard to change.
SPLIT_PLOT = {
    "spec": {
        "design_type": "d_optimal",
        "factors": factors_named("A", "B"),
        "response": "y",
        "model": "main_effects",
        "options": {"model_type": "main_effects", "budget": 4, "hard_to_change": ["A"]},
    },
    "columns": ["Std order", "Run order", "Whole plot", "A", "B", "y"],
    "rows": [[1, 1, 1, -1, -1, None], [2, 2, 1, -1, 1, None], [3, 3, 2, 1, -1, None], [4, 4, 2, 1, 1, None]],
}


#: Eight runs of the worked example's three factors, each at two settings, for runs given in plots.
EIGHT_RUNS = [[t, c, k] for t in (150, 200) for c, k in ((1, 10), (3, 20), (1, 20), (3, 10))]


def _supplied(**change: object) -> Callable[[Example], dict]:
    """Build a request about the runs of a design with a categorical factor, changed."""
    return lambda _: {**SUPPLIED, **change}


#: A curve each run gives, read at three times.
CURVED = {"label": "Colour", "argument": {"label": "Time", "units": "min", "values": [0, 1, 2]}}


def _curved(held: str = "held", curve: object = CURVED, **change: object) -> Callable[[Example], dict]:
    """Build a request for the curves of the runs of ``held`` (a key of the example), each run with one, changed."""

    def payload(ex: Example) -> dict:
        runs = ex.get(held, SUPPLIED)
        curves = [[0.0, 1.0 + 0.1 * i, 1.5 + 0.02 * i * i] for i in range(len(runs["rows"]))]
        sent = {key: runs[key] for key in ("spec", "columns", "rows")}
        return {**sent, "spec": {**sent["spec"], "curve": curve}, "curves": curves, **change}

    return payload


def _curve_sheet(make: Callable[[pd.DataFrame], pd.DataFrame]) -> Callable[[dict], None]:
    """Describe a curve read at three times in the stored specification, and give the workbook a Curves sheet."""

    def edit(sheets: dict) -> None:
        _stored(curve=CURVED)(sheets)
        sheets["Curves"] = make(sheets["Runs"])

    return edit


def _typed(*limits: str, factors: list[dict] = FACTORS, **change: object) -> Callable[[Example], dict]:
    """Build the request the limits panel sends as the reader types: the brief's factors, and these limits."""
    return lambda _: {"factors": factors, "constraints": [{"expression": text} for text in limits], **change}


def _limited(design_type: str, *limits: str) -> Callable[[Example], dict]:
    """Build a design request, in the worked example's factors, with limits on the settings."""
    sent = [{"expression": text} for text in limits]
    return lambda _: {"design_type": design_type, "factors": FACTORS, "constraints": sent}


def _balanced(cost: dict | None = None, costs: list | None = None, **change: object) -> Callable[[Example], dict]:
    """Build a balance request: the worked example's yield, and a cost measured in the same runs (``cost``)."""

    def payload(ex: Example) -> dict:
        spec = ex["held"]["spec"]
        described = cost or {"name": "Cost", "label": "Cost", "goal": "minimize"}
        responses = [{"name": "Yield", **spec["response_info"]}, described]
        sent = costs if costs is not None else [20 + 0.1 * i for i in range(15)]
        return {
            **ex["held"],
            "spec": {**spec, "responses": responses},
            "responses": ex["simulated"]["responses"],
            "more_responses": {"Cost": sent},
            **change,
        }

    return payload


#: A temperature, a pressure and a supplier, A or B.
WITH_SUPPLIER = [*FACTORS[:2], {"name": "S", "low": "A", "high": "B", "units": ""}]

#: Three components of a blend, each from 0 to 1, as the brief sends them with their bounds left blank.
COMPONENTS = [{"name": n, "low": None, "high": None, "units": ""} for n in "ABC"]


def _blend(*factors: dict, **change: object) -> Callable[[Example], dict]:
    """Build a request for a simplex lattice in three components, the components changed by ``factors``, by name."""
    named = {f["name"]: f for f in factors}
    sent = [{**c, **named.pop(c["name"], {})} for c in COMPONENTS] + list(named.values())
    return lambda _: {"design_type": "simplex_lattice", "factors": sent, **change}


#: The library's refusal of a limit on a blend that is not straight in the proportions.
CURVED_BLEND = (
    "Constraint 'A * B <= 0.1' is not linear in the mixture proportions. Mixture regions accept linear constraints, "
    "e.g. 'x1 + 2*x2 <= 0.8', and a ratio of two linear expressions against a number, e.g. 'x1 / x2 <= 2.5'."
)

#: A process variable of a mixture: a thickness, with a range in its own units.
THICKNESS = {"name": "Thickness", "low": 40, "high": 80, "units": "um", "process": True}


def _crossed(*factors: dict, **change: object) -> Callable[[Example], dict]:
    """Build a request for a mixture of three components with a thickness, the factors changed by ``factors``."""
    named = {f["name"]: f for f in factors}
    sent = [{**c, **named.pop(c["name"], {})} for c in [*COMPONENTS, THICKNESS]] + list(named.values())
    return lambda _: {"design_type": "mixture_process", "factors": sent, **change}


def _processed(**change: object) -> Callable[[Example], dict]:
    """Build a request about the runs of a mixture with a process variable, with simulated results, changed."""
    return lambda ex: {**ex["mixture_process"], **change}


def _mixed(**change: object) -> Callable[[Example], dict]:
    """Build a request about the runs of a simplex lattice in three components, with simulated results, changed."""
    return lambda ex: {**ex["mixture"], **change}


#: The functions a limit can use, as a refusal lists them.
FUNCTIONS = "abs, sqrt, exp, log and log10"


#: Each refusal: the entry point, the request as a function of the worked example, and the message.
REFUSALS: dict[str, tuple[str, Callable[[Example], dict], str]] = {
    # The factors, as typed into the brief.
    "no factors": ("api_make_design", _make(factors=[]), "Enter at least one factor."),
    # The study's significance level, which every request may carry.
    "a significance level the page does not offer": (
        "api_make_design",
        _make(significance_level=0.2),
        "Unknown significance level 0.2: the page offers 0.01, 0.05, 0.1.",
    ),
    "one factor, for a design of three or more": (
        "api_make_design",
        _make(factors=FACTORS[:1]),
        "The Box-Behnken design takes 3 to 7 factors on this page; you have 1.",
    ),
    "repeated name": (
        "api_make_design",
        _make(factors=[FACTORS[0], {**FACTORS[1], "name": "T"}]),
        "Factor names must be unique.",
    ),
    "name with a space": (
        "api_make_design",
        _make(factors=[FACTORS[0], {**FACTORS[1], "name": "a b"}]),
        (
            "Factor names must look like variable names (letters, digits, _) and cannot be Python keywords: "
            "try 'a_b' for 'a b'."
        ),
    ),
    "names with a percent sign and a keyword": (
        "api_make_design",
        _make(factors=[{**FACTORS[0], "name": "Water %"}, {**FACTORS[1], "name": "lambda"}, FACTORS[2]]),
        (
            "Factor names must look like variable names (letters, digits, _) and cannot be Python keywords: "
            "try 'Water_pct' for 'Water %', 'lambda_' for 'lambda'."
        ),
    ),
    "low above high": (
        "api_make_design",
        _make(factors=[FACTORS[0], {**FACTORS[1], "low": 5}]),
        "Factor P: the low value must be below the high value.",
    ),
    "blank low": (  # a blank box, which the page sends as null
        "api_make_design",
        _make(factors=[FACTORS[0], {**FACTORS[1], "low": None}]),
        "Factor P: enter a number for both the low and the high value, or a label for both, as for a supplier A and B.",
    ),
    "text for high": (
        "api_make_design",
        _make(factors=[FACTORS[0], {**FACTORS[1], "high": "abc"}]),
        "Factor P: enter a number for both the low and the high value, or a label for both, as for a supplier A and B.",
    ),
    "infinite high": (
        "api_make_design",
        _make(factors=[FACTORS[0], {**FACTORS[1], "high": "inf"}]),
        "Factor P: enter a number for both the low and the high value, or a label for both, as for a supplier A and B.",
    ),
    "two labels the same": (
        "api_make_design",
        _make(factors=[FACTORS[0], {"name": "S", "low": "A", "high": "A", "units": ""}]),
        "Factor S: A is listed twice; its levels must differ.",
    ),
    "levels that read as the same number": (
        "api_make_design",
        _make(factors=[FACTORS[0], {"name": "S", "type": "categorical", "levels": ["1", "1.0"]}]),
        (
            "Factor S: 1.0 and 1 read as the same number; its levels must differ. To keep both, put a letter before "
            "each, such as L1.0."
        ),
    ),
    "levels that are no list": (
        "api_make_design",
        _make(factors=[FACTORS[0], {"name": "S", "type": "categorical", "levels": "A, B"}]),
        "Factor S: list its levels, each a label.",
    ),
    "more levels than the page takes": (
        "api_make_design",
        _make(factors=[FACTORS[0], {"name": "S", "type": "categorical", "levels": list("ABCDEFGHJ")}]),
        "Factor S: give it 2 to 8 levels; it has 9.",
    ),
    "a blank level": (
        "api_make_design",
        _make(factors=[FACTORS[0], {"name": "S", "type": "categorical", "levels": ["A", " "]}]),
        "Factor S: a level is blank; give each level a label.",
    ),
    "a level too long": (
        "api_make_design",
        _make(factors=[FACTORS[0], {"name": "S", "type": "categorical", "levels": ["A", "x" * 65]}]),
        "Factor S: the level 'xxxxxxxxxxxxxxxxxxxx'... is longer than 64 characters.",
    ),
    "a name taken by another factor's levels": (
        "api_make_design",
        _make(
            factors=[
                {"name": "S", "type": "categorical", "levels": ["A", "B", "C"]},
                {"name": "S_L1", "low": 1, "high": 2, "units": ""},
            ]
        ),
        "Factor S_L1: rename it, as the page names a column of another factor's levels so.",
    ),
    "three levels in a two-level design": (
        "api_make_design",
        _make(
            design_type="fractional_factorial",
            factors=[*FACTORS, {"name": "S", "type": "categorical", "levels": ["A", "B", "C"]}],
        ),
        (
            "The Fractional factorial (2-level) design runs each categorical factor at two levels, and S has more: "
            "choose a full factorial, a Taguchi or an optimal design."
        ),
    ),
    "a label a spreadsheet reads as blank": (
        "api_make_design",
        _make(factors=[FACTORS[0], {"name": "S", "low": "NA", "high": "EU", "units": ""}]),
        "Factor S: a spreadsheet reads 'NA' back as a blank cell; choose another label.",
    ),
    "a categorical factor in a design that needs numbers": (
        "api_make_design",
        _make(factors=[*FACTORS[:2], {"name": "S", "low": "A", "high": "B", "units": ""}]),
        (
            "The Box-Behnken design needs numeric factors, and S is categorical: choose a full factorial, "
            "fractional factorial, Plackett-Burman, Taguchi or optimal design."
        ),
    ),
    "a run at neither label": (
        "api_analyze_runs",
        _supplied(rows=[*SUPPLIED["rows"][:3], [4, 4, 200, "C", None]]),
        "Factor S: each run must be at A or B, not 'C'.",
    ),
    "a run with no label": (
        "api_analyze_runs",
        _supplied(rows=[*SUPPLIED["rows"][:3], [4, 4, 200, None, None]]),
        "Factor S: run 4 has no setting; each run must be at A or B.",
    ),
    "the square of a categorical factor": (
        "api_analyze_runs",
        _supplied(model={"terms": [["T"], ["S", "S"]]}),
        "S is categorical, so it has no square: it is +1 at both its levels.",
    ),
    "an interaction of a factor of three levels and another without either": (
        "api_analyze_runs",
        _supplied(
            spec={
                **SUPPLIED["spec"],
                "factors": [
                    {"name": "M", "type": "categorical", "levels": ["X", "Y", "Z"], "units": ""},
                    SUPPLIED["spec"]["factors"][1],
                ],
            },
            columns=["Std order", "Run order", "M", "S", "y"],
            rows=[[1, 1, "X", "A", None], [2, 2, "Y", "A", None], [3, 3, "X", "B", None], [4, 4, "Y", "B", None]],
            model={"terms": [["M", "S"]]},
        ),
        "The term M·S needs M or S in the model too: add one of them, or take it out.",
    ),
    # The request itself, which only a script could get wrong.
    "a request that is not an object": (
        "api_make_design",
        lambda _: [1],
        "The page sent a request that is not a JSON object.",
    ),
    # The design's settings.
    "unknown design": ("api_make_design", _make(design_type="rocket"), "Unknown design type 'rocket'."),
    # What if: each response's fit, and the limits the reader's settings break.
    "models that are not models": (
        "api_predictors",
        _runs(models=["quadratic"]),
        "The page sent models for the responses this page did not write.",
    ),
    "settings that are not settings": (
        "api_outside_limits",
        lambda ex: {"spec": ex["held"]["spec"], "settings": [175, 2, 15]},
        "The page sent settings this page did not write.",
    ),
    "a setting past its range": (
        "api_outside_limits",
        lambda ex: {"spec": ex["held"]["spec"], "settings": {"T": 210, "P": 2, "F": 15}},
        "Set T to a number from 150 to 200.",
    ),
    # The trade-offs between the responses, which the page asks for at the balanced settings it holds.
    "trade-offs with no balanced settings": (
        "api_trade_offs",
        _balanced(),
        "The page sent balanced settings this page did not write.",
    ),
    "trade-offs at settings past the ranges": (
        "api_trade_offs",
        _balanced(at={"T": 0.2, "P": 1.5, "F": 0.0}),
        "The page sent balanced settings this page did not write.",
    ),
    "trade-offs with one response aimed": (
        "api_trade_offs",
        _balanced({"name": "Cost", "label": "Cost", "goal": "learn"}, at={"T": 0.0, "P": 0.0, "F": 0.0}),
        "The trade-offs are drawn for two responses or more with a goal, over factors with ranges.",
    ),
    # The settings that give a target, and one factor solved for from the others.
    "no target typed": (
        "api_target_settings",
        _runs(targets={}),
        "Type a target for a response, or for more than one.",
    ),
    "a target for a response the study does not measure": (
        "api_target_settings",
        _runs(targets={"Colour": 3}),
        "Type a target for a response, or for more than one.",
    ),
    "a target that is no number": (
        "api_target_settings",
        _aimed_at("high"),
        "The target of Yield must be a number.",
    ),
    "a target the log cannot take": (
        "api_target_settings",
        lambda ex: {
            **_aimed_at(0)(ex),
            "spec": {**ex["held"]["spec"], "analysis_transforms": {ex["held"]["spec"]["response"]: "log"}},
        },
        "The log of Yield needs a target above 0.",
    ),
    "a target for a response with no result yet": (
        "api_target_settings",
        _balanced(costs=[None] * 15, targets={"Cost": 20}),
        "Enter results for Cost first: its target is met on its model.",
    ),
    "a target with models that are not models": (
        "api_target_settings",
        _aimed_at(62, models=["quadratic"]),
        "The page sent models for the responses this page did not write.",
    ),
    "a factor solved for that changes nothing": (
        "api_solve_for",
        lambda ex: {
            **_runs()(ex),
            "models": {ex["held"]["spec"]["response"]: {"terms": [["T"], ["P"]]}},
            "response": ex["held"]["spec"]["response"],
            "target": 60,
            "factor": "F",
            "settings": {"T": 175, "P": 2, "F": 15},
        },
        "F does not change Yield at these settings, by its model: no setting of it gives the target more than another.",
    ),
    "a target's chart over one factor twice": (
        "api_target_settings",
        _aimed_at(62, pair=["T", "T"]),
        "Choose two different factors with ranges to draw over.",
    ),
    "a target inside limits that leave no setting": (
        "api_target_settings",
        lambda ex: {
            **_aimed_at(62)(ex),
            "spec": {**ex["held"]["spec"], "constraints": [{"expression": "T + P + F <= 0"}]},
        },
        "The limits on the settings leave no setting to try.",
    ),
    "a target in a study of levels alone": (
        "api_target_settings",
        lambda _: {**LEVELS_ALONE, "targets": {"y": 12}},
        "A target is met by moving a factor with a range, and this study has none.",
    ),
    "a component solved for alone": (
        "api_solve_for",
        _mixed(response="y", target=1, factor="A", settings={}),
        "A component cannot move alone: set the blend under What if.",
    ),
    "a factor of levels solved for": (
        "api_solve_for",
        lambda _: {**SUPPLIED, "response": "y", "target": 12, "factor": "S", "settings": {"T": 175, "S": "A"}},
        "Choose a factor with a range to solve for.",
    ),
    "a factor solved for at a level that is not the other's": (
        "api_solve_for",
        lambda _: {**SUPPLIED, "response": "y", "target": 12, "factor": "T", "settings": {"S": "C"}},
        "Set S to one of its levels: A, B.",
    ),
    "a factor solved for at settings that are not settings": (
        "api_solve_for",
        lambda _: {**SUPPLIED, "response": "y", "target": 12, "factor": "T", "settings": ["A"]},
        "The page sent settings this page did not write.",
    ),
    # The settings that meet a specification: a window for a response, or for several.
    "no window typed": (
        "api_specification",
        _runs(windows={}, at=CENTER),
        "Type a window for a response, or for more than one.",
    ),
    "a window that is not two ends": (
        "api_specification",
        _windowed([60]),
        "The page sent windows this page did not write.",
    ),
    "a window whose end is no number": (
        "api_specification",
        _windowed([60, "more"]),
        "The ends of the window of Yield must be numbers.",
    ),
    "a window with neither end": (
        "api_specification",
        _windowed([None, None]),
        "Type an end of the window of Yield.",
    ),
    "a window upside down": (
        "api_specification",
        _windowed([70, 60]),
        "The window of Yield must run from a lower value to a higher one.",
    ),
    "a window the log cannot take": (
        "api_specification",
        lambda ex: {
            **_windowed([0, 60])(ex),
            "spec": {**ex["held"]["spec"], "analysis_transforms": {ex["held"]["spec"]["response"]: "log"}},
        },
        "The log of Yield needs a window above 0.",
    ),
    "a window for a response with no result yet": (
        "api_specification",
        _balanced(costs=[None] * 15, windows={"Cost": [None, 20]}, at=CENTER),
        "Enter results for Cost first: its window is judged on its model.",
    ),
    "a window judged at settings that are not settings": (
        "api_specification",
        _windowed([60, 70], at=[175, 2, 15]),
        "The page sent settings this page did not write.",
    ),
    "a window inside limits that leave no setting": (
        "api_specification",
        lambda ex: {
            **_windowed([60, 70])(ex),
            "spec": {**ex["held"]["spec"], "constraints": [{"expression": "T + P + F <= 0"}]},
        },
        "The limits on the settings leave no setting to try.",
    ),
    "a window in a study of levels alone": (
        "api_specification",
        lambda _: {**LEVELS_ALONE, "windows": {"y": [11, 13]}, "at": {"S": "A", "Shift": "day"}},
        "A specification is met by moving a factor with a range, and this study has none.",
    ),
    # The settings that balance the responses, and the goals the reader sets for them.
    "goals that are not goals": (
        "api_balance",
        _balanced(goals="narrow"),
        "The page sent goals for the responses this page did not write.",
    ),
    "an acceptable range upside down": (
        "api_balance",
        _balanced(goals={"Yield": {"low": 70, "high": 60}}),
        "The acceptable range of Yield must run from a lower value to a higher one.",
    ),
    "a target outside its acceptable range": (
        "api_balance",
        _balanced(
            {"name": "Cost", "label": "Cost", "goal": "target", "target": 21}, goals={"Cost": {"low": 0, "high": 10}}
        ),
        "The target of Cost, 21, must lie inside its acceptable range.",
    ),
    "an importance of six": (
        "api_balance",
        _balanced(goals={"Yield": {"importance": 6}}),
        "The importance of Yield must be a whole number from 1 to 5.",
    ),
    "a shape the page does not offer": (
        "api_balance",
        _balanced(goals={"Cost": {"shape": "steep"}}),
        "The shape of Cost's desirability must be one the page offers.",
    ),
    "a response to balance without results": (
        "api_balance",
        _balanced(costs=[None] * 15),
        "Enter results for Cost first: the balance is found on each response's model.",
    ),
    # Several responses, as the brief lists them.
    "a list of responses that is not one": (
        "api_make_design",
        _make(responses="Yield, Cost"),
        "The page sent a list of responses this page did not write.",
    ),
    "a first response that is not the study's": (
        "api_make_design",
        _make(response="Yield", responses=[{"name": "Cost"}, {"name": "Yield"}]),
        "The page sent a list of responses this page did not write.",
    ),
    "six responses": (
        "api_make_design",
        _make(responses=[{"name": f"y{i}"} for i in range(1, 7)]),
        "A study measures at most 5 responses; this one has 6.",
    ),
    "two responses of one name": (
        "api_make_design",
        _make(responses=[{"name": "Cost"}, {"name": "Cost"}]),
        "Two responses cannot share the name Cost.",
    ),
    "a response named as a factor, after the first": (
        "api_make_design",
        _make(responses=[{"name": "Yield"}, {"name": "P"}]),
        "The response name must be a variable name different from every factor.",
    ),
    "a response the study does not measure": (
        "api_analyze_runs",
        _runs(response="Colour"),
        "The study measures no response named 'Colour'.",
    ),
    "results for a response the study does not measure": (
        "api_analyze_runs",
        _runs(more_responses={"Colour": [1.0] * 15}),
        "The page sent results for a response the study does not measure.",
    ),
    "a later response's results, one short": (
        "api_simulate",
        lambda ex: {
            **ex["held"],
            "spec": {**ex["held"]["spec"], "responses": [{"name": "Yield"}, {"name": "Cost"}]},
            "more_responses": {"Cost": [1.0] * 14},
        },
        "14 responses were sent for 15 runs.",
    ),
    "a later response's model that is not one": (
        "api_workbook",
        lambda ex: {
            **ex["held"],
            "spec": {**ex["held"]["spec"], "responses": [{"name": "Yield"}, {"name": "Cost"}]},
            "models": {"Colour": "quadratic"},
        },
        "The page sent a design this page did not make.",
    ),
    "response named as a factor": (
        "api_make_design",
        _make(response="T"),
        "The response name must be a variable name different from every factor.",
    ),
    "too few factors for the design": (
        "api_make_design",
        lambda _: {"design_type": "dsd", "factors": factors_named("A", "B")},
        "The Definitive screening (DSD) design takes 3 to 40 factors on this page; you have 2.",
    ),
    "more factors than a Taguchi array on this page takes": (
        "api_make_design",
        lambda _: {"design_type": "taguchi", "factors": factors_named(*(f"X{i}" for i in range(41)))},
        "The Taguchi orthogonal array design takes 2 to 40 factors on this page; you have 41.",
    ),
    "a Taguchi array at levels the page does not offer": (
        "api_make_design",
        _make(design_type="taguchi", n_levels=4),
        "A Taguchi array runs each numeric factor at 2 levels or at 3 on this page.",
    ),
    "unknown axial distance": (
        "api_make_design",
        _make(design_type="ccd", alpha="spherical"),
        "Unknown axial distance 'spherical'.",
    ),
    "blank axial distance": (  # the number box beside "A distance you choose", left blank
        "api_make_design",
        _make(design_type="ccd", alpha=None),
        "Enter the axial distance in coded units: a number above 0, such as 1.4.",
    ),
    "axial distance not above 0": (
        "api_make_design",
        _make(design_type="ccd", alpha=-1),
        "The axial distance must be above 0 in coded units, not -1.",
    ),
    "blocks out of range": (
        "api_make_design",
        _make(n_blocks=9),
        "Blocks must be a whole number from 1 to 8.",
    ),
    "response named Block": (
        "api_make_design",
        _make(response="Block"),
        "The response cannot be named Block: a blocked design's run sheet has a Block column.",
    ),
    # The response's description, from the response card.
    "a description of the response that is not one": (
        "api_make_design",
        _make(response_info="Yield, in %"),
        "The page sent a description of the response this page did not write.",
    ),
    "a response's units that are not text": (
        "api_make_design",
        _make(response_info={"label": "Yield", "units": 5}),
        "The page sent a description of the response this page did not write.",
    ),
    "a typical value that is not a number": (
        "api_make_design",
        _make(response_info={"typical": "about sixty"}),
        "The response's typical value must be a number.",
    ),
    "a target that is not a number": (
        "api_make_design",
        _make(response_info={"goal": "target", "target": "high"}),
        "The response's target must be a number.",
    ),
    "no run-to-run noise": (
        "api_make_design",
        _make(response_info={"noise": 0}),
        "The run-to-run noise must be a number above 0.",
    ),
    "a smallest change below 0": (
        "api_compare",
        lambda _: {"model": "main_effects", "designs": [], "noise": 1.5, "smallest_change": -2},
        "The smallest change worth finding must be a number above 0.",
    ),
    # A pass and fail result or a count (``kind`` in the response's description).
    "a kind of response this page does not know": (
        "api_make_design",
        _make(response_info={"kind": "rate"}),
        "The page sent a kind of response this page does not know.",
    ),
    "a number tested in each run for a count": (
        "api_make_design",
        _make(response_info={"kind": "count", "trials": 20}),
        "The page sent a number tested in each run for a response that is not pass and fail.",
    ),
    "a number tested in each run that is not whole": (
        "api_make_design",
        _make(response_info={"kind": "pass_fail", "trials": 2.5}),
        "The number tested in each run must be a whole number from 1 to 100,000.",
    ),
    "practice results for a count": (
        "api_simulate",
        _spec(response_info={"kind": "count"}),
        (
            "Practice results are simulated as measured amounts, so a study with a pass and fail result or a count "
            "has none."
        ),
    ),
    "a pass and fail result that is not a whole number of units": (
        "api_analyze_runs",
        lambda ex: {**_spec(response_info=PASSED)(ex), "responses": [2.5 if run == 1 else 10 for run in _orders(ex)]},
        "Passed, run 1, holds 2.5, and takes how many of the 20 units tested passed, from 0 to 20.",
    ),
    "a count below 0": (
        "api_analyze_runs",
        lambda ex: {
            **_spec(response_info={"kind": "count"})(ex),
            "responses": [-1 if run == 1 else 3 for run in _orders(ex)],
        },
        "Yield, run 1, holds -1, and takes a whole number of 0 or more.",
    ),
    "every unit failed in every run": (
        "api_analyze_runs",
        lambda ex: {**_spec(response_info=PASSED)(ex), "responses": [0] * len(_orders(ex))},
        "Every unit failed in every run, so Passed shows no effect to fit.",
    ),
    "results a pass and fail model separates": (
        "api_analyze_runs",
        lambda ex: {**_spec(response_info=PASSED)(ex), "responses": _by_temperature(ex, 0, 10, 20)},
        (
            "The results separate: the model fits runs 1, 2, 4, 5, 9, 10, 11 and 13 with a chance of exactly 0% or "
            "100%, so its coefficients have no finite estimate. Choose a smaller model, or add runs where some units "
            "pass and some fail."
        ),
    ),
    "counts a Poisson model separates": (
        "api_analyze_runs",
        lambda ex: {**_spec(response_info={"kind": "count"})(ex), "responses": _by_temperature(ex, 0, 4, 9)},
        (
            "The results separate: the model fits runs 5, 9, 11 and 13 with a mean count of exactly 0, so its "
            "coefficients have no finite estimate. Choose a smaller model, or add runs where the count is above 0."
        ),
    ),
    "a count with a transform": (
        "api_analyze_runs",
        lambda ex: {
            **_spec(response_info={"kind": "count"}, analysis_transforms={ex["held"]["spec"]["response"]: "sqrt"})(ex),
            "responses": [4] * len(_orders(ex)),
        },
        (
            "A pass and fail result or a count is not yet fitted for a mixture, for a design whose runs come in "
            "plots, or with a transform."
        ),
    ),
    "a blocked workbook without its blocks": (
        "api_analyze",
        _workbook(_stored(options={"random_state": 42, "n_center_points": 3, "n_blocks": 2})),
        "The Runs sheet is missing column(s): Block.",
    ),
    "replicates out of range": (
        "api_make_design",
        _make(n_replicates=0),
        "Replicates must be a whole number from 1 to 10.",
    ),
    "replicates not a whole number": (
        "api_make_design",
        _make(n_replicates=1.5),
        "Replicates must be a whole number from 1 to 10.",
    ),
    "a space-filling design with too few runs to fit the main effects": (
        "api_make_design",
        _make(design_type="maximin_lhs", budget=3),
        "A space-filling design in 3 factors has 4 to 200 runs.",
    ),
    "a space-filling design with runs not a whole number": (
        "api_make_design",
        _make(design_type="maximin_lhs", budget=12.5),
        "A space-filling design in 3 factors has 4 to 200 runs.",
    ),
    "an optimal design with fewer runs than its model has coefficients": (
        "api_make_design",
        _make(design_type="d_optimal", model_type="quadratic", budget=6),
        "The quadratic model in 3 factors has 10 coefficients, so it needs at least 10 runs.",
    ),
    "unknown model to design for": (
        "api_make_design",
        _make(design_type="d_optimal", model_type="cubic"),
        "Unknown model 'cubic'.",
    ),
    "an optimal design for a model of more coefficients than the page fits": (
        "api_make_design",
        lambda _: {
            "design_type": "i_optimal",
            "factors": factors_named(*(f"X{i}" for i in range(13))),
            "model_type": "interactions",
        },
        (
            "The interactions model in 13 factors has 92 coefficients, and the I-optimal design is made for a model "
            "of up to 91 on this page: choose the main effects model, or fewer factors."
        ),
    ),
    "negative center points": (
        "api_make_design",
        _make(n_center_points=-1),
        "The number of center points cannot be negative.",
    ),
    "no center point": (
        "api_make_design",
        _make(n_center_points=0),
        (
            "This design needs at least one center point: without one every other run lies on one sphere around "
            "the center, so the squared terms cannot be told apart from the intercept."
        ),
    ),
    "resolution above the factor count": (
        "api_make_design",
        _make(design_type="fractional_factorial", resolution=4),
        "A fractional factorial in 3 factors can have resolution III on this page, not IV.",
    ),
    "resolution above V": (
        "api_make_design",
        lambda _: {"design_type": "fractional_factorial", "factors": factors_named(*"ABCDEF"), "resolution": 6},
        "A fractional factorial in 6 factors can have resolution III to V on this page, not VI.",
    ),
    "resolution V past the factors whose interactions the page models": (
        "api_make_design",
        lambda _: {"design_type": "fractional_factorial", "factors": _many(13), "resolution": 5},
        "A fractional factorial in 13 factors can have resolution III to IV on this page, not V.",
    ),
    "a fraction past 24 factors": (
        "api_make_design",
        lambda _: {"design_type": "fractional_factorial", "factors": _many(25)},
        "The Fractional factorial (2-level) design takes 3 to 24 factors on this page; you have 25.",
    ),
    "a screening design past 40 factors": (
        "api_make_design",
        lambda _: {"design_type": "plackett_burman", "factors": _many(41)},
        "The Plackett-Burman screening design takes 2 to 40 factors on this page; you have 41.",
    ),
    "the interactions of more than 12 factors": (
        "api_analyze_runs",
        lambda _: _screening(13, model="interactions"),
        (
            "Past 12 factors, the page fits the main effects, or the terms you choose: 13 factors have 78 two-factor "
            "interactions."
        ),
    ),
    "a comparison past 12 factors aimed at more than main effects": (
        "api_candidates",
        lambda _: {"factors": _many(13), "model": "main_quadratic"},
        (
            "Past 12 factors, a study aims to find which factors matter, and the designs are compared for their main "
            "effects: 13 factors have 78 two-factor interactions."
        ),
    ),
    # The runs the page sends back.
    "a design the page did not make": (
        "api_simulate",
        _spec(design_type="rocket"),
        "The page sent a design this page did not make.",
    ),
    "response that is not a name": (
        "api_analyze_runs",
        lambda ex: {**_spec(response="__import__('os')")(ex), "responses": ex["simulated"]["responses"]},
        "The response name must be a variable name (letters, digits, _): try 'import_os'.",
    ),
    "unknown model to analyze with": (
        "api_analyze_runs",
        _runs(model="y ~ T"),
        "Model must be one of main_effects, interactions, quadratic.",
    ),
    "no terms chosen": (
        "api_analyze_runs",
        _runs(model={"terms": []}),
        "Choose at least one term for the model.",
    ),
    "a chosen term of another factor": (
        "api_analyze_runs",
        _runs(model={"terms": [["T"], ["Z"]]}),
        "A model term can name only the design's factors, T, P and F, not ['Z'].",
    ),
    "a chosen term that is no term": (
        "api_analyze_runs",
        _runs(model={"terms": [["T", "P", "T"]]}),
        "A model term is a factor, an interaction of two or three different factors, or a factor squared.",
    ),
    "a workbook analyzed with a formula": (  # a workbook keeps its analysis model, which is checked as data
        "api_read_workbook",
        _workbook(_stored(analysis_model="y ~ __import__('os').getcwd()")),
        "Model must be one of main_effects, interactions, quadratic.",
    ),
    "kept settings that are not settings": (
        "api_workbook",
        lambda ex: {**ex["held"], "what_if": [{"name": "Hot", "settings": {"T": [200]}}]},
        "The page sent kept settings this page did not write.",
    ),
    "a workbook's settings that are not settings": (
        "api_workbook",
        lambda ex: {**ex["held"], "settings": ["lajolla"]},
        "The workbook's settings are not settings the page reads.",
    ),
    "a workbook's setting under no plain name": (
        "api_workbook",
        lambda ex: {**ex["held"], "settings": {"Colour Map": "lajolla"}},
        "The workbook's setting 'Colour Map' is not a setting the page reads.",
    ),
    "a workbook judged at a level the page does not offer": (
        "api_workbook",
        lambda ex: {**ex["held"], "settings": {"significance_level": 0.02}},
        "The workbook is judged at a significance level the page does not offer, 0.02.",
    ),
    "a workbook's target for a response the study does not have": (
        "api_workbook",
        lambda ex: {**ex["held"], "targets": {"Not measured": 5}},
        "The workbook holds a target for a response the study does not measure.",
    ),
    "a workbook's target that is not a number": (
        "api_workbook",
        lambda ex: {**ex["held"], "targets": dict.fromkeys(_measured(ex), "high")},
        "The workbook holds a target that is not a number.",
    ),
    "a workbook's window for a response the study does not have": (
        "api_workbook",
        lambda ex: {**ex["held"], "windows": {"Not measured": [1, 2]}},
        "The workbook holds a window for a response the study does not measure.",
    ),
    "a workbook's window with both ends open": (
        "api_workbook",
        lambda ex: {**ex["held"], "windows": {name: [None, None] for name in _measured(ex)}},
        "The workbook holds a window that does not have two ends.",
    ),
    "a workbook's window with an end that is not a number": (
        "api_workbook",
        lambda ex: {**ex["held"], "windows": {name: ["low", 2] for name in _measured(ex)}},
        "The workbook holds a window with an end that is not a number.",
    ),
    "a workbook keeping two settings under one name": (  # edited by hand: its kept settings are checked as data
        "api_read_workbook",
        _workbook(_stored(what_if=[{"name": "Hot", "settings": {"T": 200}}, {"name": "Hot", "settings": {"T": 150}}])),
        "The page sent kept settings this page did not write.",
    ),
    "a study built on that is not named": (
        "api_workbook",
        lambda ex: {**ex["held"], "builds_on": [{"id": "round-1", "sha256": "not a digest"}]},
        "The page sent a study this one builds on that this page did not write.",
    ),
    "a workbook whose procedure is not text": (  # edited by hand: the procedure is checked as data
        "api_read_workbook",
        _workbook(_stored(procedure=7)),
        "The procedure is not text of at most 2,000 characters.",
    ),
    "a workbook of a round built on a study with no name": (  # edited by hand: the round before is checked as data
        "api_read_workbook",
        _workbook(_stored(builds_on=[{"id": ""}])),
        "The page sent a study this one builds on that this page did not write.",
    ),
    "a transform the page does not offer": (
        "api_analyze_runs",
        lambda ex: {
            **_runs()(ex),
            "spec": {**ex["held"]["spec"], "analysis_transforms": {ex["held"]["spec"]["response"]: "box_cox"}},
        },
        "A response is analyzed as it is, or as its log, square root or inverse.",
    ),
    "a workbook analyzed with a transform it does not offer": (  # a workbook keeps its transforms, checked as data
        "api_read_workbook",
        _workbook(_stored(analysis_transforms={"y": "__import__('os')"})),
        "A response is analyzed as it is, or as its log, square root or inverse.",
    ),
    "a result at or below 0 for its log": (
        "api_analyze_runs",
        lambda ex: {
            **_runs(responses=[-1.0] * len(ex["held"]["rows"]))(ex),
            "spec": {**ex["held"]["spec"], "analysis_transforms": {ex["held"]["spec"]["response"]: "log"}},
        },
        (
            "The log of Yield needs every result above 0, and run 1 has -1. "
            "Analyze it as it is, or with another transform."
        ),
    ),
    "an acceptable range below 0 for a logged response": (
        "api_balance",
        lambda ex: {
            **_balanced(goals={"Cost": {"low": 0, "high": 30}})(ex),
            "spec": {**_balanced()(ex)["spec"], "analysis_transforms": {"Cost": "log"}},
        },
        "The log of Cost needs an acceptable range above 0.",
    ),
    "a target at 0 for its log": (
        "api_best_settings",
        lambda ex: {
            **_runs()(ex),
            "spec": {
                **ex["held"]["spec"],
                "response_info": {**ex["held"]["spec"].get("response_info", {}), "goal": "target", "target": 0},
                "analysis_transforms": {ex["held"]["spec"]["response"]: "log"},
            },
        },
        "The log of Yield needs a target above 0.",
    ),
    "a mixture's response transformed": (
        "api_analyze_runs",
        lambda ex: {
            **_mixed()(ex),
            "spec": {**ex["mixture"]["spec"], "analysis_transforms": {ex["mixture"]["spec"]["response"]: "log"}},
        },
        "A mixture's responses are analyzed as they are on this page.",
    ),
    "no term the design can estimate": (
        "api_analyze_runs",
        _runs(model={"terms": [["T", "P", "F"]]}),  # zero in every run of a Box-Behnken design
        "None of the model's terms can be estimated from this design.",
    ),
    "unknown model to chart": (
        "api_plots",
        _runs(model="y ~ T"),
        "Model must be one of main_effects, interactions, quadratic.",
    ),
    "missing factor column": (
        "api_analyze_runs",
        _runs(columns=["Std order", "Run order", "P", "F", "y"]),
        "The run sheet is missing the factor column(s) ['T'].",
    ),
    "no runs": ("api_workbook", _runs(rows=[]), "No runs."),
    "responses for other runs": (
        "api_analyze_runs",
        _runs(responses=[1.0, 2.0]),
        "2 responses were sent for 15 runs.",
    ),
    "sources for other runs": (
        "api_workbook",
        _runs(sources=["simulated", "entered"]),
        "2 sources were sent for 15 runs.",
    ),
    "unknown process": ("api_simulate", _runs(scenario="rocket"), "Unknown process 'rocket'."),
    # The best settings, and the confirmation runs made at them.
    "every run a confirmation run": (
        "api_analyze_runs",
        lambda ex: {
            **_runs()(ex),
            "columns": [*ex["held"]["columns"], "Confirmation run"],
            "rows": [[*row, "yes"] for row in ex["held"]["rows"]],
        },
        "Every run on the run sheet is marked as a confirmation run, and the model is fitted to the design's runs.",
    ),
    "best settings before any result": (
        "api_best_settings",
        _runs(responses=[None] * 15),
        "Enter results first: the best settings are found on the model fitted to them.",
    ),
    "best blend before any result": (
        "api_best_settings",
        lambda ex: {
            **_mixed()(ex),
            "spec": {**ex["mixture"]["spec"], "response_info": {"goal": "maximize"}},
            "responses": [None] * len(ex["mixture"]["rows"]),
        },
        "Enter results first: the best blend is found on the model fitted to them.",
    ),
    "a blend's charts drawn through a best blend the page did not write": (
        "api_plots",
        _mixed(best={"A": 0.5, "B": 0.6, "C": 0.0}),
        "The page sent a best blend this page did not write.",
    ),
    "a triangle over components that are not three of the study's": (
        "api_plots",
        _mixed(triangle=["A", "A", "B"]),
        "Pick three different components of the study to draw the triangle over.",
    ),
    "a mixture's model to simplify": (
        "api_simpler_model",
        _mixed(),
        "A mixture's model is chosen by name, under Model: the page proposes no simpler one.",
    ),
    "a mixture's count": (
        "api_analyze_runs",
        lambda ex: {
            **ex["mixture"],
            "spec": {**ex["mixture"]["spec"], "response_info": {"kind": "count"}},
            "responses": [4] * len(ex["mixture"]["rows"]),
        },
        (
            "A pass and fail result or a count is not yet fitted for a mixture, for a design whose runs come in "
            "plots, or with a transform."
        ),
    ),
    "a count's model to simplify": (
        "api_simpler_model",
        lambda ex: {**_spec(response_info={"kind": "count"})(ex), "responses": [4] * len(_orders(ex))},
        "The page proposes no simpler model for a pass and fail result or a count.",
    ),
    "a model with one factor nested in another, to simplify": (
        "api_simpler_model",
        lambda ex: ex["nested"],
        (
            "The page proposes no simpler model where one factor is nested in another: "
            "take terms out, or add them, in the list of terms."
        ),
    ),
    "a model that uses every run, to simplify": (  # ten coefficients, and ten runs with a result
        "api_simpler_model",
        lambda ex: {**ex["held"], "responses": [*ex["simulated"]["responses"][:10], *[None] * 5]},
        (
            "The model uses every run, so none is left to compare a simpler model with: "
            "judge the effects by Lenth's method, in the table of effects."
        ),
    ),
    "an OMARS design of too few runs": (
        "api_make_design",
        lambda _: {"design_type": "omars", "factors": FACTORS, "budget": 9},
        "An OMARS design in 3 factors has 11 to 41 runs on this page.",
    ),
    "no table to read": (
        "api_read_table",
        lambda _: {"text": "  "},
        "There is no table to read: paste one, or choose a .csv or .xlsx file.",
    ),
    "a table of headings alone": (
        "api_read_table",
        lambda _: {"text": "A,B,y\n1,2,3\n"},
        "The table needs a line of headings and at least two runs below it.",
    ),
    "a table too large to read": (
        "api_read_table",
        lambda _: {"text": "A,B\n" + "1,2\n" * 600_000},
        "The table is larger than this page reads: 2 MB at most.",
    ),
    "a file too large to read": (
        "api_read_table",
        lambda _: {"xlsx_base64": "A" * 2_800_000},
        "The file is larger than this page reads: 2 MB at most.",
    ),
    "a file that is no workbook": (
        "api_read_table",
        lambda _: {"xlsx_base64": "bm90IGEgd29ya2Jvb2s="},
        "The file could not be read as an Excel workbook (.xlsx).",
    ),
    "a quote never closed": (
        "api_read_table",
        lambda _: {"text": 'A,B,y\n1,"2,3\n' + "4,5,6\n" * 30_000},
        "The table could not be split into columns: look for a quote that is opened and never closed.",
    ),
    "a workbook that unpacks to far more than it weighs": (
        "api_read_table",
        lambda _: {"xlsx_base64": _zipped(60_000_000)},
        "The workbook unpacks to more than this page reads: 50 MB.",
    ),
    "a table of too many columns": (
        "api_read_table",
        lambda _: {"text": ",".join(f"c{i}" for i in range(61)) + "\n" + ("1," * 61 + "\n") * 2 + ("2," * 61 + "\n")},
        "The table has 61 columns; this page reads 60 at most.",
    ),
    "a table of too many runs": (
        "api_read_table",
        lambda _: {"text": "A,B\n" + "".join(f"{i},{i % 3}\n" for i in range(2001))},
        "The table has 2001 runs; a study holds 2000 at most.",
    ),
    "two columns of one heading": (
        "api_read_table",
        lambda _: {"text": "A,A,y\n1,2,3\n2,3,4\n3,4,5\n"},
        "Two columns share the heading A: give each column its own.",
    ),
    "a table the page did not read": (
        "api_import_study",
        lambda _: {"columns": [{"role": "factor"}], "rows": [[1, 2], [3, 4]]},
        "The page sent a table this page did not read.",
    ),
    "a table with no response chosen": (
        "api_import_study",
        lambda _: {"columns": [{"role": "factor", "name": "A"}, {"role": "ignore"}], "rows": [[1, 2], [2, 4], [1, 5]]},
        "A study needs at least one factor and one response: choose which columns they are.",
    ),
    "a table whose runs lack a factor's setting": (
        "api_import_study",
        lambda _: {
            "columns": [{"role": "factor", "name": "A"}, {"role": "response", "name": "y"}],
            "rows": [[1, 2], [None, 4], [None, 5]],
        },
        "Fewer than two runs have a setting for every factor: leave out a factor with blanks.",
    ),
    "a factor at one setting": (
        "api_import_study",
        lambda _: {
            "columns": [{"role": "factor", "name": "A"}, {"role": "response", "name": "y"}],
            "rows": [[1, 2], [1, 4], [1, 5]],
        },
        "A has one setting in every run, so these runs say nothing of it: leave it out.",
    ),
    "a factor set at two numbers that no float tells apart": (
        "api_import_study",
        lambda _: {
            "columns": [
                {"role": "factor", "name": "Lot", "digits": {"0": "12345678901234567", "2": "12345678901234567"}},
                {"role": "response", "name": "y"},
            ],
            "rows": [[12345678901234568, 2], [12345678901234568, 4], [12345678901234568, 5]],
        },
        (
            "Factor Lot: 12345678901234567 and 12345678901234568 read as the same number. To keep both, put a letter "
            "before each, such as L12345678901234567, and read the table again."
        ),
    ),
    "a factor of too many labels": (
        "api_import_study",
        lambda _: {
            "columns": [{"role": "factor", "name": "Lot"}, {"role": "response", "name": "y"}],
            "rows": [[f"lot {i}", i] for i in range(9)],
        },
        (
            "Lot has 9 different labels, and a categorical factor has 2 to 8 levels: "
            "leave it out, or make its column numbers."
        ),
    ),
    "a table with two columns as the whole plot": (
        "api_import_study",
        lambda _: {
            "columns": [
                {"role": "factor", "name": "A"},
                {"role": "whole_plot"},
                {"role": "whole_plot"},
                {"role": "response", "name": "y"},
            ],
            "rows": [[1, 1, 1, 2], [1, 1, 1, 4], [2, 2, 2, 5], [2, 2, 2, 6]],
        },
        (
            "Choose one column at most as the block, one at most as the run order, and one at most as each kind of "
            "plot: the whole plot, the sub-plot, the plot row and the plot column."
        ),
    ),
    "a response of text": (
        "api_import_study",
        lambda _: {
            "columns": [{"role": "factor", "name": "A"}, {"role": "response", "name": "y"}],
            "rows": [[1, 2], [2, "high"], [1, 5]],
        },
        "The response y holds text in some runs: a response is a number.",
    ),
    "a surface over one factor twice": (
        "api_plots",
        _runs(contour_factors=["T", "T"]),
        "A response surface is drawn over two different factors of ['T', 'P', 'F'].",
    ),
    "a surface held at best settings the page did not write": (
        "api_plots",
        _runs(best={"T": 1.0, "P": -1.0, "F": 3.0}),
        "The page sent best settings this page did not write.",
    ),
    "no noise": ("api_simulate", _runs(sigma=0), "The noise standard deviation must be a number above 0."),
    "no design for these factors": (  # 41 factors, one more than any design on the page takes
        "api_candidates",
        lambda _: {
            "factors": [
                *({"name": f"X{i}", "low": -1, "high": 1} for i in range(40)),
                {"name": "S", "low": "A", "high": "B"},
            ],
            "model": "main_effects",
        },
        "None of the designs this page offers can be made for these factors.",
    ),
    "a true process over other factors": (
        "api_analyze_runs",
        _runs(truth=[{"term": "Z", "coefficient": 1.0}]),
        "The true process names factors the design does not have: ['Z'].",
    ),
    "too few completed runs": (
        "api_analyze",
        _workbook(_blank(8), model="quadratic"),
        (
            "The quadratic model has 10 coefficients, so it needs at least 10 completed runs, and 7 are complete. "
            "Still to run: 1, 2, 3, 4, 5, 6, 7, 8."
        ),
    ),
    "a design too small for the model": (
        "api_analyze_runs",
        lambda ex: {**ex["dsd"], "responses": [float(i) for i in range(len(ex["dsd"]["rows"]))], "model": "quadratic"},
        (
            "This design cannot fit the quadratic model: only 13 of its 28 coefficients can be estimated from these "
            "13 runs. Choose a smaller model."
        ),
    ),
    # Workbooks.
    "not a workbook": ("api_read_workbook", _foreign_file, "That file could not be read as an .xlsx workbook."),
    "a workbook from elsewhere": (
        "api_read_workbook",
        _workbook(lambda sheets: sheets.pop("_pi_design")),
        "This workbook was not made by this page: it needs the 'Runs' sheet and its design.",
    ),
    "a workbook from another version": (
        "api_read_workbook",
        _workbook(_stored(version=0)),
        "This workbook was made by a different version of the page.",
    ),
    "a workbook without its results column": (
        "api_read_workbook",
        _workbook(lambda sheets: sheets["Runs"].pop("Yield")),
        "The Runs sheet has no 'Yield' column for the results.",
    ),
    "an uploaded workbook without a factor": (
        "api_analyze",
        _workbook(lambda sheets: sheets["Runs"].pop("T")),
        "The Runs sheet is missing column(s): T.",
    ),
    # Renaming the factors of a run sheet.
    "a rename that moves a level": (
        "api_relabel",
        _renamed([{**FACTORS[0], "name": "Temp", "high": 210}, *FACTORS[1:]]),
        "Only the factors' names and units can change without making the run sheet again.",
    ),
    "a factor renamed as the results column": (
        "api_relabel",
        _renamed([{**FACTORS[0], "name": "Yield"}, *FACTORS[1:]]),
        "A factor cannot be named Yield: the run sheet has a Yield column.",
    ),
    # Comparisons.
    "unknown model to compare on": (
        "api_compare_plan",
        lambda _: {"factors": FACTORS, "model": "cubic"},
        "Model must be one of main_effects, interactions, main_quadratic, quadratic.",
    ),
    "unknown model for the comparison": (
        "api_compare",
        lambda _: {"model": "cubic", "designs": []},
        "Model must be one of main_effects, interactions, main_quadratic, quadratic.",
    ),
    "nothing to compare": (
        "api_compare",
        lambda _: {"model": "main_effects", "designs": []},
        "Give at least one design to compare.",
    ),
    # Limits on the settings, as the reader types them: the panel shows each limit's problem beside it.
    "an empty limit": (
        "api_limits",
        _typed(""),
        "Write each limit as an inequality of your factors, such as 2*T + P <= 10.",
    ),
    "a product without its *": (
        "api_limits",
        _typed("2T + P <= 300"),
        "The limit '2T + P <= 300' cannot be read: write 2*T for 2 times T.",
    ),
    "an equals sign for a limit": (
        "api_limits",
        _typed("T + P = 200"),
        (
            "The limit 'T + P = 200' cannot be read: write <= for at most, and >= for at least. T and P add up to "
            "200, so they are one factor: leave P out, as it is 200 minus T."
        ),
    ),
    "an equals sign for three factors that add up": (
        "api_limits",
        _typed("T + P + T = 200"),
        (
            "The limit 'T + P + T = 200' cannot be read: write <= for at most, and >= for at least. Factors that "
            "add up to a total are the parts of a mixture: choose a mixture design, or leave one out, as it is the "
            "total minus the others."
        ),
    ),
    "an equals sign with no sum": (
        "api_limits",
        _typed("T = 2*P"),
        "The limit 'T = 2*P' cannot be read: write <= for at most, and >= for at least.",
    ),
    "an inequality's signs the wrong way round": (
        "api_limits",
        _typed("T + P =< 200"),
        "The limit 'T + P =< 200' cannot be read: write <= for at most, and >= for at least.",
    ),
    "an unclosed bracket": (
        "api_limits",
        _typed("T + (P <= 3"),
        "The limit 'T + (P <= 3' cannot be read: '(' was never closed.",
    ),
    "an unfinished limit": (
        "api_limits",
        _typed("T + P <"),
        "The limit 'T + P <' cannot be read: check it for a missing number, factor or bracket.",
    ),
    "a decimal comma": (
        "api_limits",
        _typed("0,5*T + P <= 100"),
        "The limit '0,5*T + P <= 100' cannot be read: write a decimal number with a point, as in 0.5, not 0,5.",
    ),
    "a number before a bracket": (
        "api_limits",
        _typed("2(T + P) <= 300"),
        "The limit '2(T + P) <= 300' cannot be read: write 2*(T + P) for 2 times (T + P).",
    ),
    "two limits in one": (
        "api_limits",
        _typed("T <= 190, P <= 2.5"),
        "The limit 'T <= 190, P <= 2.5' holds 2 comparisons: type each as a limit of its own.",
    ),
    "a limit with or": (
        "api_limits",
        _typed("T <= 160 or P <= 1.5"),
        "The limit 'T <= 160 or P <= 1.5' joins comparisons with or, which a limit cannot: each limit must hold.",
    ),
    "a sum with no comparison": (
        "api_limits",
        _typed("T + 25*P"),
        "The limit 'T + 25*P' is not an inequality: write it as one, such as 2*T + P <= 10.",
    ),
    "a sum with no comparison, in a brief of one numeric factor": (
        "api_limits",
        _typed("T + 25", factors=[FACTORS[0], WITH_SUPPLIER[2]]),
        "The limit 'T + 25' is not an inequality: write it as one, such as 2*T <= 10.",
    ),
    "an equality": (
        "api_limits",
        _typed("T == 175"),
        "The limit 'T == 175' must compare with <, <=, > or >=, not with ==.",
    ),
    "a function a limit cannot use": (
        "api_limits",
        _typed("sin(T) <= 0.5"),
        f"The limit 'sin(T) <= 0.5' uses sin, which a limit cannot: the functions it can use are {FUNCTIONS}.",
    ),
    "an operator a limit cannot use": (
        "api_limits",
        _typed("T % 7 <= 3"),
        (
            "The limit 'T % 7 <= 3' cannot use 'T % 7': a limit is written with numbers, your factors, + - * / ** "
            f"and the functions {FUNCTIONS}."
        ),
    ),
    "a limit on a categorical factor that is not for one of its levels": (
        "api_limits",
        _typed("T + S <= 3", factors=WITH_SUPPLIER),
        (
            "The limit 'T + S <= 3' names S, which is categorical: write a limit for one of its levels as "
            "not (S == 'B' and 2*T + P > 10), which keeps the settings where that does not hold."
        ),
    ),
    "a limit for a level the factor does not have": (
        "api_limits",
        _typed("not (S == 'C' and T > 170)", factors=WITH_SUPPLIER),
        "The limit \"not (S == 'C' and T > 170)\" names the level 'C', which S does not have: A and B.",
    ),
    "limits that leave a level with nothing to run": (
        "api_limits",
        _typed("not (S == 'A' and T > 170)", "not (S == 'A' and T < 180)", factors=WITH_SUPPLIER),
        "No setting in your ranges meets every limit at S = A: loosen a limit, or widen a range.",
    ),
    "limits that never run a level": (
        "api_limits",
        _typed(
            "not (S == 'A' and R == 'X')",
            "not (S == 'A' and R == 'Y')",
            factors=[*WITH_SUPPLIER, {"name": "R", "low": "X", "high": "Y", "units": ""}],
        ),
        (
            "The limits cannot be kept together: The constraints leave no allowed run with S = 'A'. Remove that "
            "level from the factor, or loosen the constraints."
        ),
    ),
    "a limit on another factor": (
        "api_limits",
        _typed("T + Z <= 300"),
        "The limit 'T + Z <= 300' names Z, which is not one of your factors: T, P and F.",
    ),
    "a limit on no factor": ("api_limits", _typed("3 <= 5"), "The limit '3 <= 5' names none of your factors."),
    "a limit too long": (
        "api_limits",
        _typed("T + " * 130 + "P <= 3"),
        "The limit 'T + T + T + T + T + T + ...' is longer than 500 characters.",
    ),
    "a limit on one factor alone": (
        "api_make_design",
        lambda _: {
            "design_type": "full_factorial",
            "factors": FACTORS[:1],
            "constraints": [{"expression": "T <= 190"}],
        },
        "A limit on T alone narrows its range: set its low and high to the settings you can run, and remove the limit.",
    ),
    "limits that leave nothing": (
        "api_make_design",
        _limited("d_optimal", "T + P >= 300"),
        "No setting in your ranges meets every limit: loosen a limit, or widen a range.",
    ),
    "limits with a design that cannot keep to them": (
        "api_make_design",
        _limited("box_behnken", "T + 25*P <= 250"),
        (
            "The Box-Behnken design cannot keep its runs inside limits on the settings: choose the D-optimal or "
            "I-optimal design, or remove the limits."
        ),
    ),
    # What only a script, or a doctored workbook, could send.
    "limits the page did not write": (
        "api_make_design",
        lambda _: {"design_type": "d_optimal", "factors": FACTORS, "constraints": "T <= 190"},
        "The page sent limits this page did not write.",
    ),
    "too many limits": (
        "api_limits",
        _typed(*(f"T <= {190 + i}" for i in range(9))),
        "A study can have at most 8 limits on its settings.",
    ),
    "a note too long": (
        "api_limits",
        lambda _: {"factors": FACTORS, "constraints": [{"expression": "T <= 190", "note": "x" * 81}]},
        "A limit's note is at most 80 characters, on one line.",
    ),
    "a marked row the table does not have": (
        "api_limits",
        _typed(marked=[9]),  # the worked example's table has 8 corners and the center, rows 0 to 8
        "The page sent marked settings this page did not write.",
    ),
    "cuts from the center, which is no corner": (
        "api_limits",
        _typed(marked=[8], cuts={"marked": [8], "corner": 8, "values": [190, None, None]}),
        "The page sent marked settings this page did not write.",
    ),
    "a slice along one factor twice": (
        "api_limits",
        _typed("T <= 190", slice={"x": "T", "y": "T", "at": {}}),
        "The page sent a slice of the settings this page did not write.",
    ),
    # Runs as given, which the design catalog opens: they must fit the factors.
    # A factor's possible range: the lowest and highest settings the process can take (#1322).
    "possible range: not ranges": (
        "api_make_design",
        _make(design_type="full_factorial", possible=[0, 1]),
        "The page sent possible ranges this page did not write.",
    ),
    "possible range: of no numeric factor": (
        "api_make_design",
        _make(design_type="full_factorial", possible={"Z": [0, 1]}),
        "Only a numeric factor of the study has a possible range, and Z is none.",
    ),
    "possible range: a word for a bound": (
        "api_make_design",
        _make(design_type="full_factorial", possible={"P": ["low", None]}),
        "Factor P: its lowest and highest possible settings are numbers, or blank.",
    ),
    "possible range: above the factor's low": (
        "api_make_design",
        _make(design_type="full_factorial", possible={"P": [1.5, None]}),
        "Factor P: its range starts at 1, below its lowest possible setting.",
    ),
    "possible range: below the factor's high": (
        "api_make_design",
        _make(design_type="full_factorial", possible={"T": [None, 180]}),
        "Factor T: its range ends at 200, above its highest possible setting.",
    ),
    # Runs from a model of every run (#1374): a goal of the largest, the smallest or a target; numeric factors.
    # A device's pace, which the page measures and sends with a comparison (#1298).
    "candidates: a pace below 1": (
        "api_candidates",
        lambda _: {"factors": FACTORS, "model": "main_effects", "pace": 0.5},
        "pace must be a number from 1 to 100.",
    ),
    "simpler model: every result fitted exactly": (
        "api_simpler_model",
        lambda ex: {**ex["held"], "responses": [60.0 + row[2] / 10 for row in ex["held"]["rows"]]},
        (
            "The model fits every result exactly, so these runs leave no noise to judge a simpler model by: take out "
            "the terms whose coefficients are zero, in the list of terms."
        ),
    ),
    "suggested runs: a goal of learning": (
        "api_suggest_runs",
        lambda ex: {
            **ex["held"],
            "spec": {**ex["held"]["spec"], "response_info": {**ex["held"]["spec"]["response_info"], "goal": "learn"}},
            "responses": ex["simulated"]["responses"],
        },
        (
            "Runs from a model of every run are suggested for a goal of making the response as large or as small as "
            "it can be, or of bringing it to a target: choose that goal in [Design]."
        ),
    ),
    "suggested runs: a categorical factor": (
        "api_suggest_runs",
        lambda _: {
            "spec": {
                "design_type": "given",
                "factors": [{"name": "T", "low": 150, "high": 200}, {"name": "S", "low": "A", "high": "B"}],
                "response": "y",
                "response_info": {"goal": "maximize"},
                "model": "main_effects",
            },
            "columns": ["Std order", "Run order", "T", "S", "y"],
            "rows": [[1, 1, 150, "A", None], [2, 2, 200, "B", None]],
            "responses": [1.0, 2.0],
        },
        "Runs from a model of every run are suggested for numeric factors only on this page.",
    ),
    "suggested runs: too many": ("api_suggest_runs", _runs(n_runs=9), "Ask for 1 to 8 runs."),
    "suggested runs: too few results": (
        "api_suggest_runs",
        lambda ex: {**ex["held"], "responses": [*ex["simulated"]["responses"][:4], *[None] * 11]},
        "A model of every run needs at least 6 runs with a result here; this study has 4.",
    ),
    "suggested runs: too few results for a response held in its window": (
        "api_suggest_runs",
        _balanced(costs=[20.0, 21.0, 22.0, 23.0, *[None] * 11], windows={"Cost": [None, 21]}),
        "A model of every run needs at least 6 runs with a result for Yield and Cost; this study has 4.",
    ),
    "suggested runs: a window of one value": (
        "api_suggest_runs",
        _balanced(windows={"Cost": [21, 21]}),
        "The window of Cost is one value: widen it in [Learn] to hold runs inside it.",
    ),
    "suggested runs: a response held in its window with one result in every run": (
        "api_suggest_runs",
        _balanced(costs=[20.0] * 15, windows={"Cost": [None, 21]}),
        "The results of Cost are all the same, so no model can hold it inside a window.",
    ),
    "suggested runs: a curve that is one with the shift between the blocks": (
        "api_suggest_runs",
        lambda _: _cube_and_axial(),
        (
            "These runs cannot tell whether the response curves or the blocks differ: a curve over A, B and C and a "
            "shift between the blocks give the same results, and each would send the next runs elsewhere. Center runs "
            "in every block of the next study would settle it."
        ),
    ),
    "suggested runs: a factor changed only between the blocks": (
        "api_suggest_runs",
        lambda _: {
            "spec": {
                "design_type": "given",
                "factors": [{"name": "T", "low": 150, "high": 200}, {"name": "P", "low": 1, "high": 3}],
                "response": "y",
                "response_info": {"goal": "maximize"},
                "model": "main_effects",
                "options": {"n_blocks": 2},
            },
            "columns": ["Std order", "Run order", "Block", "T", "P", "y"],
            "rows": [[i + 1, i + 1, 1 + i // 3, 150 + 50 * (i // 3), 1 + i % 3, None] for i in range(6)],
            "responses": [1.0, 2.0, 4.0, 5.0, 7.0, 8.0],
        },
        (
            "The shifts between the blocks cannot be told apart from what T and P do, since the factors change from "
            "block to block and too little inside one. Make more runs inside a block first, at different settings, "
            "and enter their results."
        ),
    ),
    "given: no runs": (
        "api_make_design",
        _make(design_type="given", runs=[]),
        "The runs as given are not there: choose a design to make, or open the runs again.",
    ),
    "given: a run short of a factor": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1]]),
        "Run 1 does not give one setting for each of the 3 factors.",
    ),
    "given: a word for a number": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, "fast"]]),
        "Factor F: each run's setting must be a number.",
    ),
    "given: too many runs": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10]] * 2001),
        "Runs as given hold at most 2000 runs; these are 2001.",
    ),
    "given: too many factors": (
        "api_make_design",
        _make(
            design_type="given",
            factors=[{"name": f"X{i}", "low": 0, "high": 1} for i in range(41)],
            runs=[[0] * 41],
        ),
        "Runs as given take 1 to 40 factors on this page; you have 41.",
    ),
    "given: a block short": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10], [200, 3, 20]], blocks=[1]),
        "The runs as given need one block for each run, or none at all.",
    ),
    "given: a block that is no whole number": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10], [200, 3, 20]], blocks=[1, 1.5]),
        "Each run's block must be a whole number from 1.",
    ),
    "given: too many blocks": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10]] * 66, blocks=[b for b in range(1, 34) for _ in (0, 1)]),
        "Runs as given come in at most 32 blocks on this page.",
    ),
    "given: a whole plot short": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10], [200, 3, 20]], whole_plots=[1]),
        "The runs as given need one whole plot for each run, or none at all.",
    ),
    "given: a whole plot that is no whole number": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10], [200, 3, 20]], whole_plots=[1, 1.5]),
        "Each run's whole plot must be a whole number from 1.",
    ),
    "given: a whole plot for each run": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10], [200, 3, 20], [150, 3, 10]], whole_plots=[1, 2, 3]),
        "The whole plots must group the runs: two or more of them, and fewer than one for each run.",
    ),
    "given: whole plots with no factor set once for each": (
        "api_make_design",
        _make(
            design_type="given",
            runs=[[150, 1, 10], [200, 3, 20], [150, 3, 10], [200, 1, 20]],
            whole_plots=[1, 1, 2, 2],
        ),
        (
            "No factor keeps one setting inside every whole plot, so these groups are not whole plots: a factor "
            "that is hard to change is set once for each of them."
        ),
    ),
    "given: a whole plot and a plot row": (
        "api_make_design",
        _make(design_type="given", runs=EIGHT_RUNS, whole_plots=[1, 1, 1, 1, 2, 2, 2, 2], plot_rows=[1, 1, 2, 2] * 2),
        (
            "Give the runs' whole plots alone, their whole plots and their sub-plots, or their plot rows and their "
            "plot columns."
        ),
    ),
    "given: one sub-plot in each whole plot": (
        "api_make_design",
        _make(design_type="given", runs=EIGHT_RUNS, whole_plots=[1, 1, 1, 1, 2, 2, 2, 2], sub_plots=[1] * 8),
        (
            "Each whole plot holds one sub-plot, so the sub-plots split nothing: give the whole plots alone, or, if "
            "each sub-plot holds several whole plots, give the two columns the other way round."
        ),
    ),
    "given: plot rows that are the plot columns": (
        "api_make_design",
        _make(design_type="given", runs=EIGHT_RUNS, plot_rows=[1, 1, 1, 1, 2, 2, 2, 2], plot_columns=[1] * 4 + [2] * 4),
        "The plot rows and the plot columns are the same groups: give them as the whole plots alone.",
    ),
    "given: plot columns inside the plot rows": (
        "api_make_design",
        _make(
            design_type="given",
            runs=EIGHT_RUNS,
            plot_rows=[1, 1, 1, 1, 2, 2, 2, 2],
            plot_columns=[1, 1, 2, 2, 3, 3, 4, 4],
        ),
        (
            "The plot rows and plot columns do not cross: each lies inside one of the other. Give the larger as the "
            "whole plots and the smaller as the sub-plots."
        ),
    ),
    "given: plot rows with no factor set once for each": (
        "api_make_design",
        _make(design_type="given", runs=EIGHT_RUNS, plot_rows=[1, 1, 2, 2] * 2, plot_columns=[1, 2, 1, 2, 3, 4, 3, 4]),
        (
            "No factor keeps one setting inside every plot row, so these groups are not plot rows: a factor that is "
            "very hard to change is set once for each of them."
        ),
    ),
    "a factor very hard to change that is no factor": (
        "api_analyze_runs",
        lambda _: {
            **SPLIT_PLOT,
            "spec": {**SPLIT_PLOT["spec"], "options": {"hard_to_change": ["A"], "very_hard_to_change": ["Z"]}},
        },
        "Each factor that is very hard to change must be one of the study's factors.",
    ),
    "a factor of runs in plots named as the fit names the plots": (
        "api_analyze_runs",
        lambda _: {
            **SPLIT_PLOT,
            "spec": {**SPLIT_PLOT["spec"], "factors": factors_named("A", "SubPlot")},
            "columns": ["Std order", "Run order", "Whole plot", "A", "SubPlot", "y"],
        },
        "A factor of runs made in plots cannot be named SubPlot: the fit names the plots so.",
    ),
    "a factor both very hard and hard to change": (
        "api_analyze_runs",
        lambda _: {
            **SPLIT_PLOT,
            "spec": {**SPLIT_PLOT["spec"], "options": {"hard_to_change": ["A"], "very_hard_to_change": ["A"]}},
        },
        "A design with factors that are very hard to change has others that are hard to change, and no factor is both.",
    ),
    "given: a block for each run": (
        "api_make_design",
        _make(design_type="given", runs=[[150, 1, 10]] * 9, blocks=list(range(1, 10))),
        "Each run is in a block of its own, so the blocks leave nothing to compare: give the runs in fewer blocks.",
    ),
    # Runs added to a study, as Learn offers them.
    "add runs: an unknown way": (
        "api_add_runs",
        lambda ex: {**ex["held"], "kind": "teleport"},
        "Unknown way to add runs 'teleport'.",
    ),
    "add runs: a way the design does not take": (
        "api_add_runs",
        lambda ex: {**ex["held"], "kind": "foldover"},
        (
            "This study's runs cannot be extended that way: a fold-over takes a two-level design whose main effects "
            "are aliased with two-factor interactions."
        ),
    ),
    "add runs: outside the limits": (
        "api_add_runs",
        lambda _: {**HALF_FRACTION, "kind": "foldover"},
        "The runs of a fold-over would fall outside your limits on the settings.",
    ),
    "correlations: every run failed": (
        "api_correlations",
        lambda ex: {
            **ex["held"],
            "columns": [*ex["held"]["columns"], "Confirmation run"],
            "rows": [[*row, "failed"] for row in ex["held"]["rows"]],
        },
        "Every run of the design failed, so there are no runs to draw this map of.",
    ),
    "add runs: every run failed": (
        "api_add_runs",
        lambda ex: {
            **ex["held"],
            "kind": "optimal",
            "columns": [*ex["held"]["columns"], "Confirmation run"],
            "rows": [[*row, "failed"] for row in ex["held"]["rows"]],
        },
        "Every run of the design failed, so no runs can be chosen from them.",
    ),
    "add runs: none called for": (
        "api_add_runs",
        _runs(kind="recommended"),  # the worked example's results call for a new study, not runs added to this one
        "The results call for no runs to add to this study: see what the next step says.",
    ),
    "add runs: a run of the reader's own with a setting left blank": (
        "api_add_runs",
        lambda ex: {**ex["held"], "kind": "own", "settings": {"T": 160, "P": 2}},
        "Type the setting of F the run was made at, as a number.",
    ),
    "add runs: a run of the reader's own at no level of a categorical factor": (
        "api_add_runs",
        _supplied(kind="own", settings={"T": 160, "S": "newest"}),
        "Choose the level of S the run was made at: A or B.",
    ),
    "add runs: a mixture": (
        "api_add_runs",
        _mixed(kind="replicate"),
        "A mixture's runs are blends, and the runs [Learn] adds to a design are not.",
    ),
    # Mixtures: the factors are the components of a blend, each a proportion.
    "mixture: a categorical factor": (
        "api_make_design",
        _blend({"name": "S", "low": "old", "high": "new", "units": ""}),
        (
            "A mixture's factors are its components, each a proportion, and S is categorical: remove it, or choose "
            "a design for factors with ranges."
        ),
    ),
    "mixture: a process variable": (
        "api_make_design",
        _blend(FACTORS[0]),
        (
            "Factor T runs from 150 to 200, which is no proportion: each component of a mixture lies between 0 and "
            "1, so 20% is entered as 0.2. For a process variable, such as a temperature, choose the design "
            "'Mixture with process variables (optimal)' and mark T as one."
        ),
    ),
    "mixture with process variables: a range that is no proportion, not marked": (
        "api_make_design",
        _crossed(FACTORS[0]),
        (
            "Factor T runs from 150 to 200, which is no proportion: each component of a mixture lies between 0 and "
            "1, so 20% is entered as 0.2. If T is no part of the blend, mark it as a process variable."
        ),
    ),
    "mixture with process variables: a process variable with a word for a value": (
        "api_make_design",
        _crossed({**THICKNESS, "high": "thick"}),
        "Process variable Thickness: enter a number for both its low and its high value.",
    ),
    "mixture with process variables: a process variable's low above its high": (
        "api_make_design",
        _crossed({**THICKNESS, "low": 90}),
        "Process variable Thickness: the low value must be below the high value.",
    ),
    "mixture with process variables: no process variable": (
        "api_make_design",
        _crossed({**THICKNESS, "low": 0.1, "high": 0.5, "process": False}),
        (
            "The Mixture with process variables (optimal) design takes 2 components or more and 1 process variable "
            "or more, 8 factors at most; you have 4 components and 0 process variables."
        ),
    ),
    "mixture with process variables: a blending model it is not built for": (
        "api_make_design",
        _crossed(mixture_model="scheffe_special_cubic"),
        (
            "A mixture with process variables is built for the linear or quadratic blending model, not "
            "'scheffe_special_cubic'."
        ),
    ),
    "mixture with process variables: an unknown way for the process variables to enter": (
        "api_make_design",
        _crossed(process_model="nested"),
        "The process variables are crossed with the blending model, or added to it.",
    ),
    "mixture with process variables: fewer runs than coefficients": (
        "api_make_design",
        _crossed(budget=5),
        "This model has 12 coefficients, so the design has 12 to 60 runs.",
    ),
    "mixture with process variables: a model of a mixture alone": (
        "api_analyze_runs",
        _processed(model="scheffe_quadratic"),
        (
            "A mixture with process variables is analyzed with the linear or quadratic blending model, its process "
            "variables crossed with it or added to it, not 'scheffe_quadratic'."
        ),
    ),
    "mixture with process variables: too few completed runs": (
        "api_analyze_runs",
        lambda ex: {
            **ex["mixture_process"],
            "responses": [*ex["mixture_process"]["responses"][:5], *[None] * (len(ex["mixture_process"]["rows"]) - 5)],
        },
        (
            "This model has 12 coefficients, so it needs at least 12 completed runs, and 5 are complete. "
            "Still to run: 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16."
        ),
    ),
    "mixture with process variables: runs that cannot fit the model": (
        "api_analyze_runs",
        lambda ex: {
            **ex["mixture_process"],
            "rows": [ex["mixture_process"]["rows"][0][:2] + row[2:] for row in [ex["mixture_process"]["rows"][0]] * 16],
        },
        "These 16 runs cannot fit this model: only 1 of its 12 coefficients can be estimated from them.",
    ),
    "mixture with process variables: a setting the pictures are not drawn at": (
        "api_plots",
        _processed(process_at={"Thickness": "top"}),
        "Draw the blends at the low, the middle or the high value of each process variable.",
    ),
    "mixture with process variables: the settings for a target": (
        "api_target_settings",
        _processed(),
        "The settings that meet a target are not yet offered for a mixture with process variables.",
    ),
    "mixture: a word for a bound": (
        "api_make_design",
        _blend({"name": "A", "high": "most"}),
        "Component A: enter its lower and upper proportions as numbers, or leave them blank for 0 and 1.",
    ),
    "mixture: a lower bound above the upper": (
        "api_make_design",
        _blend({"name": "A", "low": 0.6, "high": 0.4}, design_type="extreme_vertices"),
        "Component A: its lower proportion must be below its upper proportion.",
    ),
    "mixture: too few components": (
        "api_make_design",
        lambda _: {"design_type": "simplex_lattice", "factors": COMPONENTS[:2]},
        "The Simplex lattice (mixture) design takes 3 to 6 components on this page; you have 2.",
    ),
    "mixture: too many components": (
        "api_make_design",
        lambda _: {"design_type": "simplex_centroid", "factors": [{"name": n, "low": 0, "high": 1} for n in "ABCDE"]},
        "The Simplex centroid (mixture) design takes 3 to 4 components on this page; you have 5.",
    ),
    "mixture: lower bounds above 1 in all": (
        "api_make_design",
        _blend({"name": "A", "low": 0.5}, {"name": "B", "low": 0.4}, {"name": "C", "low": 0.3}),
        (
            "The lower proportions sum to 1.2, and must sum to less than 1: above 1 no blend gives every component "
            "its lower proportion, and at 1 only one blend does. Lower some of them."
        ),
    ),
    "mixture: upper bounds below 1 in all": (
        "api_make_design",
        _blend({"name": "A", "high": 0.3}, {"name": "B", "high": 0.3}, {"name": "C", "high": 0.3}),
        (
            "The upper proportions sum to 0.9, and must sum to more than 1: below 1 no blend of the components "
            "reaches 1, and at 1 only one does. Raise some of them."
        ),
    ),
    "mixture: a simplex design with bounds": (
        "api_make_design",
        _blend({"name": "A", "low": 0.1}, {"name": "C", "high": 0.8}),
        (
            "The Simplex lattice (mixture) design covers every blend, each component from 0 to 1, and A and C have "
            "bounds: choose extreme vertices for a mixture with bounds."
        ),
    ),
    "mixture: extreme vertices without a bound": (
        "api_make_design",
        _blend(design_type="extreme_vertices"),
        (
            "Extreme vertices are for a mixture with bounds: give a component a lower or upper proportion, or a "
            "limit, or choose the simplex lattice or simplex centroid."
        ),
    ),
    "mixture: a lattice of degree 3": (
        "api_make_design",
        _blend(lattice_degree=3),
        "A simplex lattice's degree is 1 or 2 on this page.",
    ),
    "mixture: extreme vertices for the special cubic model": (
        "api_make_design",
        _blend({"name": "A", "high": 0.6}, design_type="extreme_vertices", mixture_model="scheffe_special_cubic"),
        "Extreme vertices are built for the linear or quadratic blending model, not 'scheffe_special_cubic'.",
    ),
    "mixture: extreme vertices past the region's own face dimension": (
        "api_make_design",
        _blend({"name": "A", "high": 0.6}, design_type="extreme_vertices", face_dimension=3),
        (
            "With 3 components the faces go up to dimension 2, whose centroid is the overall centroid: choose a "
            "whole number from 0, the vertices alone, to 2, not 3."
        ),
    ),
    "mixture: the vertices alone, too few for the quadratic model": (
        "api_make_design",
        _blend({"name": "A", "high": 0.6}, design_type="extreme_vertices", face_dimension=0),
        (
            "The blends up to dimension 0 cannot estimate the quadratic blending model in your bounds: choose more "
            "blends, or linear blending."
        ),
    ),
    "mixture: more runs than a study holds": (
        "api_make_design",
        _blend(
            *({"name": n, "low": 0.1, "high": 0.3, "units": ""} for n in "ABCDEF"),
            design_type="extreme_vertices",
            mixture_model="scheffe_linear",
            face_dimension=5,
            n_replicates=10,
        ),
        "These blends make 2130 runs, and a study holds 2000 at most: choose fewer blends or replicates.",
    ),
    "mixture: limits on a simplex lattice": (
        "api_make_design",
        _blend(constraints=[{"expression": "A + B <= 0.8"}]),
        (
            "The Simplex lattice (mixture) design covers every blend, and cannot keep its blends inside your limits: "
            "choose extreme vertices, or remove the limits."
        ),
    ),
    "mixture: limits on a mixture with process variables": (
        "api_make_design",
        _crossed(constraints=[{"expression": "A + B <= 0.8"}]),
        "Limits on a mixture with process variables are not yet offered on this page: remove the limits.",
    ),
    "mixture: a limit not straight in the proportions": (
        "api_make_design",
        _blend(design_type="extreme_vertices", constraints=[{"expression": "A * B <= 0.1"}]),
        CURVED_BLEND,
    ),
    "mixture: limits that leave no blend": (
        "api_make_design",
        _blend(
            design_type="extreme_vertices", constraints=[{"expression": "A + B <= 0.3"}, {"expression": "A >= 0.5"}]
        ),
        "No blend in your bounds meets every limit: loosen a limit, or widen a bound.",
    ),
    "mixture: limits that leave one blend": (
        "api_make_design",
        _blend(
            design_type="extreme_vertices", constraints=[{"expression": "A + B <= 0.5"}, {"expression": "A >= 0.5"}]
        ),
        "Your bounds and limits leave one blend only: loosen a limit, or widen a bound.",
    ),
    "mixture: a model for factors with ranges": (
        "api_analyze_runs",
        _mixed(model="quadratic"),
        "A mixture is analyzed with the linear, quadratic or special cubic blending model, not 'quadratic'.",
    ),
    "mixture: a process for factors with ranges": (
        "api_simulate",
        _mixed(scenario="reactor"),
        (
            "The process 'A typical process' is for factors with ranges: a mixture's results are simulated from 'A "
            "synergy and an antagonism'."
        ),
    ),
    "mixture: a mixture's process for factors with ranges": (
        "api_simulate",
        _runs(scenario="blend"),
        (
            "The process 'A synergy and an antagonism' is for a mixture's components: choose another for factors "
            "with ranges."
        ),
    ),
    "curves: a curve the page did not write": (
        "api_functional",
        _curved(curve={"label": "Colour"}),
        "The page sent a curve this page did not write.",
    ),
    "curves: a point along the curve that is no number": (
        "api_functional",
        _curved(curve={"argument": {"values": [0, "soon", 2]}}),
        "The page sent a curve this page did not write.",
    ),
    "curves: target settings that are not settings": (
        "api_functional",
        lambda ex: {**_curved()(ex), "target": [0, 1, 2], "held": "B"},
        "The page sent settings this page did not write.",
    ),
    "curves: points along the curve that do not rise": (
        "api_functional",
        _curved(curve={"argument": {"values": [0, 2, 1]}}),
        "A curve is read at 3 to 1000 points along it, each one after the point before.",
    ),
    "curves: for a study that measures none": (
        "api_functional",
        lambda ex: {**ex["held"], "curves": [None] * len(ex["held"]["rows"])},
        "This study measures no curve: describe the curve each run gives, then paste the curves.",
    ),
    "curves: of a mixture": (
        "api_functional",
        _curved("mixture"),
        "A mixture's curves are not analyzed on this page yet.",
    ),
    "curves: fewer than the runs": (
        "api_functional",
        _curved(curves=[[0.0, 1.0, 2.0]]),
        "1 curves were sent for 15 runs.",
    ),
    "curves: a curve of the wrong length": (
        "api_functional",
        lambda ex: {**_curved()(ex), "curves": [[0.0, 1.0], *_curved()(ex)["curves"][1:]]},
        "Each run's curve holds 3 values, one per point along it, or blanks.",
    ),
    "curves: a target with no value": (
        "api_functional",
        _curved(target=[None, None, None]),
        "Enter the target curve: at least one value along it.",
    ),
    "curves: a target search at a level a factor lacks": (
        "api_functional",
        lambda ex: {**_curved("supplied")(ex), "model": "main_effects", "target": [0, 1, 2], "held": {"S": "Z"}},
        "S at Z is none of its levels, A and B.",
    ),
    "curves: a Curves sheet read at other points": (
        "api_read_workbook",
        _workbook(_curve_sheet(lambda runs: pd.DataFrame({"Run order": runs["Run order"], 0: 0.0, 1: 1.0, 5: 2.0}))),
        "The Curves sheet's columns are not the points along the curve this study reads it at.",
    ),
    "curves: a Curves sheet that lists a run twice": (
        "api_read_workbook",
        _workbook(_curve_sheet(lambda runs: pd.DataFrame({"Run order": 1, 0: 0.0, 1: [1.0] * len(runs), 2: 2.0}))),
        "The Curves sheet lists one run order twice: each run has one row there.",
    ),
    "curves: a Curves sheet without run orders, short of runs": (
        "api_read_workbook",
        _workbook(_curve_sheet(lambda _: pd.DataFrame({0: [0.0], 1: [1.0], 2: [2.0]}))),
        "The Curves sheet has 1 rows for 15 runs.",
    ),
    "correlation map: a mixture": (
        "api_correlations",
        _mixed(),
        "A mixture's components sum to one, so they move together by design: no map is drawn.",
    ),
    "correlation map: a factor of three levels": (
        "api_correlations",
        _spec(factors=[*FACTORS[:2], {"name": "S", "type": "categorical", "levels": ["A", "B", "C"]}]),
        "This map is for factors with ranges or of two levels, not for one of three levels or more.",
    ),
    # Factors that are hard to change: a design that sets them once for a group of runs.
    "hard to change: no factor of the study": (
        "api_make_design",
        lambda _: {"design_type": "d_optimal", "factors": FACTORS, "hard_to_change": ["Z"]},
        "Each factor that is hard to change must be one of the study's factors.",
    ),
    "hard to change: in blocks": (
        "api_make_design",
        lambda _: {"design_type": "d_optimal", "factors": FACTORS, "hard_to_change": ["T", "P"], "n_blocks": 2},
        (
            "A design that sets T and P once for a group of runs is not made in blocks on this page yet: "
            "set the blocks to 1, or mark no factor as hard to change."
        ),
    ),
    "hard to change: a run in no whole plot": (
        "api_analyze_runs",
        lambda _: {
            **SPLIT_PLOT,
            "rows": [[*row[:2], None if row[0] == 4 else row[2], *row[3:]] for row in SPLIT_PLOT["rows"]],
            "responses": [1.0, 2.0, 3.0, 4.5],
            "model": "main_effects",
        },
        "Each run needs a whole number in the Whole plot column.",
    ),
    "hard to change: runs added": (
        "api_add_runs",
        lambda _: {**SPLIT_PLOT, "kind": "replicate"},
        "This design sets a factor once for each group of runs, and the runs [Learn] adds are made one by one.",
    ),
    "correlation map: more factors than the page models the interactions of": (
        "api_correlations",
        lambda _: _screening(13),
        "This map is drawn for 2 to 12 factors, and the study has 13.",
    ),
}


@pytest.fixture(scope="module")
def example(worked_example: dict[str, Any], api) -> Example:
    """Return the worked example with its workbook, a 9-run DSD that cannot fit the quadratic model, and a mixture.

    The mixture is a simplex lattice in three components, with results simulated from a blend. ``nested`` is a
    study of batches within suppliers, three runs of each, with the model that says so.
    """
    supplier = {"name": "Supplier", "type": "categorical", "levels": ["X", "Y", "Z"]}
    batch = {"name": "Batch", "type": "categorical", "levels": ["first", "second"]}
    within = {"design_type": "full_factorial", "factors": [supplier, batch], "n_center_points": 0, "n_replicates": 3}
    batches = api.ok("api_make_design", within)
    nested = {key: batches[key] for key in ("spec", "columns", "rows")}
    nested |= {"responses": [40.0 + (7 * run) % 5 for run in range(batches["n_runs"])]}
    nested |= {"model": {"terms": [["Supplier"], ["Supplier", "Batch"]]}}
    # 13 runs in 6 factors: fewer than the 28 coefficients of a quadratic.
    six = factors_named(*"ABCDEF")
    dsd = api.ok("api_make_design", {"design_type": "dsd", "factors": six, "n_center_points": 1})
    lattice = api.ok("api_make_design", {"design_type": "simplex_lattice", "factors": COMPONENTS})
    mixture = {key: lattice[key] for key in ("spec", "columns", "rows")}
    responses = api.ok("api_simulate", mixture)["responses"]
    crossed = api.ok("api_make_design", {"design_type": "mixture_process", "factors": [*COMPONENTS, THICKNESS]})
    processed = {key: crossed[key] for key in ("spec", "columns", "rows")}
    return {
        **worked_example,
        "workbook": workbook_of(api, worked_example["design"]),
        "dsd": {key: dsd[key] for key in ("spec", "columns", "rows")},
        "mixture": {**mixture, "responses": responses},
        "mixture_process": {**processed, "responses": api.ok("api_simulate", processed)["responses"]},
        "nested": nested,
    }


def refusal(api, example: Example, case: str) -> str:
    """Return the message the page shows for one case of ``REFUSALS``.

    ``api_limits`` describes a limit that cannot be read, or limits no design can keep to, and
    goes on describing the others, so its message is the reply's ``refusal``, which holds the
    brief back; only a request the page did not write is refused outright.
    """
    fn, request, _ = REFUSALS[case]
    if fn == "api_plots":
        pytest.importorskip("plotly", reason="the page installs plotly for its first chart")
    answer = api.reply(fn, request(example))
    if fn == "api_limits" and answer["ok"]:
        assert answer["result"]["refusal"], "api_limits described limits it should hold the brief back for"
        return answer["result"]["refusal"]
    assert not answer["ok"], f"{fn} accepted a request it should refuse"
    return answer["error"]


@pytest.mark.parametrize("case", REFUSALS)
def test_each_refusal_says_what_is_wrong(api, example, case):
    assert refusal(api, example, case) == REFUSALS[case][2]


def _messages(node: ast.expr) -> list[ast.expr]:
    """List the messages a ``raise ValueError(...)`` can carry: both sides of a conditional message."""
    if isinstance(node, ast.IfExp):
        return [*_messages(node.body), *_messages(node.orelse)]
    return [node]


def _pattern(node: ast.expr) -> re.Pattern:
    """Match the text a message makes: an f-string's fields match anything."""
    if isinstance(node, ast.Constant):
        return re.compile(re.escape(str(node.value)))
    if isinstance(node, ast.JoinedStr):
        parts = [re.escape(str(v.value)) if isinstance(v, ast.Constant) else ".*?" for v in node.values]
        return re.compile("".join(parts), re.DOTALL)
    message = f"web/bootstrap.py raises ValueError with {ast.unparse(node)}, which this test cannot read"
    raise AssertionError(message)


def refusals_in_bootstrap() -> dict[str, re.Pattern]:
    """Every message ``web/bootstrap.py`` raises a refusal with: its source, and the pattern its text matches."""
    tree = ast.parse((WEB / "bootstrap.py").read_text(encoding="utf-8"))
    return {
        ast.unparse(message): _pattern(message)
        for node in ast.walk(tree)
        if isinstance(node, ast.Raise)
        and isinstance(node.exc, ast.Call)
        and getattr(node.exc.func, "id", None) in ("ValueError", "StepToTakeError")
        for message in _messages(node.exc.args[0])
    }


def test_a_model_term_from_the_library_is_checked_before_it_enters_a_formula(bootstrap):
    assert bootstrap._checked_term("I(T ** 2)", ["T"]) == "I(T ** 2)"
    with pytest.raises(ValueError, match="Unexpected model term"):
        bootstrap._checked_term("os.system", ["T"])


def test_every_refusal_bootstrap_can_make_has_a_case_here(api, bootstrap, example):
    """A ``raise ValueError`` added to ``web/bootstrap.py`` must come with a case in ``REFUSALS``."""
    shown = [refusal(api, example, case) for case in REFUSALS]
    # A guard on what the library returns, which no request reaches: its message is read off a direct call.
    with pytest.raises(ValueError, match="Unexpected model term") as guard:
        bootstrap._checked_term("os.system", ["T"])
    shown.append(str(guard.value))
    patterns = refusals_in_bootstrap()
    assert len(patterns) >= 25, "the reading of web/bootstrap.py found its refusals"
    untested = [text for text, p in patterns.items() if not any(p.fullmatch(message) for message in shown)]
    assert not untested, f"no case in REFUSALS makes the page show: {untested}"


def test_a_refusal_that_is_a_step_for_the_reader_is_marked_so(api, example):
    """Of the runs a model of every run suggests: what to choose, enter or widen is ochre, and the rest is red."""
    marked = {}
    for name, (fn, request, _) in REFUSALS.items():
        if fn == "api_suggest_runs":
            marked[name.removeprefix("suggested runs: ")] = api.reply(fn, request(example)).get("todo", False)
    assert marked == {
        "a goal of learning": True,
        "a categorical factor": False,
        "too many": False,
        "too few results": True,
        "too few results for a response held in its window": True,
        "a window of one value": True,
        "a response held in its window with one result in every run": False,
        "a curve that is one with the shift between the blocks": True,
        "a factor changed only between the blocks": True,
    }
