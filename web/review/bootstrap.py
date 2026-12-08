"""Python glue between the review page and the reviewer's checks.

Pyodide loads this file into the page's worker (``web/review/worker.js``). The page calls the
``api_*`` functions at the bottom; each takes and returns a JSON string, so only plain text crosses
into JavaScript. ``api_call`` runs one tool of the process-improve registry and returns its line of
the trace; ``api_report`` checks a review against the lines made here and draws its page.

The recorder, the checker, the script builder and the page are the doe-reviewer skill's own files
(``skills/doe-reviewer/scripts``). The build packs them beside this page and the worker puts them on
Python's path, so a review is checked in the browser by the code that checks it anywhere else.

Security
--------
A review and its calls can come from a language model that read a document nobody vetted. A call's
id and input are checked before the tool runs; the tools validate their own inputs; a review is drawn
only when it passes the checker; every text is escaped where the page is written; and the only link
the page takes is one into Factorial itself.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import render
import reproduce
import review_tool
from review_schema import Review, rating

if TYPE_CHECKING:
    from collections.abc import Callable

#: The only link a report takes: a study packed after the ``#`` of the app's own address.
STUDY_LINK = "https://factori.al/#c="

#: The most calls one review makes here, and the most text the page sends with one request.
MAX_CALLS = 200
MAX_REQUEST = 8 * 2**20

#: What the table says each tool does, in seven to ten words. A tool with no line here is described by the first
#: ten words of its own description.
ABOUT = {
    "analyze_experiment": "Fits a model to the runs and tests its terms",
    "analyze_omars": "Analyzes a definitive screening or OMARS design in stages",
    "augment_design": "Adds runs to a design that was already run",
    "boxplot": "Draws boxplots of numeric columns, one box per group",
    "compare_designs": "Scores several designs side by side for one model",
    "confidence_interval": "Gives a confidence interval for the center of values",
    "control_chart": "Builds a control chart and marks points beyond limits",
    "correct_batch_midcourse": "Corrects simulated bioreactor batches mid-course and compares final quality",
    "create_factorial_design": "Creates a two-level full factorial design in coded units",
    "create_simulator": "Creates a hidden process simulator to practice experiments on",
    "decompose_batch_quality_variance": "Splits batch-to-batch quality variance into its separate sources",
    "detect_multivariate_outliers": "Finds unusual rows using PCA, by SPE and Hotelling's T²",
    "detect_outliers": "Finds outliers in a list with the ESD test",
    "doe_knowledge": "Looks up design-of-experiments knowledge: design types, rules and terms",
    "evaluate_batch_control_policy": "Compares batch operating policies over a simulated bioreactor campaign",
    "evaluate_design": "Scores a design: efficiency, aliasing, power and degrees of freedom",
    "extract_batch_features": "Summarizes each batch's time series as a few features",
    "find_elbow": "Finds the elbow where a curve turns steep to flat",
    "fit_gaussian_process": "Fits a Gaussian process that passes through every run",
    "fit_linear_model": "Fits a linear model from a formula you write",
    "fit_pca": "Fits a principal component model to a numeric table",
    "fit_pls": "Fits a PLS regression model linking X to Y",
    "generate_design": "Generates a design: factorial, fractional, response surface, optimal or mixture",
    "interaction_components": "Splits three-level interactions into orthogonal two-degree-of-freedom components",
    "median_absolute_deviation": "Computes the median absolute deviation, a robust spread measure",
    "multistratum_anova": "Analyzes variance of designs run in groups, such as split-plots",
    "mva_explain": "Explains why some rows sit apart in a multivariate model",
    "mva_fit": "Adds a PCA or PLS model to a session",
    "mva_open": "Opens a multivariate analysis session on a data table",
    "mva_predict": "Projects rows through a model of a multivariate session",
    "mva_script": "Writes the Python that rebuilds a session's multivariate models",
    "normality_test": "Tests whether values are consistent with a normal distribution",
    "optimize_responses": "Finds factor settings that best meet the response goals",
    "pca_predict": "Projects new observations into a fitted PCA model",
    "pls_predict": "Predicts Y for new observations from a fitted PLS model",
    "process_capability": "Computes the capability index Cpk against the specification limits",
    "query_concept_graph": "Queries the textbook's graph of design terms, in Cypher",
    "read_run_sheet": "Reads a filled run sheet back into runs and results",
    "recommend_next_step": "Decides the next round of experiments from results so far",
    "recommend_strategy": "Recommends a staged experimental strategy for a described problem",
    "repeated_median": "Computes the repeated median slope, a robust slope estimate",
    "reveal_simulator": "Reveals the hidden model behind a practice simulator",
    "robust_regression": "Fits a straight line that resists outliers in the data",
    "robust_scale_sn": "Computes the Sn estimate, a robust measure of spread",
    "robust_summary_stats": "Summarizes values with classical and robust statistics side by side",
    "scale_data": "Centers each column and scales it to unit variance",
    "search_design_catalog": "Searches the catalog of designs printed in books and papers",
    "select_analysis_recipe": "Matches a request to a predefined step-by-step analysis recipe",
    "sensory_analyze_descriptive": "Runs the descriptive sensory panel analysis from start to finish",
    "sensory_panel_check": "Assesses how well each panelist of a sensory panel performs",
    "sensory_reshape_to_long": "Reshapes sensory panel data into one row per rating",
    "sensory_validate_descriptive": "Checks descriptive sensory panel data against the expected layout",
    "simulate_batch_campaign": "Simulates a campaign of bioreactor batches under one policy",
    "simulate_design_performance": "Simulates how well designs recover an expected process model",
    "simulate_process": "Runs a practice simulator at the factor settings given",
    "suggest_next_runs": "Proposes the next runs from a model of all runs",
    "trade_off_table": "Shows which two-level designs fit each budget of runs",
    "ttest_paired_samples": "Tests whether paired measurements differ on average, pair by pair",
    "ttest_two_samples": "Tests whether the means of two independent groups differ",
    "variance_components": "Estimates how much each grouping contributes to the spread",
    "visualize_doe": "Draws a chart of a design or a fitted model",
    "within_between_variance": "Splits variability into its within-group and between-group parts",
    "write_run_sheet": "Writes the runs as a run sheet to fill in",
    "yates_table": "Computes effects of a full factorial by Yates's algorithm",
}


# ---------------------------------------------------------------------------
# Plain JSON
# ---------------------------------------------------------------------------


def _clean(value: object) -> object:
    """Return ``value`` as JSON can hold it: NaN and infinity as null, anything that is not JSON as its text."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value if value is None or isinstance(value, str | int | bool) else str(value)


def _request(payload: str) -> dict:
    """Return the page's request, read from its JSON."""
    if len(payload) > MAX_REQUEST:
        raise ValueError("The request is larger than the page sends.")
    request = json.loads(payload or "{}")
    if not isinstance(request, dict):
        raise TypeError("A request is a JSON object.")
    return request


def _reply(fn: Callable[[dict], dict], payload: str) -> str:
    """Run ``fn`` on the page's request and return its answer, or the reason it was refused, as JSON."""
    try:
        return json.dumps({"ok": True, **fn(_request(payload))}, allow_nan=False)
    except (KeyError, TypeError, ValueError) as error:
        return json.dumps({"ok": False, "error": str(error)})


# ---------------------------------------------------------------------------
# What the page asks
# ---------------------------------------------------------------------------


def _tools(_: dict) -> dict:
    specs = sorted(review_tool._registry().get_tool_specs(), key=lambda spec: spec["name"])
    first_words = {spec["name"]: " ".join(spec["description"].split()[:10]) for spec in specs}
    return {"tools": [{"name": name, "about": ABOUT.get(name, words)} for name, words in first_words.items()]}


def _call(request: dict) -> dict:
    call_id, tool, tool_input = request["id"], request["tool"], request["input"]
    if not (isinstance(call_id, str) and reproduce.CALL_ID.fullmatch(call_id)):
        raise ValueError("A call's id is T and a number, such as T1.")
    if not isinstance(tool, str) or not isinstance(tool_input, dict):
        raise TypeError("A call names a tool and gives its input as an object.")
    return {"call": _clean(review_tool.run(tool, tool_input, call_id))}


def _report(request: dict) -> dict:
    review, calls, link = request["review"], request["calls"], request.get("link")
    if not isinstance(calls, list) or len(calls) > MAX_CALLS:
        raise ValueError(f"A review has at most {MAX_CALLS} calls.")
    if link is not None and not (isinstance(link, str) and link.startswith(STUDY_LINK)):
        raise ValueError("A report links only to a study in Factorial.")
    trace = {call["id"]: call for call in calls}
    opens = (link, str(request.get("said", "runs")))
    html = render.drawn(json.dumps(review), trace, opens, request.get("document"))
    return {
        "html": html,
        "script": reproduce.script(review, calls),
        "rating": rating(Review.model_validate(review)),
        "title": str(review["title"]),
    }


def api_tools(payload: str) -> str:
    """Return every tool the registry holds, with the short line the table shows for it."""
    return _reply(_tools, payload)


def api_call(payload: str) -> str:
    """Run one tool call, ``{id, tool, input}``, and return its line of the trace: how it ended and what it gave."""
    return _reply(_call, payload)


def api_report(payload: str) -> str:
    """Check a review against the calls made here and return its page, its script and its verdict.

    A review that fails a check is refused with what is wrong with it, one line for each fault, and no page is drawn.
    """
    return _reply(_report, payload)
