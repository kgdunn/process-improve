"""(c) Kevin Dunn, 2010-2026. MIT License.

Agent-callable tool wrappers for designed experiments.

Pydantic input contract (ENG-04 / ENG-10): each tool pairs its
``@tool_spec`` decorator with a ``BaseModel`` carrying
``ConfigDict(extra="forbid")``; the function receives the parsed
model as its single positional argument.

ENG-02: each tool now lives in its own module under ``_tools/``. This module
is the aggregator that ``process_improve.tool_spec`` discovery imports; importing
it pulls in every tool submodule (running their ``@tool_spec`` decorators and
``_register`` calls). The import order below is load-bearing: it fixes the
``@tool_spec`` decorator execution order, which in turn fixes the registry
insertion order and therefore the order tool specs are emitted in. Do not
reorder it - hence the file-level ``isort`` opt-out.
"""

# ruff: noqa: I001  -- import order below is significant (see module docstring)
from __future__ import annotations

from process_improve.experiments._tools import _EXPERIMENTS_TOOL_NAMES
from process_improve.tool_spec import get_tool_specs

# Tool submodules, imported in their original source order so the @tool_spec
# decorators register in the same order as before the ENG-02 split.
from process_improve.experiments._tools.create_factorial_design import create_factorial_design
from process_improve.experiments._tools.fit_linear_model import fit_linear_model
from process_improve.experiments._tools.generate_design import generate_design_tool
from process_improve.experiments._tools.evaluate_design import evaluate_design_tool
from process_improve.experiments._tools.analyze_experiment import analyze_experiment_tool
from process_improve.experiments._tools.optimize_responses import optimize_responses_tool
from process_improve.experiments._tools.augment_design import augment_design_tool
from process_improve.experiments._tools.visualize_doe import visualize_doe_tool
from process_improve.experiments._tools.doe_knowledge import doe_knowledge_tool
from process_improve.experiments._tools.recommend_strategy import recommend_strategy_tool
from process_improve.experiments._tools.trade_off_table import trade_off_table_tool
from process_improve.experiments._tools.search_design_catalog import search_design_catalog_tool

# Tools added since the split, appended so the tools before keep their place in the spec order.
from process_improve.experiments._tools.analyze_omars import analyze_omars_tool
from process_improve.experiments._tools.recommend_next_step import recommend_next_step_tool
from process_improve.experiments._tools.run_sheet import read_run_sheet_tool, write_run_sheet_tool
from process_improve.experiments._tools.simulate_design_performance import simulate_design_performance_tool
from process_improve.experiments._tools.compare_designs import compare_designs_tool
from process_improve.experiments._tools.suggest_next_runs import suggest_next_runs_tool
from process_improve.experiments._tools.fit_gaussian_process import fit_gaussian_process_tool
from process_improve.experiments._tools.variance_components import variance_components_tool
from process_improve.experiments._tools.multistratum_anova import multistratum_anova_tool
from process_improve.experiments._tools.yates_table import yates_table_tool
from process_improve.experiments._tools.interaction_components import interaction_components_tool
from process_improve.experiments._tools.query_concept_graph import query_concept_graph_tool
from process_improve.experiments._tools.covering_array import covering_array_tool
from process_improve.experiments._tools.combination_coverage import combination_coverage_tool
from process_improve.experiments._tools.life_test import accelerated_life_test_plan_tool, analyze_life_test_tool
from process_improve.experiments._tools.nonlinear_design import fit_nonlinear_tool, nonlinear_design_tool
from process_improve.experiments._tools.analyze_go_ssd import analyze_go_ssd_tool
from process_improve.experiments._tools.open_in_factorial import open_in_factorial_tool

__all__ = [
    "accelerated_life_test_plan_tool",
    "analyze_experiment_tool",
    "analyze_go_ssd_tool",
    "analyze_life_test_tool",
    "analyze_omars_tool",
    "augment_design_tool",
    "combination_coverage_tool",
    "compare_designs_tool",
    "covering_array_tool",
    "create_factorial_design",
    "doe_knowledge_tool",
    "evaluate_design_tool",
    "fit_gaussian_process_tool",
    "fit_linear_model",
    "fit_nonlinear_tool",
    "generate_design_tool",
    "get_experiments_tool_specs",
    "interaction_components_tool",
    "multistratum_anova_tool",
    "nonlinear_design_tool",
    "open_in_factorial_tool",
    "optimize_responses_tool",
    "query_concept_graph_tool",
    "read_run_sheet_tool",
    "recommend_next_step_tool",
    "recommend_strategy_tool",
    "search_design_catalog_tool",
    "simulate_design_performance_tool",
    "suggest_next_runs_tool",
    "trade_off_table_tool",
    "variance_components_tool",
    "visualize_doe_tool",
    "write_run_sheet_tool",
    "yates_table_tool",
]


def get_experiments_tool_specs() -> list[dict]:
    """Return tool specs for all experiments tools registered in this module."""
    return get_tool_specs(names=_EXPERIMENTS_TOOL_NAMES)
