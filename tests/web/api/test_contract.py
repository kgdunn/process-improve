"""The contract between the page's JavaScript and its Python: what each reply must hold.

``web/app.js``, ``web/limits.js`` (with ``web/corners.js`` and ``web/picture.js``), ``web/charts.js``
and ``web/python.js`` read the replies of ``web/bootstrap.py`` key by key. A key renamed on one side
and not the other breaks the page without breaking any Python, so ``READS`` lists every key the
JavaScript reads and the type it expects, and each entry point's reply is checked against it.
"""

from __future__ import annotations

import functools
import json
import re
import sys
import types
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tests.web._support import FACTORS, correlated_study, held_of, source

if TYPE_CHECKING:
    from collections.abc import Callable

#: What the page reads from each reply's result, and the type it expects there. ``a.b`` is a key
#: inside a key, ``a[]`` each item of a list, ``a{}`` each value of a dict, and a bare ``[]`` each
#: item of the lists reached so far. ``?`` allows null. A list may be empty unless it is followed
#: by ``[]``: then it must hold something, so the check reaches its items.
READS: dict[str, list[str]] = {
    "catalogue": [
        "demo.design.design_type: str",
        "demo.design.response: str",
        "demo.design.n_center_points: int",
        "demo.design.factors[].name: str",
        "demo.design.factors[].low: number",
        "demo.design.factors[].high: number",
        "demo.design.factors[].units: str",
        "demo.design.response_info.label: str",
        "demo.design.response_info.units: str",
        "demo.design.response_info.goal: str",
        "demo.design.response_info.typical: number",
        "demo.design.response_info.noise: number",
        "demo.design.response_info.smallest_change: number",
        "demo.design.aim: str",
        "demo.scenario: str",
        "demo.sigma: number",
        "demo.model: str",
        "demo.seed: int",
        "version: str?",
        "runtime.python: str",
        "runtime.packages{}: str",
        "runtime.pyodide: str?",
    ],
    "design": [
        "n_runs: int",
        "columns[]: str",
        "rows[]: list",
        "model: str",
        "outside_range: list",
        "facts.center_runs: int",
        "facts.notes[]: str",
        "spec.design_type: str",
        "spec.response: str",
        "spec.model: str",
        "spec.options: dict",
        "spec.factors[].name: str",
        "spec.factors[].low: number",
        "spec.factors[].high: number",
        "spec.factors[].units: str",
        "spec.response_info.label: str",
        "spec.response_info.units: str",
        "spec.aim: str",
    ],
    "simulation": [
        "scenario: str",
        "label: str",
        "sigma: number",
        "seed: int",
        "responses[]: number",
        "equation: str",
        "inactive: list",
        "truth[].term: str",
        "truth[].coefficient: number",
    ],
    "analysis": [
        "spec.factors[].name: str",
        "lone_blocks: str?",
        "left_to_centers: str?",
        "model: str",
        "formula: str",
        "equation: str",
        "n_completed: int",
        "pending_runs: list",
        "failed_runs: list",
        "notes: list",
        "summary.r_squared: number?",
        "summary.r_squared_adj: number?",
        "summary.r_squared_pred: number?",
        "summary.df_residual: int",
        # what Learn reads of the fit beside the numbers a catalog study's source prints (logic.js printedValue)
        "summary.df_model: number",
        "summary.mse_residual: number?",
        "summary.ss_residual: number",
        "summary.ss_model: number",
        "summary.ss_total: number",
        "summary.f_statistic: number?",
        "summary.f_p_value: number?",
        "coefficients[].t_value: number?",
        "anova[].mean_sq: number?",
        "coefficients[].term: str",
        "coefficients[].label: str",
        "coefficients[].coefficient: number",
        "coefficients[].std_error: number?",
        "coefficients[].ci_low: number?",
        "coefficients[].ci_high: number?",
        "coefficients[].p_value: number?",
        "coefficients[].true_value: number?",
        "coefficients[].block: bool",
        "coefficients[].vif: number?",
        "anova[].source: str",
        "anova[].df: number",
        "anova[].sum_sq: number?",
        "anova[].F: number?",
        "anova[].p_value: number?",
        "lack_of_fit.f_statistic: number?",
        "lack_of_fit.p_value: number?",
        "lack_of_fit.df_pure_error: int",
        "spread: dict?",
        "findings[].kind: str",
        "findings[].terms: list",
        "findings[].picture: str?",
        "diagnostics[].run: int",
        "diagnostics[].fitted: number",
        "diagnostics[].residual: number",
        "diagnostics[].studentized: number?",
        "diagnostics[].leverage: number",
        "diagnostics[].cooks: number?",
        "diagnostics[].unusual: bool",
        "transform: str?",
        "box_cox: dict?",
    ],
    "transformed analysis": [
        "transform: str",
        "coefficients[].ratio: number?",
        "box_cox.lambda: number",
        "box_cox.ci[]: number",
        "box_cox.suggests: str?",
        "box_cox.current: str?",
    ],
    "analysis of readings repeated at each setting": [
        "spread.kind: str",
        "spread.settings[].settings{}: any",
        "spread.settings[].runs[]: int",
        "spread.settings[].n: int",
        "spread.settings[].mean: number",
        "spread.settings[].std_dev: number",
        "spread.settings[].ln_std_dev: number?",
        "spread.settings[].sn: number?",
        "spread.left_out[]: int",
        "spread.factors[].name: str",
        "spread.factors[].levels[].level: any",
        "spread.factors[].levels[].n: int",
        "spread.factors[].levels[].mean: number?",
        "spread.factors[].levels[].ln_std_dev: number?",
        "spread.factors[].levels[].sn: number?",
        "spread.factors[].delta.mean: number?",
        "spread.factors[].delta.ln_std_dev: number?",
        "spread.factors[].delta.sn: number?",
        "spread.factors[].rank.mean: int?",
        "spread.factors[].rank.ln_std_dev: int?",
        "spread.factors[].rank.sn: int?",
        "spread.factors[].best: dict",
        "spread.adjustment: str?",
    ],
    "saturated analysis": [
        "summary.r_squared_pred: number?",
        "lenth.PSE: number",
        "lenth.ME: number",
        "lenth.SME: number",
        "lenth.effects[].label: str",
        "lenth.effects[].effect: number",
        "lenth.effects[].active_ME: bool",
        "lenth.effects[].active_SME: bool",
    ],
    "table read": [
        "columns[].heading: str",
        "columns[].name: str",
        "columns[].label: str",
        "columns[].units: str",
        "columns[].kind: str",
        "columns[].settings: int",
        "columns[].role: str",
        "columns[].order_left_out: str?",
        "columns[].digits: dict?",
        "columns[].read_as: str?",
        "columns[].low: number?",
        "columns[].high: number?",
        "columns[].levels: list?",
        "rows[]: list",
        "n_rows: int",
        "sheets: list",
        "sheet: str?",
        "exported_from: str?",
        "set_aside: list",
    ],
    "table made a study": [
        "campaign.design.n_runs: int",
        "campaign.design.spec.factors[].name: str",
        "campaign.responses: list",
        "campaign.model: str",
        "left_out: list",
    ],
    "simpler model": [
        "terms[]: list",
        "kept[]: str",
        "dropped[]: str",
        "added: list",
        "changed: bool",
        "within: str",
        "adjusted_r_squared: number",
    ],
    "correlation map": [
        "constant: list",
        "terms[]: str",
        "matrix[]: list",
        "k: int",
        "pairs[].a: str",
        "pairs[].b: str",
        "pairs[].r: number",
        "pairs[].both: bool",
        "pairs[].blocks: bool",
        "n_pairs: int",
        "listed_from: number",
        "together_from: number",
        "inseparable_from: number",
    ],
    "charts": [
        "plotly_js: str",
        "contour_factors[]: str",
        "contour_chosen: bool",
        "axes[]: str",
        "figures{}: str",
        "shaded: bool",
        "held: list",
        "held_best: bool",
        "plot_options{}.plot_type: str",
    ],
    "charts through the best settings": [
        "held[].name: str",
        "held[].value: any",
        "held_best: bool",
        "plot_options.contour.hold_values{}: number",
    ],
    "best settings": [
        "goal: str",
        "target: number?",
        "flat: bool",
        "predicted: number",
        "reached: bool?",
        "level: number",
        "confidence[]: number",
        "prediction[]: number",
        "leverage: number",
        "max_leverage: number",
        "extrapolating: bool",
        "settings[].name: str",
        "settings[].kind: str",
        "settings[].value: any",
        "settings[].coded: number",
        "settings[].in_model: bool",
        "settings[].end: str?",
        "settings[].beyond: bool",
        "coded{}: number",
        "limits: list",
        "stationary.factors[]: str",
        "stationary.inside: bool",
        "stationary.kind: str",
        "ascent{}: number",
        "ascent_unclear: list",
        "unclear: bool",
        "sensitivity[].name: str",
        "sensitivity[].step: number",
        "sensitivity[].down: number",
        "sensitivity[].up: number",
        "sensitivity[].down_runnable: bool",
        "sensitivity[].up_runnable: bool",
        "sensitivity[].in_model: bool",
        "confirm_at{}: any",
        "confirmation: list",
        "search.held: dict",
        "search.goal.goal: str",
        "search.goal.low: number",
        "search.goal.high: number",
    ],
    "best settings on a limit": [
        "limits[].index: int",
        "limits[].expression: str",
        "limits[].beyond: bool",
    ],
    "confirmation runs judged": [
        "confirmation[].rows[]: int",
        "confirmation[].at{}: any",
        "confirmation[].runs: int",
        "confirmation[].done: int",
        "confirmation[].mean: number?",
        "confirmation[].predicted: number",
        "confirmation[].interval[]: number",
        "confirmation[].inside: bool?",
    ],
    "best settings without a goal": [
        "goal: str",
    ],
    "design of several responses": [
        "columns[]: str",
        "spec.response: str",
        "spec.responses[].name: str",
        "spec.responses[].label: str",
        "spec.responses[].units: str",
        "spec.responses[].goal: str",
    ],
    "simulation of several responses": [
        "responses[]: number",
        "truth[].term: str",
        "more{}.responses[]: number",
        "more{}.truth[].term: str",
        "more{}.truth[].coefficient: number",
        "more{}.equation: str",
        "more{}.inactive: list",
        "more{}.sigma: number",
        "more{}.seed: int",
    ],
    "upload with kept settings": [
        "what_if[].name: str",
        "what_if[].settings: dict",
    ],
    "upload of several responses": [
        "spec.responses[].name: str",
        "spec.analysis_models: dict",
        "responses[]: number?",
        "sources[]: str?",
        "more_responses{}.[]: number?",
        "more_sources{}.[]: str?",
    ],
    "trade-offs": [
        "candidates.settings{}.[]: number",
        "candidates.responses{}.[]: number?",
        "candidates.d[]: number",
        "candidates.far[]: int",
        "held: list",
        "alternatives: list",
        "asked.drawn: int",
        "asked.seed: int",
    ],
    "trade-offs with other settings as good": [
        "alternatives[].settings{}: any",
        "alternatives[].responses{}: number?",
        "alternatives[].d{}: number",
        "alternatives[].composite: number",
        "held[].name: str",
        "held[].value: str",
    ],
    "settings for targets": [
        "responses[].name: str",
        "responses[].label: str",
        "responses[].units: str",
        "responses[].target: number",
        "responses[].predicted: number",
        "responses[].prediction[]: number",
        "reached: bool",
        "settings[].name: str",
        "settings[].kind: str",
        "settings[].value: any",
        "leverage: number",
        "max_leverage: number",
        "leverage_of: str",
        "extrapolating: bool",
        "fraction: number",
        "tried: int",
        "near: number",
        "confirm_at{}: any",
        "overlay.x: str",
        "overlay.y: str",
        "overlay.grid[]: number",
        "overlay.ticks{}.tickvals[]: number",
        "overlay.ticks{}.ticktext[]: str",
        "overlay.responses[].name: str",
        "overlay.responses[].z[].[]: number",
        "overlay.responses[].levels[]: number",
        "overlay.acceptable: list?",
        "overlay.runnable: list?",
        "overlay.runs[].[]: number",
        "overlay.at[]: number",
        "overlay.held[].name: str",
        "overlay.held[].value: any",
        "search.held: dict",
        "search.formulas{}: str",
        "search.targets{}: number",
        "search.reach{}: number",
        "search.drawn: int",
        "search.seed: int",
    ],
    "specification": [
        "responses[].name: str",
        "responses[].label: str",
        "responses[].units: str",
        "responses[].low: number?",
        "responses[].high: number?",
        "fraction: number",
        "likely{}: number",
        "surest.probability: number",
        "surest.settings{}: any",
        "surest.confirm_at{}: any",
        "surest.responses{}: number",
        "tried: int",
        "held: list",
        "levels: list",
        "overlay.x: str",
        "overlay.y: str",
        "overlay.grid[]: number",
        "overlay.ticks{}.tickvals[]: number",
        "overlay.ticks{}.ticktext[]: str",
        "overlay.responses[].name: str",
        "overlay.responses[].z[].[]: number",
        "overlay.responses[].levels[]: number",
        "overlay.acceptable[].[]: int",
        "overlay.runnable: list?",
        "overlay.probability[].[]: number",
        "overlay.chances[]: number",
        "overlay.runs[].[]: number",
        "overlay.at[]: number",
        "overlay.held[].name: str",
        "overlay.held[].value: any",
        "search.formulas{}: str",
        "search.windows{}.[]: number?",
        "search.at{}: number",
        "search.correlation: list?",
        "search.drawn: int",
        "search.seed: int",
    ],
    "one factor solved for": [
        "response: str",
        "factor: str",
        "target: number",
        "solutions[].value: number",
        "solutions[].interval[]: number?",
        "nearest.value: number",
        "nearest.predicted: number",
    ],
    "balance": [
        "balanced: bool",
        "aimed[]: str",
        "responses[].name: str",
        "responses[].label: str",
        "responses[].units: str",
        "responses[].goal: str",
        "responses[].low: number",
        "responses[].high: number",
        "responses[].default_low: number",
        "responses[].default_high: number",
        "responses[].importance: int",
        "responses[].shape: str",
        "responses[].predicted: number",
        "responses[].prediction[]: number",
        "responses[].confidence[]: number",
        "responses[].d: number",
        "composite: number",
        "limiting: str",
        "coded{}: any",
        "settings[].name: str",
        "settings[].kind: str",
        "settings[].value: any",
        "settings[].in_model: bool",
        "settings[].end: str?",
        "leverage: number",
        "max_leverage: number",
        "leverage_of: str",
        "extrapolating: bool",
        "limits: list",
        "confirm_at{}: any",
        "confirmation: list",
        "overlay.x: str",
        "overlay.y: str",
        "overlay.grid[]: number",
        "overlay.ticks{}.tickvals[]: number",
        "overlay.ticks{}.ticktext[]: str",
        "overlay.responses[].name: str",
        "overlay.responses[].z[].[]: number",
        "overlay.responses[].levels[]: number",
        "overlay.acceptable[].[]: int",
        "overlay.runnable: list?",
        "overlay.at[]: number",
        "overlay.held[].name: str",
        "overlay.held[].value: any",
        "search.held: dict",
        "search.goals[].response: str",
        "search.goals[].low: number",
        "search.goals[].high: number",
        "search.goals[].weight: number",
        "search.goals[].importance: int",
        "search.goals[].shape: str",
        "search.formulas{}: str",
    ],
    # A goal counted smoothly has no ``weight``: the code the page shows takes its ``shape`` in its place.
    "balance counted smoothly": [
        "responses[].shape: str",
        "responses[].d: number",
        "composite: number",
        "search.goals[].response: str",
        "search.goals[].low: number",
        "search.goals[].high: number",
        "search.goals[].importance: int",
        "search.goals[].shape: str",
        "search.formulas{}: str",
    ],
    "balance confirmed": [
        "confirmation[].rows[]: int",
        "confirmation[].at{}: any",
        "confirmation[].runs: int",
        "confirmation[].responses[].name: str",
        "confirmation[].responses[].done: int",
        "confirmation[].responses[].mean: number?",
        "confirmation[].responses[].predicted: number",
        "confirmation[].responses[].interval[]: number",
        "confirmation[].responses[].inside: bool?",
    ],
    "nothing to balance": [
        "balanced: bool",
        "aimed: list",
    ],
    "relabel of several responses": [
        "simulation.more{}.truth[].term: str",
        "simulation.more{}.truth[].coefficient: number",
        "simulation.more{}.equation: str",
        "simulation.more{}.inactive: list",
    ],
    "mixture design": [
        "n_runs: int",
        "columns[]: str",
        "rows[].[]: number?",
        "model: str",
        "facts.center_runs: int",
        "facts.notes[]: str",
        "spec.design_type: str",
        "spec.model: str",
        "spec.options.model_type: str",
        "spec.factors[].name: str",
        "spec.factors[].low: number",
        "spec.factors[].high: number",
    ],
    "mixture analysis": [
        "spec.design_type: str",
        "model: str",
        "formula: str",
        "equation: str",
        "lenth: any?",
        "coefficients[].label: str",
        "coefficients[].true_value: number?",
        "anova[].source: str",
        "effects[].component: str",
        "effects[].effect: number",
        "effects[].low: number",
        "effects[].high: number",
    ],
    "mixture charts": [
        "plotly_js: str",
        "figures{}: str",
        "held_best: bool",
        "ternary.components[]: str",
        "ternary.grid.a[]: number",
        "ternary.grid.b[]: number",
        "ternary.grid.c[]: number",
        "ternary.grid.fitted[]: number",
        "ternary.grid.true[]: number",
        "ternary.runs.a[]: number",
        "ternary.runs.b[]: number",
        "ternary.runs.c[]: number",
        "ternary.runs.y[]: number",
    ],
    "mixture traces": [
        "cox.traces[].component: str",
        "cox.traces[].change[]: number",
        "cox.traces[].fitted[]: number",
        "cox.traces[].true[]: number",
    ],
    "mixture balance": [
        "balanced: bool",
        "responses[].name: str",
        "responses[].predicted: number",
        "responses[].d: number",
        "composite: number",
        "limiting: str",
        "coded{}: number",
        "settings[].name: str",
        "settings[].kind: str",
        "settings[].value: number",
        "settings[].low: number",
        "settings[].high: number",
        "settings[].end: str?",
        "settings[].beyond: bool",
        "confirm_at{}: number",
        "rounding.decimals: int?",
        "rounding.adjusted: str?",
        "overlay.kind: str",
        "overlay.components[]: str",
        "overlay.a[]: number",
        "overlay.b[]: number",
        "overlay.c[]: number",
        "overlay.acceptable[]: int",
        "overlay.at[]: number",
        "overlay.responses[].name: str",
        "overlay.responses[].z[]: number",
        "overlay.responses[].levels[]: number",
        "overlay.responses[].lines[].a[]: number?",
        "overlay.responses[].lines[].b[]: number?",
        "overlay.responses[].lines[].c[]: number?",
        "search.held: dict",
        "search.goals[].response: str",
        "search.formulas{}: str",
    ],
    "mixture blend for a target": [
        "responses[].name: str",
        "responses[].label: str",
        "responses[].units: str",
        "responses[].target: number",
        "responses[].predicted: number",
        "responses[].prediction[]: number",
        "reached: bool",
        "settings[].name: str",
        "settings[].value: number",
        "settings[].low: number",
        "settings[].high: number",
        "settings[].end: str?",
        "settings[].beyond: bool",
        "confirm_at{}: number",
        "leverage: number",
        "max_leverage: number",
        "leverage_of: str",
        "extrapolating: bool",
        "fraction: number",
        "tried: int",
        "near: number",
        "overlay.acceptable: list?",
        "overlay.kind: str",
        "overlay.components[]: str",
        "overlay.a[]: number",
        "overlay.b[]: number",
        "overlay.c[]: number",
        "overlay.at[]: number",
        "overlay.runs[].[]: number",
        "overlay.responses[].name: str",
        "overlay.responses[].z[]: number",
        "overlay.responses[].levels[]: number",
        "overlay.responses[].lines[].a[]: number?",
        "overlay.responses[].lines[].b[]: number?",
        "overlay.responses[].lines[].c[]: number?",
    ],
    "mixture specification": [
        "responses[].name: str",
        "responses[].label: str",
        "responses[].units: str",
        "responses[].low: number?",
        "responses[].high: number?",
        "fraction: number",
        "likely{}: number",
        "surest.probability: number",
        "surest.settings{}: number",
        "surest.confirm_at{}: number",
        "tried: int",
        "held: list",
        "levels: list",
        "overlay.acceptable[]: int",
        "overlay.chances[].chance: number",
        "overlay.chances[].a[]: number?",
        "overlay.chances[].b[]: number?",
        "overlay.chances[].c[]: number?",
        "overlay.kind: str",
        "overlay.components[]: str",
        "overlay.a[]: number",
        "overlay.b[]: number",
        "overlay.c[]: number",
        "overlay.at[]: number",
        "overlay.runs[].[]: number",
        "overlay.responses[].name: str",
        "overlay.responses[].z[]: number",
        "overlay.responses[].levels[]: number",
        "overlay.responses[].lines[].a[]: number?",
        "overlay.responses[].lines[].b[]: number?",
        "overlay.responses[].lines[].c[]: number?",
        "search.correlation: list?",
    ],
    "mixture traces through the best blend": [
        "held_best: bool",
        "cox.through: str",
        "cox.traces[].component: str",
        "cox.traces[].change[]: number",
        "cox.traces[].fitted[]: number",
    ],
    "mixture best blend": [
        "goal: str",
        "flat: bool",
        "predicted: number",
        "reached: bool?",
        "level: number",
        "confidence[]: number",
        "prediction[]: number",
        "leverage: number",
        "max_leverage: number",
        "extrapolating: bool",
        "settings[].name: str",
        "settings[].kind: str",
        "settings[].value: number",
        "settings[].low: number",
        "settings[].high: number",
        "settings[].in_model: bool",
        "settings[].end: str?",
        "settings[].beyond: bool",
        "coded{}: number",
        "limits: list",
        "unclear: bool",
        "sensitivity[].name: str",
        "sensitivity[].step: number",
        "sensitivity[].down: number",
        "sensitivity[].up: number",
        "sensitivity[].down_runnable: bool",
        "sensitivity[].up_runnable: bool",
        "sensitivity[].in_model: bool",
        "confirm_at{}: number",
        "rounding.decimals: int?",
        "rounding.adjusted: str?",
        "confirmation: list",
        "search.held: dict",
        "search.goal.goal: str",
        "search.goal.low: number",
        "search.goal.high: number",
    ],
    "workbook": [
        "xlsx_base64: str",
    ],
    "relabel": [
        "spec.design_type: str",
        "spec.response: str",
        "spec.options: dict",
        "spec.factors[].name: str",
        "spec.factors[].low: number",
        "spec.factors[].high: number",
        "spec.factors[].units: str",
        "columns[]: str",
        "outside_range: list",
        "facts.center_runs: int",
        "facts.notes[]: str",
        "simulation.label: str",
        "simulation.sigma: number",
        "simulation.seed: int",
        "simulation.equation: str",
        "simulation.inactive: list",
        "simulation.truth[].term: str",
        "simulation.truth[].coefficient: number",
    ],
    "upload": [
        "spec.design_type: str",
        "spec.response: str",
        "spec.model: str",
        "spec.options: dict",
        "spec.factors[].name: str",
        "spec.factors[].low: number",
        "spec.factors[].high: number",
        "spec.factors[].units: str",
        "columns[]: str",
        "rows[]: list",
        "responses[]: number?",
        "sources[]: str?",
    ],
    "candidates": [
        "model: str",
        "notes: list",
        "waiting: list",
        "left_out: list",
        "made[].label: str",
        "made[].design_type: str",
        "made[].warnings: list",
        "made[].design.n_runs: int",
        "made[].design.model: str",
        "made[].design.columns[]: str",
        "made[].design.rows[]: list",
        "made[].design.spec.response: str",
        "made[].design.spec.options: dict",
        "result.designs[]: str",
        "result.measures[].key: str",
        "result.measures[].group: str",
        "result.measures[].label: str",
        "result.measures[].description: str",
        "result.measures[].direction: str?",
        "result.display{}.[]: str",
        "result.notes{}: list",
        "result.terms[]: str",
        "result.effect_size: number",
        "result.significance_level: number",
        "result.g_points: any",
        "result.values{}.runs: int",
        "result.values{}.fits: bool",
        "result.values{}.residual_df: int",
        "result.values{}.power_main: number?",
        "result.values{}.power_interaction: number?",
        "result.values{}.power_quadratic: number?",
        "result.fds{}.fraction[]: number",
        "result.fds{}.variance[]: number",
        "result.fds_asked.model: str",
        "result.fds_asked.n_samples: number",
        "result.fds_asked.fds_resolution: number",
        "result.fds_asked.random_state: number",
        "result.correlations{}.terms[]: str",
        "result.correlations{}.matrix[].[]: number?",
    ],
    "candidates with designs left out": [
        "left_out[].design_type: str",
        "left_out[].label: str",
        "left_out[].reason: str",
        "left_out[].low: int",
        "left_out[].high: int",
    ],
    "slow candidates": [
        "waiting[].label: str",
        "waiting[].design_type: str",
        "waiting[].seconds: number",
    ],
    # Past 12 factors, scored on power alone: the page hides "Compare them in detail" for no measures.
    "candidates of many factors": [
        "result.measures: list",
        "result.values{}.power_main: number?",
        "notes[]: str",
    ],
    "design with limits": [
        "spec.constraints[].expression: str",
        "spec.constraints[].type: str",
        "facts.notes[]: str",
    ],
    "next runs": [
        "offers[].kind: str",
        "offers[].label: str",
        "offers[].why: str",
        "offers[].blocked: bool",
        "offers[].added: list",
        "offers[].reasons: list",
        "notes: list",
    ],
    "next runs outside the limits": [
        "notes[]: str",
    ],
    "next runs called for": [
        "recommendation.action: str",
        "recommendation.headline: str",
        "recommendation.reasons[]: str",
        "recommendation.after: str",
        "recommendation.judged_by: str",
        "recommendation.does: str",
        "recommendation.label: str",
        "recommendation.ranges[].low: number",
        "recommendation.ranges[].high: number",
        "recommendation.outside_limits: bool",
    ],
    "next runs confirmed at": [
        "recommendation.settings.T: number",
        "recommendation.settings.P: number",
        "recommendation.settings.F: number",
    ],
    "next runs waiting": [
        "waiting: str",
    ],
    "next runs after runs failed": [
        "failed_limit.runs[]: int",
        "failed_limit.expression: str",
        "failed_limit.removed: number",
        "failed_limit.constraints[].expression: str",
    ],
    "runs suggested": [
        "runs[].settings.T: number",
        "runs[].settings.P: number",
        "runs[].settings.F: number",
        "runs[].predicted: number",
        "runs[].within_windows: number?",
        "runs[].why: str",
        "held: list",
        "best: number?",
        "stop: str?",
        "repeated: int",
        "blocks: str?",
        "unsure: str?",
    ],
    "runs suggested inside windows": [
        "runs[].settings.T: number",
        "runs[].predicted: number",
        "runs[].within_windows: number",
        "runs[].why: str",
        "held[]: str",
        "best: number?",
    ],
    "runs added": [
        "added: int",
        "n_runs: int",
        "columns[]: str",
        "rows[]: list",
        "model: str",
        "outside_range: list",
        "facts.center_runs: int",
        "facts.notes[]: str",
        "spec.design_type: str",
        "spec.model: str",
        "spec.options.n_blocks: int",
        "spec.factors[].name: str",
    ],
    "limits": [
        "constraints[].expression: str",
        "constraints[].note: str",
        "constraints[].type: str",
        "constraints[].removed: number",
        "constraints[].removes: list",
        "constraints[].redundant: str?",
        "constraints[].linear.lhs: str",
        "constraints[].linear.low: number?",
        "constraints[].linear.high: number?",
        "probes.center: int",
        "probes.columns[]: str",
        "probes.rows[].[]: number",
        "probes.ruled_out_by[]: list",
        "kept: number",
        "empty: bool",
        "center_allowed: bool",
        "bounds[].name: str",
        "bounds[].low: number?",
        "bounds[].high: number?",
        "refusal: str?",
    ],
    "limits with a problem": [
        "constraints[].expression: str",
        "constraints[].problem: str",
        "refusal: str",
    ],
    "limits proposed": [
        "proposals[].marked[]: int",
        "proposals[].expression: str",
        "proposals[].removes: list",
        "proposals[].removed: number",
        "proposals[].corner: int?",
        "proposals[].cuts[].name: str",
        "proposals[].cuts[].at: number",
        "proposals[].cuts[].cut: number?",
        "adjusted.marked: list",
        "adjusted.expression: str",
        "adjusted.removes: list",
        "adjusted.removed: number",
        "adjusted.cuts[].cut: number?",
    ],
    "limits not proposed": [
        "proposals[].marked: list",
        "proposals[].problem: str",
        "adjusted.problem: str",
    ],
    "picture": [
        "picture.pairs[].x: str",
        "picture.pairs[].y: str",
        "picture.pairs[].shadow.kind: str",
        "picture.pairs[].shadow.points: list",
        "picture.pairs[].lines[].limit: int",
        "picture.pairs[].lines[].points[].[]: number",
        "picture.pairs[].trace: any?",
        "picture.pairs[].curves: list",
        "picture.shown[]: str",
        "picture.center{}: number",
        "slice.x: str",
        "slice.y: str",
        "slice.at{}: number",
        "slice.region.kind: str",
        "slice.region.points[].[]: number",
        "slice.lines[].limit: int",
        "slice.lines[].points[].[]: number",
        "slice.trace: any?",
        "slice.curves: list",
    ],
    "curved picture": [
        "picture.pairs[].shadow.kind: str",
        "picture.pairs[].shadow.x[]: number",
        "picture.pairs[].shadow.y[]: number",
        "picture.pairs[].shadow.z[]: list",
        "picture.pairs[].trace.x[]: number",
        "picture.pairs[].trace.y[]: number",
        "picture.pairs[].trace.z[].[]: int",
        "picture.pairs[].trace.crossings[].[]: number",
        "picture.pairs[].curves[].limit: int",
        "picture.pairs[].curves[].trace.z[].[]: int",
        "picture.pairs[].curves[].trace.crossings[].[]: number",
    ],
    "curved slice": [
        "slice.region.kind: str",
        "slice.region.z[].[]: int",
        "slice.trace.x[]: number",
        "slice.trace.y[]: number",
        "slice.trace.z[].[]: int",
        "slice.trace.crossings[].[]: number",
        "slice.curves[].limit: int",
        "slice.curves[].trace.x[]: number",
        "slice.curves[].trace.crossings[].[]: number",
    ],
    "predictors": [
        "mixture: bool",
        "factors[].name: str",
        "factors[].kind: str",
        "factors[].low: number",
        "factors[].high: number",
        "responses[].name: str",
        "responses[].label: str",
        "responses[].units: str",
        "responses[].terms[]: list",
        "responses[].terms[].[]: str",
        "responses[].coefficients[]: number",
        "responses[].inverse[].[]: number",
        "responses[].mse: number?",
        "responses[].t: number?",
        "responses[].run_quantiles: list?",
        "responses[].max_leverage: number",
    ],
    "predictors of levels": [
        "factors[].kind: str",
        "factors[].levels[]: str",
        "factors[].columns[].{}: number",
    ],
    "analysis of one factor's levels": [
        "comparison.several.test.p_value: number",
        "comparison.several.checks[].test: str",
        "comparison.several.checks[].statistic: number",
        "comparison.several.checks[].df: int",
        "comparison.several.checks[].p_value: number",
    ],
    "transformed predictors": ["responses[].transform: str"],
    "nothing to predict yet": ["responses[].waiting: bool"],
    "predictors refused": ["responses[].error: str"],
    "mixture predictors": ["mixture: bool", "factors: list", "responses: list"],
    "limits broken": ["broken[].index: int", "broken[].expression: str"],
    "curves": [
        "points[]: number",
        "runs: int",
        "terms[].[]: str",
        "mean[]: number",
        "map[].[]: number",
        "replicates[].mean[]: number",
        "replicates[].map[].[]: number",
        "t: number",
        "widening: number",
        "level: number",
        "components[].kept: bool",
        "plotly_js: str",
    ],
    "curves matched to a target": ["match.settings: dict"],
    "upload of curves": ["curves[]: list?"],
}

#: The entry point each reply comes from.
ENTRY_POINTS = {
    "catalogue": "api_catalogue",
    "design": "api_make_design",
    "simulation": "api_simulate",
    "analysis": "api_analyze_runs",
    "analysis of readings repeated at each setting": "api_analyze_runs",
    "transformed analysis": "api_analyze_runs",
    "saturated analysis": "api_analyze_runs",
    "table read": "api_read_table",
    "table made a study": "api_import_study",
    "simpler model": "api_simpler_model",
    "correlation map": "api_correlations",
    "charts": "api_plots",
    "charts through the best settings": "api_plots",
    "best settings": "api_best_settings",
    "best settings on a limit": "api_best_settings",
    "confirmation runs judged": "api_best_settings",
    "best settings without a goal": "api_best_settings",
    "design of several responses": "api_make_design",
    "simulation of several responses": "api_simulate",
    "upload of several responses": "api_read_workbook",
    "upload with kept settings": "api_read_workbook",
    "relabel of several responses": "api_relabel",
    "balance": "api_balance",
    "balance counted smoothly": "api_balance",
    "trade-offs": "api_trade_offs",
    "trade-offs with other settings as good": "api_trade_offs",
    "settings for targets": "api_target_settings",
    "one factor solved for": "api_solve_for",
    "specification": "api_specification",
    "balance confirmed": "api_balance",
    "nothing to balance": "api_balance",
    "mixture design": "api_make_design",
    "mixture analysis": "api_analyze_runs",
    "mixture charts": "api_plots",
    "mixture traces": "api_plots",
    "mixture best blend": "api_best_settings",
    "mixture traces through the best blend": "api_plots",
    "mixture balance": "api_balance",
    "mixture blend for a target": "api_target_settings",
    "mixture specification": "api_specification",
    "workbook": "api_workbook",
    "relabel": "api_relabel",
    "upload": "api_read_workbook",
    "candidates": "api_candidates",
    "candidates with designs left out": "api_candidates",
    "slow candidates": "api_candidates",
    "candidates of many factors": "api_candidates",
    "design with limits": "api_make_design",
    "next runs": "api_next_runs",
    "predictors": "api_predictors",
    "transformed predictors": "api_predictors",
    "predictors of levels": "api_predictors",
    "analysis of one factor's levels": "api_analyze_runs",
    "nothing to predict yet": "api_predictors",
    "predictors refused": "api_predictors",
    "mixture predictors": "api_predictors",
    "limits broken": "api_outside_limits",
    "next runs outside the limits": "api_next_runs",
    "next runs called for": "api_next_runs",
    "next runs confirmed at": "api_next_runs",
    "next runs waiting": "api_next_runs",
    "next runs after runs failed": "api_next_runs",
    "runs suggested": "api_suggest_runs",
    "runs suggested inside windows": "api_suggest_runs",
    "runs added": "api_add_runs",
    "limits": "api_limits",
    "limits with a problem": "api_limits",
    "limits proposed": "api_limits",
    "limits not proposed": "api_limits",
    "picture": "api_limits",
    "curved picture": "api_limits",
    "curved slice": "api_limits",
    "curves": "api_functional",
    "curves matched to a target": "api_functional",
    "upload of curves": "api_read_workbook",
}

#: Entry points the page does not call: ``api_analyze`` analyzes a workbook in one call, for the
#: tests (``tests/web/wasm`` among them) and for scripted use; the page reads a workbook and then
#: analyzes its runs. ``api_compare_plan`` and ``api_compare`` are the two halves of
#: ``api_candidates``, which the page calls once for both.
NOT_CALLED_BY_THE_PAGE = {"api_analyze", "api_compare_plan", "api_compare"}

#: Three responses, as the brief lists them: a yield to maximize, a cost to minimize and a purity with a target.
THREE = [
    {"name": "Yield", "label": "Yield", "units": "%", "goal": "maximize"},
    {"name": "Cost", "label": "Cost", "units": "$/kg", "goal": "minimize"},
    {"name": "Purity", "label": "Purity", "units": "%", "goal": "target", "target": 63.0},
]

#: Two straight limits, one with a note: between them they narrow both ranges, so ``bounds`` has entries to read.
LIMITS = [{"expression": "T + 25*P <= 215", "note": "the product chars"}, {"expression": "400 <= 3*T + 5*P <= 600"}]

TYPES = {
    "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "str": lambda v: isinstance(v, str),
    "bool": lambda v: isinstance(v, bool),
    "list": lambda v: isinstance(v, list),
    "dict": lambda v: isinstance(v, dict),
    "any": lambda _: True,
}


def values_at(result: dict, path: str) -> list[Any]:
    """Return every value ``path`` reaches in ``result``, failing on a missing key or an empty list."""
    found: list[Any] = [result]
    for step in path.split("."):
        key, fan = re.fullmatch(r"(\w*)(\[\]|\{\})?", step).groups()
        if key:
            missing = [item for item in found if not isinstance(item, dict) or key not in item]
            assert not missing, f"{path}: no {key!r} in the reply"
            found = [item[key] for item in found]
        if fan:
            found = [x for item in found for x in (item if fan == "[]" else item.values())]
            assert found, f"{path}: nothing to check at {step!r}"
    return found


#: A Box-Behnken design measuring the three responses, as the page asks for it.
THREE_DESIGN = {"design_type": "box_behnken", "factors": FACTORS, "responses": THREE}


#: What the page asks to solve one factor from the others: T, for the yield to be 62%, with P and F where they are.
SOLVED_FOR = {"response": "Yield", "target": 62.0, "factor": "T", "settings": {"P": 2, "F": 15}}


#: What the page asks of a specification: a window on two responses, judged through the center of the ranges.
WINDOWS = {"windows": {"Yield": [58.0, None], "Cost": [None, 62.0]}, "at": {"T": 175, "P": 2, "F": 15}}


def several_responses(api) -> dict[str, Callable[[], dict]]:
    """Return the requests about a study of three responses: its design, its simulation, its workbook and a renaming."""

    def simulated() -> tuple[dict, dict]:
        design = held_of(api.ok("api_make_design", THREE_DESIGN))
        return design, api.ok("api_simulate", {**design, "seed": 2})

    def uploaded() -> dict:
        design, sim = simulated()
        results = {"responses": sim["responses"], "more_responses": {n: m["responses"] for n, m in sim["more"].items()}}
        marks = {"sources": ["simulated"] * 15, "more_sources": {n: ["simulated"] * 15 for n in sim["more"]}}
        sent = {**design, **results, **marks, "models": {"Cost": "interactions"}}
        return {"xlsx_base64": api.ok("api_workbook", sent)["xlsx_base64"]}

    def relabelled() -> dict:
        design, sim = simulated()
        return {"design": design, "factors": [{**f, "name": f"{f['name']}_new"} for f in FACTORS], "simulation": sim}

    def balanced() -> dict:
        design, sim = simulated()
        results = {"responses": sim["responses"], "more_responses": {n: m["responses"] for n, m in sim["more"].items()}}
        return {**design, **results, "models": {"Cost": "interactions"}, "goals": {"Yield": {"importance": 4}}}

    def traded() -> dict:
        sent = balanced()
        return {**sent, "at": api.ok("api_balance", sent)["coded"]}

    def traded_twice() -> dict:
        """Two responses whose balance has two bests, far apart and nearly as good, with a supplier held at a level."""
        factors = [*FACTORS[:2], {"name": "S", "low": "A", "high": "B", "units": ""}]
        responses = [THREE[0], THREE[1]]
        made = api.ok("api_make_design", {"design_type": "full_factorial", "factors": factors, "responses": responses})
        design = {key: made[key] for key in ("spec", "columns", "rows")}
        at = [dict(zip(design["columns"], row, strict=True)) for row in design["rows"]]
        t, p = [(r["T"] - 175) / 25 for r in at], [r["P"] - 2 for r in at]
        results = {
            "responses": [60 + 5 * a * b for a, b in zip(t, p, strict=True)],
            "more_responses": {"Cost": [20 + 0.2 * a + 0.2 * b for a, b in zip(t, p, strict=True)]},
        }
        sent = {**design, **results, "models": {"Yield": "interactions", "Cost": "interactions"}}
        sent["goals"] = {"Cost": {"high": 30.0}}
        return {**sent, "at": api.ok("api_balance", sent)["coded"]}

    def confirmed() -> dict:
        sent = balanced()
        at = api.ok("api_balance", sent)["confirm_at"]
        columns = [*sent["columns"], "Confirmation run"]
        extra = [[{"Run order": 16 + i, "Confirmation run": "yes", **at}.get(c) for c in columns] for i in range(3)]
        rows = [*[[*row, None] for row in sent["rows"]], *extra]
        more = {n: [*values, 50.0, None, 52.0] for n, values in sent["more_responses"].items()}
        return {
            **sent,
            "columns": columns,
            "rows": rows,
            "responses": [*sent["responses"], 60, 61, 62],
            "more_responses": more,
        }

    def learning() -> dict:
        design, sim = simulated()
        spec = {**design["spec"], "responses": [THREE[0], {**THREE[1], "goal": "learn"}, {**THREE[2], "goal": "learn"}]}
        return {**design, "spec": spec, "responses": sim["responses"]}

    return {
        "design of several responses": lambda: THREE_DESIGN,
        "simulation of several responses": lambda: {**simulated()[0], "seed": 2},
        "upload of several responses": uploaded,
        "relabel of several responses": relabelled,
        "balance": balanced,
        "balance counted smoothly": lambda: {
            **balanced(),
            "goals": {"Yield": {"shape": "smooth"}, "Cost": {"shape": "smooth"}},
        },
        "runs suggested inside windows": lambda: {**balanced(), "n_runs": 2, "windows": WINDOWS["windows"]},
        "trade-offs": traded,
        "trade-offs with other settings as good": traded_twice,
        "settings for targets": lambda: {**balanced(), "targets": {"Yield": 62.0, "Cost": 60.0}},
        "one factor solved for": lambda: {**balanced(), **SOLVED_FOR},
        "specification": lambda: {**balanced(), **WINDOWS},
        "balance confirmed": confirmed,
        "nothing to balance": learning,
    }


def next_steps(api) -> dict[str, Callable[[], dict]]:
    """Return the requests about runs added to a study: the ways offered, with and without limits, and one added."""

    def fraction() -> dict:
        factors = [{"name": n, "low": -1, "high": 1} for n in "ABCDEFG"]
        spec = {"design_type": "fractional_factorial", "factors": factors, "resolution": 3, "n_center_points": 0}
        return held_of(api.ok("api_make_design", spec))

    def half_fraction() -> dict:
        factors = [{"name": n, "low": -1, "high": 1} for n in "ABC"]
        runs = [[-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, 1]]
        limits = [{"expression": "A + B + C >= -2"}]
        spec = {"design_type": "given", "factors": factors, "runs": runs, "constraints": limits}
        return held_of(api.ok("api_make_design", spec))

    return {
        "next runs": fraction,
        "next runs outside the limits": half_fraction,
        "runs added": lambda: {**fraction(), "kind": "foldover"},
    }


def aimed_at(api, worked_example: dict[str, Any], target: float) -> dict:
    """Return a face-centered CCD of the worked example's process, with results, aiming at a target in its ranges."""
    demo = worked_example["demo"]
    info = {**demo["design"]["response_info"], "goal": "target", "target": target}
    spec = {**demo["design"], "response_info": info, "design_type": "ccd", "alpha": "face_centered"}
    made = held_of(api.ok("api_make_design", {**spec, "n_center_points": 4}))
    drawn = {"scenario": demo["scenario"], "sigma": demo["sigma"], "seed": demo["seed"]}
    return {**made, "responses": api.ok("api_simulate", {**made, **drawn})["responses"]}


def aimed_blend(request: dict) -> dict:
    """Return a request about a blend's runs with a hardness to maximize: its best blend is searched for."""
    return {**request, "spec": {**request["spec"], "response_info": {"label": "Hardness", "goal": "maximize"}}}


def through_best_blend(api, request: dict) -> dict:
    """Return a request for a blend's charts drawn through its best blend, as the page asks for them."""
    return {**request, "best": api.ok("api_best_settings", request)["coded"]}


def two_blends(api) -> dict:
    """Return a simplex lattice measuring a hardness to maximize and a cost to minimize, with simulated results."""
    responses = [{"name": "Hardness", "goal": "maximize"}, {"name": "Cost", "goal": "minimize"}]
    factors = [{"name": n, "low": None, "high": None, "units": ""} for n in "ABC"]
    spec = {"design_type": "simplex_lattice", "factors": factors, "n_replicates": 2, "responses": responses}
    held = held_of(api.ok("api_make_design", spec))
    simulation = api.ok("api_simulate", held)
    more = {"Cost": simulation["more"]["Cost"]["responses"]}
    return {**held, "responses": simulation["responses"], "more_responses": more}


def asked_blends(api, question: str) -> dict:
    """Return that mixture asked for a target, or for a window on each response, in the middle of its results."""
    blends = two_blends(api)
    hardness, cost = (sorted(results) for results in (blends["responses"], blends["more_responses"]["Cost"]))
    middle = {"Hardness": hardness[len(hardness) // 2], "Cost": cost[len(cost) // 2]}
    if question == "targets":
        return {**blends, "targets": {"Hardness": middle["Hardness"]}}
    return {**blends, "windows": {"Hardness": [middle["Hardness"], None], "Cost": [None, middle["Cost"]]}}


def levels(api) -> dict:
    """Return a full factorial in a catalyst of three levels and a supplier of two, with results."""
    catalyst = {"name": "Catalyst", "type": "categorical", "levels": ["A", "B", "C"], "units": ""}
    supplier = {"name": "S", "low": "x", "high": "y", "units": ""}
    spec = {"design_type": "full_factorial", "factors": [catalyst, supplier], "n_replicates": 2, "n_center_points": 0}
    held = held_of(api.ok("api_make_design", spec))
    return {**held, "responses": [float(i % 4) for i in range(len(held["rows"]))]}


def one_factor_levels(api) -> dict:
    """Return a full factorial in one catalyst of three levels, three runs at each, every result different."""
    catalyst = {"name": "Catalyst", "type": "categorical", "levels": ["A", "B", "C"], "units": ""}
    spec = {"design_type": "full_factorial", "factors": [catalyst], "n_replicates": 3, "n_center_points": 0}
    held = held_of(api.ok("api_make_design", spec))
    return {**held, "responses": [float(i) for i in range(len(held["rows"]))]}


#: A table of the reader's own: a 2^2 factorial with each of two catalysts, its units in the headings.
TABLE = "Temp (degC),Pressure (bar),Catalyst,Yield (%)\n" + "".join(
    f"{t},{p},{c},{60 + 0.1 * (t - 175) - 3 * (p - 2) + 0.3 * i}\n"
    for i, (t, p, c) in enumerate([(t, p, c) for t in (150, 200) for p in (1, 3) for c in "AB"])
)


def table_read(api) -> dict:
    """Return the table as ``api_read_table`` reads it, with the roles it guessed: what the page sends back."""
    read = api.ok("api_read_table", {"text": TABLE})
    return {"columns": read["columns"], "rows": read["rows"], "title": "Trials"}


def repeated(api) -> dict:
    """Return Schmidt and Launsby's 2^(3-1) read twice a setting, aimed at a target, one reading still to do."""
    factors = [{"name": n, "low": 1, "high": 2, "units": ""} for n in "ABC"]
    runs = [s for s in ([1, 1, 2], [2, 1, 1], [1, 2, 1], [2, 2, 2]) for _ in range(2)]
    info = {"goal": "target", "target": 20}
    design = api.ok(
        "api_make_design", {"design_type": "given", "factors": factors, "runs": runs, "response_info": info}
    )
    return {**held_of(design), "responses": [20.0, 30.0, 9.0, 11.0, 26.0, 24.0, 15.0, None]}


#: Settings the reader kept from the what-if panel, as a workbook keeps them.
KEPT = [{"name": "Hot", "settings": {"T": 190, "P": 2.5, "F": 12}}]


def logged(analysed: dict) -> dict:
    """Analyze the worked example's yield on the log scale, its main effects only, so Box-Cox has a fit to judge."""
    spec = {**analysed["spec"], "analysis_transforms": {analysed["spec"]["response"]: "log"}}
    return {**analysed, "spec": spec, "model": "main_effects"}


def curved(held: dict) -> dict:
    """Return the runs held, each giving a curve read at three times, which T raises and P bends."""
    rng = np.random.default_rng(3)
    rows = [dict(zip(held["columns"], row, strict=True)) for row in held["rows"]]
    curves = [[0.0, 1 + (r["T"] - 175) / 50, 1.5 + (r["P"] - 2) / 4 + rng.normal(0, 0.01)] for r in rows]
    curve = {"label": "Colour", "argument": {"label": "Time", "values": [0, 5, 10]}}
    return {**held, "spec": {**held["spec"], "curve": curve}, "curves": curves}


@pytest.fixture(scope="module")
def reply(api, worked_example: dict[str, Any]) -> Callable[[str], dict]:
    """Return the result of each kind of request, made once, when a test first asks for it.

    The requests reach every key the page reads.
    """
    held, simulated = worked_example["held"], worked_example["simulated"]
    analysed = {**held, "responses": simulated["responses"], "truth": simulated["truth"]}

    def saturated() -> dict:
        spec = {"design_type": "plackett_burman", "factors": FACTORS, "n_center_points": 0}
        return {**held_of(api.ok("api_make_design", spec)), "responses": [1.0, 2.5, 3.0, 5.5], "model": "main_effects"}

    def upload() -> dict:
        return api.ok("api_workbook", {**analysed, "sources": ["simulated"] * 15, "simulated": simulated})

    def slow() -> dict:
        return {"factors": [{"name": n, "low": -1, "high": 1} for n in "ABCDE"], "model": "quadratic"}

    def through_best() -> dict:
        best = api.ok("api_best_settings", analysed)
        return {**analysed, "best": best["coded"]}

    def on_a_limit() -> dict:
        spec = {"design_type": "d_optimal", "factors": FACTORS, "constraints": LIMITS}
        design = held_of(api.ok("api_make_design", {**spec, "response_info": {"goal": "maximize"}}))
        rows = [dict(zip(design["columns"], row, strict=True)) for row in design["rows"]]
        responses = [50 + 3 * (r["T"] - 175) / 25 + 2 * (r["P"] - 2) - ((r["F"] - 15) / 5) ** 2 for r in rows]
        return {**design, "responses": responses}

    def confirmed() -> dict:
        at = api.ok("api_best_settings", analysed)["confirm_at"]
        columns = [*held["columns"], "Confirmation run"]
        extra = [[{"Run order": 16 + i, "Confirmation run": "yes", **at}.get(c) for c in columns] for i in range(3)]
        rows = [*[[*row, None] for row in held["rows"]], *extra]
        return {**held, "columns": columns, "rows": rows, "responses": [*simulated["responses"], 67.0, 68.0, None]}

    def no_goal() -> dict:
        spec = {**held["spec"], "response_info": {**held["spec"]["response_info"], "goal": "learn"}}
        return {**analysed, "spec": spec}

    def blend(q: int) -> dict:
        """Return a replicated simplex lattice in ``q`` components, with results simulated from a blend."""
        factors = [{"name": n, "low": None, "high": None, "units": ""} for n in "ABCD"[:q]]
        spec = {"design_type": "simplex_lattice", "factors": factors, "n_replicates": 2}
        made = held_of(api.ok("api_make_design", spec))
        simulation = api.ok("api_simulate", made)
        return {**made, "responses": simulation["responses"], "truth": simulation["truth"]}

    def relabel() -> dict:
        design = worked_example["design"]
        sent = {**held, "facts": design["facts"], "outside_range": design["outside_range"]}
        factors = [{**f, "name": f"{f['name']}_new"} for f in held["spec"]["factors"]]
        return {"design": sent, "factors": factors, "simulation": simulated}

    requests: dict[str, Callable[[], dict]] = {
        "catalogue": dict,
        "design": lambda: worked_example["demo"]["design"],
        "simulation": lambda: {**held, "seed": 2},
        "analysis": lambda: analysed,
        "transformed analysis": lambda: logged(analysed),
        "analysis of readings repeated at each setting": lambda: repeated(api),
        "saturated analysis": saturated,
        "table read": lambda: {"text": TABLE},
        "table made a study": lambda: table_read(api),
        "simpler model": lambda: analysed,
        "correlation map": lambda: held_of(api.ok("api_make_design", correlated_study())),
        "charts": lambda: analysed,
        "charts through the best settings": through_best,
        "best settings": lambda: analysed,
        "best settings on a limit": on_a_limit,
        "confirmation runs judged": confirmed,
        "best settings without a goal": no_goal,
        **several_responses(api),
        "mixture design": lambda: {
            "design_type": "simplex_centroid",
            "factors": [{"name": n, "low": 0, "high": 1, "units": ""} for n in "ABC"],
        },
        "mixture analysis": lambda: blend(3),
        "mixture charts": lambda: blend(3),
        "mixture traces": lambda: blend(4),
        "mixture best blend": lambda: aimed_blend(blend(3)),
        "mixture traces through the best blend": lambda: through_best_blend(api, aimed_blend(blend(4))),
        "mixture balance": lambda: two_blends(api),
        "mixture blend for a target": lambda: asked_blends(api, "targets"),
        "mixture specification": lambda: asked_blends(api, "windows"),
        "workbook": lambda: analysed,
        "relabel": relabel,
        "upload": upload,
        "upload with kept settings": lambda: api.ok("api_workbook", {**analysed, "what_if": KEPT}),
        "candidates": lambda: {"factors": FACTORS, "model": "main_quadratic"},
        "candidates with designs left out": lambda: {"factors": FACTORS[:2], "model": "main_effects"},
        "slow candidates": slow,
        "candidates of many factors": lambda: {
            "factors": [{"name": f"X{i}", "low": -1, "high": 1} for i in range(13)],
            "model": "main_effects",
        },
        "design with limits": lambda: {"design_type": "d_optimal", "factors": FACTORS, "constraints": LIMITS},
        **next_steps(api),
        "next runs called for": lambda: analysed,
        "next runs confirmed at": lambda: aimed_at(api, worked_example, 60),
        "next runs waiting": lambda: {**analysed, "responses": [None, *analysed["responses"][1:]]},
        "next runs after runs failed": lambda: failed_at_highest(analysed, "T"),
        "runs suggested": lambda: {**analysed, "n_runs": 2},
        "limits": lambda: {"factors": FACTORS, "constraints": LIMITS},
        "limits with a problem": lambda: {"factors": FACTORS, "constraints": [{"expression": "T + Z <= 3"}]},
        "limits proposed": lambda: {
            "factors": FACTORS,
            "constraints": [],
            "marked": [6, 7],
            "cuts": {"marked": [6, 7], "corner": 6, "values": [180, 2.5, None]},
        },
        "limits not proposed": lambda: {
            "factors": FACTORS,
            "constraints": [],
            "marked": [8],
            "cuts": {"marked": [7], "corner": 7, "values": [200, None, None]},
        },
        "picture": lambda: {
            "factors": FACTORS,
            "constraints": [{"expression": "T + 25*P <= 250"}],
            "slice": {"x": "T", "y": "P", "at": {"F": 15}},
        },
        "curved picture": lambda: {"factors": FACTORS[:2], "constraints": [{"expression": "T * P <= 450"}]},
        "curved slice": lambda: {
            "factors": FACTORS,
            "constraints": [{"expression": "T * F <= 3000"}],
            "slice": {"x": "T", "y": "F", "at": {"P": 2}},
        },
        "predictors": several_responses(api)["balance"],
        "transformed predictors": lambda: logged(analysed),
        "predictors of levels": lambda: levels(api),
        "analysis of one factor's levels": lambda: one_factor_levels(api),
        "nothing to predict yet": lambda: {**held, "responses": [None] * len(held["rows"])},
        "predictors refused": lambda: {**levels(api), "models": {"y": {"terms": [["Catalyst", "S"]]}}},
        "mixture predictors": lambda: blend(3),
        "limits broken": lambda: {"spec": on_a_limit()["spec"], "settings": {"T": 200, "P": 3, "F": 20}},
        "curves": lambda: curved(held),
        "curves matched to a target": lambda: {**curved(held), "target": [0.0, 1.2, 1.6]},
        "upload of curves": lambda: api.ok("api_workbook", curved(held)),
    }
    return functools.cache(lambda kind: api.ok(ENTRY_POINTS[kind], requests[kind]()))


def failed_at_highest(analysed: dict, name: str) -> dict:
    """Return the study with its runs at the highest setting of ``name`` marked failed, as best.js withFailed does."""
    at = analysed["columns"].index(name)
    high = max(row[at] for row in analysed["rows"])
    failed = [row[at] == high for row in analysed["rows"]]
    rows = [[*row, "failed" if out else None] for row, out in zip(analysed["rows"], failed, strict=True)]
    responses = [None if out else y for y, out in zip(analysed["responses"], failed, strict=True)]
    return {**analysed, "columns": [*analysed["columns"], "Confirmation run"], "rows": rows, "responses": responses}


@pytest.mark.parametrize("kind", READS)
def test_each_reply_holds_what_the_page_reads(reply, kind):
    if kind.startswith("charts"):
        pytest.importorskip("plotly", reason="the page installs plotly for its first chart")
    for read in READS[kind]:
        path, expected = (part.strip() for part in read.split(":"))
        allowed, nullable = TYPES[expected.rstrip("?")], expected.endswith("?")
        wrong = [v for v in values_at(reply(kind), path) if not (allowed(v) or (nullable and v is None))]
        assert not wrong, f"{kind}: {path} should be {expected}, not {wrong[:3]}"


def test_each_chart_is_a_plotly_figure_the_page_can_restyle(reply):
    pytest.importorskip("plotly", reason="the page installs plotly for its first chart")
    figures = {key: json.loads(text) for key, text in reply("charts")["figures"].items()}
    for key, figure in figures.items():
        assert isinstance(figure["data"], list), key
        assert isinstance(figure.get("layout", {}), dict), key
    for key in ("contour", "true_contour"):  # the page gives these two one color scale
        assert isinstance(figures[key]["data"][0]["z"], list), key


def test_each_measure_has_a_cell_for_each_design(reply):
    comparison = reply("candidates")["result"]
    for label in comparison["designs"]:
        assert len(comparison["display"][label]) == len(comparison["measures"]), label
        assert label in comparison["notes"], label


#: The page's modules that call Python.
CALLERS = ("app.js", "limits.js", "import.js")


def test_the_page_calls_only_entry_points_this_contract_covers(bootstrap):
    called = {fn for module in CALLERS for fn in re.findall(r'call\("(api_\w+)"', source(module))}
    defined = {name for name in dir(bootstrap) if name.startswith("api_")}
    assert called <= defined, "app.js calls an entry point bootstrap.py does not define"
    assert called == set(ENTRY_POINTS.values()), "a new call from app.js needs its READS here"
    assert defined - called == NOT_CALLED_BY_THE_PAGE


def test_the_catalogue_is_what_bootstrap_offers(api, bootstrap):
    catalogue = api.ok("api_catalogue")
    assert catalogue["designs"] == bootstrap.DESIGNS
    assert catalogue["models"] == list(bootstrap.MODELS)
    assert catalogue["alphas"] == list(bootstrap.ALPHAS)
    assert catalogue["demo"] == bootstrap.DEMO
    assert list(catalogue["scenarios"]) == list(bootstrap.SCENARIOS)
    for key, scenario in bootstrap.SCENARIOS.items():
        offered = {name: scenario[name] for name in ("label", "hint", "sigma")}
        assert catalogue["scenarios"][key] == offered, key


def test_the_catalogue_names_the_release_a_notebook_installs(api):
    from importlib.metadata import PackageNotFoundError, version

    try:
        installed = version("process-improve")
    except PackageNotFoundError:
        installed = None
    assert api.ok("api_catalogue")["version"] == installed


def test_a_page_run_from_a_source_tree_names_no_release(api, bootstrap, monkeypatch):
    """Without an installed release to name, the notebook installs process-improve unpinned."""

    def not_installed(name: str) -> str:
        raise bootstrap.PackageNotFoundError(name)

    monkeypatch.setattr(bootstrap, "version", not_installed)
    assert api.ok("api_catalogue")["version"] is None
    assert api.ok("api_catalogue")["runtime"]["packages"] == {}, "nor any package's, which a report then leaves out"


def test_the_catalogue_names_what_the_page_runs_on_for_a_report(api, bootstrap, monkeypatch):
    import platform
    from importlib.metadata import version

    runtime = api.ok("api_catalogue")["runtime"]
    assert runtime["python"] == platform.python_version()
    assert runtime["packages"] == {name: version(name) for name in bootstrap.RUNTIME_PACKAGES}
    assert runtime["pyodide"] is None, "outside a browser, no Pyodide"
    monkeypatch.setitem(sys.modules, "pyodide", types.SimpleNamespace(__version__="314.0.7"))
    assert api.ok("api_catalogue")["runtime"]["pyodide"] == "314.0.7"
