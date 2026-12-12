"""Designed experiments: factorial designs, linear models, optimization, and design generation.

Every public name is imported from its module when it is first asked for (PEP 562), not when the package is:
``from process_improve.experiments import generate_design`` loads the design generators and nothing of the analysis,
which needs statsmodels, or of the functional fits, which need scikit-learn (#1235). The names and where they live
are in :data:`_WHERE`; the imports under ``TYPE_CHECKING`` say the same to a type checker, and
``tests/test_lazy_imports.py`` keeps the two in step.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any

from process_improve import _lazy

if TYPE_CHECKING:
    from process_improve.experiments._moment_aberration import (
        MomentAberrationResult,
        NotTwoLevelError,
        moment_aberration,
    )
    from process_improve.experiments.across_blocks import BlockedFit, fit_across_blocks
    from process_improve.experiments.allocation import allocate_runs
    from process_improve.experiments.analysis import analyze_experiment
    from process_improve.experiments.augment import augment_design
    from process_improve.experiments.compare import DesignComparison, compare_designs
    from process_improve.experiments.covering_arrays import (
        combination_coverage,
        covering_array,
        failing_combinations,
    )
    from process_improve.experiments.crossed_arrays import cross_arrays, signal_to_noise
    from process_improve.experiments.design_bias import (
        all_bias_levels,
        design_moments,
        integrated_bias,
        lack_of_fit_detectability,
        region_moments,
    )
    from process_improve.experiments.designs import generate_design
    from process_improve.experiments.designs_constrained import rename_factors
    from process_improve.experiments.designs_cost_aware import cost_aware_design
    from process_improve.experiments.designs_doehlert import add_doehlert_factor, move_doehlert
    from process_improve.experiments.designs_factorial import full_factorial
    from process_improve.experiments.designs_life_test import accelerated_life_test_plan, evaluate_life_test_plan
    from process_improve.experiments.designs_nonlinear import fit_nonlinear, nonlinear_design
    from process_improve.experiments.designs_omars import is_omars, omars_properties
    from process_improve.experiments.designs_omars_ilp import generate_omars
    from process_improve.experiments.designs_saturated import koshal_design, regular_simplex
    from process_improve.experiments.designs_screening import defining_relation
    from process_improve.experiments.designs_split_plot import (
        SplitSplitPlotLayout,
        SplitSplitPlotOptions,
        StripPlotLayout,
        StripPlotOptions,
        split_split_plot_design,
        strip_plot_design,
    )
    from process_improve.experiments.effect_estimates import aberrant_run, lenth, normal_plot_line
    from process_improve.experiments.evaluate import evaluate_all, evaluate_design
    from process_improve.experiments.expected_improvement import SuggestedRuns, suggest_next_runs
    from process_improve.experiments.factor import Constraint, DesignResult, Factor, Response, ResponseGoal
    from process_improve.experiments.functional import FunctionalFit, analyze_functional_experiment
    from process_improve.experiments.gaussian_process import GaussianProcessFit, fit_gaussian_process
    from process_improve.experiments.go_ssd import GoSsdResult, analyze_go_ssd
    from process_improve.experiments.incomplete_blocks import balanced_incomplete_block_design, bibd_analysis
    from process_improve.experiments.knowledge import doe_knowledge
    from process_improve.experiments.layouts import estimate_missing, tukey_nonadditivity
    from process_improve.experiments.least_squares_means import Comparisons, least_squares_means
    from process_improve.experiments.life_test_analysis import analyze_life_test
    from process_improve.experiments.marginal_means import marginal_means_prediction
    from process_improve.experiments.mixture_conversions import (
        project_mixture,
        proportions_to_ratios,
        ratios_to_proportions,
    )
    from process_improve.experiments.model_comparison import compare_models, compare_to_values, group_test
    from process_improve.experiments.models import Model, lm, predict, summary
    from process_improve.experiments.msa import gauge_rr_intervals, msa_design
    from process_improve.experiments.multistratum import multistratum_anova
    from process_improve.experiments.next_step import recommend_next_step
    from process_improve.experiments.omars import OmarsResult, analyze_omars
    from process_improve.experiments.omars_trade_off import (
        OmarsTradeOffTableEntry,
        box_behnken_runs,
        definitive_screening_runs,
        get_omars_trade_off_table_entry,
        omars_anchor_entry,
        omars_minimum_runs,
        omars_trade_off_table,
    )
    from process_improve.experiments.optimal_measures import optimal_measure
    from process_improve.experiments.optimization import feasible_region, optimize_responses, restriction_basis
    from process_improve.experiments.projections import evaluate_projections
    from process_improve.experiments.pseudocomponents import (
        from_pseudocomponents,
        to_pseudocomponents,
        u_simplex_check,
    )
    from process_improve.experiments.random_effects import (
        expected_mean_squares,
        intraclass_correlation_interval,
        sampling_scheme_variance,
        variance_components,
    )
    from process_improve.experiments.region import DesignRegion
    from process_improve.experiments.robust import robust_fit
    from process_improve.experiments.run_order import (
        cost_aware_run_order,
        run_order_trends,
        time_trends,
        trend_robust_run_order,
    )
    from process_improve.experiments.run_sheet import read_run_sheet, run_sheet
    from process_improve.experiments.separating import (
        NotSeparableError,
        constraint_through_cuts,
        separating_constraint,
    )
    from process_improve.experiments.sequential import (
        NoSteepestDirectionError,
        locate_on_path,
        next_design,
        steepest_ascent_cone,
        steepest_path,
    )
    from process_improve.experiments.simulate import simulate_design_performance
    from process_improve.experiments.simulations import grocery, manufacture, popcorn
    from process_improve.experiments.strategy import recommend_strategy
    from process_improve.experiments.structures import (
        Column,
        Expt,
        c,
        expand_grid,
        gather,
        supplement,
    )
    from process_improve.experiments.surface_checks import (
        curvature_contrast,
        fit_canonical_form,
        pooled_pure_error,
        stationary_point_region,
        third_order_contrasts,
    )
    from process_improve.experiments.three_level_components import interaction_components
    from process_improve.experiments.trade_off import TradeOffTableEntry, get_trade_off_table_entry, trade_off_table
    from process_improve.experiments.true_process import TrueProcess
    from process_improve.experiments.variance_dispersion import variance_dispersion
    from process_improve.experiments.visualization import main_effects_plot, visualize_doe
    from process_improve.experiments.yates import reverse_yates, yates_table, yates_table_3k

#: Each module of the package that has public names, and the names: what ``from process_improve.experiments import``
#: offers.
_WHERE = {
    "_moment_aberration": ("moment_aberration", "MomentAberrationResult", "NotTwoLevelError"),
    "across_blocks": ("BlockedFit", "fit_across_blocks"),
    "allocation": ("allocate_runs",),
    "analysis": ("analyze_experiment",),
    "augment": ("augment_design",),
    "compare": ("compare_designs", "DesignComparison"),
    "covering_arrays": ("covering_array", "combination_coverage", "failing_combinations"),
    "crossed_arrays": ("cross_arrays", "signal_to_noise"),
    "design_bias": (
        "all_bias_levels",
        "design_moments",
        "integrated_bias",
        "lack_of_fit_detectability",
        "region_moments",
    ),
    "designs": ("generate_design",),
    "designs_constrained": ("rename_factors",),
    "designs_cost_aware": ("cost_aware_design",),
    "designs_factorial": ("full_factorial",),
    "designs_life_test": ("accelerated_life_test_plan", "evaluate_life_test_plan"),
    "designs_nonlinear": ("fit_nonlinear", "nonlinear_design"),
    "designs_omars": ("is_omars", "omars_properties"),
    "designs_omars_ilp": ("generate_omars",),
    "designs_screening": ("defining_relation",),
    "designs_split_plot": (
        "split_split_plot_design",
        "SplitSplitPlotLayout",
        "SplitSplitPlotOptions",
        "strip_plot_design",
        "StripPlotLayout",
        "StripPlotOptions",
    ),
    "effect_estimates": ("aberrant_run", "lenth", "normal_plot_line"),
    "evaluate": ("evaluate_all", "evaluate_design"),
    "expected_improvement": ("suggest_next_runs", "SuggestedRuns"),
    "designs_doehlert": ("add_doehlert_factor", "move_doehlert"),
    "designs_saturated": ("koshal_design", "regular_simplex"),
    "factor": ("Constraint", "DesignResult", "Factor", "Response", "ResponseGoal"),
    "functional": ("analyze_functional_experiment", "FunctionalFit"),
    "gaussian_process": ("fit_gaussian_process", "GaussianProcessFit"),
    "go_ssd": ("analyze_go_ssd", "GoSsdResult"),
    "incomplete_blocks": ("balanced_incomplete_block_design", "bibd_analysis"),
    "knowledge": ("doe_knowledge",),
    "layouts": ("estimate_missing", "tukey_nonadditivity"),
    "least_squares_means": ("Comparisons", "least_squares_means"),
    "life_test_analysis": ("analyze_life_test",),
    "marginal_means": ("marginal_means_prediction",),
    "mixture_conversions": ("project_mixture", "proportions_to_ratios", "ratios_to_proportions"),
    "model_comparison": ("compare_models", "compare_to_values", "group_test"),
    "models": ("lm", "Model", "predict", "summary"),
    "msa": ("gauge_rr_intervals", "msa_design"),
    "multistratum": ("multistratum_anova",),
    "next_step": ("recommend_next_step",),
    "omars": ("analyze_omars", "OmarsResult"),
    "omars_trade_off": (
        "box_behnken_runs",
        "definitive_screening_runs",
        "get_omars_trade_off_table_entry",
        "omars_anchor_entry",
        "omars_minimum_runs",
        "omars_trade_off_table",
        "OmarsTradeOffTableEntry",
    ),
    "optimal_measures": ("optimal_measure",),
    "optimization": ("feasible_region", "optimize_responses", "restriction_basis"),
    "projections": ("evaluate_projections",),
    "pseudocomponents": ("from_pseudocomponents", "to_pseudocomponents", "u_simplex_check"),
    "random_effects": (
        "expected_mean_squares",
        "intraclass_correlation_interval",
        "sampling_scheme_variance",
        "variance_components",
    ),
    "region": ("DesignRegion",),
    "robust": ("robust_fit",),
    "run_order": ("cost_aware_run_order", "run_order_trends", "time_trends", "trend_robust_run_order"),
    "run_sheet": ("read_run_sheet", "run_sheet"),
    "separating": ("constraint_through_cuts", "NotSeparableError", "separating_constraint"),
    "sequential": (
        "locate_on_path",
        "next_design",
        "NoSteepestDirectionError",
        "steepest_ascent_cone",
        "steepest_path",
    ),
    "simulate": ("simulate_design_performance",),
    "simulations": ("grocery", "manufacture", "popcorn"),
    "strategy": ("recommend_strategy",),
    "structures": ("c", "Column", "expand_grid", "Expt", "gather", "supplement"),
    "surface_checks": (
        "curvature_contrast",
        "fit_canonical_form",
        "pooled_pure_error",
        "stationary_point_region",
        "third_order_contrasts",
    ),
    "three_level_components": ("interaction_components",),
    "trade_off": ("get_trade_off_table_entry", "trade_off_table", "TradeOffTableEntry"),
    "true_process": ("TrueProcess",),
    "variance_dispersion": ("variance_dispersion",),
    "visualization": ("main_effects_plot", "visualize_doe"),
    "yates": ("reverse_yates", "yates_table", "yates_table_3k"),
}

_MODULE_OF = {name: module for module, names in _WHERE.items() for name in names}

#: The names that are both a function of the package and the module the function lives in.
_SAME_NAME = frozenset(name for name, module in _MODULE_OF.items() if name == module)


class _Package(types.ModuleType):
    """Module type of this package, for the names in :data:`_SAME_NAME`.

    Importing a module makes the import system set it as its package's attribute. For a module named as the
    function it holds, the package's attribute has always been the function: so the function is set in the
    module's place, whoever imports the module and however. The module itself stays in ``sys.modules``.
    """

    def __setattr__(self, name: str, value: object) -> None:
        if name in _SAME_NAME and isinstance(value, types.ModuleType):
            value = getattr(value, name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package


def __getattr__(name: str) -> Any:  # noqa: ANN401 - a class, a function or a module of the package
    """Import the module that holds one of the package's public names, the first time the name is asked for.

    Any other module of the package is its attribute too, as when the package imported them all:
    ``experiments.models.lm``.
    """
    if name in _MODULE_OF:
        value = getattr(_lazy.load(f"{__name__}.{_MODULE_OF[name]}"), name)
        globals()[name] = value  # found in the package itself from here on
        return value
    return _lazy.submodule(__name__, name)


def __dir__() -> list[str]:
    return _lazy.listing(sys.modules[__name__], _MODULE_OF)


__all__ = [
    "BlockedFit",
    "Column",
    "Comparisons",
    "Constraint",
    "DesignComparison",
    "DesignRegion",
    "DesignResult",
    "Expt",
    "Factor",
    "FunctionalFit",
    "GaussianProcessFit",
    "GoSsdResult",
    "Model",
    "MomentAberrationResult",
    "NoSteepestDirectionError",
    "NotSeparableError",
    "NotTwoLevelError",
    "OmarsResult",
    "OmarsTradeOffTableEntry",
    "Response",
    "ResponseGoal",
    "SplitSplitPlotLayout",
    "SplitSplitPlotOptions",
    "StripPlotLayout",
    "StripPlotOptions",
    "SuggestedRuns",
    "TradeOffTableEntry",
    "TrueProcess",
    "aberrant_run",
    "accelerated_life_test_plan",
    "add_doehlert_factor",
    "all_bias_levels",
    "allocate_runs",
    "analyze_experiment",
    "analyze_functional_experiment",
    "analyze_go_ssd",
    "analyze_life_test",
    "analyze_omars",
    "augment_design",
    "balanced_incomplete_block_design",
    "bibd_analysis",
    "box_behnken_runs",
    "c",
    "combination_coverage",
    "compare_designs",
    "compare_models",
    "compare_to_values",
    "constraint_through_cuts",
    "cost_aware_design",
    "cost_aware_run_order",
    "covering_array",
    "cross_arrays",
    "curvature_contrast",
    "defining_relation",
    "definitive_screening_runs",
    "design_moments",
    "doe_knowledge",
    "estimate_missing",
    "evaluate_all",
    "evaluate_design",
    "evaluate_life_test_plan",
    "evaluate_projections",
    "expand_grid",
    "expected_mean_squares",
    "failing_combinations",
    "feasible_region",
    "fit_across_blocks",
    "fit_canonical_form",
    "fit_gaussian_process",
    "fit_nonlinear",
    "from_pseudocomponents",
    "full_factorial",
    "gather",
    "gauge_rr_intervals",
    "generate_design",
    "generate_omars",
    "get_omars_trade_off_table_entry",
    "get_trade_off_table_entry",
    "grocery",
    "group_test",
    "integrated_bias",
    "interaction_components",
    "intraclass_correlation_interval",
    "is_omars",
    "koshal_design",
    "lack_of_fit_detectability",
    "least_squares_means",
    "lenth",
    "lm",
    "locate_on_path",
    "main_effects_plot",
    "manufacture",
    "marginal_means_prediction",
    "moment_aberration",
    "move_doehlert",
    "msa_design",
    "multistratum_anova",
    "next_design",
    "nonlinear_design",
    "normal_plot_line",
    "omars_anchor_entry",
    "omars_minimum_runs",
    "omars_properties",
    "omars_trade_off_table",
    "optimal_measure",
    "optimize_responses",
    "pooled_pure_error",
    "popcorn",
    "predict",
    "project_mixture",
    "proportions_to_ratios",
    "ratios_to_proportions",
    "read_run_sheet",
    "recommend_next_step",
    "recommend_strategy",
    "region_moments",
    "regular_simplex",
    "rename_factors",
    "restriction_basis",
    "reverse_yates",
    "robust_fit",
    "run_order_trends",
    "run_sheet",
    "sampling_scheme_variance",
    "separating_constraint",
    "signal_to_noise",
    "simulate_design_performance",
    "split_split_plot_design",
    "stationary_point_region",
    "steepest_ascent_cone",
    "steepest_path",
    "strip_plot_design",
    "suggest_next_runs",
    "summary",
    "supplement",
    "third_order_contrasts",
    "time_trends",
    "to_pseudocomponents",
    "trade_off_table",
    "trend_robust_run_order",
    "tukey_nonadditivity",
    "u_simplex_check",
    "variance_components",
    "variance_dispersion",
    "visualize_doe",
    "yates_table",
    "yates_table_3k",
]
