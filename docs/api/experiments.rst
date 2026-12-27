Designed Experiments
====================

.. automodule:: process_improve.experiments.structures
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.designs
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.factor
   :members: Factor, Constraint, Response, ResponseGoal, DesignResult

.. automodule:: process_improve.experiments.designs_screening
   :members: dispatch_fractional_factorial, defining_relation, dispatch_plackett_burman, plackett_burman_runs, dispatch_taguchi

.. automodule:: process_improve.experiments.designs_response_surface
   :members: dispatch_ccd, orthogonal_alpha, blocking_alpha, ccd_center_points, blocking_center_points, all_bias_distance, all_bias_ccd, optimum_spread, dispatch_box_behnken, dispatch_dsd, dsd_conference_order, dsd_run_count

.. automodule:: process_improve.experiments.designs_doehlert
   :members: doehlert_shell, dispatch_doehlert, move_doehlert, add_doehlert_factor

.. automodule:: process_improve.experiments.designs_saturated
   :members: regular_simplex, koshal_design, dispatch_regular_simplex, dispatch_koshal

.. automodule:: process_improve.experiments.designs_three_level_screening
   :members: dispatch_three_level_screening

.. automodule:: process_improve.experiments.designs_optimal
   :members: dispatch_d_optimal, dispatch_i_optimal, dispatch_a_optimal

.. automodule:: process_improve.experiments.designs_split_plot
   :members: split_plot_design, SplitPlotOptions, strip_plot_design, StripPlotLayout, StripPlotOptions, split_split_plot_design, SplitSplitPlotLayout, SplitSplitPlotOptions, CRITERIA

.. automodule:: process_improve.experiments.run_order
   :members: trend_robust_run_order, run_order_trends, time_trends, cost_aware_run_order, MAX_COSTED_RUNS

.. automodule:: process_improve.experiments.designs_cost_aware
   :members: cost_aware_design

.. automodule:: process_improve.experiments.designs_covariates
   :members: covariate_design, CovariateOptions

.. automodule:: process_improve.experiments.msa
   :members: gauge_rr_intervals, msa_design

.. automodule:: process_improve.experiments.designs_nonlinear
   :members: fit_nonlinear, nonlinear_design

.. automodule:: process_improve.experiments.robust
   :members: robust_fit

.. automodule:: process_improve.experiments.designs_life_test
   :members: accelerated_life_test_plan, evaluate_life_test_plan

.. automodule:: process_improve.experiments.life_test_analysis
   :members: analyze_life_test

.. automodule:: process_improve.experiments.covering_arrays
   :members: covering_array, combination_coverage, failing_combinations

.. automodule:: process_improve.experiments.designs_mixture
   :members: dispatch_mixture

.. automodule:: process_improve.experiments.pseudocomponents
   :members: to_pseudocomponents, from_pseudocomponents

.. automodule:: process_improve.experiments.mixture_conversions
   :members: ratios_to_proportions, proportions_to_ratios, project_mixture

.. automodule:: process_improve.experiments.designs_constrained
   :members: constrained_optimal_design, ConstrainedOptions, Criterion, parse_constraint, rename_factors, build_candidates, model_matrix, fedorov_exchange

.. automodule:: process_improve.experiments.designs_alias
   :members: alias_optimal_design, AliasOptions

.. automodule:: process_improve.experiments.optimal_measures
   :members: optimal_measure

.. automodule:: process_improve.experiments.region
   :members: DesignRegion

.. automodule:: process_improve.experiments.separating
   :members: separating_constraint, constraint_through_cuts, NotSeparableError
   :show-inheritance:

.. automodule:: process_improve.experiments.designs_mixture_constrained
   :members: constrained_mixture_design, extreme_vertices, mixture_candidates, mixture_inequalities, scheffe_matrix

.. automodule:: process_improve.experiments.designs_mixture_process
   :members: mixture_process_design, mixture_process_model, MixtureProcessModel, ReducedRank, ReducedRankFormula, split_constraints

.. automodule:: process_improve.experiments.designs_mixture_of_mixtures
   :members: mixture_of_mixtures_design, crossed_scheffe_model, component_groups, blending_products, group_totals

.. automodule:: process_improve.experiments.designs_mixture_blocks
   :members: orthogonal_mixture_blocks, blocks_orthogonal

.. automodule:: process_improve.experiments.designs_main_effects
   :members: main_effects_plan, pairwise_chi_square, least_chi_square, least_runs

.. automodule:: process_improve.experiments.designs_supersaturated
   :members: dispatch_supersaturated, dispatch_go_ssd, go_ssd_size, hadamard, e_s2, e_s2_lower_bound, n_fully_aliased

.. automodule:: process_improve.experiments.designs_space_filling
   :members: space_filling_design

.. automodule:: process_improve.experiments.designs_omars_ilp
   :members: generate_omars, solve_omars_ilp, OmarsSearchReport
   :show-inheritance:

.. automodule:: process_improve.experiments.designs_factorial
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.crossed_arrays
   :members: cross_arrays, signal_to_noise

.. automodule:: process_improve.experiments.designs_three_level
   :members: dispatch_three_level_fraction

.. automodule:: process_improve.experiments.three_level_components
   :members: interaction_components

.. automodule:: process_improve.experiments.models
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.model_comparison
   :members: compare_models, group_test, compare_to_values

.. autofunction:: process_improve.experiments.designs_omars.omars_properties

.. autofunction:: process_improve.experiments.designs_omars.is_omars

.. automodule:: process_improve.experiments.omars
   :members: analyze_omars, OmarsResult

.. automodule:: process_improve.experiments.go_ssd
   :members: analyze_go_ssd, GoSsdResult

.. automodule:: process_improve.experiments.marginal_means
   :members: marginal_means_prediction

.. automodule:: process_improve.experiments.least_squares_means
   :members: least_squares_means

.. automodule:: process_improve.experiments.yates
   :members: yates_table, reverse_yates, yates_table_3k

.. automodule:: process_improve.experiments.effect_estimates
   :members: lenth, normal_plot_line, aberrant_run

.. automodule:: process_improve.experiments.layouts
   :members: tukey_nonadditivity, estimate_missing

.. automodule:: process_improve.experiments.multistratum
   :members: multistratum_anova, error_terms

.. automodule:: process_improve.experiments.random_effects
   :members: variance_components, expected_mean_squares, intraclass_correlation_interval, sampling_scheme_variance

.. automodule:: process_improve.experiments.visualization.api
   :members: visualize_doe, main_effects_plot

.. automodule:: process_improve.experiments.evaluate
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.compare
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.projections
   :members: evaluate_projections

.. automodule:: process_improve.experiments._moment_aberration
   :members: moment_aberration, MomentAberrationResult, NotTwoLevelError

.. automodule:: process_improve.experiments.allocation
   :members: allocate_runs

.. automodule:: process_improve.experiments.incomplete_blocks
   :members: balanced_incomplete_block_design, bibd_analysis

.. automodule:: process_improve.experiments.variance_dispersion
   :members: variance_dispersion

.. automodule:: process_improve.experiments.design_bias
   :members: region_moments, design_moments, integrated_bias, lack_of_fit_detectability, all_bias_levels

.. automodule:: process_improve.experiments.true_process
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.analysis
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.gaussian_process
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.expected_improvement
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.across_blocks
   :members: fit_across_blocks, BlockedFit

.. automodule:: process_improve.experiments.functional
   :members: analyze_functional_experiment, FunctionalFit

.. automodule:: process_improve.experiments.augment
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.optimization
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.sequential
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.surface_checks
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.trade_off
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.omars_trade_off
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.simulations
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.datasets
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.reference_catalogue
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.design_catalog
   :members:
   :show-inheritance:

.. automodule:: process_improve.experiments.design_measures
   :members:
   :show-inheritance:

Run Sheets
~~~~~~~~~~

.. automodule:: process_improve.experiments.run_sheet
   :members: run_sheet, read_run_sheet

Strategy Recommender
~~~~~~~~~~~~~~~~~~~~

.. automodule:: process_improve.experiments.strategy
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.strategy.engine
   :members: recommend_strategy
   :show-inheritance:

The Next Round
~~~~~~~~~~~~~~

.. automodule:: process_improve.experiments.next_step
   :members: recommend_next_step, ACTIONS

Simulated Studies
~~~~~~~~~~~~~~~~~

.. automodule:: process_improve.experiments.simulate
   :members: simulate_design_performance

.. automodule:: process_improve.experiments.strategy.models
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.strategy.domain_templates
   :members: get_domain_template
   :show-inheritance:

.. automodule:: process_improve.experiments.strategy.budget
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: process_improve.experiments.knowledge.api
   :members: doe_knowledge

.. automodule:: process_improve.experiments.app_link
   :members: brief_link
