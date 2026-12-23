- **The Box-Cox plot draws the profile of the fitted model.** `visualize_doe(plot_type="box_cox")` profiled the
  response about its own mean, with no factor in it, also when it was given the fitted analysis. For a replicated
  2^2 with additive errors it marked an optimal lambda of -1.70 where
  `analyze_experiment(..., analysis_type="box_cox")` gives 1.10, with an interval that holds 1: no transform. The
  plot now fits the model's formula again to the runs in `design_data`, so its peak and its interval are the
  analysis's. Runs in coded units are first put back in the units of the formula, for a term such as `np.log(T)`;
  where nothing gives the ranges, runs that do not reproduce the fit are refused.
  Without a model the profile is of the response alone, and the title says so. With
  `residual_diagnostics` and no `design_data` there is no model to fit, and the plot asks for the runs in place
  of profiling the fitted values plus the residuals. The line passes through the powers -1, 0, 0.5 and 1 exactly.
