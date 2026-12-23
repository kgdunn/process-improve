- **`analyze_experiment` names the levels of the model's categories.** Beside `coefficients` and
  `confidence_intervals` the result has `factor_levels`, each factor of labels (and `Block`) with its levels in the
  order the contrasts code them, and `numeric_levels`, the same for a numeric factor the formula takes as a category,
  `C(x)`; a pandas category that no run has is named again under `levels_without_runs`. With them the model can be evaluated from its result alone, also at the level that no contrast names;
  the plots of the fitted model, the profiler among them, no longer need `design_data` for that. A result
  saved without these keys is drawn from the runs in `design_data`, and refused without them.
