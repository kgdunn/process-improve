- `analyze_experiment(..., error=(variance, df))` takes an error variance estimated from other runs or
  another fit, and `error="pure_error"` the mean square of the replicated runs (#789 B11). The
  coefficients, effects, confidence intervals, significance, predictions and confirmation tests then
  use it instead of the residual, with their t tests and intervals on its degrees of freedom; a
  saturated design gets standard errors too. The ANOVA and the lack-of-fit test keep the residual.
  `model_summary` reports `error_variance` and `error_df`, and `optimize_responses`, `feasible_region`
  and `steepest_ascent_cone` read them, as do the Pareto chart's limits.
