- `analyze_experiment(weights="n")` fits by weighted least squares, each run weighted by the column named, as a
  response that averages n readings is. `model_summary` reports the weighted residual mean square (the variance of
  a run of weight 1) and R-squared about the weighted mean; the ANOVA, effects, coefficients, significance,
  intervals, predictions and confirmation test use the weighted fit, and the analyses that work from the runs
  unweighted refuse weights (#801 F3). A new point with a value in the weights column is predicted as a run of
  that weight. The `analyze_experiment` tool takes `weights` too.
