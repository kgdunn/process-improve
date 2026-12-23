- **The residuals of a model that fits every run exactly are no longer tested.**
  `analyze_experiment(analysis_type="residual_diagnostics")` gave a response of 5.0 in every run a Shapiro-Wilk
  p-value of 0.093 and a Durbin-Watson statistic, worked on rounding error. These are now `None`, with a `note`, as
  they are for a model with no residual degrees of freedom.
