- `visualize_doe(..., plot_type="profiler")`: a prediction profiler. A panel for each factor draws
  the fitted model as that factor moves with the others held at one point (`hold_values`, or the
  best settings of an `optimize_responses` result, or the center), with the confidence interval
  of the mean response as dashed lines, the point marked, and the factor's axis in its own units
  when the fit's `factor_coding` or a `region` gives its range. A factor of labels is a point at
  each level. With an `optimize_responses(..., method="desirability")` result there is a row for
  each response and a last row of the composite desirability. The desirability result's
  `"responses"` now carry each model's unscaled covariance and residual mean square, from which
  the band is worked (#1575).
