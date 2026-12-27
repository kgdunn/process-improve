- **The result of the `fit_linear_model` tool is what `visualize_doe` and `optimize_responses` read.** Its description
  sent it to `visualize_doe`, which drew an empty Pareto chart titled "no effects data" and answered a contour with
  `{"error": "'coefficient'"}`. Each coefficient now also has `term` and `coefficient`, with the values of `name` and
  `estimate`; the intercept is among them, in the order of the fit; and `effects`, their standard errors and limits,
  `coding`, `factor_coding`, `factor_levels` and `model_summary` are as `analyze_experiment` gives them. Where a term
  has no single effect, or the fit is too large for a second analysis, `effects_note` says why there are none.
