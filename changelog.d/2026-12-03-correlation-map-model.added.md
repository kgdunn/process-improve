- **The correlation map is drawn for a model**: its terms first, then, past a line, the second-order terms outside
  it, the r between each pair as `evaluate_design(..., metric="column_correlation")` computes it. It takes a
  `model`, as the FDS plot does; without one it uses the fitted model's, or else the richest model the runs can
  estimate. The chart's metadata holds the model, the matrix and the largest correlations: overall, among the main
  effects, and between the model and the terms outside it (#1579).
