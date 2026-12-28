- **The plots of a design's quality do not take the labels of its plots for factors.** `design_points`, `fds_plot`,
  `power_curve`, `prediction_variance` and `correlation_map` read the `Row` and `Column` of a strip-plot design, and the
  `SubPlot` of a split-split-plot design, as factors unless `random_effects` named them: a strip-plot design of three
  factors was drawn as five, or refused as one that cannot estimate its model. They now read the columns as
  `analyze_experiment` does (#1982).
