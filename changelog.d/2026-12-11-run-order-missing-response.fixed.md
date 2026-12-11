- The residuals-vs-order plot draws a fit with a missing response in its run order. Given every run in
  `design_data`, the one left out of the fit among them, it read the design's `RunOrder` for one run more than
  the residuals, so it drew the residuals at their positions 1, 2, ... among the fitted runs under the title
  "Run Order", with no message. It now picks the fitted runs' rows by the analysis's `run_labels` when they
  are positions in `design_data`, as through the tools (#1679).
