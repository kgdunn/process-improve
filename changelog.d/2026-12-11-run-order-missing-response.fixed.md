- The residuals-vs-order plot draws a fit with a missing response in its run order. Given every run in
  `design_data`, the one left out of the fit among them, it read the design's `RunOrder` for one run more than
  the residuals, so it drew the residuals at their positions 1, 2, ... among the fitted runs on an axis titled
  "Run Order", with no message. It now picks the fitted runs' rows by the analysis's `run_labels` when they
  are positions in `design_data`, as through the tools: each picked row's response must be its run's response
  in the fit. A frame's own index (a generated design's, from 1) fails that check, and the rows' order is
  drawn as before (#1679).
- The Box-Cox plot leaves a run without a response out of the profile. Given `design_data` with one, it drew
  no log-likelihood and reported the grid's end, -3, as the optimal lambda.
- `analyze_experiment`'s `residual_diagnostics` gives a run label that JSON cannot write (a `Timestamp` of a
  `DatetimeIndex`, a tuple of a `MultiIndex`) as its text, so the result passes to `json.dumps` and to a tool.
  When the data's index repeats a label, so that a label names more than one run, its `note` says so.
