- The studentized residual chart of `visualize_doe` now also names the runs beyond its limits by the
  analysis's `run_labels` (`run_labels_beyond_individual`, `run_labels_beyond_simultaneous`). Its
  `rows_beyond_*` count from 1 among the fitted runs, so a run left out for a missing response
  shifted every number after it away from the run it named (#1679).
