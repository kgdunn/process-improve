- **A response of importance 0 has no say in the best settings.** `composite_desirability([0.0, 0.8], [0, 1])` was
  0.0, and 0.8 with 1e-300 in place of the 0.0; both are 0.8 now. `optimize_responses` therefore no longer keeps the
  settings within the limits of a response whose `importance` is 0: its desirability is reported and not used. An
  `"in_range"` goal holds its response whatever its importance, as before (#1980).
