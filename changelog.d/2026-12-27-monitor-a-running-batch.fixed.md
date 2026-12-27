- **The documented way to monitor a running batch compares a T² with its own limit.** The docstring of
  `BatchMonitor.monitor` sent a batch in progress to `predict_online` and compared its T² with `t2_limit_over_time_`.
  That T² scales the scores by their spread at the end of the batch, and the limit is for the spread at the sample: in
  one simulated batch the two are 0.74 and 1.20 after the first sample, and equal after the last. The docstrings now
  say so and give two routes that agree with the limit. No number changes.
