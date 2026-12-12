- `recommend_next_step`: after a second confirmation miss, when the full quadratic model misses
  the runs as well, the step (`investigate`, or the confirmation of a moved optimum) now offers
  `add_runs_by_expected_improvement` among its `alternatives`, with a reason: if the process has
  not changed, no polynomial describes the response, and a Gaussian process of every run proposes
  the runs. The step itself is unchanged.
  ([#1374](https://github.com/kgdunn/process-improve/issues/1374))
