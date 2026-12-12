- `recommend_next_step`: a second confirmation miss, when the full quadratic model lacks fit as
  well, now goes to `add_runs_by_expected_improvement` (runs where a Gaussian process of every
  run expects the most improvement), not to a new optimum of the quadratic or to `investigate`.
  A study whose response no polynomial describes no longer confirms one quadratic optimum after
  another. ([#1374](https://github.com/kgdunn/process-improve/issues/1374))
