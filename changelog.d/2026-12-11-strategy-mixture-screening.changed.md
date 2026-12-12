- `recommend_strategy` screens four or more mixture components with Snee and Marquardt's mixture screening
  design (`design_type="mixture_screening"`, `3q + 1` blends) when they span the simplex, or the smaller simplex
  that lower bounds leave. It gives each component's effect over its whole range with a standard error, where the
  `q + 1` blends of before left about one degree of freedom; a plan with no budget grows by up to `2q` runs. Three
  components, a region that upper bounds, a `min_when_used` or constraints cut, and a budget the screening
  design does not fit keep the blends for the linear Scheffe model of before (#1563).
- When one cut makes a plan fit its budget, `recommend_strategy` now takes the cut that keeps the most runs,
  so a large stage is no longer given up where a smaller cut to another stage fits. Three factors with a budget
  of 30 runs now keep the screening design's three center points and drop one of the central composite design's:
  11, 16 and 3 runs, where the plan was 8, 17 and 3.
