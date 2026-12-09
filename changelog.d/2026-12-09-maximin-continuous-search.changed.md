- A `"maximin"` space-filling design on the plain factor box, and the runs `add_runs_space_filling` adds
  there with `method="maximin"`, are no longer held to the points of the sample they are chosen from: a
  bounded continuous search follows the exchanges and keeps the result when it raises the smallest
  distance between runs. Six runs in two factors reach the best spacing known, 1.20 in coded units,
  for about nine seeds in ten, and 1.17 for the rest (it was 1.00 to 1.18, by seed). The runs of such a design change for a given `random_state`; the runs
  already made stay as they are. In a constrained or mixture region the runs still come from the
  sample. ([#1562](https://github.com/kgdunn/process-improve/issues/1562))
- `"latin_hypercube"`, `"maximin_lhs"`, `"uniform"` and `"imse"` designs with a factor that has a
  `min_when_used` are refused before they are built. They were built when no run fell in the factor's gap
  by chance, and refused once built when one did. ([#1562](https://github.com/kgdunn/process-improve/issues/1562))
