- **Covering arrays.** `covering_array(levels, strength=2, disallowed=None)` builds runs that hold
  every combination of the levels of any `strength` factors, to find a failure that a combination
  of settings causes. The factors may differ in their number of levels, and `disallowed` lists the
  combinations that cannot be run together. The result gives a lower bound on the run count. The
  array is the smallest there is for two-level factors at strength 2, and for up to `q + 1`
  factors of `q` levels when `q` is a prime power; for other factors a search removes runs from a
  greedy array. `combination_coverage(design, strength)` gives the fraction of the combinations
  that a set of runs holds, and `failing_combinations(design, passed)` lists the combinations
  found only in the runs that failed (#1553).
