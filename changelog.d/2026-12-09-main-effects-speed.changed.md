- `design_type="main_effects_plan"` searches faster where a factor uses its levels equally often: thirty
  3-level factors in 99 runs take 19 s, against 32 s, and one 3-level and five 2-level factors in 12 runs 1.3 s,
  against 1.55 s. `least_chi_square` no longer adds one unit at a time: a million runs took 5.8 s before and now
  take under a millisecond. A design whose run count is a multiple of every level count is the same for the same
  `random_state`; another can differ run for run, as rounding breaks a tie between two equally good interchanges
  differently, and in each of the 456 designs compared the total chi-square was the same.
