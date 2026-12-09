- `design_type="main_effects_screening"` searches faster where a factor uses its levels equally often: thirty
  3-level factors in 99 runs take 19 s, against 32 s, and one 3-level and five 2-level factors in 12 runs 1.3 s,
  against 1.55 s. `least_chi_square` is found at once for any number of runs (a million runs took 5.8 s). The
  designs are the same, except where rounding now breaks a tie between two equally good interchanges
  differently.
