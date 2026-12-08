- **`evaluate_design` on many factors: the alias structure in a second, and the tool's result bounded.**
  `alias_structure` and `confounding` took 7 s each for 20 factors in 25 runs, and 151 s with the other
  metrics for 30 factors, as each pair of columns was correlated by its own call. One product per column now
  gives the same chains in 0.2 s and 1.1 s; at an exact tie with the 0.995 threshold, two columns are no
  longer listed as aliased where `clear_effects` lists them as clear. The `evaluate_design` tool also leaves
  out each matrix of `information_matrix`, `correlation`, `column_correlation`, `estimate_correlation` and
  `alias_matrix` with more terms a side than `settings.max_formula_terms` (100), keeps their summary values,
  and says so in `left_out`: 20 factors with their interactions in 230 runs returned 758 KB and now return
  8 KB, and 40 main effects in 44 runs 676 KB and now 25 KB (#1682).
