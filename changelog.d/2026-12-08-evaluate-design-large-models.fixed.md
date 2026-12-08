- **`evaluate_design` on many factors: the alias structure in a second, and the tool's result bounded.**
  `alias_structure` and `confounding` took 7 s each for 20 factors in 25 runs, and 151 s with the other
  metrics for 30 factors, as each pair of columns was correlated by its own call. One product per column now
  gives the same chains in 0.2 s and 1.1 s. The `evaluate_design` tool also leaves out each matrix of
  `information_matrix`, `correlation` and `column_correlation` with more terms a side than
  `settings.max_formula_terms` (100), keeps their summary values, and says so: 20 factors with their
  interactions returned 930 KB and now return 5 KB (#1682).
