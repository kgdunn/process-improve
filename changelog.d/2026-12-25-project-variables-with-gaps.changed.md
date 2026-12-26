- **`project_variables` correlates a variable over the observations that have its value.** One missing cell in a
  supplementary variable gave it a correlation of exactly 0 with every component, without a word: it stood at the
  origin, as a variable unrelated to the model does. Each variable is now correlated over its observed rows, one with
  fewer than two values has NaN, and after a fit with `sample_weight` the rows count by their weights. Complete
  variables on an unweighted model have the correlations they had (#1986).
