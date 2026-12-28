- **`cv_scheme="ek"` states its limit.** Its Q² is too low even on data without noise: with the default five folds,
  0.60 and 0.98 where it should be 1, in two examples of 40 rows and 9 columns. The method predicts every cell a
  little too small. The docstring said its numbers match `pcaMethods::Q2` in R; that package weights the two models
  in another way, and they do not (#1978).
