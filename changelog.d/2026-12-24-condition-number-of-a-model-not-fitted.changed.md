- **`evaluate_design` gives no condition number for a model the design cannot fit.** A 2^2 factorial has 4 runs for the
  6 terms of the quadratic model, and `condition_number` and `scaled_condition_number` were 1.73, which reads as well
  conditioned; `e_optimality` and `e_efficiency` were rounding error, and could be below zero. All four are now `None`
  with the note that the design is rank-deficient, as `d_efficiency` is, and the `e_criterion` of `information_matrix`
  is 0, as its `d_criterion` is.
