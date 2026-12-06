- **Maximum entropy designs.** `generate_design(..., design_type="maximum_entropy")` is the
  space-filling design made for a Gaussian-process surrogate: the determinant of the runs'
  correlation matrix, with correlation `exp(-sum_k theta_k (difference in factor k)^2)` between
  two runs, is made as large as it can be (Shewry and Wynn, 1987). The new argument `theta` gives
  the correlation parameter of each factor by name, in the factor's own units, as
  `fit_gaussian_process` estimates them; without it each of the `k` factors takes
  `4 / (k range^2)`. It works on the box, in a constrained region and for mixture blends;
  `metadata["log_det_correlation"]` and `metadata["theta"]` report the criterion and the values
  used, and `log_det_correlation` in `process_improve.experiments.designs_space_filling` computes
  the criterion for any design. A `theta` at which the determinant cannot rank designs is refused
  with the reason. The `generate_design` tool takes the new type (#1562).
