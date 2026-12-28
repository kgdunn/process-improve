- **`PRM` says when its weights have not settled.** A fit that stopped at `max_weight_iter` without meeting
  `coefficient_tol` gave no sign but `weights_converged_`; it now gives a `SpecificationWarning`, as the other
  iterative fits do.
