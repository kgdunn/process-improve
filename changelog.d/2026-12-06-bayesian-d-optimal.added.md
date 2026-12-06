- **Bayesian D-optimal designs.** `generate_design(..., design_type="d_optimal",
  potential_terms=..., tau=1.0)` names terms that may be active although the runs cannot estimate
  them all: a larger model type, or the terms by name such as `["A:B", "A^2"]`. The runs estimate the
  `model_type` terms and are placed so that a potential term biases those estimates little
  (DuMouchel and Jones, 1994). For four factors in nine runs with a main-effects model, naming the
  interactions lowers the largest alias on a main effect from 0.85 to 0.08 at the same D-efficiency.
  `metadata["potential_terms"]` and `metadata["log_det_posterior_precision"]` record the result.
  Not yet with blocks, `hard_to_change` or mixture components (#1559).
