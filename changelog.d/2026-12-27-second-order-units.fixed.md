- **A second-order analysis no longer depends on the units of the response.** `optimize_responses` compared the
  model's coefficients with a fixed 1e-8, so with every coefficient of 40 + 5.25 A - 2 B - 3 A^2 - 1.5 B^2 + 1.5 A B
  multiplied by 1e-9, `method="stationary_point"`, `"canonical_analysis"` and `"ridge_analysis"` answered that the
  model has no quadratic or interaction terms. It has the same maximum, at (0.810, -0.262), in any units. Whether a
  ridge rises, and what a point between the eigenvalues is, are now judged beside the model's own size too (#1980).
- **Two ranges of a factor in small units are told apart.** `optimize_responses` took a `factor_ranges` of 3e-9 to
  5e-9 for the 1e-9 to 2e-9 that the model was coded with; it now refuses it, as it does in larger units (#1980).
