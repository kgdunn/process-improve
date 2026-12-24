- **With `random_effects`, the `vif` of `evaluate_design` measures collinearity again.** It divided a generalized least
  squares variance by an ordinary one, so the whole-plot factor of an orthogonal split-plot design had a VIF of 5 with
  four runs in a whole plot and equal variances, which reads as collinear. The VIF is now taken in one metric: 1 for
  every term of an orthogonal split-plot design. What setting a factor once for each whole plot costs is in
  `estimation_efficiency`, as before. Without `random_effects` no VIF changes.
