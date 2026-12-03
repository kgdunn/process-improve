- **`evaluate_design(..., metric="column_correlation")`**: the Pearson correlation between every pair of
  columns, of the model's terms and of the terms outside the model that `alias_terms` names (the two-factor
  interactions left out, and with `"quadratic"` the squares): the matrix a colour map of correlations draws.
  The `correlation` metric covers the second-order terms alone, after taking the main effects out of them;
  this one also gives the correlation between two main effects, between a main effect and an interaction
  left out of the model, and with a covariate, a block or a time trend named in the model.
  - The result has the `terms`, the `matrix`, and the largest size between two different terms: over every
    pair, between two main effects, and between a term of the model and a term outside it.
  - A term that does not vary over the runs (each square of a two-level design) is named in
    `constant_terms`, and its entries of the matrix are `None`.
  - It needs no inverse of `X'X`, so it is there for a design of fewer runs than terms.
  - The `evaluate_design` tool takes `alias_terms`, which it did not pass on.

  Closes #1567.
