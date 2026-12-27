- **`generate_omars` says what its default selection returns.** `selection_criterion="dominance"` was
  described as a balance of the D-efficiency against the largest correlation between second-order
  terms. It returns a design of the highest D-efficiency, as `"d_efficiency"` does, and the
  correlation only settles an exact tie. The documentation now says so, and that a limit in `satisfice`
  is how to weigh the correlation. No design changes.
