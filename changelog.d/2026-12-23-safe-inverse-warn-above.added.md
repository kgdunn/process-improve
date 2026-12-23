- **`safe_inverse` can warn before it refuses.** `process_improve._linalg.safe_inverse(matrix, warn_above=1e10)`
  returns the inverse of an ill-conditioned matrix with an `IllConditionedWarning` that says how many digits are
  left; without `warn_above` it behaves as before, and refuses only a matrix with no correct digit.
