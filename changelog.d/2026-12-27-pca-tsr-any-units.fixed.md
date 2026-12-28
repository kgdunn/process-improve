- **`PCA(algorithm="tsr")` fits the same model in any units, and says when it did not converge.** Its loop stopped
  on the size of the change in the imputed cells, in the squared units of X: a block in units of 1e-4 stopped after 1
  pass instead of 13, with a plane 3.9 degrees from the converged one. The change is now judged against the variance
  of the observed cells, so an autoscaled block is fitted as before. A fit that reaches `max_iter` with cells still
  changing gives a `SpecificationWarning`, as `algorithm="nipals"` does; it gave none.
