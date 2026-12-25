- **`BatchPLS.score` returns the R2 of the predicted quality.** It raised "Found input variables with inconsistent
  numbers of samples" for every call. `y` is matched to the batches by identifier, and `initial_conditions` is taken as
  `predict` takes it. What `predict` returns is unchanged (#1984).
