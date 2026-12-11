- `optimize_responses` now proves the optimum of a goal of smooth shape (`"shape": "smooth"`), as it does for a
  linear goal: with straight-line models and constraints, `proven_optimal` is True where it was False, and the
  setting reported is the proven one. A smooth `"target"` with an `"exponent"` below 1 is still searched for from
  starting points. (#1570)
