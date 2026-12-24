- **Each spherical region says its radius.** `region="spherical"` is the ball of radius sqrt(k), through the cube's
  corners, in `evaluate_design`, and the ball of radius 1 in `integrated_bias` and `region_moments`, so an average over
  one does not compare with an average over the other: the scaled variance of a straight line in a 2^3 averages 2.8 and
  1.6. The docstrings now say so, `evaluate_design` gives the radius in `result["notes"]["region"]`, and
  `integrated_bias` names its region under `region`. No number changes.
