- **`evaluate_design` keeps a `RunOrder` column the model formula names**, as a linear time trend coded onto
  [-1, 1], so a design with a trend term can be evaluated. It raised `UnsafeFormulaError` before. A
  `RunOrder` column the formula does not name is still left out.
- **`evaluate_design(metric="prediction_variance")` reports the variance at the points given as `region`.**
  It returned the variance at the design's runs and ignored the points.
