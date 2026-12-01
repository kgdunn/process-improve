- **`evaluate_design` codes a categorical factor of three or more levels orthogonally for the design's
  properties.** Its effect-coding columns are made orthogonal and each scaled so its squares over the levels sum
  to the number of levels, so a design that runs every level equally often is the ideal design the
  efficiencies are measured against. D- and A-efficiency, the E-criterion, the condition numbers, the
  correlations and the alias matrix change for such designs: a 40-run design orthogonal in its 4- and 5-level
  factors scored D 62.2 and A 47.1, and now scores 100 for both, as published design software reports it.
  Power and VIF keep effect coding, the coding the model is fitted in. Two-level factors, the
  prediction-variance metrics and G-efficiency are unchanged. `categorical_coding="effect"` gives the earlier
  numbers; the new `"orthogonal"` codes every metric orthogonally.
