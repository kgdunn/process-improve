- **`evaluate_design` codes a categorical factor of three or more levels orthogonally for the design's
  properties.** Its effect-coding columns are made orthogonal and each scaled so its squares over the levels sum
  to the number of levels, so a design that runs every level equally often is the ideal design the
  efficiencies are measured against. D- and A-efficiency, the E-criterion, the condition numbers, the
  correlations and the alias matrix change for such designs: a 40-run design orthogonal in its 4- and 5-level
  factors scored D 62.2 and A 47.1, and now scores 100 for both, as published design software reports it.
  Power and VIF keep effect coding, the coding the model is fitted in. Two-level factors, the
  prediction-variance metrics and G-efficiency are unchanged. `categorical_coding="effect"` gives the earlier
  numbers; the new `"orthogonal"` codes every metric orthogonally.
- **`generate_design` searches in the same orthogonal coding**, in the candidate exchange, the split-plot,
  covariate and mixture-process searches and pyoptex, so the criterion a design reports equals
  `evaluate_design`'s. D-, I- and G-optimal designs are as good as before (the criteria do not depend on the
  coding, though a tie can now break the other way). A-, E- and K-optimal designs with a factor of three or
  more levels change, and are better measured against the ideal design: over five seeds (16 runs, a
  three-level factor) the mean A-criterion goes from 0.6843 to 0.6836 and the condition number from 1.95 to
  1.50. When a region's rules leave columns inestimable, the note now names the term and how many of its
  columns are lost ("1 of the 2 columns of T:catalyst"), since an orthogonal contrast stands for no single
  level.
