- **The user-guide pages on designed experiments state several things rightly that they had wrong.** `a_optimality` is
  the sum of the coefficient variances, not their average. A design that loses a run keeps `(1 - h)^(1/p)` of
  `det(X'X)^(1/p)`, not of its D-efficiency. The D-, A- and I-optimal designs come from a modified Fedorov exchange,
  from 5 to 50 random starts, not from five. The exact Lenth value for seven contrasts is 2.30, not 2.31. The budget
  split of `recommend_strategy` is the library's own rule, not a textbook's, and the five center points of its
  fermentation template are those of the composite design. `nonlinear_design` takes a categorical factor. The interval
  from `anchors` is exact only when their results are not in the fit. The sweet spot of the overlay plot is drawn from
  predicted means.
- **Their examples show what they print.** The split-split-plot analysis, the simulated success table, two run orders
  and the plan of `recommend_strategy` with prior knowledge were out of date. The last block of the OMARS page printed
  other numbers than it showed, and the examples on the interactions and run-sheet pages failed. A test now runs 21 of
  these pages and compares what the code prints with the output shown in a comment under a print or in the block
  after the code. The pages also list more of the sources that they cite.
