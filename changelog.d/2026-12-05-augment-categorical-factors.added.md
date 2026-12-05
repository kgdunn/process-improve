- `augment_design` takes a categorical factor, one whose levels are labels, where it was refused or failed
  with `bad operand type for unary -: 'str'`. `"replicate"` copies the labels. `"add_center_points"` puts the
  numeric factors at 0 and spreads the center runs evenly over the settings of the categorical factors in the
  design (a label has no midpoint), refusing a count that does not spread evenly. `"foldover"` and
  `"semifold"` swap a two-level factor's labels where they switch a sign; a factor of three levels or more
  cannot be folded, and `fold_on` folds the others. The other augmentations raise `ValueError` and point to
  `generate_design(..., design_type="d_optimal", fixed_runs=...)`. The aliasing and block checks code a
  two-level categorical factor as -1 and +1 and effects code one of more levels, so an interaction holds no
  part of a main effect. Without `factor_names`, a column of labels counts as a factor when two runs share a
  label (#1585).
