- `augment_design(..., "foldover")` ignored `fold_on` and folded every factor. It now switches the signs of
  the factors `fold_on` names, one or a list: a defining word with an odd number of them no longer holds, and
  one with an even number survives. Folding one factor of a resolution III design separates its main effect
  and its two-factor interactions from the others. `fold_on` given to an augmentation that folds no runs now
  raises `ValueError` rather than being ignored, as does a list of factors for `"semifold"` (#1585).
- `augment_design(..., "add_axial_points")` said the design now supported the quadratic model even when it
  did not: axial runs at alpha = sqrt(k) without center runs put every run at one distance from the center,
  and a resolution IV cube keeps its two-factor interactions aliased. It now checks the model's rank, says
  which terms cannot be estimated and why, and warns (#1585).
