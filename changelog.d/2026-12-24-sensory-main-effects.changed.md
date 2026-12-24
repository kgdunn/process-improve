- **`factorial_anova` and `compare_products` report main effects when an interaction is in the model.** The row of a
  factor tested that factor at the first level, in sorted order, of the other one, so the answer changed when a level
  was renamed. A balanced panel whose condition effect only changes sign between the formulations gave the condition a
  sum of squares of 18.06 (p = 2e-8); its level means give 0.25 (p = 0.38), as the table now does. The rows of the
  interaction, the block and the residual were right, and so was every call with one factor or `interactions=False`.
  Where a combination of the levels has no score at all, the terms it touches are NaN with the reason in `note`, where a
  number that depended on the solver stood before.
