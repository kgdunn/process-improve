- `box_cox_profile(interval="chi2_residual")`, and the `box_cox` analysis's `intervals["chi2_residual"]`: the
  interval for the Box-Cox power whose critical sum of squares is S_min exp(chi2(1)/nu) on the model's nu residual
  degrees of freedom, Box and Draper's rule (2007, Eq. 8.4.5). Eleven of Box and Draper's printed limits agree
  with it, and the three read off plots that do not record why (#801 F8).
