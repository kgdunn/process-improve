- `box_cox_profile(interval="chi2_residual")`, and the `box_cox` analysis's `intervals["chi2_residual"]`: the
  interval for the Box-Cox power whose critical sum of squares is S_min exp(chi2(1)/nu) on the model's nu residual
  degrees of freedom, Box and Draper's rule (2007, Eq. 8.4.5). Three of Box and Draper's printed limits now agree
  with it, and the other three read off plots record why they differ (#801 F8).
