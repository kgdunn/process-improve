- **`compare_cv_criteria` recommends the same number of components in any units of Y.** With two or more
  responses, the `q2_1se` and `van_der_voet` recommendations pooled the prediction errors in the units each
  response was recorded in, so the response with the largest numbers decided: multiplying one of two responses
  by 1000 changed a recommendation on all 24 simulated data sets tried. The errors are now pooled after dividing
  each response's by its standard deviation, the scale the model is fitted on, and none changes. `q2y_se` was the
  standard error of another Q², pooled in those units; it is now that of the `q2y` beside it, and so is the band
  `cv_criteria_plot` draws. With one response nothing changes (#1978).
