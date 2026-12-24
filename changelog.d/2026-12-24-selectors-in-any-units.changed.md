- **`select_n_components` recommends the same number of components in any units of Y.** With two or more
  responses, `PLS.select_n_components` and `MBPLS.select_n_components` chose on errors pooled in the units each
  response was recorded in, so the response with the largest numbers decided: multiplying one of two responses by
  1000 changed the number on 17 of 24 simulated data sets for PLS and 21 of 24 for MBPLS. The example of five
  quality measurements in the README now gets 6 components, the most allowed there, and got 3, which suited the
  two in the tens of thousands. The choice is now read
  from `rmsecv_scaled` and `se_rmsecv_scaled`, new in the result: the error of each response in its own
  standard deviation over all rows (`"q2_increment"` reads `scaled_total`). It agrees with
  `compare_cv_criteria` for the same rule and folds. `rmsecv`, `se_rmsecv` and `per_fold_rmsecv` stay in the units
  of Y, with the numbers they had. `PLS.nested_cv` and `PLSDA` choose through the same method. With one
  response, or responses of equal spread, every number is as it was (#1978).
