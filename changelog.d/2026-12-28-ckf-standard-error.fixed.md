- **The standard error of PRESS under `cv_scheme="ckf"` is on the scale of PRESS.** `PCA.select_n_components` gave
  `se_press` and `q2_se` for one column group, beside a PRESS that is the sum over all of them: a fifth of the
  value with the default five groups. With `selection_rule="1se"` the band was so narrow that the rule kept nearly as
  many components as `"min"`. It now keeps fewer where the groups disagree: in 124 of 200 simulated tables of 40 rows
  by 12 columns with much noise, where it also finds the true count less often (17 times, not 75). That is the
  rule's own behaviour on a noisy table: `"ekf"` with `"1se"`, whose band was already right, finds it no more often.
  `"min"` finds it more often with either scheme. The other schemes, and the default rule `"min"`, give the same
  numbers as before (#1978).
