- **The power of a whole categorical factor.** `evaluate_design(metric="power")` also returns
  `effect_power` (or `effect_power_curves`): for a term with several columns, such as a factor of three or more
  levels, the power of the F test that all its columns are zero.
- **`evaluate_design(metric="estimation_efficiency")`**: each coefficient's standard error in units of sigma,
  and how much longer its confidence interval is than in an ideal design with as many runs. Unlike the VIF, it
  also counts a factor that is not always at its low or high setting: each main effect of the 15-run
  Box-Behnken design has a VIF of 1, yet a confidence interval 37% longer than the ideal.
