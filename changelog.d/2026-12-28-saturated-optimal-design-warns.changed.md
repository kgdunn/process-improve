- **An optimal design of the default size warns when it leaves nothing to estimate error with.** Without a `budget`,
  `generate_design` gives an optimal design `2k + 1` runs, or one for each coefficient of its model when that is more:
  a quadratic model in two factors has 6 runs for 6 coefficients, and no effect can be tested. A `UserWarning` now says
  so, and the logged message says that the default was used, not that the budget given was too small. The default is
  unchanged.
