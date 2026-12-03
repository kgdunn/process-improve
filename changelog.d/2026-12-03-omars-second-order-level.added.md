- **`analyze_omars` can hold the level of its second-order tests: `second_order_p_values="simulated"`.** The
  p-values of the overall second-order test and of the tests that end the search are then the fraction of 100,000
  analyses of pure noise, run in the same stages, whose F-test p-value is at most the one found. These tests
  reject pure noise at their level. The default, `"f"`, is unchanged, and its level is now documented: the
  F-test holds its level when every main effect found active is real, but a main effect found active by chance
  comes with an error estimate that is too small, so over all analyses of pure noise the overall test rejects
  in 27% for a level of 20% (a 17-run definitive screening design of six factors, `alpha_main=0.05`).
  `details["second_order_p_values"]` says which kind a result holds, and the `analyze_omars` tool takes the same
  option. (#1598)
