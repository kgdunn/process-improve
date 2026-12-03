- **Sample size and power of a t-test of means.** `mean_test_power` (in `process_improve.univariate`) takes
  the sample size, the power and the difference to detect, and solves for the one left as `None`: for one
  sample against a stated value, two independent samples, or pairs, two-sided or one-sided. The power is the
  t-test's own, from the noncentral t distribution with both tails counted, so the sample size is the
  smallest that reaches the power asked for, where the normal formula asks for too few (9 against 11 for a
  one-sided shift of one standard deviation at a power of 0.90). The result carries the power at a range of
  sample sizes, for a plot. First part of #1558.
