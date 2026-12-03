- **Sample size and power of the tests of means, of variances and of equivalence.** Three functions in
  `process_improve.univariate` answer "how many observations?" before the data exist. Each takes the sample
  size, the power and the effect to detect, and solves for the one left as `None`; the result carries the
  power at a range of sample sizes, for a plot.
  - `mean_test_power`: the t-test of one mean against a stated value, of two independent samples, or of
    pairs, two-sided or one-sided. The power is the t-test's own, from the noncentral t distribution with both
    tails counted, so the sample size is the smallest that reaches the power asked for, where the normal
    formula asks for too few (9 against 11 for a one-sided shift of one standard deviation at a power of
    0.90).
  - `variance_test_power`: the chi-square test of one variance against a stated value, and the F-test of two,
    for a ratio of variances.
  - `equivalence_test_power`: the two one-sided t-tests that show a difference of means to lie inside a
    margin, for one sample, two samples or pairs; it solves for the sample size, the power or the margin. The
    power is the probability that both tests reject, not the sum of their two powers less one, which is a
    lower bound.

  First part of #1558.
