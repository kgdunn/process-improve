- **Sample size and power of an exact test of the rate of a count.** `rate_test_power` in
  `process_improve.univariate` plans a test of events that come at a steady rate (defects in a length,
  stoppages in a week): one sample against a stated rate, or two samples against each other. It solves for
  the number of units, the power, or the rate it can detect, whichever is left as `None`.
  - The power is the exact test's own: the probability of the counts that are significant. The result gives
    the level the test reaches, which is under `alpha` because counts are whole, and for one sample the
    totals at which it rejects.
  - The power of a test of counts falls each time the count it takes to reject moves up by one, so a sample
    size that has the power can be followed by one that lacks it (1,238 units reach a power of 0.90 for a
    rate of 0.02 against 0.01, and 1,409 do not). The sample size found is the smallest from which every
    larger one has the power too, which a bound on the two error rates shows.

  Part of #1558.
