- **Reliability demonstration tests.** Two functions in `process_improve.univariate` plan a test that
  shows a reliability with a stated confidence. Each solves for the one of its quantities left as
  `None`, and the result carries the probability of passing the test against the true reliability.
  - `reliability_demonstration`: the number of units to test with at most a given number of failures (the
    success-run plan when none may fail), the confidence, or the reliability shown, which is the exact lower
    confidence limit. Units may be tested for more or less than one life, with a Weibull shape known from past
    tests; with `lives=None` the length of the test is solved for, for the units at hand.
  - `mtbf_demonstration`: the time on test that shows a mean time between failures, for equipment with a
    constant failure rate. It gives the factors of the test length table of the NIST e-Handbook, section
    8.3.1.1.

  Part of #1558.
