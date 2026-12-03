- **Sample size and power of an exact test of a proportion.** `proportion_test_power` in
  `process_improve.univariate` plans a test of units that either count or do not (a part that is defective,
  a batch that is in specification): one sample against a stated proportion, by the exact binomial test, or
  two samples against each other, by Fisher's exact test. It solves for the number of units, the power, or
  the proportion it can detect, whichever is left as `None`.
  - The power is the exact test's own: the probability of the counts that are significant. The result gives
    the level the test reaches and, for one sample, the counts at which it rejects.
  - The sample size found is the smallest from which every larger one has the power too. For proportions of
    0.10 and 0.20, a two-sided test at 0.05 and a power of 0.90, that is 281 units in each sample. The normal
    approximation gives 266, which have a power of 0.88, and its continuity-corrected form gives 286.

  Part of #1558.
