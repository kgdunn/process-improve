- **Sample size for a confidence interval.** Two functions in `process_improve.univariate` plan an interval
  instead of a test, and solve for the quantity left as `None`.
  - `mean_interval_precision`: the sample size, the half-width (the margin of error), or the assurance of the
    t-interval of one mean, of the difference of two, or of pairs. The assurance is the probability that the
    interval comes out no wider than the half-width, which the normal formula of the textbooks leaves out: a
    sample of the size it gives is wider than asked more often than not. The result carries that formula's
    sample size as well, to compare.
  - `variance_interval_precision`: the sample size at which the confidence limits of a variance, or of the
    ratio of two, are within a stated ratio of each other. The ratio is known before the data are in.

  Part of #1558.
