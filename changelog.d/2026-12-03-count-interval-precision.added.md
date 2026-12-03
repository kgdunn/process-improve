- **Sample size of the exact interval of a proportion and of a rate.** Two functions in
  `process_improve.univariate` plan a margin of error for counts: `proportion_interval_precision` the exact
  (Clopper-Pearson) interval of a proportion, and `rate_interval_precision` the exact (Garwood) interval of
  the rate of a Poisson count. Each solves for the number of units, the half-width, or the assurance,
  whichever is left as `None`.
  - The width of the interval depends on the count the sample gives, so it is planned with an assurance: the
    probability that the interval comes out no wider than asked.
  - The sample size found is the smallest from which every larger one has the assurance too. For a proportion
    of 0.10 within 0.05 on each side, in nine studies of ten, that is 193 units. The normal formula gives
    139, whose interval is that narrow in one study of four.
  - `proportion_interval` and `rate_interval` give those two intervals once the data are in.

  Part of #1558.
