- **The Breusch-Pagan test of `residual_diagnostics` rejects a constant variance at its stated rate in a small
  design.** Its p-value was read from the chi-squared distribution, which holds for many runs. In a design run in
  duplicate the squared residuals come in equal pairs: a 2³ in duplicate with its interactions was found to have an
  uneven spread in 34% of responses of pure noise at the 5% level, and with every term of the cube in all of them
  (p = 0.0251 whatever the responses). The p-value is now the fraction of responses of pure noise, on the same runs,
  whose statistic is as large, so it differs from the one other programs print, by little in a large design. The
  statistic is as before. Where it has one value whatever the responses are, it and its p-value are None, and the
  `note` says so. The draws add about a twentieth to the time of a call for `residual_diagnostics` alone, and up to a half
  where the p-value is small: 30 ms at 100 runs.
- **[Second opinion](https://factori.al/second-opinion/) no longer doubts the spread of the residuals because the
  runs were made in duplicate.** Its fixed rules read the same test: of 200 tables of pure noise about one effect, a
  2³ in duplicate, 51 were told that the spread of the residuals changes with the factors, and now 9 are. It also no
  longer calls the spread even where the runs could not show it.
