- **The noise `recommend_next_step` reports is that of one run, whatever method judged the design.** For an
  unreplicated two-level design, judged by Lenth's method, `evidence["noise_sd"]` held the standard error of a
  coefficient, which is the noise divided by the square root of the number of runs: with a true standard deviation of 4
  it read 1.0 in 16 runs, where the same design run twice read 3.9. It is now the pseudo standard error times that
  root. The rule that moves the study past its ranges compares the slope with twice this noise, so an unreplicated
  design now moves less often: for one effect of 1.25 standard deviations in 16 runs, in 31 of 100 simulated studies and
  not 59, against 23 for the design run twice. The p-values and which effects count as active have not changed.
