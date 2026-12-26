- **The interval a `confirm` step announces is the one the confirmation runs are judged against.**
  `recommend_next_step` took the degrees of freedom of the method that judged the terms for the interval it announced,
  and those of the model for prediction when the runs came back. A mean inside the announced interval could so be called
  a miss: for an unreplicated 2^3 design with two active factors the announced interval was 1.7 times as wide as the one
  used. Both are now the interval the runs were judged against before, so no verdict has changed; the announced interval
  (`evidence["optimum"]["interval_for_mean"]`, the reasons and `after`) is narrower.
  The words now write its ends, and the prediction beside them, with the digits that keep them apart: `20016.2 and
  20024.3`, where both read `2.002e+04`. The step also says that the interval holds the mean less often than its 95%,
  as the model's terms were chosen on the same runs: in 81% to 93% of simulated studies of 8 to 32 runs.
