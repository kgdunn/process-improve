- **Lenth's method: a t-ratio and two p-values for each effect.**
  `analyze_experiment(..., analysis_type="lenth_method")` now gives each effect its `t_ratio`, the contrast
  over the pseudo standard error, with a `p_value` (the chance that one ratio is that large when nothing is
  active) and a `p_value_simultaneous` (the chance that the largest ratio of an analysis is), from 20,000
  analyses of pure noise (Ye and Hamada 2000). `t_ratio_margins` holds that null's quantiles at the
  significance level: 2.16 and 4.24 for 15 contrasts at 0.05. `ME` and `SME` are unchanged: they stay Lenth's
  t quantiles (2.57 and 5.22 times the PSE there), as published, which are passed less often than the level
  says. The null is a fixed table, so one design always has the same p-values. For the t-ratio every contrast
  is put on one variance, its coefficient times the length of its column. The effects of a design with
  squares do not have one variance, so one margin flags an interaction about three times as often as a
  square when nothing is active; the result now says so in `lenth_note`, and the t-ratios hold their level
  for every term. `recommend_next_step` reads its Lenth p-values from the same table.
