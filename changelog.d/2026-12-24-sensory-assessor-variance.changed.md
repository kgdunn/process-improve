- **`assessor_variance_equality` no longer takes scale use for noise.** It compared the scores' spread about the panel's
  product means, which is wider for an assessor who stretches the scale: with equal noise and slopes from 0.5 to 1.5 it
  rejected equal variances in 81% of 2,000 simulated panels, at a stated 5%, and is meant to tell the two apart. It now
  compares the spreads of the replicates that each assessor gave each product, and rejects 5%. It has fewer scores to
  go by: with noise from 0.25 to 1.0 and no scaling it finds the difference in 83% of the panels, where the confounded
  test found 98%. `levene_stat`, `p_equal_variance` and `spread_ratio_max_min` all change. A panel
  without replicates gets NaN, and the new column `note` says why.
