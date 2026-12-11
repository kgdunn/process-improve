- `accelerated_life_test_plan` reports a tighter `efficiency_lower_bound` for a prior and for
  `criterion="d_optimal"`, and a correct one where a prior's bound was too high. With four sets of planning
  values a millionth apart and four stresses, the bound was 0.37 and 0.65 for two such priors, and is now
  0.999; it takes Elfving's direction, one for all the sets. With a prior, the search for the setting of the
  largest gain missed it by up to 3.4%, which made the bound pass the efficiency of a known plan (0.99995
  against 0.9972 over four equal stresses). The D-optimal bound is Atwood's, `p * log(largest gain)` in
  place of `p * (largest gain - 1)`. (#1554)
