- `accelerated_life_test_plan` reports a tighter `efficiency_lower_bound` for a prior and for
  `criterion="d_optimal"`. A prior now also takes the limit at Elfving's direction, one for all its sets
  of planning values: four sets a millionth apart gave limits of 0.37 and 0.65, and now give 0.999. The
  D-optimal limit is Atwood's, `p * log(largest gain)` in place of `p * (largest gain - 1)`. (#1554)
