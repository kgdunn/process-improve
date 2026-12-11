- `accelerated_life_test_plan`'s `efficiency_lower_bound` for `criterion="quantile_variance"`, with planning
  values and not a prior, is also taken at Elfving's direction, the one that is best over the candidate
  settings. The plan's own direction gave limits that moved with the last digits of `life_at_use`: in a
  four-stress case from 0.90 to 0.99 for plans whose variances differ by under 1%. They are now 0.993 to
  0.999. A plan takes some 0.1 to 0.3 s longer (#1554).
