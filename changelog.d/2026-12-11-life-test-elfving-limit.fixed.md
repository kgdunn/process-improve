- `accelerated_life_test_plan`'s `efficiency_lower_bound` for `criterion="quantile_variance"`, with planning
  values and not a prior, is also taken at Elfving's direction, solved over the candidate settings and again
  with the settings where its gain is largest added. The plan's own direction gave limits that moved with the
  last digits of `life_at_use`: in a four-stress case from 0.39 to 0.985 for plans whose variances differ by
  about 1%. They are now 0.990 to 0.9999 (#1554).
- With linear stresses alike in every way, the climbs to the largest gain missed its top by up to 2.5%, so
  `efficiency_lower_bound` could report up to 0.99999 for a plan another plan beat by 0.3%. With one set of
  planning values the top is on an edge of the test region, and the climbs now also start from the edges'
  best points. A plan takes about twice as long, 0.9 s in place of 0.5 s on average for four stresses (#1554).
