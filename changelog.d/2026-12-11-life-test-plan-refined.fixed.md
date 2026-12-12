- `accelerated_life_test_plan` adds the test region's setting of largest gain to its best fractions and chooses
  and polishes them again, while that lowers the loss. The polish could stop at a plan of efficiency 0.83 when
  `life_at_use` changed in its last digits, and a test of 100,000 units, which the rounding moves at most 20 units
  of, kept a plan of efficiency 0.970. Such a test now gets a plan of efficiency above 0.999. The whole units are
  rounded from both sets of fractions, and the better plan is kept.
