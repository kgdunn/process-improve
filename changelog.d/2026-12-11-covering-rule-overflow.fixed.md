- A rule of `covering_array` or `combination_coverage` whose arithmetic on integer levels passes what 64-bit
  numbers hold, such as `a * b < 0` with levels near 3.04e9, is refused. Before, the product wrapped round to a
  negative number without an error, and the rule disallowed a combination it does not name. The check works
  the rule again in Python's integers, which do not wrap, so levels past 2**53 are compared exactly; integer
  levels of a narrower type are worked in 64 bits (#1553).
