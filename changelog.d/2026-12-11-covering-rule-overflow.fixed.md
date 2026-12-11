- A `covering_array` rule whose arithmetic on integer levels passes what 64-bit numbers hold, such as
  `a * b < 0` with levels near 3.04e9, is refused. Before, the product wrapped round to a negative number
  without an error, and the rule disallowed a combination it does not name (#1553).
