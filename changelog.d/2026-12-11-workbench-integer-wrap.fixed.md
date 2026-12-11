- The workbench's `AddColumn`, `FilterRows` and `Transform` steps refuse an expression whose integer arithmetic
  goes past what the column's type holds (2**63 for 64-bit integers, or below zero for unsigned ones), naming
  the part that does, instead of wrapping it round to a wrong number without a warning. A sum, difference,
  product, power, negation or `abs` is checked. Signed and unsigned 64-bit columns worked together past 2**53,
  which numpy does in floats that round them, are refused too, and so is a constant past 64 bits, such as
  `9 ** 9 ** 8`, which raised an `OverflowError` or took minutes before. Integers that the type holds are
  still compared and worked exactly (#1842).
- The disallowed rules of `covering_array` and `combination_coverage` use the same check, step by step. A rule
  whose arithmetic wraps is now refused even where the wrapped number did not change which combinations it
  disallows, and the arithmetic in a rule that also uses `&`, `|` or `~` on integers is now checked too.
  Unsigned levels that signed 64-bit numbers hold are worked as signed, so a difference below zero is no
  longer refused.
