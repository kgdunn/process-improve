- The workbench's `AddColumn` and `FilterRows` steps refuse an expression whose integer arithmetic goes past
  what the column's type holds (2**63 for 64-bit integers), naming the part that does, instead of wrapping it
  round to a wrong number without a warning. A sum, difference, product, power, negation or `abs` is checked;
  integers past 2**53 are still compared and worked exactly. The disallowed rules of `covering_array` and
  `combination_coverage` use the same check, so the arithmetic in a rule that also uses `&`, `|` or `~` on
  integers, which was not checked before, is now checked too (#1842).
