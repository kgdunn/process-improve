- A Taguchi design whose 2-level factors take the digits of 4-level columns, in `L16(4^5)` or
  `L32(2^1 4^9)`, now takes the least aliased digits and whole columns, not the first ones in order.
  Each 4-level column counts as two 2-level digits, as the 6-level column of the L18 counts as a 2-level and
  a 3-level digit. Two 4-level and four 2-level factors in `L16(4^5)` go from `A3` = 7 to 6, and one 4-level
  and seven 2-level factors from 9 to 7; `A4` can rise, as `A3` comes first. The design's runs and
  `metadata["columns"]` change for such factors. In `L64(4^21)`, where every set cannot be tried, the
  factors keep the columns in order (#1594).
