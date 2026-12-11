- A Taguchi design, or a `main_effects_plan` of 16, 32 or 64 runs, whose 2-level factors can take the digits
  of 4-level columns (in `L16(4^5)`, `L32(2^1 4^9)` or `L64(4^21)`) now takes the least aliased digits and whole
  columns, not the first ones in order. Each 4-level column counts as two 2-level digits, as the 6-level column
  of the L18 counts as a 2-level and a 3-level digit. Two 4-level and four 2-level factors in `L16(4^5)` go from
  `A3` = 7 to 6, and one 4-level and seven 2-level factors from 9 to 7; `A4` can rise, as `A3` comes first. The
  design's runs and `metadata["columns"]` change for such factors. The search is made only when every set of
  columns and digits can be tried, which depends on the array and on how many factors of each level count it
  holds: eight 4-level and six 2-level factors in `L64(4^21)` keep the columns in order (#1594).
