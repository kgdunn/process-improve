- A Taguchi design in the L18 (`L18(6^1 3^6)`) with a two-level factor now takes the least aliased columns with
  the six-level column split into its two-level and three-level digits, where before the factors took the
  columns in order. One two-level and three three-level factors alias main effects with two-factor
  interactions about a quarter as much (`A3` from 1.83 to 0.5; `A4` rises from 0.17 to 1.5, as `A3` comes
  first). Factors may now share the six-level column where none did before: one two-level and four three-level
  factors take columns 0, 1, 4, 5 and 0. The design for such factors changes; Taguchi's L18 for one two-level
  and seven three-level factors keeps its columns (#1594).
