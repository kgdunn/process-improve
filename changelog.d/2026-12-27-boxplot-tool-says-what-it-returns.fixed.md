- **The `boxplot` tool says what its five numbers are, and returns the group's own range.** It called `q_stats` "the
  five-number summary"; the first and the last are the ends of the whiskers, so a group of values from 2 to 9 with one
  of 40 was reported to end at 9. Each box now also has `minimum` (2), `maximum` (40), `n_values`, `n_missing` and
  `n_beyond_whiskers`, and the result says how the quartiles are found (`quartile_method`), how many values
  `show_points=false` leaves undrawn (`n_not_drawn`) and how many rows had no group (`n_without_a_group`). `q_stats` is
  the same (#1982).
