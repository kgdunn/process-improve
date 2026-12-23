- **`variance_decomposition` leaves out a row with no group label.** Such a row, also through the
  `within_between_variance` tool, counted in the total and in no group, so the difference between the two, reported as
  "between groups", held it. For `[101, 102, 94, 95, 99]` in the groups `[1, 1, 2, 2, missing]` the between-group
  terms were 2 degrees of freedom and a standard deviation of 3.49; they are 1 and 4.92, as without that row (#1972).
