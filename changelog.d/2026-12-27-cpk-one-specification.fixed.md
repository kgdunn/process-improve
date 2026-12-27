- **`calculate_cpk` with one specification does not call the column constant.** With a lower or an upper limit alone,
  the value was right and came with the warning "spread is zero or non-finite", as from a constant column. The side left
  out now says nothing, and a call with neither limit says that none was given (#1972).
