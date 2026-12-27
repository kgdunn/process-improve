- **A mistyped time axis is refused by `f_area`, `f_slope` and `f_crossing`.** A `time_tag` or `age_col` that is
  neither a column nor a level of the index was ignored, so `f_area` returned an area against the row number: 9.0
  where the truth is 90.0 for ten samples taken every ten minutes. Give an index that holds the time that name, for it
  to be found (#1984).
