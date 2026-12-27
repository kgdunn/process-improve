- **`f_slope` takes an `x_axis_tag` that is not one of the `tags`.** It raised a `KeyError` unless the column was in
  `tags` or was the `age_col` as well. The docstring now says that the slope is the robust repeated-median slope, not
  the least-squares one, and so does the tool `extract_batch_features` (#1984).
