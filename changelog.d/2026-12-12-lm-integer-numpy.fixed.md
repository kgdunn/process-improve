- `lm` and `predict` now pass an integer column to a numpy function in the formula, such as
  `np.reciprocal(x)`, as floats. numpy keeps an integer's type, so `np.reciprocal(2)` was 0: the model
  was fitted on the wrong values and `predict` returned them. A column that a categorical term such
  as `C(x)` also names keeps its type, so its level names do not change.
