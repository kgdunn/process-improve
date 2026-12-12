- `lm`, `predict` and `fit_across_blocks` (and its `predict`) now read an integer column that the formula passes
  to a numpy function, such as `x` in `np.reciprocal(x)`, as floats. numpy keeps an integer's type, so
  `np.reciprocal(2)` was 0: the model was fitted on the wrong values and predicted them. The column is a float
  for the whole formula, so `C(x)` then names its levels `2.0`, and `I(x ^ 2)`, a bitwise XOR of integers that
  `I(x ** 2)` was meant to be, now fails.
