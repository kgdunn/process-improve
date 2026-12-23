- **A formula that is no expression is refused with a message in every tool.** `evaluate_design` (the tool) failed with
  an empty `AssertionError` on `A + 0B` or `A + 1_`, and `fit_linear_model` and `lm` with "'str' object has no
  attribute 'ndim'" on a formula that names no response. Each now says what is wrong.
