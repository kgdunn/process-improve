- **A formula that is no expression is refused with a message in every tool.** `evaluate_design` (the tool) failed with
  an empty `AssertionError` on `A + 0B` or `A + 1_`, and `fit_linear_model` and `lm` with "'str' object has no
  attribute 'ndim'" on a formula that names no response. Each now says what is wrong.
- **A formula may be typed over several lines.** Line ends (Windows' too), tabs and no-break spaces mean what a space
  does, in every function and tool that takes a formula; `analyze_experiment` and `lm` refused `y ~ A +` with `B` on
  the next line. White space inside a quoted level, as in `C(lot, Treatment('low  a'))`, is kept.
