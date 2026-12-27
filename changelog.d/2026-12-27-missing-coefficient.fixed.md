- **A model with a missing coefficient is refused by name.** `optimize_responses`, `evaluate_model` and
  `feasible_region` took a coefficient of NaN and gave a setting, such as (-1, 1) with a composite desirability of NaN,
  or a stationary point of NaN, without a word. A `ValueError` now names the response and the term.
  `composite_desirability` refuses a value outside 0 to 1: `[1.5, 0.8]` gave 1.095 (#1980).
