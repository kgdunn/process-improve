- **The `correlation` and `estimate_correlation` of `evaluate_design` hold second-order terms only.** In a model with
  terms beyond second order, `I(A ** 3)` and `I(A ** 2):B` counted as second order, as did the cubic blending terms of
  a `scheffe_cubic` model, so `max_abs_r` could be the correlation of a square with a cubic. A term's order is now the
  sum of its factors' exponents, and `result["notes"]` names the terms left out. A term that is no polynomial, such as `I(1 / (A + 3))`,
  counts the factors it holds, so it has order 1 and is a main effect in the `max_abs_main_effect_rows` of
  `alias_matrix` and the `max_abs_r_main_effects` of `column_correlation`. An `I(...)` of more than about 450 terms in a
  row is refused in words by these metrics.
  The `main_effects`, `interactions` and `quadratic` models give the numbers they gave.
