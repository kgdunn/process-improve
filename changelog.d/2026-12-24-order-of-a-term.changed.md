- **The `correlation` and `estimate_correlation` of `evaluate_design` hold second-order terms only.** In a model with
  terms beyond second order, `I(A ** 3)` and `I(A ** 2):B` counted as second order, as did the cubic blending terms of
  a `scheffe_cubic` model, so `max_abs_r` could be the correlation of a square with a cubic. A term's order is now the
  sum of its factors' exponents, and `result["notes"]` names the terms left out. A term that is no polynomial, such as `I(A ** 0.5)`, counts the factors it holds.
  The `main_effects`, `interactions` and `quadratic` models give the numbers they gave.
