- A desirability goal of `optimize_responses` to maximize, minimize or reach a target may leave `low` or `high`
  out: the limit is then the least or the greatest response the model was fitted to (with a `target` given, as
  far from the target as the result farthest from it), and a `target` left out is the midpoint of the limits. The result of `analyze_experiment`
  holds that range in `model_summary` as `response_min` and `response_max`, and the result's `responses` list the
  limits used. (#1570)
- factori.al: in the balance of several responses, a response can be counted "Smoothly", on Harrington's curve,
  which never reaches 0. Outside its acceptable range it lowers the overall desirability and does not rule the
  settings out. A study with such a goal is saved in study format 17, which an earlier page refuses by its
  format. (#1570)
