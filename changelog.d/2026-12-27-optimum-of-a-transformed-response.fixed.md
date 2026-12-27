- **The best settings for a transformed response say which scale they are on.** A model that `analyze_experiment`
  fitted with `transform="log"` predicts logarithms, and `optimize_responses` reported them with no label: 4.27 where
  the response is 71. The result now has `prediction_scale`, and `predicted_in_response_units` beside each prediction.
  Limits given in the response's own units, 40 to 70 for that model, gave a composite desirability of 0 and the advice
  to relax them; they are now refused with their values on the model's scale, 3.689 and 4.248. There is a warning
  where the limits may be on either scale, and where a goal to maximize an inverse minimizes the response (#1980).
