- `analyze_experiment` gives `model_summary.r_squared_pred` and `r_squared_pred_without_blocks` as NaN, not a large
  number made of rounding, when a run has a leverage of 1 (a saturated fit in the factors' own units, or a run alone
  at a level): the fit without that run cannot predict it. The refit that keeps one term per alias chain now keeps
  the constant of blends that sum to 1 only after rounding.
