- **Lenth's method gives no margin where the noise is zero, and no p-value of 0.** With a response that one factor
  alone moves, `analyze_experiment(analysis_type="lenth_method")` judged every effect against a pseudo standard error
  of 1e-15, which is rounding. `PSE` is now 0 and the margins, t-ratios and p-values are None, with a `lenth_note`, by
  the rule and in the words with which `effect_estimates.lenth` refuses such effects. A simulated p-value is (b + 1) /
  (m + 1) in both: every one moves by at most 0.00005, and one that was 0 is 0.00005 for the largest of 15 effects.
- **Lenth's method says what it cannot do with one, two or three effects.** An effect twelve standard errors from zero
  is "not active" for a model of one or two terms, as the effects are their own noise. The result now says so, and that
  the model has residual degrees of freedom to test against when it has.
