- **`estimate_missing` refuses a table that the observed runs cannot complete.** With as many estimates
  as residual degrees of freedom it returned an F of 0.0, a p-value of NaN and an infinite mean square;
  it now says that no error is left to test against. A level with no observed run, which failed in the
  formula parser, is named. A run whose response the observed runs do not determine, such as an empty
  cell in a model with the interaction, got an arbitrary estimate, and is refused; so is a run with no
  response that also lacks a factor setting.
