- **Cook's distance is no longer too small for a model with aliased terms.** `residual_diagnostics` divided it by
  the number of terms in the model, where the definition has the number the runs can estimate. For a 2⁴⁻¹ in
  duplicate with its interactions, 11 terms of which 8 can be estimated, each distance was 8/11 of its value, so an
  influential run could pass a limit unseen. It is now the distance of the same model written without the aliased
  terms. A model without aliasing gives the same numbers as before.
