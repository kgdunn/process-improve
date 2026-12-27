- **A fit without an error reports no test or interval made of rounding, and no AIC of it.** Where a model fits
  every run exactly, as it does results worked out from a formula, `analyze_experiment` gave standard errors of 1e-14
  and p-values such as 0.69 for a term that is not in the formula; they are now None or not a number, with a note. A
  saturated model had an AIC of -2747 for four runs, and so won every comparison; `log_likelihood`, `aic`, `bic` and
  `aic_step` are now None there, as `aicc` was. The page of factori.al already left these numbers out.
- **A run that alone estimates a term is named in the residual diagnostics.** Its leverage is 1, so it has no
  studentized residual and no Cook's distance; the `note` now says which run and why.
