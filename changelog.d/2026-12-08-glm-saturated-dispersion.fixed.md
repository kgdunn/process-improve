- **Generalized linear models that fit every run exactly, or whose terms are aliased.** `analyze_experiment`
  with `analysis_type="glm"` raised `ZeroDivisionError` for a model with as many estimable terms as runs,
  such as an unreplicated two-level design with every effect, when the dispersion was to be estimated (the
  gamma, inverse Gaussian and Gaussian families by default); a model that fitted every run exactly with
  residual degrees of freedom left returned a dispersion of zero and no standard errors; `dispersion="ml"`
  returned a dispersion near zero for the one, and the optimizer's bound for a Poisson or binomial count;
  and terms the runs could not tell apart gave the error `Singular matrix`. Each is now refused with a
  reason that says what to change, which the tool returns as its `error`: the aliased terms by name, and
  `"ml"` for the two count families, whose likelihood has no dispersion. A fixed dispersion, as the
  binomial and Poisson families have by default, still fits an exact model (#1680).
