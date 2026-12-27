- **Hosmer and Lemeshow's test of a binomial model counts the degrees of freedom its statistic has.** With ten or fewer
  settings each is its own group, and the statistic is Pearson's; `analyze_experiment(analysis_type="glm")` referred it
  to the groups less two degrees of freedom instead of the settings less the terms of the model, so a true model of
  eight settings was rejected in 2% of cases at a stated 5%. For a book's coupon experiment the p-value is now 0.674 on
  3 degrees of freedom, as Pearson's test beside it, and was 0.957 on 6. A model with a term for every setting, and
  results that separate, have no p-value. Nor do ten groups made of the settings of a larger factorial, where the
  statistic is well below its eight degrees of freedom even when the model is true. A `note` says why.
