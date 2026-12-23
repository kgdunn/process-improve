- **Whether a generalized linear model fits every run exactly no longer depends on the units or on the number of
  trials.** `analyze_experiment(analysis_type="glm")` refused a gaussian response in units of 1e-12, such as a mass in
  grams given in teragrams, as an exact fit whatever its scatter; it is now fitted.
- **Hosmer and Lemeshow's statistic is a number beside a group fitted at a chance of 1.** It was NaN, from 0 over 0, for
  a steep logistic model whose last group all pass. Such a group now adds nothing.
