- **A generalized linear model whose search for the estimates failed gives no p-values.** Under `link="cloglog"` the
  search can run off to chances of exactly 0 and 1. `analyze_experiment(analysis_type="glm")` then gave every term
  p = 0.0, with no warning. It now warns, `converged` is `False` with a `convergence_note`, and every coefficient,
  standard error, test and interval is `None`. A binomial model with `link="log"` that reaches a chance of 1 is refused
  with that reason, where it stopped with "Singular matrix".
