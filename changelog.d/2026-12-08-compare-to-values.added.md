- `compare_to_values(model, values, alpha=0.05)` in `process_improve.experiments` tests stated
  values of some of a model's coefficients together: the sum of squares of the hypothesis,
  `(b - beta0)' V^-1 (b - beta0)` on as many degrees of freedom as values stated, its F test
  against the residual, and the joint confidence region of those coefficients (its matrix and
  bound). When every coefficient is stated it also gives the sum of squares of the observations
  about the stated model. It reproduces Box and Draper's (2007) Tables 3.4 and 3.5 and
  Exercises 3.1(h), 3.3, 3.4(f) and 7.6(c). (#789)
