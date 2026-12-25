- **The `"bayes"` rule and `predict_proba` of a two-class `PLSDA` count the evidence once.** The indicators of two
  classes mirror each other, and the rule multiplied the likelihood ratio by itself: it applied the square root of the
  prior odds, and every probability was too near 0 or 1. On 150 rows of one class and 50 of the other, 18 rows were
  assigned against the reported `thresholds_`, and a row given a probability of 0.63 has 0.43. Both now follow Bayes'
  rule for the fitted normal densities, and the class changes at `thresholds_`. With the training frequencies as
  priors, a rare class is therefore predicted less often than before; `priors="uniform"` counts a missed rare sample
  as much as a missed common one. Three or more classes, and the default rule `"max"`, assign as before (#1986).
- **`PLSDA.thresholds_` is right when it lies past the mean of a class.** With priors far from even the two weighted
  densities can cross outside the two means; the midpoint of the means was reported there. It is now the crossing
  (#1986).
