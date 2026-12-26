- **The `"bayes"` rule and `predict_proba` of a two-class `PLSDA` count the evidence once.** The indicators of two
  classes mirror each other, and the rule multiplied the likelihood ratio by itself: it applied the square root of the
  prior odds, and every probability was too near 0 or 1, whatever the priors. On 150 rows of one class and 50 of the
  other, 18 rows were assigned against the reported `thresholds_`, and a row given a probability of 0.63 has 0.43. Both
  now follow Bayes' rule for the fitted normal densities. With the training frequencies as priors, a rare class is
  therefore predicted less often than before; `priors="uniform"` counts a missed rare sample as much as a missed common
  one. The classes and probabilities of three or more classes, and the classes of the default rule `"max"`, are as
  before (#1986).
- **`PLSDA.thresholds_` is right when it lies past the mean of a class.** The value at which a class and the rest are
  equally probable can lie outside their two means: when the means are close for their spreads, or the priors far from
  even. The midpoint of the means was reported there, for any number of classes, priors and decision rule; it is now
  that value. Of three classes of the LDPE conversion, with equal priors, the middle one moves from 0.353 to 0.490. When
  no value is equally probable the midpoint is still reported, and the `"bayes"` rule predicts one class on both sides
  of it; the documentation now says so (#1986).
