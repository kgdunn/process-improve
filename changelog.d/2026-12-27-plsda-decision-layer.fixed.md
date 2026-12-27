- **`PLSDA` leaves a row of weight 0 out of its decision rule too.** `sample_weight` reached the PLS fit alone: the
  class Gaussians, the `"empirical"` priors, the thresholds and the training accuracy still read every row at full
  weight. With five wild rows of a 30-row class at weight 0, `sd_in` of that class was 3.295; it is now 0.193, as with
  those rows dropped. Other weights count in the Gaussians, the priors and the thresholds, and a class whose every row
  has weight 0 is not a class of the model.
- **A `PLSDA` class with one training member can be predicted for a new row under `decision_rule="bayes"`.** Its
  spread was taken as 1.5e-8, so only a row with exactly the member's indicator value was given the class: a row 0.05
  away in one variable had a probability of 0.00. It now has the spread pooled within the classes, as in linear
  discriminant analysis. Classes of two or more members keep their own statistics.
