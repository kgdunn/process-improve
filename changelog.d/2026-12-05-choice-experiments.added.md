- **`choice_design`, `choice_d_error` and `choice_analysis`: discrete choice experiments, in
  `process_improve.sensory`.** `choice_design` makes the choice sets by coordinate exchange on the
  D-error of the conditional logit model: for one guess of the part-worths (utility-neutral when the
  guess is zero), or averaged over a normal prior on them, the Bayesian D-error, with the prior
  sampled quasi-randomly and the D-error returned taken from a fresh sample. Attributes are `Factor`
  objects: a categorical one has a part-worth per level, a continuous one (a price) a part-worth per
  unit. `forbidden` leaves out combinations of levels. `choice_d_error` evaluates any design, and
  gives the D-errors published by Zwerina, Huber and Kuhfeld (1996). `choice_analysis` fits the
  model, with standard errors clustered on the respondent, part-worths for every level, and the
  willingness to pay with Fieller's interval; its `coefficients` and `covariance` are the prior of
  the next design, so a pilot study feeds the main one. Answers that do not determine every
  part-worth are found by an exact rank test
  ([#1551](https://github.com/kgdunn/process-improve/issues/1551)).
