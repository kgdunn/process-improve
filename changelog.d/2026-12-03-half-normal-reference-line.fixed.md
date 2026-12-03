- **The half-normal and Daniel plots draw the line that inactive effects fall along.** The half-normal
  plot joined its first and last inactive points, so in a small design the line ran through, or toward, the
  largest effect; the Daniel plot fitted a least-squares line through every point, which the active effects
  pulled toward themselves. Both lines now pass through the origin with Lenth's pseudo standard error as
  their slope: effects of noise alone are normal draws with that standard error. The name of an active
  effect is drawn beside its marker, where it sat on it, and the labels no longer add an entry to the legend.
- **A generator word may join its factors with `*`.** `generate_design(..., generators=["D=A*B*C"])` was
  refused ("refers to '*', which is not a factor name") though a block generator is written that way. A word's
  names may now be joined with `*` or `:`, for one-letter and for longer names (`"Time=Temp*Feed*Speed"`).
- **A fit of every run raises no arithmetic warning.** `analyze_experiment` on a saturated design let
  statsmodels' "divide by zero" and "invalid value" `RuntimeWarning`s through from the adjusted R-squared,
  the PRESS residuals and the standard errors, which have no value without residual degrees of freedom. The
  results are as they were; the warnings are gone.
