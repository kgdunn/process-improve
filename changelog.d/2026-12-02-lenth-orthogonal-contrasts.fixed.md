- **Lenth's method on a design whose model columns are not orthogonal.**
  `analyze_experiment(..., analysis_type="lenth_method")` handed the method the fitted coefficients, which
  are correlated in such a design and, with more terms than the runs can estimate, not unique: a 12-run
  Plackett-Burman design fitted with all two-factor interactions, a supersaturated design, a factorial that
  lost a run. The columns are now rotated to orthogonal contrasts of equal variance first. They enter one at a
  time, main effects first and the largest first, then the interactions of the largest main effects; each is
  made orthogonal to those before it, and a term that adds nothing beside them is left out. The result says so
  with `contrasts="orthogonal"`, marks each effect that the earlier terms changed, names the terms
  `left_out`, and carries a `lenth_note`. On twelve runs of Box, Hunter and Hunter's reactor experiment with
  interactions, that is 11 contrasts with a pseudo standard error of 5.79 on the effect scale. The
  half-normal, Pareto and Daniel plots draw those contrasts. An orthogonal design gives the same result as
  before.
