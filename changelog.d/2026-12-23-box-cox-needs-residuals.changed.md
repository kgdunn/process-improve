- **Box-Cox no longer recommends a power from a model with too few residual degrees of freedom.** With one, which is
  what the default model leaves in an unreplicated 2^3, some power takes the single residual to zero whatever the
  responses are. `analyze_experiment(analysis_type="box_cox")` returned that power: for a response whose true power is
  0, half of the 95% intervals had no width. With none, the power came from rounding error. The model must now leave
  two residual degrees of freedom or more, and not fit every run exactly. Otherwise `lambda`, `lambda_ci` and the
  `recommendation` are `None` and a `note` says why, and `transform="box_cox"` raises `ValueError`: fit a smaller
  model, or name the transform. A power and a shift chosen together, with `box_cox_shifts`, need three.
