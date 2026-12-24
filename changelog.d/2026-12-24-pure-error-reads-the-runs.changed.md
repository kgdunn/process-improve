- **The pure error of replicated runs does not depend on the index of the design.** A design joined from its parts
  with `pd.concat` holds each row label more than once, and the runs were fetched by label, so runs at other settings
  entered the sum of squares of a set of replicates. For four pairs of runs and three center runs it was 442.5, and is
  9.5 on 6 degrees of freedom. This reached, with no warning, `pooled_pure_error`, the standard errors of
  `third_order_contrasts` and `curvature_contrast` when no `sigma` is given, and the curvature test and
  `error="pure_error"` of `analyze_experiment`. Its lack-of-fit test gave an error with a wrong reason (#1980).
