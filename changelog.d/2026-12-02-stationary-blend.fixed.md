- **`optimize_responses`: the stationary point of a Scheffé mixture model is a blend.**
  `method="stationary_point"` solved a Scheffé quadratic model as if its components could move one at a
  time. For a three-component formulation it returned (0.656, -0.027, 0.040), which sums to 0.67, called it
  a saddle point and reported `inside_design_space: true`. A model of that form (no intercept, no squares, a
  term for each component and each pair) is now solved on the simplex: the stationary point is the blend
  where the response stops changing in every direction that keeps the total, classified by the curvature
  in those directions. The same model gives (0.635, 0.156, 0.209), a maximum of 19.57, which a search over
  the simplex confirms. The result carries `constraint`, the `q - 1` eigenvalues on the simplex, and
  `inside_design_space`: whether no component is negative, or, with a mixture `region`, whether the blend
  is inside its limits. `method="canonical_analysis"` gives that stationary point and says that the
  canonical forms do not describe a blend. `"steepest_ascent"`, `"steepest_descent"` and `"ridge_analysis"`
  refuse a Scheffé model, as their paths leave the simplex; `method="desirability"` with the region
  optimizes one. An ordinary second-order model is solved as before.
