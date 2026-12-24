- **`optimize_responses` finds a blend for a Scheffé model given without a region.** `"desirability"` and
  `"pareto_front"` searched each component from -1 to +1: for a quadratic model of three components the best recipe
  was 1.0 of each, at a response of 58.3, where the best blend has 17.38. They now search the blends, each proportion
  0 or more and the sum 1, as `"stationary_point"` does, and say so under `constraint`. A mixture model with a process
  factor is refused without its region, and so is a Scheffé model beside a model with an intercept (#1980).
- **A mixture fitted in coded units is optimized in proportions.** The settings of a `main_effects`, `interactions` or
  `quadratic` fit to blends run from -1 to +1, and `optimize_responses` read them as proportions, with a mixture
  `region` too: for a response of 10 at the first component alone it said 5. The model is now put back in proportions,
  and `optimal_coded` and `optimal_actual` both hold the blend (#1980).
- **`"stationary_point"` no longer reads a process model without an intercept as a blend.** A fit of `y ~ A * B - 1`
  has the form of a Scheffé model. The coefficients of `analyze_experiment` now say whether a fit is of a
  blend: `mixture_components` is an empty list when it is not. A stored result without that key is read as before, by
  its coding and then its form. The contour, perturbation, profiler and other plots that refused such a model draw it,
  and refuse a mixture fitted in coded units, which they drew over the cube (#1980).
- **The coefficients of `analyze_experiment` name the components of a mixture**, under `mixture_components`. A linear
  Scheffé model has the form of any first-order model without an intercept, and is now known for a blend by them:
  `"steepest_ascent"`, `"steepest_descent"` and `"ridge_analysis"` refuse it, as they refuse a quadratic one, where
  they stepped off the simplex. `steepest_path` refuses a fit to blends unless an equality among its `constraints`
  holds the components' total at 1, and then keeps each component at 0 or more (#1980).
