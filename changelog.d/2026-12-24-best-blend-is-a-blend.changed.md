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
  has the form of a Scheffé model. The coefficients of `analyze_experiment` now have an empty list under
  `mixture_components` when the runs show that the factors move freely, and the model is then of process factors to
  every method. The contour, perturbation, profiler and other plots that refused such a model draw it, and refuse a
  mixture fitted in coded units, which they drew over the cube (#1980).
- **A fit to runs that keep another total of the factors is refused by the optimizer and the plots of a model.**
  Components in percent sum to 100 in every run, and `"desirability"` gave 0% of each as the best, at a response of
  29.1 where no run passes 12.0. The coefficients of `analyze_experiment` hold such a total under `constant_total`,
  also of proportions rounded so far that their sums miss 1, and `optimize_responses`, `steepest_path` and the plots
  over the coded box name it and say to give fractions that sum to 1. Runs that show neither a held total nor free
  factors, as proportions rounded to one decimal whose sums run from 0.9 to 1.1, have neither key, and the fit is
  read as it was (#1980).
- **A stored result without `mixture_components` is read as it was, but for a named Scheffé model.** One of
  `scheffe_linear` or `scheffe_quadratic` is of a blend, by the name in its `model_summary`: the linear one was
  searched over the cube, to 25.0 at 1.0 of each component where the best blend has 11.2. Fit again a mixture stored
  in coded units (`main_effects`, `interactions`, `quadratic`) or by a formula: nothing in the result says that it is
  one (#1980).
- **The coefficients of `analyze_experiment` name the components of a mixture**, under `mixture_components`. A linear
  Scheffé model has the form of any first-order model without an intercept, and is now known for a blend by them:
  `"steepest_ascent"`, `"steepest_descent"` and `"ridge_analysis"` refuse it, as they refuse a quadratic one, where
  they stepped off the simplex. `steepest_path` refuses a fit to blends unless an equality among its `constraints`
  holds the components' total at 1, and then keeps each component at 0 or more (#1980).
