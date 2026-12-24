- **`optimize_responses` finds a blend for a Scheffé model given without a region.** `"desirability"` and
  `"pareto_front"` searched each component from -1 to +1: for a quadratic model of three components the best recipe was
  1.0 of each, at a response of 58.3, where the best blend has 17.38. They now search the blends, each proportion 0 or
  more and the sum 1, as `"stationary_point"` does, and say so under `constraint`. A mixture model with a process
  factor is refused without its region, and so is a Scheffé model beside a model with an intercept (#1980).
- **The coefficients of `analyze_experiment` name the components of a mixture**, under `mixture_components`. A linear
  Scheffé model has the form of any first-order model without an intercept, and is now known for a blend by them:
  the steepest paths and `"ridge_analysis"` refuse it, as they refuse a quadratic one, where they stepped off the
  simplex (#1980).
