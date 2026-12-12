- `analyze_experiment` refuses a model term that is infinite at a run, such as `np.log(x)` or `I(1 / x)`
  where `x` is 0, and names the runs. Before, the fit failed in the SVD with no word of the term. A run
  where a term is NaN, such as a Becker term at a vertex, is still left out of the fit.
- `analyze_experiment` refuses a new point where the model has no value, such as `I(x ** 0.5)` where `x`
  is below 0, in a prediction, a confirmation test, a GLM or a split-plot analysis, and names it. Before,
  the point was left out and each prediction after it was reported for the point before.
