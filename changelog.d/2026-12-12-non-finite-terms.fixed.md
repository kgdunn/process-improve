- `analyze_experiment` refuses a model term with no finite value at a run, such as `np.log(x)` or
  `I(x ** 0.5)` where `x` is below 0, and names the runs. Before, a run whose term was NaN was left
  out of the fit without a word, and an infinite term, such as `I(1 / x)` at 0, failed in the SVD.
