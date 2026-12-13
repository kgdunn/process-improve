- `analyze_experiment` accepts element-wise numpy transforms of the factors in a model formula, such as
  `np.log(x)`, `np.log10(x)`, `np.sqrt(x)` and `np.reciprocal(x)`: the same curated list that `lm`
  allows, in every analysis including `"split_plot"` (#801 F6). Box and Draper's power law
  (Eq. 8.3.15), ln Y on the logs of the three inputs, now fits. Such a term has no coded scale, so
  its coefficients are in the factors' own units, as for `I(x ** 0.5)`. A formula whose left-hand
  side transforms the response, such as `np.log(y) ~ x`, is pointed to `transform=`.
