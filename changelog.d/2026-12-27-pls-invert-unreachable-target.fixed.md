- **`PLS.invert` says when the model cannot reach the target.** With more responses than components, or responses
  that are combinations of each other, only some targets can be reached. For any other, the answer is the nearest
  response in reach, which the docstring gave as equal to the target, and nothing said so: a model with two components
  and three responses, asked for 1 in the third, predicted -2.14 there. It now gives a `SpecificationWarning` with the
  response furthest off and by how much. The inputs returned are the same.
- **`PLS.invert` reaches a target that it can reach when some responses are combinations of the others.** Rounding
  error in the Y-loadings could leave `y_hat` off the target, by up to 8% of a standard deviation in simulated fits;
  it now agrees with the target to rounding.
