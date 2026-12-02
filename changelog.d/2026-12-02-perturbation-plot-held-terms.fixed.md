- **The perturbation plot keeps every term of the model at the hold point.** With `hold_values` away from
  the center, a held factor's own square was dropped, and a term was tied to the swept factor by a substring
  test (`"A"` is in `"I(AB ** 2)"`), so the traces did not pass through the model's prediction there: for a
  three-factor quadratic model that predicts 450.00 at a fitted optimum, the three traces read 465.03, 447.90
  and 463.45 at their own hold values. The plot now evaluates the model as the contour and surface plots do,
  at each point's full setting, and its axis title says "Deviation from Center" only when nothing is held
  away from it. `hold_values` are in coded units, which the docstrings now say; a value beyond 3 coded units
  warns, as it reads as a value in actual units that the plot would extrapolate to.
