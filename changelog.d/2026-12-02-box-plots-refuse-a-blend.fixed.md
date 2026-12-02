- **The plots of a model over a box refuse a Scheffé mixture model.** `contour`, `surface_3d`,
  `perturbation` and the other plots that draw a fitted model over the coded box of its factors accepted a
  Scheffé model and drew it from -1 to +1 in each component, holding the others at 0: negative proportions,
  and blends that do not sum to 1, with no warning. They now raise a `ValueError` that says why and names
  what does work for a blend: `optimize_responses` for its stationary and its best blend. A model with an
  intercept or a squared term is drawn as before.
