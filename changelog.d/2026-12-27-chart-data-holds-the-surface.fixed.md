- **`visualize_doe(...)["data"]` holds the surface of a plot that draws one.** The layer of a contour, 3D surface,
  prediction-variance, desirability, overlay or correlation plot came back with no rows and nothing else, so the values
  were in the figures only. Such a layer now has a `grid` with its `x`, its `y` and the matrix `z`, a row for each `y`
  (#1982).
