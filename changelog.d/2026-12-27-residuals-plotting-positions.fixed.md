- **The normal probability plot of residuals places its points as the plots of effects do.** The `i`-th smallest of `n`
  residuals is now at the normal quantile of `(i - 1/2) / n`, the position the half-normal and Daniel plots and the
  textbooks use; it was at scipy's (Filliben's). The two end points move the most: from 1.38 to 1.53 with 8 residuals
  and from 1.72 to 1.86 with 16. The line is still the least-squares line through every point, and the docstrings of the
  three plots say which residual, which position and which line each has (#1982).
