- **A fit that did not converge now says so to an assistant and on factori.al.** The tools and the app left out
  every warning raised inside numpy, scipy, statsmodels, pandas, patsy and scikit-learn. That spared a caller the
  noise of a saturated fit's division by zero, and it also dropped what only those packages know: statsmodels'
  and scikit-learn's `ConvergenceWarning`, a Hessian that could not be inverted, a perfect separation, an
  ill-conditioned solve. Those now reach `library_warnings` in a tool's result and the warnings of the page.
  A warning also counted as one of those packages' whenever its file sat under any folder named `numpy`,
  `pandas` and so on, so a checkout of this library below such a folder lost its own warnings; the installed
  package's folder is now what counts.
