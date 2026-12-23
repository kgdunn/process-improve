- **The tools and factori.al keep what only a numerical package can say about a fit, and leave its noise out.** Both
  left out every warning raised inside numpy, scipy, statsmodels, pandas, patsy and scikit-learn, to spare a caller
  the noise of a saturated fit's division by zero. Three things were wrong with that filter:
  - It dropped by where a warning came from, never by what it said. A warning whose class says that a fit stopped
    before it converged, that a Hessian could not be inverted, that a separation was perfect or that a matrix was
    solved near singularity is now kept, for `library_warnings` in a tool's result and for the warnings of the page.
    The binomial and Poisson fits of `analyze_experiment` still silence statsmodels themselves, so their own
    warnings do not reach this filter yet.
  - On factori.al it matched nothing. The packages there carry file names such as `numpy/_core/fromnumeric.py`,
    with no folder in front, so their arithmetic warnings were shown to the reader as if they were about the runs.
  - Elsewhere it matched too much: any file under a folder named `numpy`, `pandas` and so on counted as that
    package's, so a checkout of this library below such a folder lost its own warnings.
