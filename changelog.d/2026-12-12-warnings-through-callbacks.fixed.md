- A warning the library raises inside a function that scipy, numpy, pandas, statsmodels or patsy calls back (a
  minimiser's objective, `Series.apply`) now names the caller's line, not the numerical package's. The agent tools
  and the browser app leave out what those packages raise, so they dropped such a warning; they now pass it on.
