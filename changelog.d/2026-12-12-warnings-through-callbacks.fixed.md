- A warning raised in a function that the library itself hands to scipy, numpy, pandas, statsmodels or patsy,
  which call it back (an objective the library minimises, a function it passes to `Series.apply`), now names the
  caller's line, not the numerical package's. The agent tools and the browser app leave out what those packages
  raise, so they would have dropped such a warning; they now pass it on.
