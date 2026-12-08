- **Kenward-Roger tests on 4 or 2 error degrees of freedom.** A split-plot analysis with
  `df_method="kenward_roger"` raised `ZeroDivisionError` for some data sets when a test's denominator had
  exactly 4 degrees of freedom, such as a whole-plot factor in 3 blocks of 3 whole plots, and on 2 it
  could return a denominator of 2.13 where the classical test has 2. Both are limits of the
  approximation that rounding decides whether the data hit exactly; the test now takes the limits, as R's
  pbkrtest does, and returns 4 and 2 for every data set of such a layout (#1677).
