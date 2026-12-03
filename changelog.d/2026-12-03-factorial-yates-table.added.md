- **Yates's table in the Factorial app.** For a two-level full factorial, "For the statistician" shows
  Yates's algorithm on the corner runs in standard order: each pass's column, and each effect with its
  estimate and sum of squares, so a reader can check the effects by hand. A corner run more than once
  enters as its average; center runs are left out. The Python shown for the analysis gives the same
  table with `yates_table`. Part of #803.
