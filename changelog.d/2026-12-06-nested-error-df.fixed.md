- **Error degrees of freedom of nested random effects.** `analyze_experiment(analysis_type="split_plot",
  whole_plot=[...])` with one grouping inside another (subplots inside whole plots) counted the
  whole plots' degrees of freedom again in the subplots' `error_df`, and put a whole-plot term in
  the subplots' stratum when the subplot column was named first. The tests and their degrees of
  freedom were not affected. Crossed groupings (rows and columns) are unchanged (#1571).
