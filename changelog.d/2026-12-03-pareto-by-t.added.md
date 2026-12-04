- **The Pareto chart of a fitted model ranks the terms by t ratio**, each effect over its standard error, and
  draws two limits: the individual t limit, and a simultaneous limit that all the terms of a model with no
  effects stay under with probability `1 - alpha`. The simultaneous limit is the studentized maximum modulus:
  exact for an orthogonal design, on the safe side for correlated estimates, and never wider than Bonferroni's
  (#1580). The chart's metadata holds each bar and the limits. `rank_by="effect"` draws the effects instead,
  with Lenth's margins when the analysis has `"lenth_method"`; the `visualize_doe` tool takes `rank_by` too. A
  positive and a negative effect each have an entry in Plotly's legend, and a term is named as in a formula (`A·B`).
  See the user-guide page "Which terms matter".
