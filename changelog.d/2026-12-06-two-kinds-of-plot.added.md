- **Split-split-plot and strip-plot designs.** `generate_design(..., hard_to_change=[...],
  very_hard_to_change=[...])` builds a design with two kinds of plot. By default they are nested, a
  split-split-plot design: the very-hard-to-change factors are set once for each whole plot, the
  hard-to-change factors once for each subplot inside it, and the design has `WholePlot` and
  `SubPlot` columns. With `crossed=True` they are crossed, a strip-plot (two-way split-plot)
  design with `Row` and `Column` columns, where every row meets every column in one run. The
  designs are D-, I- or A-optimal on `X'V^-1 X`, by coordinate exchange. `evaluate_design`
  (`random_effects`) and `compare_designs` score them with both variances, and
  `analyze_experiment(analysis_type="split_plot")` finds both columns and tests each term in its
  own stratum. `split_split_plot_design`, `strip_plot_design` and their layout and option classes
  are now exported from `process_improve.experiments`, and the `generate_design` tool takes the two
  new arguments (#1571).
