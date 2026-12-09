- A split-split-plot design and a strip-plot design take `constraints` and `fixed_runs`, in `generate_design`
  and through the new `region` and `fixed_runs` of `SplitSplitPlotOptions` and `StripPlotOptions`. Every run
  that is not fixed keeps to the limits. The fixed runs are the design's first runs, and a plot, row or column
  that holds one keeps its settings for all its runs. A candidate set and blocks are still refused with two
  kinds of plot.
