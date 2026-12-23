- **A run sheet has more columns, and its run number comes back as `RunOrder`.** `run_sheet` and the
  `write_run_sheet` tool write `WholePlot`, `SubPlot`, `Row` and `Column` between `Run` and the factors for a design
  with hard-to-change factors, so code that reads such a sheet by the position of its columns has to move with them.
  `read_run_sheet` and its tool return the `Run` column, in any case, under the name it has in a design, `RunOrder`, and
  refuse a sheet that has both.
  `analyze_experiment` took `Run` for a factor, with its interactions: in one split-plot experiment of 24 runs the
  p-value of the hard-to-change factor went from below 0.0001 to 0.054. The runs read back now give the fit of the
  design itself. A second response, or a column such as the operator, is still a factor to `analyze_experiment`; the
  guide and the tools' descriptions now say which columns to pass on (#1970).
