- **`run_sheet` keeps the plots of a design with hard-to-change factors.** The sheet of a split-plot design left out
  its `WholePlot` column, so it did not say when to set the hard-to-change factor again, and the sheet read back was
  analyzed as completely randomized: with a variance between whole plots equal to that between runs, a hard-to-change
  factor with no effect was significant at the 5% level in 13% of simulated experiments. `WholePlot`, `SubPlot`, `Row`
  and `Column` are now written as `Block` is, by the `write_run_sheet` tool too, and read back (#1970).
