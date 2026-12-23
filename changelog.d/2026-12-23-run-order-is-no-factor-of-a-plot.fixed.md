- **The interaction, cube and square plots no longer take `RunOrder`, `Block` or `WholePlot` as a factor.** For a
  design from `generate_design` with no `factors_to_plot`, the interaction plot was of `RunOrder x A`. The two plot
  columns of a strip-plot or split-split-plot design (`Row` and `Column`, `WholePlot` and `SubPlot`) are left out as the
  analysis leaves them out. A function in
  the model's formula is no longer read as a factor either: `C(Catalyst)` gave one named `C`.
