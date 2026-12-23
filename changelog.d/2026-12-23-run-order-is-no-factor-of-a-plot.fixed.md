- **The interaction, cube and square plots no longer take `RunOrder`, `Block` or `WholePlot` as a factor.** For a
  design from `generate_design` with no `factors_to_plot`, the interaction plot was of `RunOrder x A`. A function in
  the model's formula is no longer read as a factor either: `C(Catalyst)` gave one named `C`.
