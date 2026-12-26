- **`maxdiff_design` makes only designs that `maxdiff_analysis` can score.** With few sets for the items, the sets
  could leave the items in groups never shown together, with no warning, and the analysis then refused every answer:
  9 items in 4 sets of 3 did so for 9 of 20 seeds. Such a design now has items exchanged between its sets until they
  are all connected, each shown as often as before; a design that was connected keeps its sets for the same seed.
  Sizes that cannot connect the items (fewer than `(n_items - 1) / (items_per_set - 1)` sets over all the versions,
  such as 12 items in 3 sets of 4 in one version) are refused, with the number of sets or versions that can (#1991).
