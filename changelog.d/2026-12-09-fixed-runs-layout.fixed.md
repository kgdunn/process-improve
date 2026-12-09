- A split-split-plot or strip-plot design from `generate_design` now places each fixed run where its
  whole plot and subplot, or its row and column, hold no fixed run with other settings. A design's own
  runs, given as `fixed_runs`, can therefore be grown to a larger budget; before, the fixed runs took the
  first places of the layout in their given order and were often refused (#1571).
