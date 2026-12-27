- **The recipe `sensory_panel_processing` no longer reads a larger MAM F-test as proof of scale-use differences.** The
  MAM F of the products was larger than the classical one in 45% to 47% of simulated panels in which nobody scales
  differently (8 panelists, 4 or 6 products, 2 replicates). The recipe, and the docstring of `MAMResult`, now give the
  test of the scaling differences themselves, which follows from the two F values (#1983).
