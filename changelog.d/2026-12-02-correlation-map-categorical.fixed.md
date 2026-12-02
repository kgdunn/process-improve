- **The correlation map takes a categorical factor.** `visualize_doe(plot_type="correlation_map")` raised
  `could not convert string to float` for a design with a column of labels. A categorical factor of two
  levels is now one row and column of the map, its levels in sorted order coded -1 and +1, with no square,
  as `compare_designs` takes it. A factor of more levels is refused with a message that says why.
