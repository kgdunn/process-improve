- **A highlighted row leaves the other rows of an SPE, T2 or score plot in order.** With `items_to_highlight`,
  `spe_plot` and `t2_plot` drew the observations in an order that changed with each Python process when their labels
  are text: of 40 rows named `b00` to `b39`, the first points drawn were `b37`, `b39`, `b03`. The points and the axis
  now follow the order of the rows, the highlighted ones in their own places, and two rows of one label are two points.
  `score_plot` lists its points in that order too (#1986).
