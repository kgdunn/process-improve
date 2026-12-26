- **A model of one component has its plots.** `score_plot`, `loading_plot` and `correlation_loadings_plot` draw
  component 1 against component 2 by default, and refused a PCA or PLS model of one component. They now draw the one it
  has: the score against the order of the rows, and a bar per variable for the loadings and the correlation loadings,
  with a line at each variance threshold. `super_score_plot` of `MBPLS` and `MBPCA` does the same. A component that
  the model does not have, asked for by any other number, is refused as before (#1986).
