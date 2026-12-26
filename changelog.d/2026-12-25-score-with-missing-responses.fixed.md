- **`score` takes a Y with missing cells, as `fit` does.** `PLS.score`, `MBPLS.score`, `TPLS.score` and the named
  metrics of `make_tpls_scorer` failed with "Input contains NaN", so a cross-validated search could not run on data the
  model fits. Each column of Y is now judged over the cells it has, and the columns are averaged as before. A column
  with too few cells for the metric, one for R², is left out. A complete Y has the score it had (#1986).
