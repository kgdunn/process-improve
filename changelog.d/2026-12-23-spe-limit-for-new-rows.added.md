- **An SPE limit for new rows: `spe_limit(judged_rows="new")`.** The limit is fitted to the SPE of
  the rows the model was fitted to, which are smaller than those of new rows, and it was the only
  one there was: with 30 rows of 20 variables and 3 components, about 20% of new rows in control lay
  beyond the 95% limit. The limit for new rows is fitted to `SPE / (1 - leverage)`, close to the SPE
  of each row left out of the fit, and about 7% lie beyond it (5% with 60 rows). `PCA`, `PLS`, `PLSDA`,
  `PRM`, `OPLS`, `BatchPCA` and `BatchPLS` take it, and so do `block_spe_limit` and `super_spe_limit` of
  `MBPCA` and `MBPLS`. The default, `judged_rows="fitted"`, gives the same limit as before (#1971).
