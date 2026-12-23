- **PCA cross-validation says when it supports no component.** `PCA.select_n_components` recommended every
  component on a table of noise: as many components as the data have give a Q² of exactly 0 whatever the data
  are, and every smaller number was below 0. It now recommends 1, with a `SpecificationWarning`, when no number
  of components has a Q² above 0, and `mva_fit(n_components="auto")` carries a note that says so. On 60 tables of
  noise, 30 rows by 6 columns, it recommended 6 components every time, and now 1, with the warning, every time;
  the choice does not change where some Q² is above 0 (#1978).
- **A PCA or PLS model with nothing left over has no SPE limit in the workbench.** Such a model reproduces every
  row, so its SPE is rounding error; `mva_fit` gave a limit of 2e-15 and listed rows beyond it. `Fit.limits()`,
  `mva_fit` and `mva_predict` now give no SPE limit (NaN, null in a tool's result), `mva_fit` says why, and the
  multivariate page draws no limit line (#1978).
