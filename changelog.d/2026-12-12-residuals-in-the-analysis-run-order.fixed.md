- The residuals-vs-run-order plot draws each residual at the place in the run order that the
  analysis used, which `residual_diagnostics["run_order"]["positions"]` now holds. Before, it read the
  order from `design_data`, and drew the residuals in the rows' order, with no message, when
  `design_data` had no response column or held its rows in another order than the data that was
  analyzed (#1679).
