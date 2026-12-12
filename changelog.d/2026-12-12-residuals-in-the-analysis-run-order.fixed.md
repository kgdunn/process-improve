- The residuals-vs-run-order plot draws each residual at the place in the run order that the
  analysis used, which `residual_diagnostics["run_order"]["positions"]` now holds, also for a
  saturated fit. Before, it read the order from `design_data`: with no response column there it drew
  the residuals in the rows' order, with no message, and with the rows in another order than the data
  that was analyzed it gave each residual another run's number (#1679). A `RunOrder` with an infinite
  value is no longer taken as a run order.
