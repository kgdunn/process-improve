- **Optimizing a full cubic Scheffé model.** `optimize_responses` refused a model fitted with
  `model="scheffe_cubic"`: it could not read the term `I(A * B * (A - B))`. It now searches the blend for
  that model as for the other three, and `feasible_region` and the steepest path read the term too. The
  second-order analyses (canonical, ridge, stationary point) still refuse it, by name, as they refuse any
  cubic term (#1617).
