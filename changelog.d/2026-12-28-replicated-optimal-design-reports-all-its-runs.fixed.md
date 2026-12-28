- **A replicated optimal design reports the variance of all its runs.** With `n_replicates`, an I-, G- or A-optimal
  design reported `metadata["trace_criterion"]` or `metadata["max_prediction_variance"]` of one replicate: 0.43125 for
  a design of 18 runs in two replicates whose average prediction variance is 0.21563. The value is now that of the
  design returned, which `evaluate_design` gives too. A split-plot design, and `log_det_information`, are as they were.
