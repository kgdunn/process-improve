- **`analyze_experiment` takes the result of `generate_design`.** `analyze_experiment(generate_design(...), y)`
  stopped with `AttributeError: 'DesignResult' object has no attribute 'copy'`; it now analyzes the result's
  `design`, the runs in coded units, as `evaluate_design` does, with the responses in the order of its rows.
