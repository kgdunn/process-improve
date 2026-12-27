- **The `evaluate_design` tool names a response left in `design_matrix`.** It reads every column as a factor, and
  `analyze_experiment` takes the response in the same list: a replicated 2² with its response, scaled to lie between -1
  and +1, was given a D-efficiency of 1.1 in place of 100, with nothing to say why. A column that has the values of a
  measured response is now named in `library_warnings`, and the description says what the matrix may hold.
