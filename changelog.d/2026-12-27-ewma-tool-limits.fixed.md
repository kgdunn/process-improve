- **The `control_chart` tool gives the limits that each point of an EWMA chart was judged against.** It returned the
  steady-state limits only, and flagged each point against the narrower limits of its own sample: a statistic of 10.10
  at the first sample was reported out of control beside an upper limit of 10.14. `ewma_upper_limits` and
  `ewma_lower_limits` now hold one limit per observation; `upper_control_limit` and `lower_control_limit` keep the
  steady-state values, and the description says which is which.
