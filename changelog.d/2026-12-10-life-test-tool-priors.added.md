- The `accelerated_life_test_plan` tool takes a prior for a planning value (normal, lognormal or uniform), as the
  Python function does: it evaluates a plan over the prior, and chooses one for a single stress, as a choice for
  more takes too long for a tool call (#1554).
- A prior too wide for a float to hold its values is refused, naming the parameter, in `nonlinear_design` and
  `accelerated_life_test_plan`; a planning value that is not positive is named with its smallest value (#1554).
