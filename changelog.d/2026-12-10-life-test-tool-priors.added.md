- The `accelerated_life_test_plan` tool takes a prior for a planning value (normal, lognormal or uniform), as the
  Python function does: it evaluates a plan over the prior, and chooses one for up to two stresses, as a choice for
  more takes too long for a tool call (#1554).
