- **`allocate_budget` gives every stage enough runs for its model, and says when a plan passes the budget.** Its
  "minimum feasible" optimization stage had `2k + 3` runs: 9 for three factors, whose quadratic model has 10
  coefficients. The minimum is now one run more than the coefficients, 11 there, and a tight budget cuts the
  confirmation runs to three before it cuts a stage below its model. A budget too small for that gets the smallest
  plan, with the new key `over_budget` set to `True` and a warning that says by how many runs; before, a budget of 10
  runs for eight factors came back as a total of 12 runs, with a warning that did not say so. The docstring and the user
  guide now state the fractions the code gives (34, 56 and 10 percent). No design of `recommend_strategy` changes.
