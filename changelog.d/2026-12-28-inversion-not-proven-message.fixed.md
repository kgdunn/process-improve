- **`optimal_inversion` says why an answer is not proven optimal when its inputs are the best set.** The search could
  prove that no other set of inputs does better and still stop short of the best amounts of those inputs. The result
  then had `proven_optimal=False` and an empty `message`. The message now says so, with the optimality residual. The
  docstring states the two levels: the search aims at a residual of 1e-6, and an answer is reported optimal for its
  inputs below 1e-3, since where the search ends changes with the platform (#1986).
