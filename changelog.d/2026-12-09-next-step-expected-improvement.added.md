- `recommend_next_step` has a new action, `add_runs_by_expected_improvement`. The action applies when the model
  does not fit the repeats, even though the runs fit the full quadratic model in every factor with some evidence
  of an effect. In that case no polynomial describes the response, so the action proposes three runs where a
  Gaussian process of every run expects the most improvement (`suggest_next_runs`). It does so each round until
  the process expects less than 1% more; the optimum is then confirmed, as before. Such studies were
  previously told to confirm, or to move the region. In factori.al the Next stage adds these runs to the run
  sheet like any other runs the results call for. (#1374 N6)
