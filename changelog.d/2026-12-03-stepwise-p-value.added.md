- **Stepwise selection by p-value.** `analyze_experiment(..., analysis_type="model_selection")` takes
  `criterion="p_value"`: terms enter and leave by the p-value of their partial F test, with
  `direction="forward"`, `"backward"` or `"mixed"` (the default: forward, and a term leaves when a later
  entry has made it redundant). `p_enter` and `p_leave` are `significance_level` unless given. Effect
  heredity holds and the blocks stay in, as in the search by AICc. The result lists the `steps` taken,
  each with its term and p-value.
  - A search takes the best of several tests at each step, so it selects a term from pure noise more
    often than `p_enter` says. The result gives that rate for the runs in hand, as
    `familywise_error_rate`, found by running the same search on 2,000 seeded responses of noise. On a
    2^5 factorial with the interactions as candidates it is 0.23 at thresholds of 0.05, and 0.79 at 0.25.
  - `p_enter_for_significance_level` is the `p_enter` that holds that rate at the significance level,
    going forward or mixed.
  - `criterion` also reaches `"aic"` and `"bic"`, which the search had and `analyze_experiment` did not
    pass on. The `analyze_experiment` tool takes the same four options.

  A new user-guide page, "Which terms to keep: stepwise model selection", shows both. Closes #1588.
