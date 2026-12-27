- **The best settings say when the clock ended the search for them.** The exact search of `optimize_responses`,
  which proves a setting where the models are straight lines, may take 20 seconds, and nothing in the result said when
  that limit had cut it short. The desirability result now has `stopped_by_time_limit`; the docstring says what then
  depends on the machine. `proven_optimal` was already False without a bound worked out in time (#1980).
