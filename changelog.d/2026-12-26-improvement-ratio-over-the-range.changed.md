- **`suggest_next_runs` gives the same verdict wherever the response's zero is.** For a response to
  raise or lower, `improvement_ratio` was the expected improvement over the size of the best result,
  so a constant added to the response changed it, and with it `little_to_gain` and the browser app's
  advice to stop: on ten runs of a bowl it was 0.98, and 0.0000025 with 1,000 added to every result.
  It is now a fraction of the range of the results, 0.006 in both, as `recommend_next_step` takes it.
  For a target it is still a fraction of the best result's distance from the target.
