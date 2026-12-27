- **The best settings say when they are one of many.** A goal to maximize with no `high` takes the largest response
  observed, which a fitted surface can pass over a whole area. The composite desirability is 1 there, and
  `optimize_responses` reported one setting of that area as proven: for a quadratic fit with its maximum of 81.25 at
  (0.41, -0.37) and a largest response of 80.07, the setting was (0.55, -0.12) with `random_state=42` and
  (0.66, -0.18) with 1. The setting is as it was; the result now has `other_settings_as_good`, and a `note` that names
  the limit that was passed. `proven_optimal` says that no setting has a higher composite desirability (#1980).
