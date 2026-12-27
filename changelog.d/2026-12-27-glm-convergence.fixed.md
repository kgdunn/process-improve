- **A generalized linear model that found no maximum of its likelihood is refused, not printed as a fit.**
  `analyze_experiment(analysis_type="glm")` did not check where its search stopped. Some models with `link="cloglog"`
  had run off to means of 0 and 1 and gave p = 0.0 for every term; with `link="log"` or `"identity"` a run fitted at a
  chance of exactly 1, or a mean count of 0, gave a factor with no effect p < 1e-6; and some stopped on `Singular
  matrix`. Each now raises an error that says what happened and which link avoids it. The canonical links of pass and
  fail results and counts, which the browser app uses, do not reach such an end.
- **A saturated generalized linear model with a `dispersion` given as a number fits the results themselves.** Its search
  stopped after one step: for y = 3, 8, 12 and 17 the fitted means of a gamma model with a log link were 3.8, 8.1, 12.0
  and 17.5.
