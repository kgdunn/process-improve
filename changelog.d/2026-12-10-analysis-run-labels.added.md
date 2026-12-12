- `analyze_experiment`'s `residual_diagnostics` gives `run_labels`, each run's label in the data, in the order of its
  per-run lists (residuals, leverage, Cook's distance and the rest): a run left out for a missing response no longer
  moves the runs after it. Through the tool a run's label is its row in the list of runs, from 0. A label that
  JSON cannot write (a `Timestamp`, a tuple of a `MultiIndex`, NaN) is given as its text, and the `note` says when
  the data's index repeats a label (#1679).
- With `"anova"` and `"coefficients"` both asked for, `anova_note` names each term of one degree of freedom whose
  ANOVA p-value differs from the t-test in the coefficients table (in a design that is not orthogonal, or with
  `coding="actual"`), with both p-values, and says what each adjusts for (#1679).
- The `analyze_experiment` tool says how a `Block` column enters the model (#1679).
