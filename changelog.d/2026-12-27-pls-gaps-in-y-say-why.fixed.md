- **`PLS` says why a component with gaps in Y did not converge, and what to do.** With several responses, some missing
  in some rows, a row's Y-score is a ratio with no bound as the loading of its only response nears 0, so a component
  can move about for ever, and is left where the last pass stopped. In 57 of 200 simulated data sets a fit of four
  components had one, and 200 passes more changed a prediction by up to 2.4 standard deviations of the noise. The
  docstring of `missing_data_settings` now states the limit, and the warning names the cause and two ways out: one
  model per response, or `md_method="tsr"`. The fits themselves are as before.
