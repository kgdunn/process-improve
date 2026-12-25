- **`mva_fit` reports the number of components fitted.** `n_components` in its report was the number asked for: with
  3 asked on 2 X columns it said 3 for a model of 2, and the call failed when a row lay beyond a limit. It is now
  2; the number asked for stays in the session, in the model's `variant` (#1976).
