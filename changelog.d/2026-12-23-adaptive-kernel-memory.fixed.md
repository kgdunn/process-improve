- **`forgetting_factor` of `AdaptivePCA` and `AdaptivePLS` now sets their memory, whatever the
  number of training rows.** The kernel is a sum over the `N` training rows, and a new row entered
  it as one row at a weight of `forgetting_factor`, so the model forgot at a rate of about
  `forgetting_factor / (N - 1)`. With 500 training rows and a factor of 0.02, the loading was still
  the training one after 3000 rows of a process whose columns correlated otherwise, and
  `distance_` read 0.99 of 1, no drift; it now reads 0.30 after 100 rows, as the textbook update
  does. A model of the default settings now adapts within about 50 rows, so its loadings,
  predictions and `distance_` move; `forgetting_factor=0` still freezes them. A short memory
  costs a little on a process that does not change: with 500 training rows, the prediction error of
  `AdaptivePLS` is about 1% larger than before. Divide `forgetting_factor` by `N - 1` for the
  speed it had (#1971).
- **`AdaptivePLS` learns a changed gain between the inputs and the response.** `X'Y` was re-scaled to
  its own training norm at every update, so the size of the relation could not change. It now takes
  the re-scale and the injection weight of its `X'X` (#1971).
- **`AdaptivePLS` holds its regression between responses.** On a row without a response the weights
  and the scaled coefficients no longer move, and the loadings and the score spread do. The
  regression is read from the rows with a response alone (#1971).
