- `t2_plot` of an adaptive model (`AdaptivePCA`, `AdaptivePLS`) drew its Hotelling's T² limit from the
  rows monitored since the fit, not from the rows the model was fitted to: after 10 monitored rows of a
  model fitted to 40, a limit of 18.4 where the model's own is 9.27, and an error with none monitored.
  It now draws the model's own limit at the plot's confidence level. A count of components a plot
  cannot draw (any but the full count for an adaptive model, and for the SPE of `OPLS`) is refused
  with the count it can draw, whether or not it is in range; before, a count out of range was told
  the number of components fitted (#1149).
