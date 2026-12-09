- `t2_plot` of an adaptive model (`AdaptivePCA`, `AdaptivePLS`) drew its Hotelling's T² limit from the
  rows monitored since the fit, not from the rows the model was fitted to: after 10 monitored rows of a
  model fitted to 40, a limit of 18.4 where the model's own is 9.27, and an error with none monitored.
  It now draws the model's own limit. A count of components an adaptive model does not keep is refused
  with the count it keeps, whether or not it is in range (#1149).
