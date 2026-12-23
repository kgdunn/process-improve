- **A label that no run has left no longer costs `analyze_experiment` the rank of its model.** A factor of pandas'
  category type keeps a label after its runs are filtered out, or when their responses are missing. The model then
  had a column of zeros for it: the fit was reported as rank deficient, and `split_plot` refused it. The runs left
  are now analyzed as they are with the same labels as text. `new_points` may be
  copied from the study's rows, category and all. A new point at a label that no run has, in either type, is refused
  with a `ValueError` that names the factor and the label; with the category type it was given a prediction before.
