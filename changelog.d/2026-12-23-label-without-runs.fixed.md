- **A label that no run has left no longer costs `analyze_experiment` the rank of its model.** A factor of pandas'
  category type keeps a label after its runs are filtered out, or when their responses are missing. The model then
  had a column of zeros for it: the fit was reported as rank deficient, and `split_plot` refused it. The runs left
  are now analyzed as they are with the same labels as text. `new_points` at such a label are refused, also as with
  text, where the prediction was of a label the model knew nothing of.
