- `optimal_measure` no longer refuses candidates whose categorical column declares a category that no
  candidate has. Such a category made the model's columns linearly dependent, and the error said that the
  candidates could not estimate the model. It is now dropped, as it holds no setting, so a categorical column
  with one category in use drops out of the model, as a column of text did already, and the column in
  `support_points` holds the categories in use. A design's categorical column is read as its values, so a
  design whose categories are in another order than the candidates' is no longer refused (#972).
