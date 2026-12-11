- `optimal_measure` no longer refuses candidates whose categorical column declares a category that no
  candidate has. Such a category gave the model a column of zeros, and the error said that the candidates
  could not estimate the model. It is now dropped, as it holds no setting (#972).
