- **A composite design on a Plackett-Burman cube takes columns that estimate the quadratic model precisely.**
  `cube="plackett_burman"` took the first columns with which the model fits at all: for 10 factors one interaction had
  1.6 million times the variance of an orthogonal design's (a standard error of 180 sigma), for 7 factors 174 times and
  for 11 factors 156 times. The first set of columns that inflates no variance more than 10 times is now taken, or the
  best of 250 sets: 17, 8 and 21 times. The designs for 7 factors and for 9 or more have another cube; the run counts,
  and the designs for 3 to 6 factors, are as before. For 8 factors only the designs whose first columns inflated a
  variance past 10 times change: the face-centered one, and one with a small `alpha` (1.2 or 1.5).
  `metadata["largest_variance_inflation"]` names the least precise
  term and its number, a `UserWarning` says it past 10, and `full_quadratic_estimable` is False past 100.
