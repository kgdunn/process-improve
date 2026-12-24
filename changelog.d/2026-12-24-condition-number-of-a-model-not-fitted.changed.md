- **`evaluate_design` gives no condition number for a model the design cannot fit.** A 2^2 factorial has 4 runs for the
  6 terms of the quadratic model, and `condition_number` and `scaled_condition_number` were 1.73, which reads as well
  conditioned; `e_optimality` and `e_efficiency` were rounding error, and could be below zero. All four are now `None`
  with the note that the design is rank-deficient, as `d_efficiency` is, and the `e_criterion` of `information_matrix`
  is 0, as its `d_criterion` is.
- **A term that cannot vary has no correlation in `evaluate_design`.** The squares of a two-level factorial are 1 in
  every run. Under the quadratic model of a 2^2 the `max_abs_r` of `correlation` was 0.0, which reads as uncorrelated,
  and 1.0 for three copies of the same design. It is now `None`, as are the terms' entries in the `matrix`, and
  `result["notes"]` names the terms; pairs that have a correlation keep it. `column_correlation` has the same note.
  An interaction that the main effects reproduce, as in a 2^(3-1), has none in `correlation` either: 0.87 there was
  rounding, as was 0.90 for a 12-run Plackett-Burman design in 11 factors.
- **`evaluate_design` raises no `LinAlgError` for nearly collinear columns.** With a condition number of about 1e8 or
  more every metric could stop with "Singular matrix". The two condition numbers are now given, and what is read from the
  coefficients' variances, of which no digit is left, is `None` with a note that says so.
