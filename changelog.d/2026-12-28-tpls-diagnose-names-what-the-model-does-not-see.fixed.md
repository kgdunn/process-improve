- **`TPLS.diagnose` warns when a new row has a value the model does not see.** The fit leaves out a column of F or Z
  with no variance or no observed value, such as the column of zeros of a material that no training blend uses, and
  `diagnose` reads every cell of that column as missing. A new blend that used the material got the scores, the
  predictions and the SPE of the same blend without it, and nothing said so: on made-up blends, taking a material from
  50% of a blend to 10% left the prediction where it was. The numbers are the same; a `SpecificationWarning` now names
  each group and its columns and counts the rows, once for the call. `TPLS.score` reads its rows through `diagnose`, so
  a cross-validation says the same of a fold whose model left a material out. Nothing is named where the value is not
  read as missing: in F used as given (`skip_f_matrix_preprocessing=True`), which is not scaled, or in a group whose
  weight is zero because its D has no variation, where the SPE shows it (#2051).
