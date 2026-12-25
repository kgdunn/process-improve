- **`age_col` in `f_agemin`, `f_agemax` and `BatchFeatureExtractor`** names the column that holds the time or the
  sample number within the batch, and the feature is then that column's value where the tag is lowest or highest. In
  the two functions it can name a level of the index too. Without it the feature is the index label, as before: for
  three equal batches of 6 samples that peak at sample 2, stacked under one running index, 2, 8 and 14. When the
  integer labels never repeat from one batch to the next, a `UserWarning` now says that they are the rows' labels in
  the whole frame, not ages within the batch (#1984).
