- **`age_col` in `f_agemin`, `f_agemax` and `BatchFeatureExtractor`** names the column that holds the time or the sample
  number within the batch, and the feature is then that column's value where the tag is lowest or highest. Without it the
  feature is the index label, as before. For batches stacked under one running index that label counts from the top of
  the data: three equal batches of 6 samples that peak at sample 2 give 2, 8 and 14. A `UserWarning` now says so when
  the integer labels never repeat from one batch to the next (#1984).
