- **`dict_to_wide` no longer averages two batches of one name.** Frames whose `batch_id` columns held the same value
  became one row, their average, so `BatchPCA` and `BatchPLS` could be fitted to fewer batches than they were given.
  They are refused by name, as is a frame that holds two batches. A tag that is missing at one sample in every batch
  keeps its column (#1984).
- **Batches numbered again keep their names in every result.** When the `batch_id` column differs from the
  dictionary's keys, `transform`, `diagnose` and `predict` of `BatchPCA` and `BatchPLS` returned rows of NaN; they
  return the scores and the predictions, under the names in that column. Names that are text are taken too (#1984).
- **`dict_to_melted` takes batches of unequal length**, as `melted_to_dict` gives them. It raised "All batches must
  have the same number of samples" (#1984).
