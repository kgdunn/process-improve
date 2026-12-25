- **The aligned batches of `batch_dtw` go straight into `BatchPCA`, `BatchPLS` and `unfold_blocks`.** The `batch_id`
  column that `batch_dtw` adds was counted as a tag: `n_tags_` was one too high and `predict_online` failed, and with
  text identifiers the fit was refused for a column that is not a number. It now names the batch and nothing else
  (#1984).
- **`batch_dtw` carries a text column along**, such as the phase of each sample, where it stopped with "could not
  convert string to float" after the whole alignment. Such a column takes the value of the nearest sample;
  `align_with_path` gave every row the batch's first label (#1984).
