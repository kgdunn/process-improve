- `target_projection` and `selectivity_ratio` on a PLS fitted with `scale=False` returned infinite
  scores for an X with an infinite cell. They now refuse it as `predict` does: "Input X contains
  infinity". A missing cell is still skipped.
