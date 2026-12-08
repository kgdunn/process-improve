- **`find_reference_batch` no longer drops the most typical of 3 to 6 batches by their SPE (#1169).**
  With `n - 2` components for the `n` batches it was fitted to, its PCA leaves the residuals one
  direction, along which the batches' coordinates sum to zero, so the 50% SPE limit dropped about half
  of them whatever they were. A batch at the mean of the others was dropped in every one of 200
  simulated sets. Such a model now ranks the batches by their Hotelling's T2 alone. `ResampleAligner`
  and `DTWAligner`, which pick their reference with it, follow.
  A model with as many components as unfolded columns, which leaves no residual, ranks them the same
  way, rather than by the rounding error its SPE holds.
