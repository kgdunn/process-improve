- **A replicated ORTH-augment definitive screening design keeps every main effect orthogonal** (#1633). The
  method's own center runs balance the 2 that its fold-over pairs add to each categorical column, so they are now
  made once a replicate, where they were made once. Five numeric and two categorical factors with
  `categorical_method="orth"` and `n_replicates=2` now give 40 runs, not 36, and the categorical columns sum to 0,
  not 2. A DSD-augment design is unchanged: its center runs mirror each other.
