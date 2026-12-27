- **`classify_zero_states` no longer counts a missing cell as non-zero.** For the values 0, 0, 1.2, missing, 3.0 and
  missing, `n_nonzero` was 4 and is 2, so `n_zero`, `n_nonzero` and `n_missing` add up to the number of products
  (#1983).
