- `combination_coverage` and its agent tool take `higher_strength`, the sets of factors of
  `covering_array`, and count each set's combinations at its strength beside those of any
  `strength` factors: an array of variable strength is checked in one call. `failing_combinations`
  takes it too, so a failure caused by a combination of more factors of a set is listed (#1553).
