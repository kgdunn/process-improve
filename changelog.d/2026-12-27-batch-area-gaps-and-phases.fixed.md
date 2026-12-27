- **`f_area` skips a missing sample, and the areas of the phases add up.** One missing value made the area of the
  whole batch NaN; the two measured samples beside it are now joined by a straight line (six samples of 1.0, one of
  them missing: NaN before, 5.0 now). Where a tag has no value at the start or the end of a batch, the area is that of
  the measured part, and a warning names the tag. With `phase_col`, the interval between two phases was in neither; it
  now belongs to the phase that ends, so two phases of a batch of area 9.0 give 5.0 and 4.0, not 4.0 and 4.0 (#1984).
