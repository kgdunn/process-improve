- `DesignRegion` diagnostics leave out the gap of a factor with a `min_when_used` (#1259):
  `vertices()` lists the vertices of every piece of the region, none in a gap;
  `volume_fraction()` is exact for the settings that use each such factor, as the sampled
  fraction already was (0.4, not 1, for a factor from 0 to 10 used at 6 or more);
  `shadow()` marks the cells each piece's shadow meets; and `slice_polygon()` is empty at a
  held setting in a gap, and a mask across a gap.
