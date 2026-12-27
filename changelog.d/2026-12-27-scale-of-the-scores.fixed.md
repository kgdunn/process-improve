- **`boundary_occupancy` and `detection_rate` warn when scores lie outside the scale they assume.** Both take the scale
  to run from 0 to 10 unless `lo` and `hi` say otherwise. For scores from 20 to 80 on a 0 to 100 scale,
  `boundary_occupancy` reported every score at the ceiling (`frac_ceiling` 1.0) and said nothing. The numbers are the
  same; a `SpecificationWarning` now asks for the ends of the panel's scale (#1983).
