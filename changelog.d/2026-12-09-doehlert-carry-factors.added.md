- `move_doehlert` and `add_doehlert_factor` record the factors of the design they return in
  `metadata["factors"]`, with the moved ranges, so a second move or an added factor starts from the
  design just made. `add_doehlert_factor(..., earlier_center_points=)` says how many center runs the
  earlier design made; the new design's center runs beyond those are new runs (#1373).
