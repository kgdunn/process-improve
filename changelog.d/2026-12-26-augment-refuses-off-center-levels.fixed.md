- **`augment_design` refuses a design whose levels are not centered on 0 where it places runs about 0.** A design coded
  0/1 was taken as coded -1/+1: its "center" runs repeated the corner with every factor at its low level, its axial runs
  lay around that corner, and its fold-over added runs at -1. `"foldover"`, `"semifold"`, `"add_center_points"`,
  `"add_axial_points"` and `"upgrade_to_rsm"` now raise a `ValueError` that names the columns, their levels and how to
  code them. A `region` gives the ranges, so with one the columns are read as coded; `"replicate"`, `"add_blocks"` and
  the runs chosen for a model or to fill gaps are as before.
