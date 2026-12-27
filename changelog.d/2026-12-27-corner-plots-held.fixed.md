- **The cube plot and the square plot say where they hold the factors they do not draw.** Their corners are the model
  with every other factor at its center, or at `hold_values`, and nothing said so: in a half fraction of four factors,
  fitted exactly, a corner read 9 and the run there 8, because that run was at D = -1. The title now ends with "D held
  at 0", `metadata["held"]` holds it, and a run's tooltip says its mean is at the run's own D. The square plot also
  printed "nan" at a corner that was not run, and now writes nothing there (#1982).
