- `move_doehlert` and `add_doehlert_factor` record `metadata["runs_made"]`: every run made once the
  design they return is run. Given to the next move as `move_doehlert(..., runs_made=)`, it compares the
  new design with every earlier design of the study, not only the one just before, so a move back onto the
  first design finds all of its runs. A first move takes the design moved to have made as many center
  runs as the new design; give its `design_actual` as `runs_made` if it made another number. A run made
  within a thousandth of each factor's half-range of a run of the new design is taken as that run, so
  settings rounded on a run sheet still match (#1373).
- Montgomery's hexagon (Problem 11.10) is now checked in the reference catalog against the library's
  Doehlert design in two factors, and agrees. A `same_runs` check takes a `scale` for each of the
  library's columns, as the book prints the hexagon's second column at ±√0.75 where the library stretches
  it to ±1 (#1373).
