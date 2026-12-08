- **`evaluate_design` finds the resolution of a fraction given as its runs.** Without generators,
  `resolution` and `defining_relation` were null with the note "Not a fractional factorial design", while
  `moment_aberration` and `confounding` in the same result treated the runs as the fraction they were. The
  defining relation is now found from the runs: the words whose product column is constant over them, center
  runs aside, each with its sign (`I=-ABCD`), as the generators would give it. A design that is not a regular
  two-level fraction (a Plackett-Burman design, axial runs) has a note that says why there is none (#1679).
- **The standard error of each coefficient, at the `sigma` given.** `estimation_efficiency` gives each
  coefficient's standard error per unit sigma; with `sigma` it also gives `standard_error`, at that sigma.
  The `evaluate_design` tool now lists the metric, which a plan's standard errors are read from (#1679).
