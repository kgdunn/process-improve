- **The design catalog's `runs_per_parameter` counts the coefficients of the model it speaks of.** It
  counted every factor as a numeric one: one coefficient for a categorical factor of any number of
  levels, so 56 dice of four colors stated 28 runs per coefficient where it is 14, and a square for a
  categorical factor in the full quadratic. It now divides by the columns of the design's own model;
  168 published designs state a smaller value and 5 a larger one. A design of numeric factors keeps
  its value.
