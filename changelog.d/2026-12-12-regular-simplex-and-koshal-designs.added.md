- Two saturated designs, with as many runs as the model has coefficients (#788). `regular_simplex(k, scale)`
  builds Box's (1952) regular simplex first-order design in `k + 1` runs, and `koshal_design(k, order)`
  builds Koshal's one-factor-at-a-time design for a polynomial of any order. `generate_design` takes
  `design_type="regular_simplex"` (inside the factors' ranges, with center runs) and `design_type="koshal"`
  (a run per coefficient of `model_type`, from each factor's low). Box and Draper's Table 15.14a,
  Table 15.15 and Exercise 15.9 are now checked by the reference catalogue.
