- Two saturated designs, with as many runs as the model has coefficients (#788). `regular_simplex(k, scale)`
  builds Box's (1952) regular simplex first-order design in `k + 1` runs, and `koshal_design(k, order)`
  builds Koshal's one-factor-at-a-time design for a polynomial of any order. `generate_design` takes
  `design_type="regular_simplex"` (inside the factors' ranges, with center runs) and `design_type="koshal"`
  (a run per coefficient of `model_type`, from each factor's low). The reference catalogue now checks
  Box and Draper's Koshal designs of Section 15.6 (Tables 15.14a and 15.15 among them) run for run, and
  the radius, edges and angle of their regular simplex designs (Section 15.2 and Exercise 15.9).
