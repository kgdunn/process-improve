- `ratios_to_proportions` and `proportions_to_ratios` convert mixture blends to and from ratio variables, such as
  `x2 / x1` and `x2 / x3`: `q - 1` ratios that link the `q` components fix a blend, so a factorial or composite
  design in the ratios is a mixture design. `project_mixture` leaves components out of a mixture design, and
  gives the design in the amounts of those kept, their total amount, and the blend of the kept components
  (Box and Draper 2007, Sections 18.1, 18.2 and 18.4; #973 M5 and M6).
