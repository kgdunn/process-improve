- **`steepest_path` turns along the linear limits it meets, and reports the gradient (#798 S4, S5).**
  `steepest_path(fit, 0.1, 30, constraints=["X1 + X2 + X3 >= 26.4", "X3 <= 8"])` follows the
  steepest ascent until it meets a limit, then goes on along it, its direction the gradient less the
  part that would cross the limits it is on (Box and Draper, 2007, Sections 6.5 and 19.6), until it
  meets the next or no direction within the limits follows the gradient at the base. The result's `legs` give each
  straight piece: its start, its direction, the limits it runs along with the multiple of each taken
  from the gradient, and where it meets the next. It also gives `gradient`, `gradient_norm`, `end`,
  and each step's `leg` and `theta`, the multiple of the leg's direction. Box and Draper's
  Exercise 6.4 and the dog-leg path of Exercise 19.6 reproduce.
  A limit linear over the factors' ranges only, such as `abs(A) <= 5` with `A` above zero, is refused,
  as the path leaves the ranges.
