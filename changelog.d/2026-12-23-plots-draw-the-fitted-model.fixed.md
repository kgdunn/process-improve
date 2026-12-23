- **The plots of a fitted model draw that model's own prediction, whatever its terms.** The `contour`,
  `surface_3d`, `cube_plot`, `square_plot`, `perturbation`, `desirability_contour`, `overlay` and
  `steepest_ascent_path` plots of `visualize_doe` read `I(A ** 2):B` as `I(A ** 2)`, and left out a cube and
  every term of a factor of three or more labels, without a warning. For the model
  `10 + 2A + 3B + 4A^3 + 5A^2 B` the contour at A = B = +1 was drawn at 20 where the model gives 24, and
  `hold_values={"C": "w"}` drew the same surface for every label of C. They now build the fit's own design
  matrix from the formula and the levels in the result, as its `predict` does, for any way the formula writes a
  factor. A factor of labels is held at the label given, or averaged over its levels with runs when `hold_values` does
  not name it, and so are the blocks: `hold_values={"Block": 3}` had no effect. A label the factor does not have
  raises a `ValueError` that lists its labels, and so does a term such as `np.log(A)` in a list of
  coefficients given without the model's formula.
