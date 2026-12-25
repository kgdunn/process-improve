- **`midcourse_correction` keeps `bounds`, `rate_limits` and `seam` for a model fitted with `group_by_batch=True`.** It
  read the tag from the wrong part of each column label of such a model, so the three options, and the grouping of
  `n_knots`, were dropped without a message. With `bounds={"u": (0.8, 1.2)}` one schedule came back between 3.77 and
  4.18; it now lies between 1.12 and 1.20, as for `group_by_batch=False` (#1984).
- **A limit that nothing would use is refused.** A key of `bounds` or `rate_limits` that is not the tag of a free column
  (or, in `MidCourseCorrector`, not in `mv_tags`), a key of `seam` that is not a tag of the model, and an unknown key of
  `weights` were ignored; each now raises a `ValueError` that names the key and the ones it can be (#1984).
