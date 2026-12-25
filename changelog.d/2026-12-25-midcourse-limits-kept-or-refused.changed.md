- **`midcourse_correction` keeps `bounds`, `rate_limits` and `seam` for a model fitted with `group_by_batch=True`.** It
  read the tag from the wrong part of each column label of such a model, so the three options, and the grouping of
  `n_knots`, were dropped without a message. With `bounds={"u": (0.8, 1.2)}` one schedule came back between 3.77 and
  4.18; it now lies between 1.12 and 1.20, as for `group_by_batch=False` (#1984).
- **A mistyped limit is refused.** A key of `bounds`, `rate_limits` or `seam` that names no tag of the model, and an
  unknown key of `weights`, were ignored; each now raises a `ValueError` that names the key and the ones it can be, in
  `midcourse_correction` and in `MidCourseCorrector`. A limit for a tag of the model that has no free column at a
  decision point is accepted and limits nothing, as before, so one dict serves every decision point (#1984).
