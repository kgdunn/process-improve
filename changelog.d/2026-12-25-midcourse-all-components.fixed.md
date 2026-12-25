- **The mid-course code takes a `BatchPLS` fitted with `n_components=None`.** `midcourse_correction` and
  `MidCourseCorrector` read the number of components that was asked for, not the number fitted, and stopped with
  `int() argument must be ... not 'NoneType'` (#1984).
