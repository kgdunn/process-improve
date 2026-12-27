- **Docstrings of the multivariate models say what the code does.** `distance_` of the adaptive models is the overlap
  with the training subspace, which falls as the model drifts; the quickstart called it the drift. `center()` skips
  missing values by default. The bars of `coefficient_plot` are in units of Y per unit of X, so they compare variables
  only when X was autoscaled before the fit. `TPLS.r2_frac` holds the R² of each component alone, and the rotated
  loadings behind `TPLS.vip(method="deflated")` do not give back the super scores. `PLS.invert` gives the scores of
  least norm, and `OPLS.invert` the input with no orthogonal score, which is not the shortest. FAMD describes the
  coordinate of a level, and MFA what its group weights multiply. The caller, not `PCA`, autoscales X.
- **The docstrings on choosing a number of components are corrected**: which tail the van der Voet test counts, that
  the threshold on the gain in Q² is not Wold's R criterion, what the covariance permutation test asks, and that the
  predictive rules of `compare_cv_criteria` never return 0. On noise, the Q² of `cv_scheme="ckf"` is -0.02 on average
  for 60 rows and 12 columns and +0.05 for 30 rows and 20 columns; the docstring gave the value of one draw.
- **Four sources are cited rightly.** The article of Miller, Swanson and Heckler on contribution plots is of 1998. The
  Bayes threshold of `PLSDA` follows Pérez, Ferré and Boqué (2009). `ASCA(add_residuals=True)` is APCA; ASCA+ is the
  least-squares extension of Thiel, Féraud and Govaerts (2017), now cited. The article on VASCA has its volume, and
  `ASCA.vasca` says where it departs from it.
