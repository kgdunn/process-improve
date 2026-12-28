- **The pages on reproducibility, errors and deprecations say what the package does.** A seed is read as NumPy's
  `default_rng` reads it, not as scikit-learn does. A seed that the library fixes itself is one of two stated
  exceptions, and `tests/test_fixed_seeds.py` lists each with its reason. The error page says which fits raise when
  they do not converge and which return the last iteration with a warning, and when `except Exception` is allowed.
  The deprecation page names `diagnose`, not `predict`, as what returns a `Bunch` in `multivariate` (#1977).
