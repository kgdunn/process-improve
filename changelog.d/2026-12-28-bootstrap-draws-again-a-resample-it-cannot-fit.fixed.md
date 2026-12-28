- `PLS.cross_validate(n_bootstrap=...)`, and so that of `PRM` and of `PLSDA`, stopped with `NotEnoughVarianceError`
  when one bootstrap resample held too few distinct rows for the components asked for: with 8 rows, 4 components
  and 100 resamples, on every one of 40 seeds. Such a resample is now drawn again, as one on whose rows Y does
  not vary already was, and a `SpecificationWarning` gives the number drawn again. A seed whose resamples could
  all be fitted gives the result it gave before.
