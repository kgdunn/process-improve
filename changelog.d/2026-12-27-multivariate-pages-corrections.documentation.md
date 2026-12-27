- **The multivariate pages of the user guide state several things rightly that they had wrong.** PLS maximizes the
  covariance with Y, not the correlation. With `scale=True` its coefficients are in the original units and act on
  mean-centered, unscaled X. The outlier screen of PCA uses the ESD test with the mean and standard deviation, not
  the median and MAD. PCA fits incomplete data by NIPALS unless asked for `"tsr"`, and has no `"scp"` fit; PLS sets
  its method with `md_method`. A constant column gives a warning, not a `LinAlgError`. `MBPLS` scores an incomplete
  row by one regression over all blocks. The `threshold` argument of `PCA.select_n_components` is gone since 2.0,
  its `"ckf"` scheme is now listed, and the count it recommends on the LDPE data depends on how many are tried. The
  modified RV coefficient is less biased than the RV coefficient, not unbiased: on unrelated blocks of 5000 variables
  and 20 rows it is 0.93. The p-value beside the enrichment counts is 0.0107, not 0.0004.
- **Three of their examples no longer fail.** The walk along the null space, the comparison of the fitted and the
  validated R², and the LDPE multiblock example raised an error. A test now runs the model-inversion page and compares
  the output it shows.
