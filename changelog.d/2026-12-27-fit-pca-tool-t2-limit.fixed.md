- **The `fit_pca` tool judges its training rows by the limit for those rows.** It used the T² limit for new rows, where
  the `detect_multivariate_outliers` tool uses the one for the rows the model was fitted to: 7.43 against 5.49 at 95%
  with 25 rows and 2 components, so a row between the two was an outlier in one tool and not in the other. Both now use
  the second, `fit_pca` also returns `t2_limit` and `spe_limit`, and `t2_limit_note` and each outlier's
  `hotellings_t2_limit_note` say which limit it is, where `fit_pca` gave a notice about a change in version 3.0.
