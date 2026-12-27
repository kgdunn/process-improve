- **`pca_predict` no longer says that a row it could not score is not an outlier.** A new row with a missing value got a
  null T² and SPE and `is_outlier: false`; it now gets `is_outlier: null`. `pca_predict` and `pls_predict` list such
  rows, with the reason, under `not_judged`. Estimating the scores from the values the row has takes the training
  residuals, which `model_params` does not hold; `PCA.diagnose` and `PLS.diagnose` do it.
- **The T² limit of `pca_predict` and `pls_predict` counts the components fitted, not the number asked for.** Six
  components asked of 20 rows and four columns gave the limit for six, 24.3; the model has four, whose limit is 15.0.
